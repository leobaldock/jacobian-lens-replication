"""Base-vs-IT geometry comparison (Thread 5 / E48 follow-up). Computes the
three-regime signature on the BASE-Gemma lens using the BASE model's own unembed +
final-norm, and prints it beside the known -it numbers. Answers Leo's hypothesis:
is the mid-band low-||J|| dead zone post-training-dependent?

Dead zone + effrank need only the lens (SVD/norm). cos needs the base unembed.
Run offline after the base lens is fit. Writes out/base_vs_it_geometry.json.
"""
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
import transformers

import jlens

BASE_LENS = "out/gemma4-e2b-base.jlens.pt"
IT_GEO = "out/geometry_analysis.json"  # existing -it geometry, if present


def eff_rank(s):
    p = s / s.sum()
    return float(1 / (p * p).sum())


def main():
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        "models/gemma-4-E2B-base", dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained("models/gemma-4-E2B-base")
    for owner in (hf, getattr(hf, "model", None)):
        for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, nm, None) is not None:
                setattr(owner, nm, None)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained(BASE_LENS)
    W_U = hf.lm_head.weight.detach().float().cpu()
    norm_scale = 1.0 + model._final_norm.weight.detach().float().cpu()  # gemma +1
    d = model.d_model
    nL = model.n_layers

    items = json.load(open("data/experiments/probe-swap.json"))["items"]
    tids = []
    for it in items:
        for v in (" " + it["swap_to"], it["swap_to"]):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                tids.append(e[0]); break
    tids = sorted(set(tids))
    U = W_U[tids] * norm_scale
    Un = U / U.norm(dim=1, keepdim=True)

    rows = []
    for l in sorted(lens.jacobians):
        J = lens.jacobians[l].float()
        S = (J.T @ U.T).T
        Sn = S / S.norm(dim=1, keepdim=True)
        cos = float((Sn * Un).sum(1).mean())
        s = torch.linalg.svdvals(J)
        rows.append({"layer": l, "depth": round(l / (nL - 1), 3),
                     "cos": round(cos, 3), "J_fro": round(float(J.norm()), 1),
                     "eff_rank": round(eff_rank(s), 1)})
        print(f"L{l:>2}({rows[-1]['depth']}) cos={cos:+.3f} ||J||={rows[-1]['J_fro']:>7.1f} "
              f"effrank={rows[-1]['eff_rank']:>6.1f}", flush=True)

    early = [r for r in rows if r["depth"] < 0.35]
    mid = [r for r in rows if 0.4 <= r["depth"] < 0.7]
    late = [r for r in rows if r["depth"] > 0.7]
    jmax = max(r["J_fro"] for r in rows)
    dead = min(r["J_fro"] for r in mid) / jmax
    cos_e = sum(r["cos"] for r in early) / len(early)
    cos_l = sum(r["cos"] for r in late) / len(late)
    summary = {"model": "gemma-4-E2B (BASE)", "n_layers": nL,
               "dead_zone_ratio_mid_over_max": round(dead, 4),
               "cos_early": round(cos_e, 3), "cos_late": round(cos_l, 3),
               "rows": rows}
    print("\n=== BASE-GEMMA GEOMETRY ===", flush=True)
    print(f"  mid/max ||J|| (dead-zone ratio): {dead:.4f} "
          f"{'(DEAD ZONE PRESENT)' if dead < 0.1 else '(NO dead zone / smooth)'}", flush=True)
    print(f"  cos early={cos_e:+.3f} late={cos_l:+.3f}", flush=True)
    print("  --- compare to -it: dead-zone ~0.003 (present), cos 0->~0.6 ---", flush=True)
    print("  READ: dead zone PRESENT in base too => ARCHITECTURE; ABSENT => POST-TRAINING creates it", flush=True)
    Path("out/base_vs_it_geometry.json").write_text(json.dumps(summary, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
