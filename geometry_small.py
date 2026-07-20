"""Thread 6b/6c geometry: dead-zone ratio + cos gradient for a small-model lens,
using the model's own unembed and the correct RMSNorm convention (Gemma = 1+w,
Llama/others = w).

Usage: uv run python geometry_small.py <repo> <lens_path> <out_json>
"""
import json
import sys
from pathlib import Path

import torch
import transformers

import jlens

REPO, LENS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]


def eff_rank(s):
    p = s / s.sum()
    return float(1 / (p * p).sum())


def main():
    hf = transformers.AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(REPO)
    for owner in (hf, getattr(hf, "model", None)):
        for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, nm, None) is not None:
                setattr(owner, nm, None)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained(LENS)
    offset = 1.0 if "gemma" in REPO.lower() else 0.0
    norm_scale = offset + model._final_norm.weight.detach().float().cpu()
    W_U = hf.get_output_embeddings().weight.detach().float().cpu()
    nL = model.n_layers

    words = ("France Paris Japan Tokyo water river gold music ocean money seven "
             "Italy Germany Spain China Russia India Brazil London Berlin").split()
    tids = sorted({e[0] for w in words for v in (" " + w, w)
                   for e in [tok.encode(v, add_special_tokens=False)] if len(e) == 1})
    U = W_U[tids] * norm_scale
    Un = U / U.norm(dim=1, keepdim=True)

    rows = []
    for l in sorted(lens.jacobians):
        J = lens.jacobians[l].float()
        S = (J.T @ U.T).T
        Sn = S / S.norm(dim=1, keepdim=True)
        cos = float((Sn * Un).sum(1).mean())
        sv = torch.linalg.svdvals(J)
        rows.append({"layer": l, "depth": round(l / (nL - 1), 3), "cos": round(cos, 3),
                     "J_fro": round(float(J.norm()), 1),
                     "eff_rank_frac": round(eff_rank(sv) / J.shape[0], 3)})
        print(f"L{l:>2}({rows[-1]['depth']}) cos={cos:+.3f} "
              f"||J||={rows[-1]['J_fro']:>7.1f} effrankf={rows[-1]['eff_rank_frac']:.2f}",
              flush=True)
    mid = [r for r in rows if 0.4 <= r["depth"] < 0.7]
    jmax = max(r["J_fro"] for r in rows)
    dead = min(r["J_fro"] for r in mid) / jmax
    early = [r["cos"] for r in rows if r["depth"] < 0.35]
    late = [r["cos"] for r in rows if r["depth"] > 0.7]
    summary = {"repo": REPO, "n_layers": nL,
               "dead_zone_ratio": round(dead, 4),
               "cos_early": round(sum(early) / len(early), 3),
               "cos_late": round(sum(late) / len(late), 3), "rows": rows}
    print(f"\n=== {REPO}: dead-zone ratio {dead:.4f} "
          f"{'(DEAD ZONE)' if dead < 0.1 else '(smooth)'}; "
          f"cos {summary['cos_early']:+.3f} -> {summary['cos_late']:+.3f} ===", flush=True)
    Path(OUT).write_text(json.dumps(summary, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
