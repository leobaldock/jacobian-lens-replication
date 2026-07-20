"""B3: is Gemma's mid-band ||J||~=1 dead zone an artifact of the summed-target
estimator? The fitted lens uses a cotangent at EVERY valid target position (grad at
source p = sum over targets p'>=p, meaned over p). Cancellation across targets could
in principle fake a small norm. Compare against a STRICT per-position Jacobian
J_l[p*->p*] (cotangent at ONE position, gradient read at that position), which has
no cross-target summation and so cannot cancel that way.

Method: Hutchinson probes. For random unit cotangents u, E||J^T u||^2 = ||J||_F^2/d,
so F-norm ~= sqrt(d * mean ||grad||^2). One backward yields all layers' grads.
Validation: the summed-variant probe estimate should track the fitted lens ||J||
per layer. Verdict: if the per-position mid/max ratio is also tiny, dead zone stands.

Writes out/b3_estimator_check_results.json.
"""
import json
import math
from pathlib import Path

import torch
import transformers

import jlens
from jlens.examples import load_wikitext_prompts
from jlens.fitting import ActivationRecorder, valid_position_mask, SKIP_FIRST_N_POSITIONS

MODEL = "unsloth/gemma-4-E2B-it"
LAYERS = [8, 12, 16, 20, 24, 28]  # early / edge / mid / mid / late / late
N_PROMPTS = 5
N_PROBES = 16
MAX_SEQ = 128


def main():
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf, getattr(hf, "model", None)):
        for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, nm, None) is not None:
                setattr(owner, nm, None)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    fitted_norms = {l: float(lens.jacobians[l].float().norm()) for l in LAYERS if l in lens.jacobians}
    d = model.d_model
    target_layer = max(lens.jacobians)  # same target the lens was fit against
    prompts = load_wikitext_prompts(N_PROMPTS)

    sums = {l: [] for l in LAYERS}   # summed-target estimator probe norms^2
    diag = {l: [] for l in LAYERS}   # strict per-position (p*->p*) probe norms^2
    for pi, prompt in enumerate(prompts):
        ids = model.encode(prompt, max_length=MAX_SEQ)
        seq = ids.shape[1]
        mask = valid_position_mask(seq, skip_first=SKIP_FIRST_N_POSITIONS)
        vpos = mask.nonzero(as_tuple=True)[0]
        pstar = int(vpos[-1])  # last valid position for the strict variant
        with ActivationRecorder(model.layers, at=[*LAYERS, target_layer],
                                start_graph_at=min(LAYERS)) as rec, torch.enable_grad():
            model.forward(ids)
            tgt = rec.activations[target_layer]
            srcs = [rec.activations[l] for l in LAYERS]
            vpos_dev = vpos.to(tgt.device)
            for k in range(N_PROBES * 2):
                u = torch.randn(d, device=tgt.device, dtype=tgt.dtype)
                u = u / u.float().norm().to(u.dtype)
                cot = torch.zeros_like(tgt)
                summed = k % 2 == 0
                if summed:
                    cot[0, vpos_dev, :] = u
                else:
                    cot[0, pstar, :] = u
                grads = torch.autograd.grad(tgt, srcs, grad_outputs=cot,
                                            retain_graph=True)
                for l, g in zip(LAYERS, grads):
                    if summed:
                        # match the fitted reduction: mean over valid source positions
                        r = g[0, vpos_dev, :].float().mean(dim=0)
                        sums[l].append(float((r * r).sum()))
                    else:
                        r = g[0, pstar, :].float()
                        diag[l].append(float((r * r).sum()))
            del tgt, srcs
        print(f"  prompt {pi + 1}/{N_PROMPTS} done (seq={seq})", flush=True)

    rows = []
    for l in LAYERS:
        s = math.sqrt(d * sum(sums[l]) / len(sums[l]))
        p = math.sqrt(d * sum(diag[l]) / len(diag[l]))
        rows.append({"layer": l, "probe_summed_fro": round(s, 2),
                     "probe_perpos_fro": round(p, 2),
                     "fitted_fro": round(fitted_norms.get(l, float("nan")), 2)})
    smax = max(r["probe_summed_fro"] for r in rows)
    pmax = max(r["probe_perpos_fro"] for r in rows)
    print("\n=== B3 ESTIMATOR CHECK ===", flush=True)
    print(f"{'layer':>5} {'fitted||J||':>12} {'probe-summed':>13} {'probe-perpos':>13}", flush=True)
    for r in rows:
        print(f"{r['layer']:>5} {r['fitted_fro']:>12} {r['probe_summed_fro']:>13} "
              f"{r['probe_perpos_fro']:>13}", flush=True)
    mid = [r for r in rows if r["layer"] in (16, 20)]
    dz_s = min(r["probe_summed_fro"] for r in mid) / smax
    dz_p = min(r["probe_perpos_fro"] for r in mid) / pmax
    verdict = "DEAD ZONE STANDS (per-position also collapses mid-band)" if dz_p < 0.1 \
        else "ARTIFACT SUSPECTED (per-position norm does NOT collapse mid-band)"
    print(f"  mid/max ratio: summed={dz_s:.4f} per-position={dz_p:.4f}", flush=True)
    print(f"  verdict: {verdict}", flush=True)
    Path("out/b3_estimator_check_results.json").write_text(json.dumps(
        {"rows": rows, "dead_ratio_summed": dz_s, "dead_ratio_perpos": dz_p,
         "verdict": verdict}, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
