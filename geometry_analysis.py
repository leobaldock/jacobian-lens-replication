"""CPU-only geometry of the Jacobian lens: what the transport does per layer,
and why raw-unembed steering rivals J-lens steering only at late layers.

Reads out/gemma4-e2b-it.jlens.pt and out/unembed.pt. No model forward pass.
"""
import json
import sys
import torch

import jlens

LENS_PATH = sys.argv[1] if len(sys.argv) > 1 else "out/gemma4-e2b-it.jlens.pt"
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "out/geometry_analysis.json"
lens = jlens.JacobianLens.from_pretrained(LENS_PATH)
blob = torch.load("out/unembed.pt")
W_U, norm = blob["W_U"], blob["norm"]          # [V, d], [d]
norm_scale = 1.0 + norm                          # gemma RMSNorm weight offset
layers = sorted(lens.jacobians)
d = W_U.shape[1]

import transformers
tok = transformers.AutoTokenizer.from_pretrained("unsloth/gemma-4-E2B-it")

# swap-target tokens from the causal experiment, single-token only
items = json.load(open("data/experiments/probe-swap.json"))["items"]
tids = []
for it in items:
    for v in (" " + it["swap_to"], it["swap_to"]):
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            tids.append(enc[0]); break
tids = sorted(set(tids))
U = (W_U[tids] * norm_scale)                      # [n, d] unembed dirs (unnorm)
Un = U / U.norm(dim=1, keepdim=True)

def eff_rank(s):  # participation ratio of singular values
    p = (s / s.sum())
    return float(1.0 / (p * p).sum())

rows = []
I = torch.eye(d)
for l in layers:
    J = lens.jacobians[l].float()                 # [d, d], maps h_l -> h_final basis
    # steering direction per token: J^T @ (W_U[t]*norm_scale)
    S = (J.T @ U.T).T                             # [n, d]
    Sn = S / S.norm(dim=1, keepdim=True)
    cos_su = (Sn * Un).sum(dim=1)                 # cos(jlens_dir, unembed_dir)
    # global structure of J
    s = torch.linalg.svdvals(J)
    rows.append({
        "layer": l,
        "cos_jlens_unembed_mean": round(float(cos_su.mean()), 3),
        "cos_jlens_unembed_sd": round(float(cos_su.std()), 3),
        "J_fro": round(float(J.norm()), 1),
        "J_minus_I_fro": round(float((J - I).norm()), 1),
        "sv_max": round(float(s[0]), 2),
        "eff_rank": round(eff_rank(s), 1),
    })
    print(f"L{l:>2}  cos(jlens,unembed)={rows[-1]['cos_jlens_unembed_mean']:+.3f}"
          f"±{rows[-1]['cos_jlens_unembed_sd']:.2f}  "
          f"||J||={rows[-1]['J_fro']:>6.1f}  ||J-I||={rows[-1]['J_minus_I_fro']:>6.1f}  "
          f"svmax={rows[-1]['sv_max']:>6.2f}  effrank={rows[-1]['eff_rank']:>5.1f}",
          flush=True)

json.dump(rows, open(OUT_PATH, "w"), indent=1)
print(f"SAVED {OUT_PATH}", flush=True)
