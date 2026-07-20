"""Extend the B2 scale curve with cos(jlens_dir, unembed_dir) per layer at every
Qwen size (needs the unembed matrices downloaded to out/embeds/). CPU-only, no model
load. cos rising early->late (output-orthogonal -> output-aligned) is the alignment
gradient; this reports whether its SHAPE is scale-universal.

Uses a fixed set of common single-token words as the readout basis (per-model
tokenization). norm_scale: Qwen RMSNorm = weight (no +1). We don't have per-size
final-norm weights here, so cos is computed WITHOUT the norm rescale (direction-only);
this is the same convention for all sizes, so cross-size SHAPE comparison is valid
(absolute cos may differ slightly from the normed version). Gemma E2B's normed cos is
reported separately by geometry_analysis.py.

Writes out/b2_cos_scale_results.json.
"""
import glob
import json
import os
from pathlib import Path

import torch
import transformers

import jlens

HUB = os.path.expanduser("~/.cache/huggingface/hub/models--neuronpedia--jacobian-lens/snapshots")
EMB = Path("out/embeds")
# (name, lens glob, hf repo for tokenizer, unembed file)
SIZES = [
    ("qwen3.5-0.8B", f"{HUB}/*/qwen3.5-0.8b/*/*/Qwen3.5-0.8B_jacobian_lens.pt",
     "Qwen/Qwen3.5-0.8B", "qwen3.5-0.8B_unembed.pt"),
    ("qwen3-1.7B", f"{HUB}/*/qwen3-1.7b/*/*/Qwen3-1.7B_jacobian_lens.pt",
     "Qwen/Qwen3-1.7B", "qwen3-1.7B_unembed.pt"),
    ("qwen3.5-4B", f"{HUB}/*/qwen3.5-4b/*/*/Qwen3.5-4B_jacobian_lens.pt",
     "Qwen/Qwen3.5-4B", None),  # 4B already had embeds via B1; recompute from repo
    ("qwen3-8B", f"{HUB}/*/qwen3-8b/*/*/Qwen3-8B_jacobian_lens.pt",
     "Qwen/Qwen3-8B", "qwen3-8B_unembed.pt"),
]
WORDS = ("France Paris Japan Tokyo water river gold music ocean money seven Italy "
         "Germany Spain China Russia India Brazil London Berlin").split()


def effrank(s):
    p = s / s.sum()
    return float(1 / (p * p).sum())


def main():
    out = {}
    for name, lens_glob, repo, embfile in SIZES:
        lp = glob.glob(lens_glob)
        if not lp:
            print(f"  {name}: lens not present, skip", flush=True)
            continue
        # unembed
        if embfile and (EMB / embfile).exists():
            W = torch.load(EMB / embfile).float()
        else:
            try:
                from safetensors import safe_open
                from huggingface_hub import hf_hub_download
                idx = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))
                cands = [k for k in idx["weight_map"]
                         if k.endswith("embed_tokens.weight") and "visual" not in k]
                key = sorted(cands, key=len)[0]
                fp = hf_hub_download(repo, idx["weight_map"][key])
                with safe_open(fp, framework="pt") as f:
                    W = f.get_tensor(key).float()
            except Exception as e:
                print(f"  {name}: no unembed ({type(e).__name__}), skip", flush=True)
                continue
        tok = transformers.AutoTokenizer.from_pretrained(repo)
        tids = sorted({e[0] for w in WORDS for v in (" " + w, w)
                       for e in [tok.encode(v, add_special_tokens=False)] if len(e) == 1})
        U = W[tids]
        Un = U / U.norm(dim=1, keepdim=True)
        lens = jlens.JacobianLens.from_pretrained(lp[0])
        layers = sorted(lens.jacobians)
        nL = max(layers) + 1
        rows = []
        for l in layers:
            J = lens.jacobians[l].float()
            if J.shape[0] != U.shape[1]:
                print(f"  {name} L{l}: dim mismatch J{J.shape} U{U.shape}, skip layer", flush=True)
                continue
            S = (J.T @ U.T).T
            Sn = S / S.norm(dim=1, keepdim=True)
            cos = float((Sn * Un).sum(1).mean())
            sv = torch.linalg.svdvals(J)
            rows.append({"layer": l, "depth": round(l / (nL - 1), 3),
                         "cos": round(cos, 3), "eff_rank_frac": round(effrank(sv) / J.shape[0], 3)})
        out[name] = rows
        early = [r["cos"] for r in rows if r["depth"] < 0.35]
        late = [r["cos"] for r in rows if r["depth"] > 0.7]
        print(f"  {name:<14} cos early={sum(early)/len(early):+.3f} "
              f"late={sum(late)/len(late):+.3f}  (rise {sum(late)/len(late)-sum(early)/len(early):+.3f})",
              flush=True)
    Path("out/b2_cos_scale_results.json").write_text(json.dumps(out, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
