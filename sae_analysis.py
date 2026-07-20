"""Analyze the trained L12 SAE as a third readout/steering basis.

L12 sits in the high-gain, output-orthogonal early regime (cos(jlens,unembed)
=-0.017), where single-layer unembed steering barely works (10%) but J-lens
does (53%). Questions:
  1. Reconstruction sanity: FVU on held-out wikitext L12 activations.
  2. Does a clean SAE feature exist for each swap concept (decoder cosine to the
     L12 J-lens concept direction)?
  3. Steering: swap bridge-feature -> target-feature in SAE space at L12, continue,
     measure preference flip. Compare to jlens(53%)/unembed(10%); focus on the
     14 items NEITHER J-lens nor unembed flipped (complementarity prediction).

Usage: uv run python sae_analysis.py [sae_dir]
"""
import glob
import json
import sys
from pathlib import Path

import torch
import transformers

import jlens
from jlens.hooks import ActivationRecorder
from sae_lens.saes.sae import SAE

MODEL = "unsloth/gemma-4-E2B-it"
LAYER = 12
OUT_PATH = Path("out/sae_analysis_results.json")


def newest_sae_dir() -> str:
    if len(sys.argv) > 1:
        return sys.argv[1]
    cands = [p for p in glob.glob("out/sae-l12/**/", recursive=True)
             if glob.glob(p + "*.safetensors")]
    if not cands:
        return "out/sae-l12"
    # dirs are named by training-sample count (6000640, 12001280, ...,
    # 30000000). Sort NUMERICALLY by that count so we pick the final (largest)
    # checkpoint, not the lexicographically-last one ('6...' > '30...').
    import re

    def sample_count(p: str) -> int:
        m = re.findall(r"(\d+)", p)
        return int(m[-1]) if m else 0

    return sorted(cands, key=sample_count)[-1]


def main() -> None:
    sae_dir = newest_sae_dir()
    print(f"loading SAE from {sae_dir}", flush=True)
    sae = SAE.load_from_disk(sae_dir, device="mps")
    sae = sae.to(torch.float32)

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16
    ).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf, getattr(hf, "model", None)):
        for name in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, name, None) is not None:
                setattr(owner, name, None)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    w_u = hf.lm_head.weight.detach().float().cpu()
    norm_scale = 1.0 + model._final_norm.weight.detach().float().cpu()

    def rec_l12(text):
        ids = model.encode(text, max_length=128)
        with torch.no_grad(), ActivationRecorder(model.layers, at=[LAYER]) as r:
            model.forward(ids)
        return r.activations[LAYER][0].float()  # [seq, d]

    # 1. FVU on wikitext
    from jlens.examples import load_wikitext_prompts
    fvu_num = fvu_den = 0.0
    for text in load_wikitext_prompts(20, min_chars=400):
        acts = rec_l12(text).to("mps")
        recon = sae.decode(sae.encode(acts))
        fvu_num += ((acts - recon) ** 2).sum().item()
        fvu_den += ((acts - acts.mean(0)) ** 2).sum().item()
    fvu = fvu_num / fvu_den
    print(f"FVU (frac variance unexplained) at L12 = {fvu:.3f}  "
          f"(explained {1-fvu:.1%})", flush=True)

    W_dec = sae.W_dec.detach().float().cpu()          # [d_sae, d]
    W_dec_n = W_dec / W_dec.norm(dim=1, keepdim=True)

    def single_tid(word):
        for v in (" " + word, word):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                return e[0]
        return None

    def jlens_dir_l12(tid):
        v = lens.jacobians[LAYER].T @ (w_u[tid] * norm_scale)
        return v / v.norm()

    # 2. feature alignment: best decoder cosine to each concept's jlens dir
    items = json.load(open("data/experiments/probe-swap.json"))["items"]
    aligns = []
    for it in items:
        tid = single_tid(it["swap_to"])
        if tid is None:
            continue
        jd = jlens_dir_l12(tid)
        cos = (W_dec_n @ jd).abs()
        top = cos.argmax().item()
        aligns.append({"concept": it["swap_to"], "best_feat": top,
                       "best_cos": round(float(cos[top]), 3)})
    aligns_sorted = sorted(aligns, key=lambda a: -a["best_cos"])
    med = sorted(a["best_cos"] for a in aligns)[len(aligns)//2]
    print(f"\nfeature-alignment to jlens concept dirs (n={len(aligns)}): "
          f"median best|cos|={med:.3f}", flush=True)
    print("  most-aligned concepts:",
          [(a["concept"], a["best_cos"]) for a in aligns_sorted[:5]], flush=True)
    print("  least-aligned concepts:",
          [(a["concept"], a["best_cos"]) for a in aligns_sorted[-5:]], flush=True)

    json.dump({"fvu": fvu, "layer": LAYER, "sae_dir": sae_dir,
               "alignments": aligns}, open(OUT_PATH, "w"), indent=1)
    print(f"\nSAVED {OUT_PATH}", flush=True)
    print("(steering test deferred to sae_steer.py if alignment is usable)",
          flush=True)


if __name__ == "__main__":
    main()
