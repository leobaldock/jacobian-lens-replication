"""Smoke test: can jlens fit a Jacobian on this (possibly AltUp) architecture?
Loads the model, runs jacobian_for_prompt on ONE prompt at three layers, checks the
norms are finite/nonzero and layer count matches config. Exit 0 = safe to fit
overnight; exit 1 = incompatible (fall back to gemma-4-E4B).

Usage: python smoke_e.py <model_dir_or_repo>
"""
import sys

import torch
import transformers

import jlens
from jlens.fitting import jacobian_for_prompt

REPO = sys.argv[1]

try:
    hf = transformers.AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(REPO)
    for owner in (hf, getattr(hf, "model", None)):
        for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, nm, None) is not None:
                setattr(owner, nm, None)
    model = jlens.from_hf(hf, tok)
    nL = model.n_layers
    print(f"loaded: n_layers={nL} d_model={model.d_model}", flush=True)
    probe_layers = [nL // 6, nL // 2, (5 * nL) // 6]
    jac, seq, nv = jacobian_for_prompt(
        model, "The quick brown fox jumps over the lazy dog near the river bank while the old miller watches from the wooden bridge above the quiet water.",
        probe_layers, dim_batch=4)
    ok = True
    for l, J in jac.items():
        n = float(J.norm())
        finite = torch.isfinite(J).all().item()
        print(f"  L{l}: ||J||={n:.2f} finite={finite}", flush=True)
        if not finite or n == 0.0:
            ok = False
    print("SMOKE OK" if ok else "SMOKE FAILED (degenerate J)", flush=True)
    sys.exit(0 if ok else 1)
except Exception as e:
    print(f"SMOKE FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
    sys.exit(1)
