"""Fit a Jacobian lens on a small (~1B) model for the Thread 6 architecture tests.

Usage: uv run python fit_small.py <repo> <name> [n_prompts]
e.g.:  fit_small.py unsloth/gemma-3-1b-pt g3-1b 100
       fit_small.py unsloth/Llama-3.2-1B llama-1b 100

100 prompts (vs the 200 used for E2B): geometry + ignition are corpus-robust to ~2%
(R1), and these fits exist to answer coarse structural questions (dead zone present?
ignition sharp?). dim_batch=8 is safe at ~1B (weights ~2-3GB in bf16).
Writes out/<name>.jlens.pt, checkpoints to out/<name>.ckpt.pt (resumable).
"""
import logging
import sys
import time

import torch
import transformers

import jlens
from jlens.examples import load_wikitext_prompts

REPO = sys.argv[1]
NAME = sys.argv[2]
N_PROMPTS = int(sys.argv[3]) if len(sys.argv) > 3 else 100

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    datefmt="%H:%M:%S")
logging.getLogger("jlens.fitting").setLevel(logging.DEBUG)

print(f"Loading {REPO} (bf16, MPS)...", flush=True)
t0 = time.perf_counter()
hf = transformers.AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16).to("mps")
tok = transformers.AutoTokenizer.from_pretrained(REPO)
for owner in (hf, getattr(hf, "model", None)):
    for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
        if owner is not None and getattr(owner, nm, None) is not None:
            setattr(owner, nm, None)
            print(f"  dropped {nm}", flush=True)
model = jlens.from_hf(hf, tok)
print(f"  loaded in {time.perf_counter() - t0:.0f}s: {model}", flush=True)

prompts = load_wikitext_prompts(N_PROMPTS)
print(f"Fitting on {len(prompts)} wikitext prompts...", flush=True)
import os
DIM_BATCH = int(os.environ.get("FIT_DIMBATCH", "8"))
lens = jlens.fit(model, prompts=prompts, dim_batch=DIM_BATCH,
                 checkpoint_path=f"out/{NAME}.ckpt.pt")
lens.save(f"out/{NAME}.jlens.pt")
print(f"Saved lens to out/{NAME}.jlens.pt", flush=True)
