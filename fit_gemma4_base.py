"""Fit a Jacobian lens on Gemma 4 E2B-it on Apple Silicon (MPS).

Usage:
    uv run python fit_gemma4_e2b.py [n_prompts] [prompt_offset]

With prompt_offset > 0, fits on wikitext prompts [offset, offset+n) and
writes to out/gemma4-e2b-base-off<offset>.{ckpt,jlens}.pt (corpus-sensitivity
refits). Checkpoints every prompt; safe to interrupt and re-run, it resumes
where it left off.
"""
import logging
import sys
import time

import torch
import transformers

import jlens
from jlens.examples import load_wikitext_prompts

import os
MODEL = os.environ.get("MODEL_DIR", "unsloth/gemma-4-E2B")
N_PROMPTS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
OFFSET = int(sys.argv[2]) if len(sys.argv) > 2 else 0
SUFFIX = f"-off{OFFSET}" if OFFSET else ""
# dim_batch trades memory for wall-time-neutral graph size (total FLOPs are
# constant). 16 blew past 24 GB unified memory alongside 10 GB of weights and
# got the process silently OOM-killed; 4 keeps the retained graph ~1.8 GB.
DIM_BATCH = 4

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
)
# Per-100-backward-pass heartbeat from jlens.fitting, without HTTP debug spam.
logging.getLogger("jlens.fitting").setLevel(logging.DEBUG)

print(f"Loading {MODEL} (bf16, MPS)...", flush=True)
t0 = time.perf_counter()
hf = transformers.AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.bfloat16
).to("mps")
tok = transformers.AutoTokenizer.from_pretrained(MODEL)

# Text-only fitting never runs the vision/audio towers; dropping them frees
# ~1 GB of unified memory.
for owner in (hf, getattr(hf, "model", None)):
    for name in ("vision_tower", "audio_tower", "multi_modal_projector"):
        if owner is not None and getattr(owner, name, None) is not None:
            setattr(owner, name, None)
            print(f"  dropped {name}", flush=True)

model = jlens.from_hf(hf, tok)
print(f"  loaded in {time.perf_counter() - t0:.0f}s: {model}", flush=True)

prompts = load_wikitext_prompts(OFFSET + N_PROMPTS)[OFFSET:]
print(f"Fitting on {len(prompts)} wikitext prompts (offset {OFFSET})...",
      flush=True)

lens = jlens.fit(
    model,
    prompts=prompts,
    dim_batch=DIM_BATCH,
    checkpoint_path=f"out/gemma4-e2b-base{SUFFIX}.ckpt.pt",
)
lens.save(f"out/gemma4-e2b-base{SUFFIX}.jlens.pt")
print(f"Saved lens to out/gemma4-e2b-base{SUFFIX}.jlens.pt", flush=True)
