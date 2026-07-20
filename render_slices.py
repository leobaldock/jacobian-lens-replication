"""Render self-contained slice visualisation pages for the Gemma 4 E2B lens.

Usage: uv run python render_slices.py [slug ...]
Defaults to a small showcase set. Pages land in out/slices/<slug>.html.
"""
import sys
from pathlib import Path

import torch
import transformers

import jlens
from jlens.examples import EXAMPLES, resolve_prompt
from jlens.vis import build_page, compute_slice

MODEL = "unsloth/gemma-4-E2B-it"
DEFAULT_SLUGS = ["ascii-face", "multihop", "greatest-fear", "modulation-topic"]

slugs = sys.argv[1:] or DEFAULT_SLUGS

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

out_dir = Path("out/slices")
out_dir.mkdir(parents=True, exist_ok=True)

for slug in slugs:
    example = next(e for e in EXAMPLES if e.slug == slug)
    prompt = resolve_prompt(example, tok)
    print(f"[{slug}] computing slice ({len(model.encode(prompt)[0])} tokens)...")
    slice_data = compute_slice(
        model, lens, prompt,
        layer_stride=1,
        mask_display=True,
        **({"n_tracked": example.n_tracked} if example.n_tracked else {}),
    )
    page, _, _ = build_page(
        slice_data, prompt,
        title=f"Gemma 4 E2B — {example.section}",
        description=example.description,
    )
    path = out_dir / f"{slug}.html"
    path.write_text(page)
    print(f"[{slug}] -> {path} ({len(page) / 1e6:.1f} MB)")
print("done")
