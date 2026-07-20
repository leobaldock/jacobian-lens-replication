"""Capture data for F0 (hook figure): per-layer top-5 lens readout for the Eiffel
prompt on Gemma-4-E2B-it. One lens.apply call; writes out/f0_eiffel.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
PROMPT = "The Eiffel Tower is located in the city of"

hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps")
tok = transformers.AutoTokenizer.from_pretrained(MODEL)
for owner in (hf, getattr(hf, "model", None)):
    for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
        if owner is not None and getattr(owner, nm, None) is not None:
            setattr(owner, nm, None)
model = jlens.from_hf(hf, tok)
lens = jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
layers = sorted(lens.jacobians)
ll, ml, _ = lens.apply(model, PROMPT, layers=layers, positions=[-1])
rows = []
for l in layers:
    v = ll[l][0].float()
    top = v.topk(5).indices.tolist()
    rows.append({"layer": l, "top5": [tok.decode([t]) for t in top]})
mtop = [tok.decode([t]) for t in ml[0].float().topk(5).indices.tolist()]
Path("out/f0_eiffel.json").write_text(json.dumps(
    {"prompt": PROMPT, "rows": rows, "model_final_top5": mtop}, indent=1))
print("saved out/f0_eiffel.json", flush=True)
for r in rows[::4]:
    print(r["layer"], r["top5"], flush=True)
