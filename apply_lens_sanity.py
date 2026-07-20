"""Sanity-check the fitted Gemma 4 E2B lens on two-hop prompts.

The paper's core qualitative result: at mid layers, the lens reads out an
unspoken intermediate concept (e.g. "Italy" in the boot-shaped-country
prompt) that never appears in the prompt or the output.
"""
import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"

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

PROMPTS = [
    "Fact: The currency used in the country shaped like a boot is the",
    "Fact: The capital of the country where the Eiffel Tower stands is",
    "Q: How many legs does the animal that spins webs have? A:",
]

for prompt in PROMPTS:
    print(f"\n=== {prompt!r}")
    lens_logits, model_logits, _ = lens.apply(model, prompt, positions=[-1])
    print("model top-3:",
          [tok.decode([t]) for t in model_logits[0].topk(3).indices])
    for layer in sorted(lens_logits):
        if layer % 4 == 0 or layer == max(lens_logits):
            tops = [tok.decode([t]) for t in lens_logits[layer][0].topk(5).indices]
            print(f"  L{layer:>2}: {tops}")
