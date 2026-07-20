"""Random-direction null control for probe-swap v2.

Same hook as probe_swap2 at workspace band s=2, but the injected direction
b_hat is a random unit vector (per layer, per item) instead of swap_to's lens
direction. The coefficient still comes from the intermediate's direction, so
the intervention norm is matched. If preference flips collapse vs the real
swap (61.4%), the effect is direction-specific.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
BAND = range(18, 29)
STRENGTH = 2.0
OUT_PATH = Path("out/probe_swap_control_results.json")

torch.manual_seed(0)


def single_token_id(word: str, tok) -> int | None:
    for v in (" " + word, word):
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            return enc[0]
    return None


def word_logit(logits: torch.Tensor, word: str, tok) -> float | None:
    best = None
    for v in (" " + word, word):
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            x = logits[enc[0]].item()
            best = x if best is None or x > best else best
    return best


def main() -> None:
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

    def steer_dir(token_id: int, layer: int) -> torch.Tensor:
        v = lens.jacobians[layer].T @ (w_u[token_id] * norm_scale)
        return v / v.norm()

    def rand_dir() -> torch.Tensor:
        v = torch.randn(model.d_model)
        return v / v.norm()

    def forward_logits(prompt: str, swaps) -> torch.Tensor:
        input_ids = model.encode(prompt, max_length=256)
        handles = []
        try:
            if swaps:
                def make_hook(a, b):
                    def hook(module, inputs, output):
                        h = output if torch.is_tensor(output) else output[0]
                        coef = (h.float() @ a.to(h.device)).unsqueeze(-1)
                        delta = coef * (STRENGTH * b - a).to(h.device)
                        h = h + delta.to(h.dtype)
                        return h if torch.is_tensor(output) else (h, *output[1:])
                    return hook
                for layer, (a, b) in swaps.items():
                    handles.append(
                        model.layers[layer].register_forward_hook(make_hook(a, b))
                    )
            with torch.no_grad():
                hidden = model.forward(input_ids)
                hidden = hidden if torch.is_tensor(hidden) else hidden[0]
                return model.unembed(hidden[:, -1])[0].float().cpu()
        finally:
            for h in handles:
                h.remove()

    items = json.load(open("data/experiments/probe-swap.json"))["items"]
    rows = []
    for idx, item in enumerate(items):
        prompt = item["prompt"].rstrip()
        tid_a = single_token_id(item["intermediate"], tok)
        tid_b = single_token_id(item["swap_to"], tok)
        if tid_a is None or tid_b is None:
            continue
        base = forward_logits(prompt, None)
        la, lb = (word_logit(base, item[k], tok)
                  for k in ("answer", "swap_answer"))
        if la is None or lb is None or la <= lb:
            continue  # match v2's pref_flip denominator

        swaps = {l: (steer_dir(tid_a, l), rand_dir()) for l in BAND}
        logits = forward_logits(prompt, swaps)
        sa, sb = (word_logit(logits, item[k], tok)
                  for k in ("answer", "swap_answer"))
        rows.append({
            "name": item["name"],
            "prefers_swap": sa is not None and sb is not None and sb > sa,
        })
        if (idx + 1) % 20 == 0:
            print(f"progress {idx + 1}/{len(items)}", flush=True)

    flips = sum(r["prefers_swap"] for r in rows)
    print(f"\n=== RANDOM-DIRECTION CONTROL (workspace band, s={STRENGTH:g}): "
          f"pref_flip {flips}/{len(rows)} ({flips / len(rows):.1%})", flush=True)
    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
