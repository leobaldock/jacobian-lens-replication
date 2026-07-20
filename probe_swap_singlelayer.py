"""E1: single-layer injection. Does downstream computation read the code,
or do 11 stacked additions just accumulate on the residual bus?

Same probe-swap protocol, but the swap hook is registered at ONE layer.
Conditions: layer {20, 24} x direction {jlens, unembed} x strength {4, 8}.
References (11-layer band, s=2): J-lens 61.4%, unembed 44.3%.

If single-layer J-lens injection retains most of its effect, downstream
layers actively consume the workspace code. If unembed needs the full band
to work, its 44% was accumulation, not comprehension.

Writes out/probe_swap_singlelayer_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
LAYERS = (20, 24)
STRENGTHS = (4.0, 8.0)
OUT_PATH = Path("out/probe_swap_singlelayer_results.json")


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

    def jlens_dir(token_id: int, layer: int) -> torch.Tensor:
        v = lens.jacobians[layer].T @ (w_u[token_id] * norm_scale)
        return v / v.norm()

    def unembed_dir(token_id: int) -> torch.Tensor:
        v = w_u[token_id] * norm_scale
        return v / v.norm()

    def forward_logits(prompt, layer, a, b, strength) -> torch.Tensor:
        input_ids = model.encode(prompt, max_length=256)
        handles = []
        try:
            if a is not None:
                def hook(module, inputs, output):
                    h = output if torch.is_tensor(output) else output[0]
                    coef = (h.float() @ a.to(h.device)).unsqueeze(-1)
                    delta = coef * (strength * b - a).to(h.device)
                    h = h + delta.to(h.dtype)
                    return h if torch.is_tensor(output) else (h, *output[1:])
                handles.append(
                    model.layers[layer].register_forward_hook(hook)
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
        base = forward_logits(prompt, None, None, None, None)
        la, lb = (word_logit(base, item[k], tok)
                  for k in ("answer", "swap_answer"))
        if la is None or lb is None or la <= lb:
            continue

        rec = {"name": item["name"]}
        for layer in LAYERS:
            for kind, bdir in (("jlens", jlens_dir(tid_b, layer)),
                               ("unembed", unembed_dir(tid_b))):
                a = jlens_dir(tid_a, layer)
                for s in STRENGTHS:
                    logits = forward_logits(prompt, layer, a, bdir, s)
                    sa, sb = (word_logit(logits, item[k], tok)
                              for k in ("answer", "swap_answer"))
                    key = f"{kind}_L{layer}@s{s:g}"
                    rec[key] = sa is not None and sb is not None and sb > sa
        rows.append(rec)
        if (idx + 1) % 10 == 0:
            print(f"progress {idx + 1}/{len(items)}", flush=True)

    keys = [k for k in rows[0] if k != "name"] if rows else []
    print(f"\n=== SINGLE-LAYER SWAPS (n={len(rows)}; band refs: "
          f"J-lens 61.4%, unembed 44.3%)", flush=True)
    for k in keys:
        flips = sum(r[k] for r in rows)
        print(f"  {k}: pref_flip {flips}/{len(rows)} "
              f"({flips / len(rows):.1%})", flush=True)
    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
