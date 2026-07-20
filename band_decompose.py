"""Decompose the L18-28 workspace band into hold (L18-23) vs broadcast (L24-28).

Tests the Entry-1 claim that the band swap's causal punch comes from the
output-aligned L24-28 layers, not the high-readability-but-low-gain L18-23
layers. Same swap mechanics, metric, and denominator as probe_swap2.py
(preference-flip on the baseline-prefers-answer subset), so numbers are
directly comparable to the 61.4% full-band reference at s=2.

Bands: early L5-12, hold L18-23, broadcast L24-28, full L18-28.
Writes out/band_decompose_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
BANDS = {
    "early_L5-12": range(5, 13),
    "hold_L18-23": range(18, 24),
    "broadcast_L24-28": range(24, 29),
    "full_L18-28": range(18, 29),
}
STRENGTH = 2.0
OUT_PATH = Path("out/band_decompose_results.json")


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
        row = {k: item[k] for k in ("name", "category")}
        if tid_a is None or tid_b is None:
            row["skipped"] = True
            rows.append(row)
            continue
        base = forward_logits(prompt, None)
        la, lb = (word_logit(base, item[k], tok) for k in ("answer", "swap_answer"))
        row["baseline_prefers_answer"] = la is not None and lb is not None and la > lb
        for band_name, band in BANDS.items():
            dirs = {l: (steer_dir(tid_a, l), steer_dir(tid_b, l)) for l in band}
            logits = forward_logits(prompt, dirs)
            sa, sb = (word_logit(logits, item[k], tok)
                      for k in ("answer", "swap_answer"))
            row[band_name] = sa is not None and sb is not None and sb > sa
        rows.append(row)
        if (idx + 1) % 15 == 0:
            print(f"progress {idx + 1}/{len(items)}", flush=True)

    done = [r for r in rows if not r.get("skipped")]
    base_pref = [r for r in done if r["baseline_prefers_answer"]]
    print(f"\n=== BAND DECOMPOSITION (s={STRENGTH:g}, n={len(done)}, "
          f"baseline-prefers-answer={len(base_pref)}; full-band ref 61.4%)",
          flush=True)
    for band_name in BANDS:
        flips = sum(r[band_name] for r in base_pref)
        print(f"  {band_name:>18}: pref_flip {flips}/{len(base_pref)} "
              f"({flips / len(base_pref):.1%})", flush=True)
    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
