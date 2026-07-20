"""Probe-swap v2: trailing-space fix, strength sweep, preference-flip metric.

Success metrics per band and strength s (h' = h - c*a_hat + s*c*b_hat):
- greedy: swapped greedy next-token matches swap_answer (paper-faithful)
- pref_flip: baseline prefers answer over swap_answer, swap inverts it
Writes out/probe_swap2_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
BANDS = {"workspace_L18-28": range(18, 29), "control_L5-15": range(5, 16)}
STRENGTHS = (1.0, 2.0, 4.0)
OUT_PATH = Path("out/probe_swap2_results.json")


def single_token_id(word: str, tok) -> int | None:
    for v in (" " + word, word):
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            return enc[0]
    return None


def word_logit(logits: torch.Tensor, word: str, tok) -> float | None:
    """Max logit over single-token variants of word."""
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

    def forward_logits(prompt: str, swaps, strength: float) -> torch.Tensor:
        input_ids = model.encode(prompt, max_length=256)
        handles = []
        try:
            if swaps:
                def make_hook(a, b):
                    def hook(module, inputs, output):
                        h = output if torch.is_tensor(output) else output[0]
                        coef = (h.float() @ a.to(h.device)).unsqueeze(-1)
                        delta = coef * (strength * b - a).to(h.device)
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

    def grade_greedy(logits: torch.Tensor, expected: str) -> bool:
        decoded = tok.decode([int(logits.argmax().item())]).strip().lower()
        return bool(decoded) and expected.lower().startswith(decoded)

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

        base = forward_logits(prompt, None, 1.0)
        la, lb = (word_logit(base, item[k], tok)
                  for k in ("answer", "swap_answer"))
        row["baseline_greedy_correct"] = grade_greedy(base, item["answer"])
        row["baseline_prefers_answer"] = (
            la is not None and lb is not None and la > lb
        )

        for band_name, band in BANDS.items():
            dirs = {l: (steer_dir(tid_a, l), steer_dir(tid_b, l)) for l in band}
            for s in STRENGTHS:
                logits = forward_logits(prompt, dirs, s)
                sa, sb = (word_logit(logits, item[k], tok)
                          for k in ("answer", "swap_answer"))
                row[f"{band_name}@s{s:g}"] = {
                    "greedy": grade_greedy(logits, item["swap_answer"]),
                    "prefers_swap": (
                        sa is not None and sb is not None and sb > sa
                    ),
                }
        rows.append(row)
        if (idx + 1) % 15 == 0:
            print(f"progress {idx + 1}/{len(items)}", flush=True)

    done = [r for r in rows if not r.get("skipped")]
    n = len(done)
    base_pref = [r for r in done if r["baseline_prefers_answer"]]
    print(f"\n=== SUMMARY: {n} scored; baseline greedy "
          f"{sum(r['baseline_greedy_correct'] for r in done)}/{n}; "
          f"baseline prefers answer {len(base_pref)}/{n}", flush=True)
    for band_name in BANDS:
        for s in STRENGTHS:
            key = f"{band_name}@s{s:g}"
            greedy = sum(r[key]["greedy"] for r in done)
            flips = sum(r[key]["prefers_swap"] for r in base_pref)
            print(f"{key}: greedy {greedy}/{n} ({greedy / n:.1%})  "
                  f"pref_flip {flips}/{len(base_pref)} "
                  f"({flips / len(base_pref):.1%})", flush=True)
    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print(f"RESULTS SAVED to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
