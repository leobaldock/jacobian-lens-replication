"""Run the data/evaluations lens-quality suites against the fitted Gemma lens.

Protocol per data/evaluations/README.md: at one readout position per item,
each intermediate is scored by its min-over-layers lens rank; the metric is
pass@k = mean over items of the fraction of intermediates with rank <= k.

Writes per-item results to out/lens_eval_results.json and prints a summary.
"""
import json
import sys
from pathlib import Path

import torch
import transformers

import jlens

import os

MODEL = "unsloth/gemma-4-E2B-it"
EVAL_DIR = Path("data/evaluations")
USE_JACOBIAN = "--logit-lens" not in sys.argv
LENS_PATH = os.environ.get("LENS_PATH", "out/gemma4-e2b-it.jlens.pt")
OUT_PATH = Path(os.environ.get(
    "EVAL_OUT",
    "out/lens_eval_results.json" if USE_JACOBIAN
    else "out/lens_eval_results_logitlens.json",
))
PASS_KS = (1, 10, 100)

# order-ops synonym expansion (README: numbers -> digit and word forms,
# operations -> symbol and word forms)
NUM_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "16": "sixteen",
    "20": "twenty", "100": "hundred",
}
OP_FORMS = {
    "addition": ["+", "plus", "add", "addition", "sum"],
    "subtraction": ["-", "minus", "subtract", "subtraction"],
    "multiplication": ["*", "×", "times", "multiply", "multiplication"],
    "division": ["/", "÷", "divide", "division"],
    "exponentiation": ["^", "power", "exponent", "squared"],
}


def synonyms(word: str, eval_slug: str) -> list[str]:
    if eval_slug == "lens-eval-order-ops":
        if word in OP_FORMS:
            return OP_FORMS[word]
        forms = [word]
        if word in NUM_WORDS:
            forms.append(NUM_WORDS[word])
        return forms
    return [word]


def candidate_token_ids(word: str, eval_slug: str, tok) -> list[int]:
    """Single-token ids for a word across case/leading-space/synonym variants."""
    ids = set()
    for form in synonyms(word, eval_slug):
        variants = {form, form.lower(), form.capitalize()}
        variants |= {" " + v for v in set(variants)}
        for v in variants:
            enc = tok.encode(v, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
    return sorted(ids)


def readout_position(eval_slug: str, input_ids, tok) -> int:
    if eval_slug != "lens-eval-poetry":
        return input_ids.shape[1] - 1
    newlines = [
        i for i in range(input_ids.shape[1])
        if "\n" in tok.decode([input_ids[0, i].item()])
    ]
    return newlines[-1]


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
    lens = jlens.JacobianLens.from_pretrained(LENS_PATH)
    layers = sorted(lens.jacobians)

    results: dict[str, list[dict]] = {}
    for path in sorted(EVAL_DIR.glob("lens-eval-*.json")):
        slug = path.stem
        items = json.load(open(path))["items"]
        rows = []
        for idx, item in enumerate(items):
            input_ids = model.encode(item["prompt"], max_length=512)
            pos = readout_position(slug, input_ids, tok)
            lens_logits, _, _ = lens.apply(
                model, item["prompt"], layers=layers, positions=[pos],
                use_jacobian=USE_JACOBIAN,
            )
            inter_ranks = {}
            for word in item["intermediates"]:
                cand = candidate_token_ids(word, slug, tok)
                if not cand:
                    inter_ranks[word] = None
                    continue
                best_rank, best_layer = None, None
                for layer in layers:
                    logits = lens_logits[layer][0].float()
                    for cid in cand:
                        rank = int((logits > logits[cid]).sum().item()) + 1
                        if best_rank is None or rank < best_rank:
                            best_rank, best_layer = rank, layer
                inter_ranks[word] = {"rank": best_rank, "layer": best_layer}
            rows.append({"name": item["name"], "ranks": inter_ranks})
            if (idx + 1) % 20 == 0:
                print(f"[{slug}] {idx + 1}/{len(items)}", flush=True)
        results[slug] = rows

        scored = [
            [r["ranks"][w] for w in r["ranks"] if r["ranks"][w] is not None]
            for r in rows
        ]
        scored = [s for s in scored if s]
        for k in PASS_KS:
            passk = sum(
                sum(1 for x in s if x["rank"] <= k) / len(s) for s in scored
            ) / len(scored)
            print(f"[{slug}] pass@{k} = {passk:.3f}", flush=True)

    OUT_PATH.write_text(json.dumps(results, indent=1))
    print(f"RESULTS SAVED to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
