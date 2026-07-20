"""Run the data/evaluations lens-quality suites against the fitted Gemma lens.

At one readout position per item, each intermediate is scored by its
min-over-layers lens rank. The current console summary is the repository's
historical label-weighted diagnostic, not the item-weighted primary metric
specified by data/evaluations/README.md. See REPRODUCTION_PLAN.md for the
fresh protocol.

Writes per-item results to out/lens_eval_results.json and prints a summary.
"""
import json
import os
import sys
from pathlib import Path

import torch
import transformers

import jlens
from replication.metrics import summarize_lens_suite

MODEL = "unsloth/gemma-4-E2B-it"
MODEL_REVISION = os.environ.get(
    "MODEL_REVISION", "4abfca14e6c6bfb5888b80288185b1243fb8d539"
)
DEVICE = os.environ.get(
    "DEVICE",
    "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"
    ),
)
EVAL_DIR = Path("data/evaluations")
USE_JACOBIAN = "--logit-lens" not in sys.argv
LENS_PATH = os.environ.get("LENS_PATH", "out/gemma4-e2b-it.jlens.pt")
OUT_PATH = Path(
    os.environ.get(
        "EVAL_OUT",
        "out/lens_eval_results.json"
        if USE_JACOBIAN
        else "out/lens_eval_results_logitlens.json",
    )
)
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
    dtype = torch.float32 if DEVICE == "cpu" else torch.bfloat16
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=MODEL_REVISION,
        dtype=dtype,
    ).to(DEVICE)
    tok = transformers.AutoTokenizer.from_pretrained(
        MODEL,
        revision=MODEL_REVISION,
    )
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
        with path.open(encoding="utf-8") as handle:
            items = json.load(handle)["items"]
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

        expected_intermediates = sum(
            len(item["intermediates"]) for item in items
        )
        summary = summarize_lens_suite(
            rows,
            expected_intermediates=expected_intermediates,
            ks=PASS_KS,
        )
        for k in PASS_KS:
            metric = summary["pass_at"][str(k)]
            print(
                f"[{slug}] pass@{k} = {metric['hits']}/{metric['total']} "
                f"({metric['rate']:.3f})",
                flush=True,
            )
        print(
            f"[{slug}] coverage = {summary['scored_intermediates']}/"
            f"{summary['expected_intermediates']} labels; "
            f"{summary['scored_items']}/{summary['items']} items",
            flush=True,
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=1))
    print(f"RESULTS SAVED to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
