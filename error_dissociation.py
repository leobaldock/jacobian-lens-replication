"""F3: error dissociation. Does the lens read intermediates, or preview output?

Two datasets:
  A. data/evaluations/lens-eval-multihop.json (has bridge + final target).
     "Model correct" = target token is greedy top-1 at the readout position.
  B. data/experiments/probe-swap.json, correctness = baseline logit
     preference (answer vs swap_answer), matching probe_swap2's metric.

Per item: min-over-layers lens rank of the bridge/intermediate, and (A only)
mid-band lens rank of the model's actual top-1 output token.

Pre-registered readouts:
  1. P(bridge rank<=10 | correct) vs P(bridge rank<=10 | wrong).
  2. On wrong items (A): mid-band rank of correct bridge vs of the model's
     wrong output token. Output-preview story predicts the wrong token reads
     better; workspace story predicts the bridge does.

Writes out/error_dissociation_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
BAND = range(18, 29)
OUT_PATH = Path("out/error_dissociation_results.json")


def candidate_token_ids(word: str, tok) -> list[int]:
    ids = set()
    variants = {word, word.lower(), word.capitalize()}
    variants |= {" " + v for v in set(variants)}
    for v in variants:
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            ids.add(enc[0])
    return sorted(ids)


def best_rank(lens_logits: dict, cand: list[int], layers) -> int | None:
    best = None
    for layer in layers:
        logits = lens_logits[layer][0].float()
        for cid in cand:
            rank = int((logits > logits[cid]).sum().item()) + 1
            if best is None or rank < best:
                best = rank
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
    all_layers = sorted(lens.jacobians)
    band = [l for l in BAND if l in lens.jacobians]

    def word_logit(logits: torch.Tensor, word: str) -> float | None:
        cand = candidate_token_ids(word, tok)
        return max((logits[c].item() for c in cand), default=None)

    rows_a = []
    items = json.load(open("data/evaluations/lens-eval-multihop.json"))["items"]
    for idx, item in enumerate(items):
        lens_logits, model_logits, _ = lens.apply(
            model, item["prompt"], layers=all_layers, positions=[-1]
        )
        final = model_logits[0].float()
        top1 = int(final.argmax().item())
        target_cand = candidate_token_ids(item["target"], tok)
        correct = top1 in target_cand
        bridge_cand = candidate_token_ids(item["intermediates"][0], tok)
        rows_a.append({
            "name": item["name"],
            "correct": correct,
            "top1_token": tok.decode([top1]),
            "bridge_rank_all": best_rank(lens_logits, bridge_cand, all_layers)
                if bridge_cand else None,
            "bridge_rank_band": best_rank(lens_logits, bridge_cand, band)
                if bridge_cand else None,
            "top1_rank_band": best_rank(lens_logits, [top1], band),
        })
        if (idx + 1) % 10 == 0:
            print(f"[A multihop-eval] {idx + 1}/{len(items)}", flush=True)

    rows_b = []
    ps_items = json.load(open("data/experiments/probe-swap.json"))["items"]
    for idx, item in enumerate(ps_items):
        prompt = item["prompt"].rstrip()
        lens_logits, model_logits, _ = lens.apply(
            model, prompt, layers=all_layers, positions=[-1]
        )
        final = model_logits[0].float()
        la = word_logit(final, item["answer"])
        lb = word_logit(final, item["swap_answer"])
        if la is None or lb is None:
            continue
        bridge_cand = candidate_token_ids(item["intermediate"], tok)
        if not bridge_cand:
            continue
        rows_b.append({
            "name": item["name"],
            "prefers_answer": la > lb,
            "bridge_rank_all": best_rank(lens_logits, bridge_cand, all_layers),
            "bridge_rank_band": best_rank(lens_logits, bridge_cand, band),
        })
        if (idx + 1) % 20 == 0:
            print(f"[B probe-swap] {idx + 1}/{len(ps_items)}", flush=True)

    def rate(rows, key, cond):
        sub = [r for r in rows if cond(r) and r[key] is not None]
        hit = sum(r[key] <= 10 for r in sub)
        return f"{hit}/{len(sub)}" + (f" ({hit / len(sub):.0%})" if sub else "")

    print("\n=== A. multihop eval (greedy-correct grading):", flush=True)
    n_correct = sum(r["correct"] for r in rows_a)
    print(f"  model correct: {n_correct}/{len(rows_a)}", flush=True)
    print(f"  bridge readable (rank<=10, any layer) | correct: "
          f"{rate(rows_a, 'bridge_rank_all', lambda r: r['correct'])}", flush=True)
    print(f"  bridge readable (rank<=10, any layer) | wrong:   "
          f"{rate(rows_a, 'bridge_rank_all', lambda r: not r['correct'])}",
          flush=True)
    wrong = [r for r in rows_a if not r["correct"]
             and r["bridge_rank_band"] is not None
             and r["top1_rank_band"] is not None]
    bridge_wins = sum(
        r["bridge_rank_band"] < r["top1_rank_band"] for r in wrong
    )
    print(f"  on wrong items, band rank bridge < wrong-output: "
          f"{bridge_wins}/{len(wrong)}", flush=True)

    print("\n=== B. probe-swap set (preference grading):", flush=True)
    n_pref = sum(r["prefers_answer"] for r in rows_b)
    print(f"  model prefers answer: {n_pref}/{len(rows_b)}", flush=True)
    print(f"  bridge readable | prefers:      "
          f"{rate(rows_b, 'bridge_rank_all', lambda r: r['prefers_answer'])}",
          flush=True)
    print(f"  bridge readable | dispreferred: "
          f"{rate(rows_b, 'bridge_rank_all', lambda r: not r['prefers_answer'])}",
          flush=True)

    OUT_PATH.write_text(json.dumps({"multihop_eval": rows_a,
                                    "probe_swap": rows_b}, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
