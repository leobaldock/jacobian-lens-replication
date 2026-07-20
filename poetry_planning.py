"""Position-resolved rhyme planning: where in line 2 does the rhyme word
become readable in the lens?

For each lens-eval-poetry item, compute the intermediate's min-over-layers
lens rank at every position from the last newline (end of line 1) to the
final prompt token. Aggregates hit rates by offset from the newline and by
offset from the end. Writes out/poetry_planning_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
OUT_PATH = Path("out/poetry_planning_results.json")


def candidate_token_ids(word: str, tok) -> list[int]:
    ids = set()
    for v in {word, word.lower(), word.capitalize()}:
        for form in (v, " " + v):
            enc = tok.encode(form, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
    return sorted(ids)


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
    layers = sorted(lens.jacobians)

    items = json.load(open("data/evaluations/lens-eval-poetry.json"))["items"]
    rows = []
    for idx, item in enumerate(items):
        word = item["intermediates"][0]
        cand = candidate_token_ids(word, tok)
        if not cand:
            continue
        input_ids = model.encode(item["prompt"], max_length=256)
        toks = [tok.decode([t]) for t in input_ids[0].tolist()]
        newlines = [i for i, t in enumerate(toks) if "\n" in t]
        if not newlines:
            continue
        nl = newlines[-1]
        positions = list(range(nl, input_ids.shape[1]))

        lens_logits, _, _ = lens.apply(
            model, item["prompt"], layers=layers, positions=positions
        )
        per_pos = []
        for pi, p in enumerate(positions):
            best = None
            for layer in layers:
                logits = lens_logits[layer][pi].float()
                for cid in cand:
                    r = int((logits > logits[cid]).sum().item()) + 1
                    best = r if best is None or r < best else best
            per_pos.append(best)
        rows.append({
            "name": item["name"],
            "word": word,
            "newline_pos": nl,
            "n_positions": len(positions),
            "ranks": per_pos,  # index 0 = newline, last = final token
        })
        if (idx + 1) % 20 == 0:
            print(f"progress {idx + 1}/{len(items)}", flush=True)

    # aggregate: hit rates by offset from newline and from end
    def rate(vals, k):
        return sum(1 for v in vals if v <= k) / len(vals)

    print(f"\n=== {len(rows)} items", flush=True)
    print("offset-from-newline (0 = end of line 1):", flush=True)
    for off in range(0, 8):
        vals = [r["ranks"][off] for r in rows if off < len(r["ranks"])]
        if len(vals) < 20:
            break
        print(f"  +{off}: pass@1 {rate(vals, 1):.2f}  pass@10 {rate(vals, 10):.2f}"
              f"  pass@100 {rate(vals, 100):.2f}  (n={len(vals)})", flush=True)
    print("offset-from-end (0 = final token):", flush=True)
    for off in range(0, 8):
        vals = [r["ranks"][-1 - off] for r in rows if off < len(r["ranks"])]
        if len(vals) < 20:
            break
        print(f"  -{off}: pass@1 {rate(vals, 1):.2f}  pass@10 {rate(vals, 10):.2f}"
              f"  pass@100 {rate(vals, 100):.2f}  (n={len(vals)})", flush=True)

    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
