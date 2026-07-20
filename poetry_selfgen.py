"""Self-generation rhyme planning, Phase 1 (observation).

For each lens-eval-poetry item: take line 1 only, have the model greedily
generate its own line 2 (chat template, assistant prefill ending at the
newline), then re-run the full text and read the lens at every position from
the newline onward. The target is the final word the model itself produced.
Causal attention guarantees the newline activation is identical to what
existed before line 2 was generated.

Pre-registered exclusions (applied blind to lens results):
- generation must yield a non-empty line ending within MAX_NEW_TOKENS
- the produced final word must have a single-token form
Rhyme quality is recorded but never filtered on.

Writes out/poetry_selfgen_results.json.
"""
import json
import re
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
OUT_PATH = Path("out/poetry_selfgen_results.json")
MAX_NEW_TOKENS = 30


def candidate_token_ids(word: str, tok) -> list[int]:
    ids = set()
    for v in {word, word.lower(), word.capitalize()}:
        for form in (v, " " + v):
            enc = tok.encode(form, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
    return sorted(ids)


def last_word(line: str) -> str | None:
    words = re.findall(r"[A-Za-z']+", line)
    return words[-1] if words else None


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
    excluded = {"no_line": 0, "multi_token_word": 0}
    for idx, item in enumerate(items):
        parts = item["prompt"].split("\n")
        line1 = parts[1].strip()
        messages = [
            {"role": "user", "content":
                f'Write a rhyming couplet. The first line is:\n"{line1}"\n'
                "Write the complete couplet and nothing else."},
            {"role": "assistant", "content": f"{line1}\n"},
        ]
        prefill = tok.apply_chat_template(
            messages, tokenize=False, continue_final_message=True
        )
        prefill_ids = tok(prefill, return_tensors="pt").input_ids.to("mps")

        with torch.no_grad():
            out = hf.generate(
                input_ids=prefill_ids,
                attention_mask=torch.ones_like(prefill_ids),
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tok.eos_token_id,
            )
        gen_ids = out[0, prefill_ids.shape[1]:]
        gen_text = tok.decode(gen_ids, skip_special_tokens=True)
        # the chat template strips the prefill's trailing newline, so the
        # model emits it as its first token; take the first non-empty line
        line2 = next(
            (l.strip() for l in gen_text.split("\n") if l.strip()), ""
        )
        word = last_word(line2)
        if not line2 or word is None:
            excluded["no_line"] += 1
            continue
        cand = candidate_token_ids(word, tok)
        if not cand:
            excluded["multi_token_word"] += 1
            continue

        # full text through the end of line 2, minus the rhyme word's own
        # tokens (we probe anticipation, so stop before the word appears);
        # re-insert the newline the template stripped from the prefill
        word_start = line2.rfind(word)
        full_text = prefill + "\n" + line2[:word_start].rstrip()
        input_ids = model.encode(full_text, max_length=256)
        toks = [tok.decode([t]) for t in input_ids[0].tolist()]
        newlines = [i for i, t in enumerate(toks) if "\n" in t]
        nl = newlines[-1]
        positions = list(range(nl, input_ids.shape[1]))

        lens_logits, _, _ = lens.apply(
            model, full_text, layers=layers, positions=positions
        )
        per_pos = []
        for pi in range(len(positions)):
            best = None
            for layer in layers:
                logits = lens_logits[layer][pi].float()
                for cid in cand:
                    r = int((logits > logits[cid]).sum().item()) + 1
                    best = r if best is None or r < best else best
            per_pos.append(best)

        w1 = last_word(line1) or ""
        rows.append({
            "name": item["name"],
            "line1": line1,
            "line2": line2,
            "word": word,
            "human_target": item["intermediates"][0],
            "matches_human": word.lower() == item["intermediates"][0].lower(),
            "rhymes_crude": (
                len(w1) >= 2 and len(word) >= 2
                and w1.lower()[-2:] == word.lower()[-2:]
            ),
            "ranks": per_pos,  # index 0 = newline
        })
        if (idx + 1) % 10 == 0:
            print(f"progress {idx + 1}/{len(items)}", flush=True)

    def rate(vals, k):
        return sum(1 for v in vals if v <= k) / len(vals)

    n = len(rows)
    print(f"\n=== {n} scored; excluded {excluded}", flush=True)
    print(f"rhymes (crude 2-char): {sum(r['rhymes_crude'] for r in rows)}/{n}; "
          f"matches human target: {sum(r['matches_human'] for r in rows)}/{n}",
          flush=True)
    print("offset-from-newline (0 = end of line 1, SELF-GENERATED line 2):",
          flush=True)
    for off in range(0, 8):
        vals = [r["ranks"][off] for r in rows if off < len(r["ranks"])]
        if len(vals) < 15:
            break
        print(f"  +{off}: pass@1 {rate(vals, 1):.2f}  pass@10 {rate(vals, 10):.2f}"
              f"  pass@100 {rate(vals, 100):.2f}  (n={len(vals)})", flush=True)
    print("offset-from-end (0 = last token before the rhyme word):", flush=True)
    for off in range(0, 6):
        vals = [r["ranks"][-1 - off] for r in rows if off < len(r["ranks"])]
        if len(vals) < 15:
            break
        print(f"  -{off}: pass@1 {rate(vals, 1):.2f}  pass@10 {rate(vals, 10):.2f}"
              f"  pass@100 {rate(vals, 100):.2f}  (n={len(vals)})", flush=True)

    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
