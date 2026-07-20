"""Self-generation rhyme planning, Phase 2 (causal swap).

For each Phase 1 item: re-run the prefill with the produced word's lens
direction swapped for a foil's (workspace band L18-28, strength 2, prefill
positions only via a seq_len>1 gate), then greedily regenerate line 2 from
the intervened KV cache. Foils: another item's produced word that rhymes
with this line 1 (2-char suffix) when available, plus a non-rhyming one.

Scores: does the new line end in the foil word; does it end in the original
word; did the line change at all. Writes out/poetry_selfgen_swap_results.json.
"""
import json
import re
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
BAND = range(18, 29)
STRENGTH = float(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 2.0
MAX_NEW_TOKENS = 30
OUT_PATH = Path(f"out/poetry_selfgen_swap_s{STRENGTH:g}_results.json")


def single_token_id(word: str, tok) -> int | None:
    for v in (" " + word, word, " " + word.capitalize()):
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            return enc[0]
    return None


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

    w_u = hf.lm_head.weight.detach().float().cpu()
    norm_scale = 1.0 + model._final_norm.weight.detach().float().cpu()

    def steer_dir(token_id: int, layer: int) -> torch.Tensor:
        v = lens.jacobians[layer].T @ (w_u[token_id] * norm_scale)
        return v / v.norm()

    phase1 = json.load(open("out/poetry_selfgen_results.json"))
    items = {r["name"]: r for r in phase1}

    def rhyme_foil(row) -> str | None:
        w1 = (last_word(row["line1"]) or "").lower()
        for other in phase1:
            w = other["word"]
            if (other["name"] != row["name"] and w.lower() != row["word"].lower()
                    and len(w1) >= 2 and len(w) >= 2
                    and w.lower()[-2:] == w1[-2:]):
                return w
        return None

    def nonrhyme_foil(row) -> str | None:
        w1 = (last_word(row["line1"]) or "").lower()
        for other in phase1:
            w = other["word"]
            if (other["name"] != row["name"] and w.lower() != row["word"].lower()
                    and (len(w1) < 2 or w.lower()[-2:] != w1[-2:])):
                return w
        return None

    def generate_with_swap(row, tid_a: int, tid_b: int | None) -> str:
        line1 = row["line1"]
        messages = [
            {"role": "user", "content":
                f'Write a rhyming couplet. The first line is:\n"{line1}"\n'
                "Write the complete couplet and nothing else."},
            {"role": "assistant", "content": f"{line1}\n"},
        ]
        prefill = tok.apply_chat_template(
            messages, tokenize=False, continue_final_message=True
        )
        ids = tok(prefill, return_tensors="pt").input_ids.to("mps")
        handles = []
        try:
            if tid_b is not None:
                def make_hook(a, b):
                    def hook(module, inputs, output):
                        h = output if torch.is_tensor(output) else output[0]
                        if h.shape[1] == 1:  # decode step: leave execution alone
                            return None
                        coef = (h.float() @ a.to(h.device)).unsqueeze(-1)
                        delta = coef * (STRENGTH * b - a).to(h.device)
                        h = h + delta.to(h.dtype)
                        return h if torch.is_tensor(output) else (h, *output[1:])
                    return hook
                for layer in BAND:
                    a = steer_dir(tid_a, layer)
                    b = steer_dir(tid_b, layer)
                    handles.append(
                        model.layers[layer].register_forward_hook(make_hook(a, b))
                    )
            with torch.no_grad():
                out = hf.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=False,
                    max_new_tokens=MAX_NEW_TOKENS,
                    pad_token_id=tok.eos_token_id,
                )
            gen = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            return next((l.strip() for l in gen.split("\n") if l.strip()), "")
        finally:
            for h in handles:
                h.remove()

    rows = []
    names = list(items)
    for idx, name in enumerate(names):
        row = items[name]
        tid_a = single_token_id(row["word"], tok)
        if tid_a is None:
            continue
        rec = {"name": name, "line1": row["line1"], "orig_line2": row["line2"],
               "orig_word": row["word"], "conditions": {}}
        for kind, foil in (("rhyme", rhyme_foil(row)),
                           ("nonrhyme", nonrhyme_foil(row))):
            if foil is None:
                continue
            tid_b = single_token_id(foil, tok)
            if tid_b is None:
                continue
            new_line = generate_with_swap(row, tid_a, tid_b)
            new_word = (last_word(new_line) or "").lower()
            rec["conditions"][kind] = {
                "foil": foil,
                "line2": new_line,
                "ends_foil": new_word == foil.lower(),
                "foil_in_line": foil.lower() in new_line.lower(),
                "ends_orig": new_word == row["word"].lower(),
                "changed": new_line.strip() != row["line2"].strip(),
            }
        rows.append(rec)
        if (idx + 1) % 10 == 0:
            print(f"progress {idx + 1}/{len(names)}", flush=True)

    for kind in ("rhyme", "nonrhyme"):
        sub = [r["conditions"][kind] for r in rows if kind in r["conditions"]]
        if not sub:
            continue
        n = len(sub)
        print(f"\n=== {kind}-foil swap (n={n}):", flush=True)
        print(f"  line changed:        {sum(s['changed'] for s in sub)}/{n}",
              flush=True)
        print(f"  ends with foil:      {sum(s['ends_foil'] for s in sub)}/{n}",
              flush=True)
        print(f"  foil appears in line: {sum(s['foil_in_line'] for s in sub)}/{n}",
              flush=True)
        print(f"  still ends original: {sum(s['ends_orig'] for s in sub)}/{n}",
              flush=True)
    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
