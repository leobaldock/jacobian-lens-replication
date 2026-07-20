"""F4 (proper): does a count become lens-readable ON DEMAND?

selectivity-linecount: 11 passages wrapped at their width. The first line's
character count is the target. Conditions:
  continue : maintain the wrapping for 3 more lines (needs line awareness but
             NOT an explicit count) -> the "concept not needed" control.
  direct   : "How many characters are in the first line?" (count needed)
  letter   : first letter of the count word (count computed, not output)
Target = any single-token two-digit number (10-99) or number-word. Metric:
rank-1 hit rate of a number token over band x prompt positions.

Pro-workspace prediction: number readable under direct/letter >> continue.
Null: equal (count always represented, or never). This is the clean selectivity
test the language dataset could not provide (there the concept was task-relevant
in both conditions). Writes out/selectivity_linecount_results.json.
"""
import json
import textwrap
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
BAND = range(18, 29)
OUT_PATH = Path("out/selectivity_linecount_results.json")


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
    band = [l for l in BAND if l in lens.jacobians]

    # number target token-ids: two-digit numbers + number words, single-token only
    words = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
             "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
             "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    number_tids = set()
    for s in [str(n) for n in range(10, 100)] + words:
        for v in (" " + s, s, " " + s.capitalize()):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                number_tids.add(e[0])
    number_tids = torch.tensor(sorted(number_tids))
    print(f"tracking {len(number_tids)} single-token number targets", flush=True)

    d = json.load(open("data/experiments/selectivity-linecount.json"))
    conds = d["conditions"]
    explicit_q = d["explicit_q"]

    def build(cond, wrapped):
        if cond == "continue":
            return f"{explicit_q}\n\n{wrapped}"
        c = conds[cond]
        q = (c["question"] + "\n\n") if c["question"] else ""
        return f"{q}{wrapped}{c['prefill']}"

    def number_readable(prompt):
        """True if any number token is lens rank-1 at any band x last-12 position."""
        n = model.encode(prompt).shape[1]
        positions = list(range(max(0, n - 12), n))
        lens_logits, _, _ = lens.apply(model, prompt, layers=band, positions=positions)
        for layer in band:
            L = lens_logits[layer]
            top1 = L.float().argmax(dim=-1)  # [n_pos]
            if bool((top1[:, None] == number_tids[None, :]).any()):
                return True
        return False

    rows = []
    for p in d["passages"]:
        wrapped = textwrap.fill(p["text"], p["width"])
        first_line = wrapped.split("\n")[0]
        rec = {"tag": p["tag"], "true_count": len(first_line)}
        for cond in ("continue", "direct", "letter"):
            rec[cond] = number_readable(build(cond, wrapped))
        rows.append(rec)
        print(f"  {p['tag']:>12} (count={len(first_line)}): "
              f"continue={rec['continue']} direct={rec['direct']} letter={rec['letter']}",
              flush=True)

    n = len(rows)
    print(f"\n=== SELECTIVITY-LINECOUNT (n={n}, band L18-28) ===", flush=True)
    for cond in ("continue", "direct", "letter"):
        hits = sum(r[cond] for r in rows)
        print(f"  {cond:>9}: number-readable {hits}/{n} ({hits/n:.0%})", flush=True)
    cont = sum(r["continue"] for r in rows) / n
    expl = sum(r["direct"] or r["letter"] for r in rows) / n
    print(f"  explicit(direct|letter) {expl:.0%}  vs  continue {cont:.0%}  "
          f"(delta {expl-cont:+.0%})", flush=True)
    print("  pro-workspace: explicit >> continue; null: equal.", flush=True)
    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
