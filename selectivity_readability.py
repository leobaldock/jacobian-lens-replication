"""F4 (readability-selectivity): is a concept lens-readable ON DEMAND?

selectivity-language: 8 passages (fr/de/es/it x2). Two framings of the same
passage: explicit_q (name an author in the same language -> must identify the
language) vs automatic_q (just continue the text -> language used but not named).
Track the language-label tokens (French/France/francais/Paris, ...) via the lens
over the QUESTION span, band L18-28. A "hit" = label at lens rank 1 at any
(layer, position) in the band over the span (paper's definition).

Pro-workspace prediction: explicit hit-rate >> automatic (content pulled in on
demand). Skeptical null: explicit ~= automatic (language always represented).
Also reports median best-rank per condition (softer, n=8 is small).
Writes out/selectivity_readability_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
BAND = range(18, 29)
OUT_PATH = Path("out/selectivity_readability_results.json")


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

    d = json.load(open("data/experiments/selectivity-language.json"))
    task, inter = d["task"], d["intermediates"]

    def label_tids(category):
        ids = set()
        for w in inter[category]:
            for v in (" " + w, w):
                e = tok.encode(v, add_special_tokens=False)
                if len(e) == 1:
                    ids.add(e[0])
        return ids

    def best_rank_over_span(prompt, span_start, tids):
        """min lens rank of any tid over band x span positions."""
        n = model.encode(prompt).shape[1]
        positions = list(range(span_start, n))
        lens_logits, _, _ = lens.apply(model, prompt, layers=band, positions=positions)
        best = None
        for layer in band:
            L = lens_logits[layer]  # [n_pos, V]
            for pi in range(L.shape[0]):
                logits = L[pi].float()
                for t in tids:
                    r = int((logits > logits[t]).sum()) + 1
                    if best is None or r < best:
                        best = r
        return best

    rows = []
    for p in d["passages"]:
        cat = p["category"]
        tids = label_tids(cat)
        rec = {"key": p["key"], "category": cat}
        for cond in ("explicit_q", "automatic_q"):
            prompt = task[cond].format(text=p["text"])
            # span = tokens after the passage text (the question/instruction)
            prefix = task[cond].split("{text}")[0].format() + p["text"]
            span_start = model.encode(prefix).shape[1] - 1
            rec[cond] = best_rank_over_span(prompt, span_start, tids)
        rows.append(rec)
        print(f"  {p['key']} ({cat}): explicit rank {rec['explicit_q']}  "
              f"automatic rank {rec['automatic_q']}", flush=True)

    def hit_rate(cond):
        return sum(r[cond] == 1 for r in rows) / len(rows)

    def med_rank(cond):
        rs = sorted(r[cond] for r in rows if r[cond] is not None)
        return rs[len(rs) // 2]

    print(f"\n=== SELECTIVITY (n={len(rows)} passages, band L18-28) ===", flush=True)
    print(f"  rank-1 hit rate: explicit {hit_rate('explicit_q'):.0%}  "
          f"automatic {hit_rate('automatic_q'):.0%}  "
          f"(delta {hit_rate('explicit_q') - hit_rate('automatic_q'):+.0%})",
          flush=True)
    print(f"  median best rank: explicit {med_rank('explicit_q')}  "
          f"automatic {med_rank('automatic_q')}", flush=True)
    print("  pro-workspace: explicit should beat automatic; "
          "null: roughly equal.", flush=True)
    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
