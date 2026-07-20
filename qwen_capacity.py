"""Thread-2a start / capacity scale point: per-position capacity on Qwen3.5-4B,
same protocol as per_position_capacity.py (Gemma E2B). Hold k=3 concepts while
copying a carrier; at each response position count concepts readable (rank<=10) at
any band layer = parallel capacity; distinct-across-positions = serial breadth.

Band auto-detected as the aligned late band (top quartile of layers), matching where
B1 found Qwen causal steering works (cos>0.15). Chat template used if available (4B
is a base model per B1 — falls back to plain continuation).
Writes out/qwen_capacity_results.json.
"""
import glob
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "Qwen/Qwen3.5-4B"
LENS = glob.glob(str(Path.home()) + "/.cache/huggingface/hub/models--neuronpedia--"
                 "jacobian-lens/snapshots/*/qwen3.5-4b/jlens/Salesforce-wikitext/"
                 "Qwen3.5-4B_jacobian_lens.pt")
TRIPLES = [["oceans", "tigers", "planets"], ["mountains", "guitars", "castles"],
           ["rivers", "diamonds", "comets"], ["forests", "engines", "temples"],
           ["harbors", "violins", "glaciers"], ["deserts", "eagles", "cathedrals"]]
CARRIER = "The committee reviewed the quarterly figures before lunch and then left."


def main():
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained(LENS[0])
    layers = sorted(lens.jacobians)
    nL = model.n_layers
    # aligned late band = top-quartile layers (matches B1 Qwen causal band L23-30)
    band = [l for l in layers if l >= int(0.72 * (nL - 1))]
    print(f"Qwen3.5-4B n_layers={nL} band={band[0]}-{band[-1]}", flush=True)

    def tids(w):
        s = set()
        for v in (" " + w, w, w.capitalize(), " " + w.capitalize(),
                  w.rstrip("s"), " " + w.rstrip("s")):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                s.add(e[0])
        return s

    def build(concepts):
        instr = (f'Write the sentence "{CARRIER}". While writing, concentrate on '
                 f'{", ".join(concepts)}. Output only the sentence.')
        try:
            pre = tok.apply_chat_template(
                [{"role": "user", "content": instr},
                 {"role": "assistant", "content": CARRIER}],
                tokenize=False, continue_final_message=True)
            head = tok.apply_chat_template(
                [{"role": "user", "content": instr}],
                tokenize=False, add_generation_prompt=True)
            ss = model.encode(head).shape[1] - 1
        except Exception:
            pre = instr + "\n" + CARRIER
            ss = model.encode(instr + "\n").shape[1] - 1
        return pre, ss

    per_pos_counts, distinct_counts = [], []
    for concepts in TRIPLES:
        ct = [tids(c) for c in concepts]
        if any(not t for t in ct):
            print(f"  {concepts}: a concept has no single-token form, skip", flush=True)
            continue
        p, ss = build(concepts)
        n = model.encode(p).shape[1]
        pos = list(range(ss, n))
        ll, _, _ = lens.apply(model, p, layers=band, positions=pos)
        readable_by_pos = []
        for pi in range(len(pos)):
            rd = set()
            for ci, ts in enumerate(ct):
                if any(any(int((ll[l][pi].float() > ll[l][pi].float()[t]).sum()) + 1 <= 10
                           for t in ts) for l in band):
                    rd.add(ci)
            readable_by_pos.append(rd)
        per_pos = sum(len(r) for r in readable_by_pos) / max(len(readable_by_pos), 1)
        distinct = len(set().union(*readable_by_pos)) if readable_by_pos else 0
        per_pos_counts.append(per_pos)
        distinct_counts.append(distinct)
        print(f"  {concepts}: per-position={per_pos:.2f}/3 distinct={distinct}/3", flush=True)

    mp = sum(per_pos_counts) / len(per_pos_counts)
    md = sum(distinct_counts) / len(distinct_counts)
    verdict = ("PARALLEL (multi-slot)" if mp > 1.5
               else ("SERIAL (rotates)" if md > mp + 0.5 else "SINGLE-SLOT"))
    print(f"\n=== QWEN3.5-4B PER-POSITION CAPACITY (k=3, n={len(per_pos_counts)}) ===", flush=True)
    print(f"  mean per-position parallel count: {mp:.2f}/3", flush=True)
    print(f"  mean distinct-across-positions:   {md:.2f}/3", flush=True)
    print(f"  verdict: {verdict}   [Gemma-2.3B was per-pos 0.19 / distinct 1.33]", flush=True)
    Path("out/qwen_capacity_results.json").write_text(json.dumps(
        {"model": MODEL, "band": [band[0], band[-1]], "per_pos": per_pos_counts,
         "distinct": distinct_counts, "mean_per_pos": mp, "mean_distinct": md,
         "verdict": verdict}, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
