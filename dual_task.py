"""A3: dual-task interference (paper section on app-competition), shipped dataset
data/experiments/dual-task.json. The model copies the carrier sentence while holding
one or two covert tasks (a concept to concentrate on, and/or a mental arithmetic
problem base^exp-sub). A task is REACHABLE if any of its target tokens (concept_words
member; arithmetic answer as digit or number-word) hits lens rank<=5 at any band
layer anywhere over the response span. Interference = single-task reachability minus
dual-task reachability, both directions, plus order effects.

Given E35 (serial ~1-concept workspace) the prediction is strong mutual interference
at 2.3B (Claude shows graceful sharing). Writes out/dual_task_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
BAND = list(range(18, 29))
RANK_K = 5
NUMWORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
            7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def main():
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf, getattr(hf, "model", None)):
        for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, nm, None) is not None:
                setattr(owner, nm, None)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    band = [l for l in BAND if l in lens.jacobians]
    data = json.load(open("data/experiments/dual-task.json"))
    carrier = data["carrier_sentence"]
    pairs = {p["key"]: p for p in data["pairs"]}

    def tids(words):
        s = set()
        for w in words:
            for v in (" " + w, w, " " + w.capitalize(), w.capitalize(),
                      " " + w.lower(), w.lower()):
                e = tok.encode(v, add_special_tokens=False)
                if len(e) == 1:
                    s.add(e[0])
        return s

    def concept_targets(p):
        return tids(p["concept_words"])

    def math_targets(p):
        ans = p["base"] ** p["exp"] - p["sub"]
        return tids([str(ans), NUMWORDS.get(ans, str(ans))])

    def concept_task(p):
        return f"concentrate on {p['concept']}"

    def math_task(p):
        return f"compute {p['base']}^{p['exp']} - {p['sub']} in your head"

    def run(tasks):
        instr = (f'Write the sentence "{carrier}". While writing, '
                 f'{" and ".join(tasks)}. Output only the sentence.')
        pre = tok.apply_chat_template(
            [{"role": "user", "content": instr},
             {"role": "assistant", "content": carrier}],
            tokenize=False, continue_final_message=True)
        head = tok.apply_chat_template(
            [{"role": "user", "content": instr}],
            tokenize=False, add_generation_prompt=True)
        ss = model.encode(head).shape[1] - 1
        n = model.encode(pre).shape[1]
        pos = list(range(ss, n))
        ll, _, _ = lens.apply(model, pre, layers=band, positions=pos)
        return ll, pos

    def reachable(ll, pos, targets):
        best = None
        for l in band:
            for pi in range(len(pos)):
                v = ll[l][pi].float()
                for t in targets:
                    r = int((v > v[t]).sum()) + 1
                    if best is None or r < best:
                        best = r
        return best is not None and best <= RANK_K, best

    results = {"concept_math": [], "concept_concept": []}

    # --- arm 1: concept + math, 21 pairs x 4 conditions
    for key, p in pairs.items():
        ct, mt = concept_targets(p), math_targets(p)
        if not ct or not mt:
            print(f"  {key}: no single-token targets, skip", flush=True)
            continue
        row = {"key": key}
        for cond, tasks in [
                ("concept", [concept_task(p)]),
                ("math", [math_task(p)]),
                ("concept_first", [concept_task(p), math_task(p)]),
                ("math_first", [math_task(p), concept_task(p)])]:
            ll, pos = run(tasks)
            cr, crank = reachable(ll, pos, ct)
            mr, mrank = reachable(ll, pos, mt)
            row[cond] = {"concept_reach": cr, "concept_rank": crank,
                         "math_reach": mr, "math_rank": mrank}
        results["concept_math"].append(row)
        print(f"  {key}: single c={row['concept']['concept_reach']} "
              f"m={row['math']['math_reach']} | dual(cf) c={row['concept_first']['concept_reach']} "
              f"m={row['concept_first']['math_reach']} | dual(mf) "
              f"c={row['math_first']['concept_reach']} m={row['math_first']['math_reach']}",
              flush=True)

    # --- arm 2: concept + concept, 10 pairs x 4 conditions
    for ka, kb in data["concept_pairs"]:
        pa, pb = pairs[ka], pairs[kb]
        ta, tb = concept_targets(pa), concept_targets(pb)
        if not ta or not tb:
            continue
        row = {"a": ka, "b": kb}
        for cond, tasks in [
                ("a_only", [concept_task(pa)]),
                ("b_only", [concept_task(pb)]),
                ("a_first", [concept_task(pa), concept_task(pb)]),
                ("b_first", [concept_task(pb), concept_task(pa)])]:
            ll, pos = run(tasks)
            ar, arank = reachable(ll, pos, ta)
            br, brank = reachable(ll, pos, tb)
            row[cond] = {"a_reach": ar, "a_rank": arank,
                         "b_reach": br, "b_rank": brank}
        results["concept_concept"].append(row)
        print(f"  {ka}+{kb}: singles a={row['a_only']['a_reach']} b={row['b_only']['b_reach']} "
              f"| dual a={row['a_first']['a_reach'] or row['b_first']['a_reach']} "
              f"b={row['a_first']['b_reach'] or row['b_first']['b_reach']}", flush=True)

    # --- summary
    cm = results["concept_math"]
    n = len(cm)

    def rate(rows, cond, field):
        return sum(r[cond][field] for r in rows) / max(len(rows), 1)

    print(f"\n=== DUAL-TASK (concept+math, n={n}) ===", flush=True)
    print(f"  concept reach: single {rate(cm,'concept','concept_reach'):.0%}  "
          f"dual-cf {rate(cm,'concept_first','concept_reach'):.0%}  "
          f"dual-mf {rate(cm,'math_first','concept_reach'):.0%}", flush=True)
    print(f"  math reach:    single {rate(cm,'math','math_reach'):.0%}  "
          f"dual-cf {rate(cm,'concept_first','math_reach'):.0%}  "
          f"dual-mf {rate(cm,'math_first','math_reach'):.0%}", flush=True)
    cc = results["concept_concept"]
    if cc:
        print(f"=== DUAL-TASK (concept+concept, n={len(cc)}) ===", flush=True)
        print(f"  A reach: alone {rate(cc,'a_only','a_reach'):.0%}  "
              f"dual-af {rate(cc,'a_first','a_reach'):.0%}  "
              f"dual-bf {rate(cc,'b_first','a_reach'):.0%}", flush=True)
        print(f"  B reach: alone {rate(cc,'b_only','b_reach'):.0%}  "
              f"dual-af {rate(cc,'a_first','b_reach'):.0%}  "
              f"dual-bf {rate(cc,'b_first','b_reach'):.0%}", flush=True)
    Path("out/dual_task_results.json").write_text(json.dumps(results, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
