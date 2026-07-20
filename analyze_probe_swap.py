"""Diagnose probe-swap results: did the intervention bite at all, and did it
move the swap answer in the right direction even where it missed rank 1?"""
import json
import statistics

rows = [r for r in json.load(open("out/probe_swap_results.json"))
        if "skipped" not in r]
n = len(rows)
base = sum(r["baseline_correct"] for r in rows)
print(f"{n} scored items; baseline accuracy {base}/{n} ({base / n:.1%})")

for band in ("workspace_L18-28", "control_L5-15"):
    b = [r[band] for r in rows]
    succ = sum(x["success"] for x in b)
    chg = sum(x["changed"] for x in b)
    ranks = [x["swap_answer_rank"] for x in b if "swap_answer_rank" in x]
    med = statistics.median(ranks)
    top10 = sum(1 for x in ranks if x <= 10)
    top100 = sum(1 for x in ranks if x <= 100)
    print(f"\n{band}:")
    print(f"  success {succ}/{n}  output-changed {chg}/{n}")
    print(f"  swap_answer rank: median {med}, <=10: {top10}/{len(ranks)}, "
          f"<=100: {top100}/{len(ranks)}")

# where baseline was correct AND output changed, what did it change to?
ws = [r for r in rows if r["baseline_correct"] and r["workspace_L18-28"]["changed"]]
print(f"\nbaseline-correct & workspace-changed: {len(ws)} items; sample outcomes:")
for r in ws[:12]:
    print(f"  {r['name']:<24} {r['baseline_token']!r} -> "
          f"{r['workspace_L18-28']['token']!r} "
          f"(wanted {r.get('swap_answer', '?')!r}, "
          f"rank {r['workspace_L18-28'].get('swap_answer_rank')})")
