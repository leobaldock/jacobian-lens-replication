"""Consolidated statistics for headline rates: Wilson 95% CIs and paired
McNemar tests. Pure stdlib; reads the per-item result JSONs. Addresses R2
(binomial CIs) and the F2 significance question."""
import json
from math import sqrt, comb


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1 + z*z/n
    centre = (p + z*z/(2*n)) / denom
    half = z*sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return p, max(0, centre-half), min(1, centre+half)


def mcnemar(pairs):
    """pairs: list of (a_success, b_success). Exact two-sided sign test on
    discordant pairs. Returns (b_only_helps_a, a_only, p)."""
    a_only = sum(1 for a, b in pairs if a and not b)
    b_only = sum(1 for a, b in pairs if b and not a)
    d = a_only + b_only
    if d == 0:
        return a_only, b_only, 1.0
    lo = min(a_only, b_only)
    p = min(1.0, 2 * sum(comb(d, k) for k in range(lo+1)) / 2**d)
    return a_only, b_only, p


def line(name, k, n):
    p, lo, hi = wilson(k, n)
    print(f"  {name:<26} {k:>3}/{n:<3} = {p*100:4.1f}%  95% CI [{lo*100:4.1f}, {hi*100:4.1f}]")


print("=== F2 alt-direction swaps (workspace band, s=2), n=70 ===")
alt = {r["name"]: r for r in json.load(open("out/probe_swap_altdirs_results.json"))}
ps2 = {r["name"]: r for r in json.load(open("out/probe_swap2_results.json"))}
names = [n for n in alt if n in ps2 and ps2[n].get("baseline_prefers_answer")]
jl = [ps2[n]["workspace_L18-28@s2"]["prefers_swap"] for n in names]
un = [alt[n]["unembed"] for n in names]
co = [alt[n]["concept"] for n in names]
ctrl = {r["name"]: r for r in json.load(open("out/probe_swap_control_results.json"))}
rnd = [ctrl[n]["prefers_swap"] for n in names if n in ctrl]
n = len(names)
line("J-lens", sum(jl), n)
line("unembed", sum(un), n)
line("concept-vector", sum(co), n)
line("random", sum(rnd), len(rnd))
print("\n  paired McNemar (exact, two-sided):")
for label, other in [("J-lens vs unembed", un), ("J-lens vs concept", co)]:
    a, b, p = mcnemar(list(zip(jl, other)))
    print(f"    {label:<22} J-only={a:>2} other-only={b:>2}  p={p:.4f}"
          f"  {'*' if p<0.05 else 'ns'}")

print("\n=== Band comparison at s=2 (probe_swap2), paired ===")
done = [r for r in ps2.values() if not r.get('skipped') and r.get('baseline_prefers_answer')]
ws = [r["workspace_L18-28@s2"]["prefers_swap"] for r in done]
cb = [r["control_L5-15@s2"]["prefers_swap"] for r in done]
line("workspace L18-28", sum(ws), len(done))
line("control L5-15", sum(cb), len(done))
a, b, p = mcnemar(list(zip(ws, cb)))
print(f"  McNemar workspace vs control: ws-only={a} ctrl-only={b} p={p:.4f}"
      f"  {'*' if p<0.05 else 'ns'}")

print("\n=== Reference rates with CIs ===")
line("random-direction null", sum(rnd), len(rnd))
