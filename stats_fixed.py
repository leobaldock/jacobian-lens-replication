"""Recompute all causal statistics on the CORRECTED readout data
(out/causal_fixed_results.json). Wilson CIs, paired McNemar, complementarity."""
import json
from math import sqrt, comb

def wilson(k,n,z=1.96):
    if n==0: return (0,0,0)
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den
    h=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return p,max(0,c-h),min(1,c+h)
def mcnemar(pairs):
    a=sum(1 for x,y in pairs if x and not y); b=sum(1 for x,y in pairs if y and not x)
    dd=a+b
    if dd==0: return a,b,1.0
    lo=min(a,b); p=min(1.0,2*sum(comb(dd,k) for k in range(lo+1))/2**dd)
    return a,b,p

rows=json.load(open("out/causal_fixed_results.json"))
done=[r for r in rows if not r.get("skipped")]
bp=[r for r in done if r["baseline_prefers_answer"]]
n=len(bp)
print(f"n_scored={len(done)}  baseline-prefers={n}\n")

CONDS=["jlens_full_s1","jlens_full_s2","jlens_full_s4","jlens_early_s2",
       "jlens_hold_s2","jlens_broadcast_s2","jlens_control_s2",
       "unembed_full_s2","concept_full_s2","random_full_s2"]
print("=== flip rates (Wilson 95% CI) ===")
for c in CONDS:
    k=sum(r[c] for r in bp); p,lo,hi=wilson(k,n)
    print(f"  {c:<20} {k:>2}/{n} = {p*100:4.1f}%  [{lo*100:4.1f},{hi*100:4.1f}]")

print("\n=== paired McNemar vs jlens_full_s2 ===")
jl=[r["jlens_full_s2"] for r in bp]
for c in ("unembed_full_s2","concept_full_s2","random_full_s2"):
    a,b,p=mcnemar(list(zip(jl,[r[c] for r in bp])))
    print(f"  jlens vs {c:<18} jl-only={a:>2} other-only={b:>2}  p={p:.4f} {'*' if p<0.05 else 'ns'}")

print("\n=== complementarity: jlens vs unembed (full s2) ===")
J={r['name'] for r in bp if r['jlens_full_s2']}
U={r['name'] for r in bp if r['unembed_full_s2']}
both=J&U; union=J|U
print(f"  jlens={len(J)} unembed={len(U)} both={len(both)} jl-only={len(J-U)} un-only={len(U-J)} neither={n-len(union)}")
print(f"  UNION={len(union)}/{n} ({len(union)/n:.0%})  Jaccard={len(both)/len(union):.2f}")

print("\n=== band gradient @ s2 (causal potency by sub-band) ===")
for c in ("jlens_early_s2","jlens_hold_s2","jlens_broadcast_s2","jlens_full_s2","jlens_control_s2"):
    k=sum(r[c] for r in bp); print(f"  {c:<20} {k}/{n} ({k/n:.0%})")
