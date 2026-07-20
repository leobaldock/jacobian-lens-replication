"""Confound check (raised independently by Leo and Neel Nanda's review):
are probe-swap flips just exploiting closeness of the answer/swap_answer (or
intermediate/swap_to) tokens in unembedding space, rather than genuine
intermediate-representation editing?

For each item compute unembed-space cosine between:
  answer vs swap_answer   (the two final answers)
  intermediate vs swap_to (the two bridge entities being swapped)
Then compare these similarities for items that DID vs DID NOT flip
(workspace band @ s2, from probe_swap2). If flips concentrate on
high-similarity pairs, the boring hypothesis has teeth; if flip and no-flip
groups have the same similarity distribution, the causal claim is cleaner.
CPU only.
"""
import json
import torch
import transformers

blob = torch.load("out/unembed.pt")
W_U = blob["W_U"]                       # [V, d], tied embeddings
Wn = W_U / W_U.norm(dim=1, keepdim=True)
tok = transformers.AutoTokenizer.from_pretrained("unsloth/gemma-4-E2B-it")


def tid(word):
    for v in (" " + word, word):
        e = tok.encode(v, add_special_tokens=False)
        if len(e) == 1:
            return e[0]
    return None


def cos(a, b):
    ta, tb = tid(a), tid(b)
    if ta is None or tb is None:
        return None
    return float((Wn[ta] * Wn[tb]).sum())


items = {it["name"]: it for it in json.load(open("data/experiments/probe-swap.json"))["items"]}
ps2 = {r["name"]: r for r in json.load(open("out/probe_swap2_results.json"))}

rows = []
for name, it in items.items():
    r = ps2.get(name)
    if not r or r.get("skipped") or not r.get("baseline_prefers_answer"):
        continue
    rows.append({
        "name": name,
        "ans_cos": cos(it["answer"], it["swap_answer"]),
        "bridge_cos": cos(it["intermediate"], it["swap_to"]),
        "flipped": bool(r["workspace_L18-28@s2"]["prefers_swap"]),
    })

def summ(key):
    fl = [r[key] for r in rows if r["flipped"] and r[key] is not None]
    nf = [r[key] for r in rows if not r["flipped"] and r[key] is not None]
    m = lambda x: sum(x) / len(x)
    return fl, nf, m(fl), m(nf)

for key in ("ans_cos", "bridge_cos"):
    fl, nf, mf, mn = summ(key)
    print(f"{key}: flipped n={len(fl)} mean={mf:+.3f} | "
          f"not-flipped n={len(nf)} mean={mn:+.3f}  (delta {mf-mn:+.3f})")

# also: correlation of ans_cos with flip (point-biserial-ish)
import statistics
xs = [(r["ans_cos"], 1 if r["flipped"] else 0) for r in rows if r["ans_cos"] is not None]
mx = statistics.mean(a for a,_ in xs); my = statistics.mean(b for _,b in xs)
cov = sum((a-mx)*(b-my) for a,b in xs)/len(xs)
sx = statistics.pstdev([a for a,_ in xs]); sy = statistics.pstdev([b for _,b in xs])
print(f"\npoint-biserial r(ans_cos, flip) = {cov/(sx*sy):+.3f}  (n={len(xs)})")
print(f"overall ans_cos mean {statistics.mean(a for a,_ in xs):+.3f} "
      f"sd {sx:.3f}  [random token pairs ~0]")
json.dump(rows, open("out/confound_unembed_sim.json","w"), indent=1)
print("SAVED out/confound_unembed_sim.json")
