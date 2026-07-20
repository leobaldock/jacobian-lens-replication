"""R4 grader audit, part 1: re-run a sample of probe-swap items with raw logits
printed and verify the stored booleans in out/causal_fixed_results.json reproduce.
Replicates rerun_causal_fixed.py exactly (incl. random-generator call order and the
full concept grand-mean) so stored judgments are directly comparable. bf16 MPS is
nondeterministic ACROSS process launches, so tiny-margin items may flip judgment;
report the margin so disagreements can be classified (grader bug vs bf16 noise).

Writes out/audit_causal_results.json.
"""
import json
import random
from pathlib import Path

import torch
import transformers

import jlens
from jlens.hooks import ActivationRecorder

MODEL = "unsloth/gemma-4-E2B-it"
TEMPLATES = [" An article about {w}", " I keep thinking about {w}",
             " The lecture was about {w}", " A story about {w}",
             " Here is some information about {w}"]
AUDIT_CONDS = ["jlens_full_s2", "unembed_full_s2", "concept_full_s2", "random_full_s2"]
N_SAMPLE = 10

tok = transformers.AutoTokenizer.from_pretrained(MODEL)
hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps")
for owner in (hf, getattr(hf, "model", None)):
    for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
        if owner is not None and getattr(owner, nm, None) is not None:
            setattr(owner, nm, None)
model = jlens.from_hf(hf, tok)
lens = jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
w_u = hf.lm_head.weight.detach().float().cpu()
ns = 1.0 + model._final_norm.weight.detach().float().cpu()
d = model.d_model


def stid(w):
    for v in (" " + w, w):
        e = tok.encode(v, add_special_tokens=False)
        if len(e) == 1:
            return e[0]
    return None


def wl(logits, w):
    best = None
    for v in (" " + w, w):
        e = tok.encode(v, add_special_tokens=False)
        if len(e) == 1:
            x = logits[e[0]].item()
            best = x if best is None or x > best else best
    return best


def jlens_dir(t, l):
    v = lens.jacobians[l].T @ (w_u[t] * ns)
    return v / v.norm()


def unembed_dir(t):
    v = w_u[t] * ns
    return v / v.norm()


items = json.load(open("data/experiments/probe-swap.json"))["items"]
stored = json.load(open("out/causal_fixed_results.json"))
BANDF = list(range(18, 29))

# concept vectors: identical construction to the original run
words = sorted({it["swap_to"] for it in items})
raw = {w: {l: torch.zeros(d) for l in BANDF} for w in words}
with torch.no_grad():
    for w in words:
        for t in TEMPLATES:
            ids = model.encode(t.format(w=w), max_length=32)
            with ActivationRecorder(model.layers, at=BANDF) as r:
                model.forward(ids)
            for l in BANDF:
                raw[w][l] += r.activations[l][0, -1].float().cpu()
        for l in BANDF:
            raw[w][l] /= len(TEMPLATES)
grand = {l: torch.stack([raw[w][l] for w in words]).mean(0) for l in BANDF}
print("concept vectors built", flush=True)


def concept_dir(w, l):
    v = raw[w][l] - grand[l]
    return v / v.norm()


# replay the random cache in the ORIGINAL call order: the original run drew dirs
# item-by-item (layers 18-28 in order) only for the random condition, item order 0..89
g = torch.Generator().manual_seed(0)
_randcache = {}
for idx in range(len(items)):
    for l in BANDF:
        v = torch.randn(d, generator=g)
        _randcache[(l, idx)] = v / v.norm()


def forward_logits(prompt, swaps):
    ids = model.encode(prompt, max_length=256)
    hs = []
    try:
        if swaps:
            def mk(a, b, s):
                def hook(m, i, o):
                    h = o if torch.is_tensor(o) else o[0]
                    c = (h.float() @ a.to(h.device)).unsqueeze(-1)
                    h = h + (c * (s * b - a).to(h.device)).to(h.dtype)
                    return h if torch.is_tensor(o) else (h, *o[1:])
                return hook
            for l, (a, b, s) in swaps.items():
                hs.append(model.layers[l].register_forward_hook(mk(a, b, s)))
        with torch.no_grad():
            return hf(ids).logits[0, -1].float().cpu()
    finally:
        for h in hs:
            h.remove()


def build(kind, ta, tb, w_target, idx, layers, s):
    sw = {}
    for l in layers:
        a = jlens_dir(ta, l)
        if kind == "jlens":
            b = jlens_dir(tb, l)
        elif kind == "unembed":
            b = unembed_dir(tb)
        elif kind == "concept":
            b = concept_dir(w_target, l)
        elif kind == "random":
            b = _randcache[(l, idx)]
        sw[l] = (a, b, s)
    return sw


KINDS = {"jlens_full_s2": ("jlens", 2.0), "unembed_full_s2": ("unembed", 2.0),
         "concept_full_s2": ("concept", 2.0), "random_full_s2": ("random", 2.0)}

rng = random.Random(7)
scored_idx = [i for i, r in enumerate(stored) if not r.get("skipped")]
pref = [i for i in scored_idx if stored[i]["baseline_prefers_answer"]]
nonpref = [i for i in scored_idx if not stored[i]["baseline_prefers_answer"]]
sample = rng.sample(pref, N_SAMPLE - 2) + rng.sample(nonpref, min(2, len(nonpref)))

agree = disagree = 0
audit_rows = []
for idx in sample:
    it = items[idx]
    st = stored[idx]
    assert st["name"] == it["name"], f"index misalignment at {idx}"
    ta, tb = stid(it["intermediate"]), stid(it["swap_to"])
    base = forward_logits(it["prompt"].rstrip(), None)
    la, lb = wl(base, it["answer"]), wl(base, it["swap_answer"])
    bpref = la is not None and lb is not None and la > lb
    row = {"idx": idx, "name": it["name"], "answer": it["answer"],
           "swap_answer": it["swap_answer"],
           "base_logit_answer": round(la, 3) if la is not None else None,
           "base_logit_swap": round(lb, 3) if lb is not None else None,
           "baseline_prefers_answer": {"recomputed": bpref,
                                       "stored": st["baseline_prefers_answer"],
                                       "margin": round(abs((la or 0) - (lb or 0)), 3)}}
    ok = bpref == st["baseline_prefers_answer"]
    agree += ok
    disagree += (not ok)
    for cname in AUDIT_CONDS:
        kind, s = KINDS[cname]
        sw = build(kind, ta, tb, it["swap_to"], idx, BANDF, s)
        lg = forward_logits(it["prompt"].rstrip(), sw)
        sa, sb = wl(lg, it["answer"]), wl(lg, it["swap_answer"])
        flip = sa is not None and sb is not None and sb > sa
        m = round(abs((sa or 0) - (sb or 0)), 3)
        row[cname] = {"recomputed": flip, "stored": st[cname],
                      "logit_answer": round(sa, 3) if sa is not None else None,
                      "logit_swap": round(sb, 3) if sb is not None else None,
                      "margin": m}
        ok = flip == st[cname]
        agree += ok
        disagree += (not ok)
        tag = "OK " if ok else ("BF16?" if m < 0.5 else "MISMATCH")
        print(f"  [{tag}] {it['name']:<28} {cname:<18} stored={st[cname]} "
              f"recomputed={flip} margin={m}", flush=True)
    audit_rows.append(row)

print(f"\n=== AUDIT: {agree} agree, {disagree} disagree "
      f"of {agree + disagree} judgments ===", flush=True)
Path("out/audit_causal_results.json").write_text(json.dumps(audit_rows, indent=1))
print("RESULTS SAVED", flush=True)
