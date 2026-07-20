"""Consolidated re-run of ALL causal steering with CORRECT single-norm logits
(hf().logits; hooks on shared model.layers). Supersedes the double-norm results
of probe_swap2 / band_decompose / probe_swap_altdirs / probe_swap_control.

One record per probe-swap item with baseline preference (correct) and, for each
condition, whether the swap flips the preference. a_hat = bridge J-lens dir in
all conditions; only the injected target direction / layer band varies.

Conditions:
  jlens  full L18-28   @ s1, s2, s4      (strength sweep)
  jlens  early L5-12   @ s2
  jlens  hold  L18-23  @ s2
  jlens  broadcast L24-28 @ s2
  jlens  control L5-15 @ s2
  unembed full L18-28  @ s2  (raw output-basis dir)
  concept full L18-28  @ s2  (mean-diff activation dir)
  random  full L18-28  @ s2  (matched-norm null)
Writes out/causal_fixed_results.json.
"""
import json
from pathlib import Path
import torch
import transformers
import jlens
from jlens.hooks import ActivationRecorder

MODEL = "unsloth/gemma-4-E2B-it"
TEMPLATES = [" An article about {w}", " I keep thinking about {w}",
             " The lecture was about {w}", " A story about {w}",
             " Here is some information about {w}"]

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
    for v in (" "+w, w):
        e = tok.encode(v, add_special_tokens=False)
        if len(e) == 1: return e[0]
    return None
def wl(logits, w):
    best=None
    for v in (" "+w, w):
        e=tok.encode(v,add_special_tokens=False)
        if len(e)==1:
            x=logits[e[0]].item(); best=x if best is None or x>best else best
    return best
def jlens_dir(t,l):
    v=lens.jacobians[l].T@(w_u[t]*ns); return v/v.norm()
def unembed_dir(t):
    v=w_u[t]*ns; return v/v.norm()

items = json.load(open("data/experiments/probe-swap.json"))["items"]

# --- concept vectors over band L18-28 (mean activation at concept token minus grand mean)
BANDF = list(range(18,29))
words = sorted({it["swap_to"] for it in items})
raw = {w:{l:torch.zeros(d) for l in BANDF} for w in words}
with torch.no_grad():
    for w in words:
        for t in TEMPLATES:
            ids = model.encode(t.format(w=w), max_length=32)
            with ActivationRecorder(model.layers, at=BANDF) as r:
                model.forward(ids)
            for l in BANDF:
                raw[w][l] += r.activations[l][0,-1].float().cpu()
        for l in BANDF: raw[w][l] /= len(TEMPLATES)
grand = {l: torch.stack([raw[w][l] for w in words]).mean(0) for l in BANDF}
def concept_dir(w,l):
    v = raw[w][l]-grand[l]; return v/v.norm()

g = torch.Generator().manual_seed(0)
_randcache = {}
def random_dir(l, item_idx):
    key=(l,item_idx)
    if key not in _randcache:
        v=torch.randn(d, generator=g); _randcache[key]=v/v.norm()
    return _randcache[key]

def forward_logits(prompt, swaps):
    ids = model.encode(prompt, max_length=256)
    hs=[]
    try:
        if swaps:
            def mk(a,b,s):
                def hook(m,i,o):
                    h=o if torch.is_tensor(o) else o[0]
                    c=(h.float()@a.to(h.device)).unsqueeze(-1)
                    h=h+(c*(s*b-a).to(h.device)).to(h.dtype)
                    return h if torch.is_tensor(o) else (h,*o[1:])
                return hook
            for l,(a,b,s) in swaps.items():
                hs.append(model.layers[l].register_forward_hook(mk(a,b,s)))
        with torch.no_grad():
            return hf(ids).logits[0,-1].float().cpu()
    finally:
        for h in hs: h.remove()

def build(kind, ta, tb, w_target, idx, layers, s):
    sw={}
    for l in layers:
        a=jlens_dir(ta,l)
        if kind=="jlens": b=jlens_dir(tb,l)
        elif kind=="unembed": b=unembed_dir(tb)
        elif kind=="concept": b=concept_dir(w_target,l)
        elif kind=="random": b=random_dir(l,idx)
        sw[l]=(a,b,s)
    return sw

CONDS = [
    ("jlens_full_s1","jlens",range(18,29),1.0),
    ("jlens_full_s2","jlens",range(18,29),2.0),
    ("jlens_full_s4","jlens",range(18,29),4.0),
    ("jlens_early_s2","jlens",range(5,13),2.0),
    ("jlens_hold_s2","jlens",range(18,24),2.0),
    ("jlens_broadcast_s2","jlens",range(24,29),2.0),
    ("jlens_control_s2","jlens",range(5,16),2.0),
    ("unembed_full_s2","unembed",range(18,29),2.0),
    ("concept_full_s2","concept",range(18,29),2.0),
    ("random_full_s2","random",range(18,29),2.0),
]

rows=[]
for idx,it in enumerate(items):
    ta,tb=stid(it["intermediate"]),stid(it["swap_to"])
    rec={"name":it["name"],"category":it.get("category")}
    if ta is None or tb is None:
        rec["skipped"]=True; rows.append(rec); continue
    base=forward_logits(it["prompt"].rstrip(),None)
    la,lb=wl(base,it["answer"]),wl(base,it["swap_answer"])
    rec["baseline_prefers_answer"]= la is not None and lb is not None and la>lb
    for cname,kind,layers,s in CONDS:
        sw=build(kind,ta,tb,it["swap_to"],idx,list(layers),s)
        lg=forward_logits(it["prompt"].rstrip(),sw)
        sa,sb=wl(lg,it["answer"]),wl(lg,it["swap_answer"])
        rec[cname]= sa is not None and sb is not None and sb>sa
    rows.append(rec)
    if (idx+1)%15==0: print(f"progress {idx+1}/{len(items)}",flush=True)

done=[r for r in rows if not r.get("skipped")]
bp=[r for r in done if r["baseline_prefers_answer"]]
print(f"\n=== CAUSAL (CORRECTED readout) n_scored={len(done)} baseline-prefers={len(bp)} ===",flush=True)
for cname,_,_,_ in CONDS:
    f=sum(r[cname] for r in bp)
    print(f"  {cname:<20} {f}/{len(bp)} ({f/len(bp):.1%})",flush=True)
Path("out/causal_fixed_results.json").write_text(json.dumps(rows,indent=1))
print("RESULTS SAVED",flush=True)
