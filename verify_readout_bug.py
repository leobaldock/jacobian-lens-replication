"""Re-run probe_swap2's key conditions with CORRECT single-norm logits
(hf().logits with swap hooks on shared model.layers) vs the old double-norm
path, to size the blast radius of the readout bug on the causal numbers.
"""
import json
import torch
import transformers
import jlens

MODEL = "unsloth/gemma-4-E2B-it"
BAND = range(18, 29)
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

def sd(t, l):
    v = lens.jacobians[l].T @ (w_u[t] * ns); return v / v.norm()
def stid(w):
    for v in (" "+w, w):
        e = tok.encode(v, add_special_tokens=False)
        if len(e)==1: return e[0]
    return None
def wl(logits, w):
    best=None
    for v in (" "+w, w):
        e=tok.encode(v,add_special_tokens=False)
        if len(e)==1:
            x=logits[e[0]].item(); best=x if best is None or x>best else best
    return best

def swap_hooks(swaps, strength):
    hs=[]
    def mk(a,b):
        def hook(m,i,o):
            h=o if torch.is_tensor(o) else o[0]
            c=(h.float()@a.to(h.device)).unsqueeze(-1)
            h=h+(c*(strength*b-a).to(h.device)).to(h.dtype)
            return h if torch.is_tensor(o) else (h,*o[1:])
        return hook
    for l,(a,b) in swaps.items():
        hs.append(model.layers[l].register_forward_hook(mk(a,b)))
    return hs

def logits_OLD(prompt, swaps, s):  # double-norm path (buggy)
    ids=model.encode(prompt,max_length=256); hs=swap_hooks(swaps,s) if swaps else []
    try:
        with torch.no_grad():
            hid=model.forward(ids); hid=hid if torch.is_tensor(hid) else hid[0]
            return model.unembed(hid[:,-1])[0].float().cpu()
    finally:
        for h in hs: h.remove()

def logits_NEW(prompt, swaps, s):  # correct single-norm via hf logits
    ids=model.encode(prompt,max_length=256); hs=swap_hooks(swaps,s) if swaps else []
    try:
        with torch.no_grad():
            return hf(ids).logits[0,-1].float().cpu()
    finally:
        for h in hs: h.remove()

items=json.load(open("data/experiments/probe-swap.json"))["items"]
for path,fn in [("OLD double-norm",logits_OLD),("NEW single-norm",logits_NEW)]:
    base_pref=0; flips=0; n=0
    for it in items:
        ta,tb=stid(it["intermediate"]),stid(it["swap_to"])
        if ta is None or tb is None: continue
        base=fn(it["prompt"].rstrip(),None,1.0)
        la,lb=wl(base,it["answer"]),wl(base,it["swap_answer"])
        if la is None or lb is None or la<=lb: continue
        base_pref+=1
        sw={l:(sd(ta,l),sd(tb,l)) for l in BAND}
        lg=fn(it["prompt"].rstrip(),sw,2.0)
        sa,sb=wl(lg,it["answer"]),wl(lg,it["swap_answer"])
        if sa is not None and sb is not None and sb>sa: flips+=1
        n+=1
    print(f"{path}: baseline-prefers={base_pref}  workspace@s2 flips={flips}/{n} ({flips/n:.1%})", flush=True)
