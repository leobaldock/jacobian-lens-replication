"""Intervention locality: is workspace steering surgical or blunt? Re-run the
J-lens swap (band L18-28, s=2) but restrict the hook to fire ONLY at the final
token position, vs all positions. If last-pos-only still flips well, the effect
is local/surgical; if it collapses, the 84% relied on blanketing the context.
Writes out/locality_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29))
tok=transformers.AutoTokenizer.from_pretrained(MODEL)
hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
for owner in (hf,getattr(hf,'model',None)):
    for nm in ("vision_tower","audio_tower","multi_modal_projector"):
        if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
w_u=hf.lm_head.weight.detach().float().cpu(); ns=1.0+model._final_norm.weight.detach().float().cpu()
def sd(t,l): v=lens.jacobians[l].T@(w_u[t]*ns); return v/v.norm()
def stid(w):
    for v in (" "+w,w):
        e=tok.encode(v,add_special_tokens=False)
        if len(e)==1: return e[0]
    return None
def wl(lg,w):
    best=None
    for v in (" "+w,w):
        e=tok.encode(v,add_special_tokens=False)
        if len(e)==1: x=lg[e[0]].item(); best=x if best is None or x>best else best
    return best
def fwd(prompt,swaps,last_only):
    ids=model.encode(prompt,max_length=256); hs=[]
    try:
        if swaps:
            def mk(a,b):
                def h(m,i,o):
                    x=o if torch.is_tensor(o) else o[0]
                    if last_only:
                        c=(x[:, -1].float()@a.to(x.device)); d=(c.unsqueeze(-1)*(2.0*b-a).to(x.device))
                        x=x.clone(); x[:, -1]=x[:, -1]+d.to(x.dtype)
                    else:
                        c=(x.float()@a.to(x.device)).unsqueeze(-1); x=x+(c*(2.0*b-a).to(x.device)).to(x.dtype)
                    return x if torch.is_tensor(o) else (x,*o[1:])
                return h
            for l,(a,b) in swaps.items(): hs.append(model.layers[l].register_forward_hook(mk(a,b)))
        with torch.no_grad(): return hf(ids).logits[0,-1].float().cpu()
    finally:
        for h in hs: h.remove()
items=json.load(open("data/experiments/probe-swap.json"))["items"]
res={"all_pos":0,"last_only":0,"bp":0}
for it in items:
    ta,tb=stid(it["intermediate"]),stid(it["swap_to"])
    if ta is None or tb is None: continue
    base=fwd(it["prompt"].rstrip(),None,False)
    la,lb=wl(base,it["answer"]),wl(base,it["swap_answer"])
    if la is None or lb is None or la<=lb: continue
    res["bp"]+=1
    sw={l:(sd(ta,l),sd(tb,l)) for l in BAND}
    for mode in (False,True):
        lg=fwd(it["prompt"].rstrip(),sw,mode)
        sa,sb=wl(lg,it["answer"]),wl(lg,it["swap_answer"])
        if sb is not None and sa is not None and sb>sa: res["last_only" if mode else "all_pos"]+=1
n=res["bp"]
print(f"\n=== INTERVENTION LOCALITY (n={n}) ===",flush=True)
print(f"  all positions: {res['all_pos']}/{n} ({res['all_pos']/n:.0%})",flush=True)
print(f"  last position only: {res['last_only']}/{n} ({res['last_only']/n:.0%})",flush=True)
print("  surgical if last-only ~ all-pos; blunt if last-only << all-pos",flush=True)
Path("out/locality_results.json").write_text(json.dumps(res,indent=1))
print("RESULTS SAVED",flush=True)
