"""B1: cross-family replication on Qwen3.5-4B (base) with the public pre-fitted
lens. Tests whether the read/hold/broadcast geometry AND the corrected causal
story generalize beyond Gemma.

Stages:
  0. sanity: lens.apply readout on a factual prompt (validates model+lens+norm).
  1. geometry: per-layer cos(jlens_dir, unembed_dir), effrank(J), ||J|| — the
     three-regime signature. Depth reported as fraction for cross-model compare.
  2. causal: probe-swap J-lens swap (Qwen single-token filtered) across the
     late/aligned band identified from geometry, vs random null.
Writes out/b1_qwen_geometry.json and out/b1_qwen_causal.json.
"""
import json, glob
from pathlib import Path
import torch, transformers, jlens

MODEL = "Qwen/Qwen3.5-4B"
LENS = glob.glob(str(Path.home())+"/.cache/huggingface/hub/models--neuronpedia--jacobian-lens/snapshots/*/qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens.pt")

def main():
    lp = LENS[0]
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained(lp)
    nL, d = model.n_layers, model.d_model
    print(f"Qwen3.5-4B: n_layers={nL} d_model={d}; lens layers={len(lens.jacobians)}", flush=True)

    # Qwen RMSNorm has no +1 offset (Gemma does). norm_scale = weight directly.
    norm_scale = model._final_norm.weight.detach().float().cpu()
    # lm_head: Qwen may untie; use lm_head weight if present else embed
    W_U = model._lm_head.weight.detach().float().cpu()

    # ---- stage 0 sanity
    for prompt in ["The capital of France is", "Fact: The currency of Japan is the"]:
        ll, ml, _ = lens.apply(model, prompt, positions=[-1])
        mid = sorted(ll)[len(ll)*3//4]
        print(f"  sanity [{prompt!r}] model top3={[tok.decode([t]) for t in ml[0].topk(3).indices]} "
              f"| lens@L{mid} top3={[tok.decode([t]) for t in ll[mid][0].topk(3).indices]}", flush=True)

    # ---- stage 1 geometry
    import re
    words = "France Paris Japan water river gold music ocean money seven Italy Germany Spain".split()
    tids = sorted({e[0] for w in words for v in (" "+w, w)
                   for e in [tok.encode(v, add_special_tokens=False)] if len(e)==1})
    U = W_U[tids]*norm_scale; Un = U/U.norm(dim=1,keepdim=True)
    def effrank(s): p=s/s.sum(); return float(1/(p*p).sum())
    geo=[]
    for l in sorted(lens.jacobians):
        J=lens.jacobians[l].float()
        S=(J.T@U.T).T; Sn=S/S.norm(dim=1,keepdim=True)
        cos=float((Sn*Un).sum(1).mean())
        sv=torch.linalg.svdvals(J)
        geo.append({"layer":l,"depth_frac":round(l/(nL-1),2),"cos":round(cos,3),
                    "J_fro":round(float(J.norm()),1),"eff_rank":round(effrank(sv),1)})
    for g in geo:
        if g["layer"]%4==0 or g["layer"]==geo[-1]["layer"]:
            print(f"  L{g['layer']:>2}({g['depth_frac']}) cos={g['cos']:+.3f} ||J||={g['J_fro']:>6.1f} effrank={g['eff_rank']:>6.1f}",flush=True)
    Path("out/b1_qwen_geometry.json").write_text(json.dumps(geo,indent=1))

    # identify late/aligned band = contiguous top layers where cos rises (>0.15)
    aligned=[g["layer"] for g in geo if g["cos"]>0.15]
    band = aligned if aligned else [l for l in sorted(lens.jacobians) if g["depth_frac"]>0.6]
    band = [l for l in band if l < nL-1][-8:] or list(range(nL*3//4, nL-1))
    print(f"  aligned/broadcast band -> L{min(band)}-{max(band)}", flush=True)

    # ---- stage 2 causal probe-swap on that band
    items=json.load(open("data/experiments/probe-swap.json"))["items"]
    def stid(w):
        for v in (" "+w,w):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: return e[0]
        return None
    def wl(lg,w):
        best=None
        for v in (" "+w,w):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1:
                x=lg[e[0]].item(); best=x if best is None or x>best else best
        return best
    def sd(t,l): v=lens.jacobians[l].T@(W_U[t]*norm_scale); return v/v.norm()
    torch.manual_seed(0); rc={}
    def rd(l,i):
        if (l,i) not in rc: rc[(l,i)]=torch.randn(d); rc[(l,i)]/=rc[(l,i)].norm()
        return rc[(l,i)]
    def fwd(prompt,swaps):
        ids=model.encode(prompt,max_length=256); hs=[]
        try:
            if swaps:
                def mk(a,b):
                    def h(m,i,o):
                        x=o if torch.is_tensor(o) else o[0]
                        c=(x.float()@a.to(x.device)).unsqueeze(-1)
                        x=x+(c*(2.0*b-a).to(x.device)).to(x.dtype)
                        return x if torch.is_tensor(o) else (x,*o[1:])
                    return h
                for l,(a,b) in swaps.items(): hs.append(model.layers[l].register_forward_hook(mk(a,b)))
            with torch.no_grad(): return hf(ids).logits[0,-1].float().cpu()
        finally:
            for h in hs: h.remove()
    jl=un=bp=n=0
    for idx,it in enumerate(items):
        ta,tb=stid(it["intermediate"]),stid(it["swap_to"])
        if ta is None or tb is None: continue
        base=fwd(it["prompt"].rstrip(),None)
        la,lb=wl(base,it["answer"]),wl(base,it["swap_answer"])
        if la is None or lb is None or la<=lb: continue
        bp+=1
        sw={l:(sd(ta,l),sd(tb,l)) for l in band}
        lg=fwd(it["prompt"].rstrip(),sw)
        sa,sb=wl(lg,it["answer"]),wl(lg,it["swap_answer"])
        if sb is not None and sa is not None and sb>sa: jl+=1
        swr={l:(sd(ta,l),rd(l,idx)) for l in band}
        lgr=fwd(it["prompt"].rstrip(),swr)
        sar,sbr=wl(lgr,it["answer"]),wl(lgr,it["swap_answer"])
        if sbr is not None and sar is not None and sbr>sar: un+=1
        n+=1
        if (idx+1)%20==0: print(f"  causal {idx+1}/{len(items)}",flush=True)
    print(f"\n=== QWEN3.5-4B CAUSAL (band L{min(band)}-{max(band)}, n={n}, baseline-prefers={bp})",flush=True)
    print(f"  jlens swap flip: {jl}/{bp} ({jl/bp:.0%})   random null: {un}/{bp} ({un/bp:.0%})",flush=True)
    Path("out/b1_qwen_causal.json").write_text(json.dumps({"band":[min(band),max(band)],"n":bp,"jlens":jl,"random":un},indent=1))
    print("RESULTS SAVED",flush=True)

if __name__=="__main__": main()
