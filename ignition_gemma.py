"""Ignition signature: blend a slot token's embedding α·emb(A)+(1-α)·emb(B), sweep
α, and measure how sharply the J-lens readout flips from B to A per layer. Sharp
transition near α=0.5 = 'ignition'. Prediction: workspace/broadcast-band layers
show sharper ignition than early layers (concept resolves decisively there).
Writes out/ignition_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
from jlens.hooks import ActivationRecorder
MODEL="unsloth/gemma-4-E2B-it"
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    layers=sorted(lens.jacobians)
    emb=model._embed_tokens.weight.detach()
    W_U=hf.lm_head.weight.detach().float().cpu(); nsw=1.0+model._final_norm.weight.detach().float().cpu()
    d=json.load(open("data/experiments/ignition.json"))
    countries=d["countries_12"]; templates=d["ctx_templates"][:8]
    def stid(w):
        for v in (" "+w,w):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: return e[0]
        return None
    pairs=[]
    for i in range(0,len(countries)-1,2):
        a,b=stid(countries[i]),stid(countries[i+1])
        if a and b: pairs.append((countries[i],countries[i+1],a,b))
    ALPHAS=[0.0,0.3,0.45,0.55,0.7,1.0]
    def rank(logits,tid): return int((logits>logits[tid]).sum())+1
    # accumulate A-share per (layer, alpha)
    share={l:{al:[] for al in ALPHAS} for l in layers}
    for tmpl in templates:
        text=tmpl.replace("{W}","PLACEHOLDER")
        pre,post=tmpl.split("{W}")
        wpos=model.encode(pre).shape[1]-1  # position of the slot token (approx: last token of prefix+1)
        for (an,bn,at,bt) in pairs:
            for al in ALPHAS:
                blend=(al*emb[at]+(1-al)*emb[bt]).to(emb.dtype)
                def hook(m,i,o,bl=blend,wp=wpos):
                    o=o.clone(); 
                    if wp<o.shape[1]: o[0,wp]=bl
                    return o
                h=model._embed_tokens.register_forward_hook(hook)
                try:
                    ids=model.encode(pre+" "+an+post if False else tmpl.replace("{W}",an))  # length ref
                    ids=model.encode(tmpl.replace("{W}",an))
                    with torch.no_grad(), ActivationRecorder(model.layers,at=layers) as r:
                        model.forward(ids)
                    for l in layers:
                        hL=r.activations[l][0,min(wpos,r.activations[l].shape[1]-1)].float().cpu()
                        lg=W_U@ (nsw* (lens.jacobians[l].float()@hL))
                        ra,rb=rank(lg,at),rank(lg,bt)
                        share[l][al].append((1/ra)/((1/ra)+(1/rb)))
                finally: h.remove()
    rows=[]
    for l in layers:
        means={al:sum(share[l][al])/len(share[l][al]) for al in ALPHAS}
        sharp=means[0.55]-means[0.45]  # jump across the 0.5 crossover
        rows.append({"layer":l,"depth":round(l/(len(layers)-1),2),
                     "share_a0":round(means[0.0],2),"share_a1":round(means[1.0],2),
                     "crossover_sharpness":round(sharp,3)})
    for r in rows:
        if r["layer"]%3==0 or r["layer"]==rows[-1]["layer"]:
            print(f"  L{r['layer']:>2}({r['depth']}) share@a=0:{r['share_a0']:.2f} @a=1:{r['share_a1']:.2f} "
                  f"crossover-sharpness:{r['crossover_sharpness']:+.2f}",flush=True)
    early=[r['crossover_sharpness'] for r in rows if r['depth']<0.35]
    band=[r['crossover_sharpness'] for r in rows if 0.5<=r['depth']<=0.85]
    print(f"\n  mean crossover-sharpness: early={sum(early)/len(early):.2f}  workspace-band={sum(band)/len(band):.2f}",flush=True)
    print("  ignition if band sharpness >> early",flush=True)
    Path("out/ignition_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
