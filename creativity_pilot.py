"""Creativity pilot: does injecting a REMOTE CONCEPT into the workspace during
generation increase divergent-association novelty beyond what temperature (surface
diversity) or random-noise injection give, at maintained coherence? DAT task: "list 10
maximally-different words." Score: divergence = mean pairwise (1-cos) of the words'
embeddings; coherence = # valid distinct words. Injection fires at EACH decode step
(band L18-28) at low strength. Conditions: baseline, temperature, random-dir inject,
remote-concept inject (J-lens dir of a random real word). Writes out/creativity_pilot_results.json.
"""
import json, re
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29)); torch.manual_seed(0)
CONCEPTS=["volcano","clarinet","jellyfish","cathedral","avalanche","typewriter","monsoon","lantern"]
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    emb=model._embed_tokens.weight.detach().float()
    w_u=hf.lm_head.weight.detach().float().cpu(); nsw=1.0+model._final_norm.weight.detach().float().cpu()
    def tid(w):
        for v in (" "+w,w):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: return e[0]
        return None
    def concept_dir(word,l):
        v=lens.jacobians[l].T@(w_u[tid(word)]*nsw); return (v/v.norm())
    def rand_dir(l):
        v=torch.randn(model.d_model); return v/v.norm()
    PROMPT='List 10 single words that are as different and unrelated to each other as possible. Number them 1-10, one per line.'
    def gen(inject=None,strength=0.0,temp=0.0):
        msgs=[{"role":"user","content":PROMPT}]
        ids=tok(tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True),return_tensors="pt").input_ids.to("mps")
        hs=[]
        try:
            if inject is not None:
                for l in BAND:
                    dirv=(concept_dir(inject,l) if inject!="__rand__" else rand_dir(l)).to("mps")
                    def mk(dv):
                        def h(m,i,o):
                            x=o if torch.is_tensor(o) else o[0]
                            x=x+ (strength*dv).to(x.dtype)
                            return x if torch.is_tensor(o) else (x,*o[1:])
                        return h
                    hs.append(model.layers[l].register_forward_hook(mk(dirv)))
            with torch.no_grad():
                out=hf.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=60,
                    do_sample=(temp>0),temperature=(temp if temp>0 else None),top_p=(0.95 if temp>0 else None),pad_token_id=tok.eos_token_id)
            return tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True)
        finally:
            for h in hs: h.remove()
    def words_of(text):
        ws=re.findall(r'\d+[\.\)]\s*([A-Za-z][A-Za-z\-]+)',text)
        if not ws: ws=re.findall(r'\b([A-Za-z][A-Za-z\-]{2,})\b',text)
        seen=[]; 
        for w in ws:
            wl=w.lower()
            if wl not in seen and wl not in ('the','and','one','word','words','list','per','line'): seen.append(wl)
        return seen[:10]
    def divergence(words):
        vs=[]
        for w in words:
            t=tid(w) or (tok.encode(" "+w,add_special_tokens=False) or [None])[0]
            if t is not None: vs.append(emb[t])
        if len(vs)<2: return 0.0,len(vs)
        V=torch.stack(vs); V=V/V.norm(dim=1,keepdim=True); S=V@V.T
        n=len(vs); off=(S.sum()-n)/(n*(n-1))
        return float(1-off), len(vs)
    conds=[("baseline",None,0,0.0),("temp1.2",None,0,1.2),
           ("rand_inject_s0.5","__rand__",0.5,0.0),
           ("concept_inject_s0.5",CONCEPTS[0],0.5,0.0),
           ("concept_inject_s1.0",CONCEPTS[0],1.0,0.0),
           ("concept_inject_s2.0",CONCEPTS[0],2.0,0.0)]
    rows=[]
    for name,inj,s,tmp in conds:
        # average over a few concept injections for the concept conditions
        injs=CONCEPTS[:4] if (inj and inj!="__rand__") else [inj]
        divs=[]; cohs=[]; samples=[]
        for ij in injs:
            txt=gen(ij,s,tmp); ws=words_of(txt); dv,nc=divergence(ws)
            divs.append(dv); cohs.append(nc); samples.append((ij,ws[:6]))
        md=sum(divs)/len(divs); mc=sum(cohs)/len(cohs)
        rows.append({"cond":name,"divergence":round(md,3),"coherence_nwords":round(mc,1),"sample":samples[0]})
        print(f"  {name:<20} divergence={md:.3f}  coherence(#words)={mc:.1f}  eg={samples[0][1]}",flush=True)
    print("\n  creative sweet spot = HIGH divergence AND HIGH coherence (~10 words)",flush=True)
    Path("out/creativity_pilot_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
