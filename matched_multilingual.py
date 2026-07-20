"""Decisive test for the readability/causality dissociation: measure MULTILINGUAL
concept readability with the SAME per-layer rank<=10 rate metric used for multihop
bridges (matched_subbands). If multilingual peaks at HOLD (L17-23) while bridges peak
at BROADCAST (L24-33) under identical methodology, a concept-type dissociation
survives; if multilingual ALSO peaks broadcast, 'readability at hold' is a metric
artifact and the dissociation is fully retracted. Writes out/matched_multilingual_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    layers=sorted(lens.jacobians)
    def ctids(w):
        s=set()
        for v in (w,w.capitalize()," "+w," "+w.capitalize()):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: s.add(e[0])
        return s
    items=json.load(open("data/evaluations/lens-eval-multilingual.json"))["items"]
    hit=dict.fromkeys(layers,0); n=0
    for it in items[:120]:
        cand=set()
        for w in it["intermediates"]: cand|=ctids(w)
        if not cand: continue
        n+=1
        pos=len(model.encode(it["prompt"])[0])-1
        ll,_,_=lens.apply(model,it["prompt"],layers=layers,positions=[pos])
        for l in layers:
            lg=ll[l][0].float()
            if any(int((lg>lg[t]).sum())+1<=10 for t in cand): hit[l]+=1
    rows=[{"layer":l,"depth":round(l/(len(layers)-1),2),"rate":round(hit[l]/n,2)} for l in layers]
    for r in rows:
        if r["layer"]%2==0:
            print(f"  L{r['layer']:>2}({r['depth']}) {r['rate']:.2f} {'#'*int(r['rate']*40)}",flush=True)
    hold=[r for r in rows if 0.5<=r['depth']<=0.72]; broad=[r for r in rows if r['depth']>0.72]
    hm=sum(r['rate'] for r in hold)/len(hold); bm=sum(r['rate'] for r in broad)/len(broad)
    peak=max(rows,key=lambda r:r['rate'])
    print(f"\n  MULTILINGUAL (n={n}) peak L{peak['layer']}({peak['depth']}); hold-mean {hm:.2f} vs broadcast-mean {bm:.2f}",flush=True)
    print(f"  bridges (matched_subbands): hold 0.15 vs broadcast 0.43 (peak broadcast)",flush=True)
    print(f"  DISSOCIATION SURVIVES if multilingual hold>=broadcast (peaks hold); else RETRACTED",flush=True)
    Path("out/matched_multilingual_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
