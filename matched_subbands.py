"""S6: matched-position test of content-type sub-bands (Entry 22 caveat). Measure the
multihop BRIDGE's per-layer readability (rank<=10 rate) the SAME way eq_layers measured
held EMOTION, and overlay. If bridge peaks in the HOLD band (L17-23) while emotion peaks
in BROADCAST (L24-33) under matched methodology, the content-type sub-band split is real,
not a position artifact. Writes out/matched_subbands_results.json.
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
    def tid(w):
        for v in (" "+w,w):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: return e[0]
        return None
    mh=json.load(open("data/evaluations/lens-eval-multihop.json"))["items"]
    hit=dict.fromkeys(layers,0); n=0
    for it in mh:
        t=tid(it["intermediates"][0])
        if t is None: continue
        n+=1
        ll,_,_=lens.apply(model,it["prompt"],layers=layers,positions=[-1])
        for l in layers:
            lg=ll[l][0].float()
            if int((lg>lg[t]).sum())+1<=10: hit[l]+=1
    rows=[{"layer":l,"depth":round(l/(len(layers)-1),2),"bridge_readable_rate":round(hit[l]/n,2)} for l in layers]
    for r in rows:
        if r["layer"]%2==0 or r["layer"]==rows[-1]["layer"]:
            bar="#"*int(r["bridge_readable_rate"]*40)
            print(f"  L{r['layer']:>2}({r['depth']}) {r['bridge_readable_rate']:.2f} {bar}",flush=True)
    peak=max(rows,key=lambda r:r["bridge_readable_rate"])
    hold=[r for r in rows if 0.5<=r['depth']<=0.72]; broad=[r for r in rows if r['depth']>0.72]
    hm=sum(r['bridge_readable_rate'] for r in hold)/len(hold); bm=sum(r['bridge_readable_rate'] for r in broad)/len(broad)
    print(f"\n  bridge readability peak L{peak['layer']}({peak['depth']}); hold-band mean {hm:.2f} vs broadcast-band mean {bm:.2f}",flush=True)
    print("  (eq_layers emotion: peaked broadcast L24-33; if bridge peaks HOLD L17-23 -> sub-bands real under matched method)",flush=True)
    Path("out/matched_subbands_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
