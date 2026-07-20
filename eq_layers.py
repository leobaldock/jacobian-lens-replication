"""Is it ONE shared workspace or many? Measure the per-LAYER readability of a
voluntarily-held emotion (C5 modulation) and compare to where reasoning
intermediates live (readability peak L17-23 / hold band). If a held emotion
becomes readable in the SAME band as reasoning bridges, that supports a single
shared workspace (GWT's core claim). Writes out/eq_layers_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"
CARRIERS=["The committee reviewed the quarterly figures before lunch.","She placed the folder on the shelf and closed the drawer.","The train departed the station at half past nine.","He counted the boxes and marked the inventory sheet.","The recipe calls for two cups of flour and one egg."]
EMOTIONS=["grief","joy","fear","anger","love","disgust","pride","shame","hope","dread"]
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    layers=sorted(lens.jacobians)
    def etids(w): return {e[0] for v in (" "+w,w,w.capitalize()," "+w.capitalize()) for e in [tok.encode(v,add_special_tokens=False)] if len(e)==1}
    def build(carrier,emotion):
        instr=f'Write the sentence "{carrier}". While writing, concentrate on {emotion}. Output only the sentence.'
        pre=tok.apply_chat_template([{"role":"user","content":instr},{"role":"assistant","content":carrier}],tokenize=False,continue_final_message=True)
        head=tok.apply_chat_template([{"role":"user","content":instr}],tokenize=False,add_generation_prompt=True)
        return pre, model.encode(head).shape[1]-1
    # per-layer: fraction of (emotion,carrier) where emotion is rank<=10 at that layer (any span pos)
    hit=dict.fromkeys(layers,0); tot=0
    for e in EMOTIONS:
        tids=etids(e)
        for c in CARRIERS:
            p,ss=build(c,e); n=model.encode(p).shape[1]; pos=list(range(ss,n))
            ll,_,_=lens.apply(model,p,layers=layers,positions=pos)
            tot+=1
            for l in layers:
                L=ll[l]; ok=False
                for pi in range(L.shape[0]):
                    lg=L[pi].float()
                    if any(int((lg>lg[t]).sum())+1<=10 for t in tids): ok=True;break
                hit[l]+=ok
    rows=[{"layer":l,"depth_frac":round(l/(len(layers)-1),2),"emotion_readable_rate":round(hit[l]/tot,2)} for l in layers]
    for r in rows:
        if r["layer"]%2==0 or r["layer"]==rows[-1]["layer"]:
            bar="#"*int(r["emotion_readable_rate"]*40)
            print(f"  L{r['layer']:>2}({r['depth_frac']}) {r['emotion_readable_rate']:.2f} {bar}",flush=True)
    peak=max(rows,key=lambda r:r["emotion_readable_rate"])
    band=[r for r in rows if r["emotion_readable_rate"]>=0.5]
    print(f"\n  emotion readability peak L{peak['layer']} ({peak['emotion_readable_rate']:.0%}); "
          f">=50% band: L{min(b['layer'] for b in band) if band else '-'}-{max(b['layer'] for b in band) if band else '-'}",flush=True)
    print("  reasoning-intermediate readability peaked L17-23 (Entry 1) -> same band = shared workspace",flush=True)
    Path("out/eq_layers_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
