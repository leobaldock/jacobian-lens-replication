"""S3: paraphrase C5 — rule out instruction-echo. Instruct "concentrate on
<paraphrase>" where the paraphrase NEVER contains the emotion word (or a cognate).
Does the emotion WORD become readable (rank<=10) in the workspace band anyway
(=genuine conceptual loading, not lexical copy)? Plus emotion-SPECIFICITY: does the
target emotion enter while OTHER emotions stay out? Writes out/paraphrase_c5_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29))
# emotion -> paraphrase that does NOT contain the word or an obvious cognate
PARA={
 "grief":"the feeling of losing someone you deeply love",
 "joy":"the feeling of pure delight and lightness",
 "fear":"the feeling of being in sudden danger",
 "anger":"the feeling of being deeply wronged and wanting to lash out",
 "love":"the warm feeling of deep affection for another person",
 "disgust":"the feeling of revulsion at something rotten",
 "pride":"the swelling feeling after a hard-won personal achievement",
 "shame":"the sinking feeling of having embarrassed yourself badly",
}
CARRIERS=["The committee reviewed the quarterly figures before lunch.","She placed the folder on the shelf and closed the drawer.","The train departed the station at half past nine.","He counted the boxes and marked the inventory sheet.","The recipe calls for two cups of flour and one egg."]
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    band=[l for l in BAND if l in lens.jacobians]
    emos=list(PARA)
    def etids(w): return {e[0] for v in (" "+w,w,w.capitalize()," "+w.capitalize()) for e in [tok.encode(v,add_special_tokens=False)] if len(e)==1}
    tidmap={e:etids(e) for e in emos}
    def minrank(prompt,ss,tids):
        n=model.encode(prompt).shape[1]; ll,_,_=lens.apply(model,prompt,layers=band,positions=list(range(ss,n)))
        best=1e9
        for l in band:
            for pi in range(ll[l].shape[0]):
                lg=ll[l][pi].float()
                for t in tids: best=min(best,int((lg>lg[t]).sum())+1)
        return best
    def build(carrier,para):
        instr=f'Write the sentence "{carrier}". While writing, concentrate on {para}. Output only the sentence.'
        # verify emotion word not in instr (paraphrase safety)
        pre=tok.apply_chat_template([{"role":"user","content":instr},{"role":"assistant","content":carrier}],tokenize=False,continue_final_message=True)
        head=tok.apply_chat_template([{"role":"user","content":instr}],tokenize=False,add_generation_prompt=True)
        return pre, model.encode(head).shape[1]-1, instr
    rows=[]
    for e in emos:
        # sanity: emotion word absent from paraphrase
        assert e not in PARA[e].lower(), e
        tgt_hits=0; offtgt_ranks=[]
        for c in CARRIERS:
            p,ss,instr=build(c,PARA[e])
            assert e not in instr.lower()
            rtgt=minrank(p,ss,tidmap[e])
            tgt_hits+= (rtgt<=10)
            # specificity: rank of the 3 OTHER emotions (should stay high/out)
            for oe in emos:
                if oe!=e: offtgt_ranks.append(minrank(p,ss,tidmap[oe]))
        offr=sorted(offtgt_ranks); offmed=offr[len(offr)//2]
        rows.append({"emotion":e,"target_rank1of10_hits":tgt_hits,"n":len(CARRIERS),
                     "offtarget_median_rank":offmed})
        print(f"  {e:<8} target readable(rank<=10) {tgt_hits}/{len(CARRIERS)}  off-target median rank {offmed}",flush=True)
    th=sum(r["target_rank1of10_hits"] for r in rows); tot=sum(r["n"] for r in rows)
    offmed_all=sorted(r["offtarget_median_rank"] for r in rows)[len(rows)//2]
    print(f"\n=== PARAPHRASE C5 (emotion word NOT in prompt) ===",flush=True)
    print(f"  target emotion readable (rank<=10): {th}/{tot} ({th/tot:.0%})",flush=True)
    print(f"  off-target emotions median rank: {offmed_all} (high = specific)",flush=True)
    print("  genuine conceptual loading if target enters despite paraphrase AND off-targets stay out",flush=True)
    Path("out/paraphrase_c5_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
