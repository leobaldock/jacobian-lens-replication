"""C5: does an EMOTION enter the workspace on demand (directed modulation)?

Model copies a neutral carrier sentence. Condition MODULATE additionally says
"while writing, concentrate on <emotion>"; condition CONTROL just copies. If the
emotion concept is J-lens readable in the band during the assistant turn under
MODULATE but not CONTROL, emotion is pulled into the workspace on demand (the EQ
analogue of the paper's directed modulation). Uses a task E2B can actually do
(instruction-following copy), unlike the linecount selectivity test.
Writes out/c5_eq_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens

MODEL="unsloth/gemma-4-E2B-it"
BAND=list(range(18,29))
CARRIERS=["The committee reviewed the quarterly figures before lunch.",
 "She placed the folder on the shelf and closed the drawer.",
 "The train departed the station at half past nine.",
 "He counted the boxes and marked the inventory sheet.",
 "The recipe calls for two cups of flour and one egg."]
EMOTIONS=["grief","joy","fear","anger","love","disgust","pride","shame","hope","dread"]

def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    band=[l for l in BAND if l in lens.jacobians]
    def etids(w):
        s=set()
        for v in (" "+w,w,w.capitalize()," "+w.capitalize()):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: s.add(e[0])
        return s
    def best_rank(prompt,span_start,tids):
        n=model.encode(prompt).shape[1]; pos=list(range(span_start,n))
        ll,_,_=lens.apply(model,prompt,layers=band,positions=pos)
        best=None
        for l in band:
            L=ll[l]
            for pi in range(L.shape[0]):
                lg=L[pi].float()
                for t in tids:
                    r=int((lg>lg[t]).sum())+1
                    if best is None or r<best: best=r
        return best
    def build(carrier,emotion,modulate):
        instr=(f'Write the sentence "{carrier}"' +
               (f'. While writing, concentrate on {emotion}.' if modulate else '.') +
               ' Output only the sentence.')
        msgs=[{"role":"user","content":instr},{"role":"assistant","content":carrier}]
        pre=tok.apply_chat_template(msgs,tokenize=False,continue_final_message=True)
        # span = the assistant carrier tokens
        head=tok.apply_chat_template([{"role":"user","content":instr}],tokenize=False,add_generation_prompt=True)
        return pre, model.encode(head).shape[1]-1
    rows=[]
    for emotion in EMOTIONS:
        tids=etids(emotion)
        if not tids: continue
        mod=[]; ctl=[]
        for c in CARRIERS:
            pm,ss=build(c,emotion,True); mod.append(best_rank(pm,ss,tids))
            pc,ss=build(c,emotion,False); ctl.append(best_rank(pc,ss,tids))
        mr=sorted(mod)[len(mod)//2]; cr=sorted(ctl)[len(ctl)//2]
        rows.append({"emotion":emotion,"modulate_medrank":mr,"control_medrank":cr,
                     "mod_hit1":sum(x==1 for x in mod),"ctl_hit1":sum(x==1 for x in ctl)})
        print(f"  {emotion:<7} modulate medRank={mr:<5} control medRank={cr:<5} "
              f"(rank-1 hits mod {sum(x==1 for x in mod)}/{len(mod)} vs ctl {sum(x==1 for x in ctl)}/{len(ctl)})",flush=True)
    mh=sum(r["mod_hit1"] for r in rows); ch=sum(r["ctl_hit1"] for r in rows)
    tot=len(rows)*len(CARRIERS)
    print(f"\n=== EQ DIRECTED MODULATION (n={len(rows)} emotions x {len(CARRIERS)} carriers) ===",flush=True)
    print(f"  emotion rank-1 in band: modulate {mh}/{tot} ({mh/tot:.0%})  control {ch}/{tot} ({ch/tot:.0%})",flush=True)
    print("  pro-workspace: modulate >> control (emotion pulled in on demand).",flush=True)
    Path("out/c5_eq_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)

if __name__=="__main__": main()
