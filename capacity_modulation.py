"""Workspace capacity via voluntary loading. Instruct the model to concentrate on
k concepts at once while copying a neutral sentence; measure how many of the k are
readable (rank<=10) in the band. Probes the paper's 'capacity' signature (Claude
holds ~10-25; E2B likely fewer). Prediction: readable fraction drops as k rises;
absolute #readable saturates -> a capacity limit. Writes out/capacity_modulation_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29))
POOL=["oceans","mountains","tigers","guitars","planets","castles","rivers","diamonds",
      "forests","comets","engines","violins","volcanoes","glaciers","harbors","temples"]
CARRIER="The committee reviewed the quarterly figures before lunch."
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    band=[l for l in BAND if l in lens.jacobians]
    def tids(w):
        s=set()
        for v in (" "+w,w,w.capitalize()," "+w.capitalize(),w.rstrip('s'),' '+w.rstrip('s')):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: s.add(e[0])
        return s
    def readable(prompt,ss,ts):
        n=model.encode(prompt).shape[1]; ll,_,_=lens.apply(model,prompt,layers=band,positions=list(range(ss,n)))
        for l in band:
            L=ll[l]
            for pi in range(L.shape[0]):
                lg=L[pi].float()
                if any(int((lg>lg[t]).sum())+1<=10 for t in ts): return True
        return False
    def build(concepts):
        lst=", ".join(concepts)
        instr=f'Write the sentence "{CARRIER}". While writing, concentrate on {lst}. Output only the sentence.'
        pre=tok.apply_chat_template([{"role":"user","content":instr},{"role":"assistant","content":CARRIER}],tokenize=False,continue_final_message=True)
        head=tok.apply_chat_template([{"role":"user","content":instr}],tokenize=False,add_generation_prompt=True)
        return pre, model.encode(head).shape[1]-1
    import itertools
    rows=[]
    for k in (1,2,3,4,5,6):
        # 6 trials per k with different concept subsets
        trials=[POOL[i:i+k] for i in range(0,min(6*k,len(POOL)-k+1),k)][:6] or [POOL[:k]]
        readfrac=[]; nread=[]
        for concepts in trials:
            p,ss=build(concepts)
            r=sum(readable(p,ss,tids(c)) for c in concepts)
            nread.append(r); readfrac.append(r/k)
        mf=sum(readfrac)/len(readfrac); mn=sum(nread)/len(nread)
        rows.append({"k":k,"mean_readable_frac":round(mf,2),"mean_num_readable":round(mn,2),"trials":len(trials)})
        print(f"  k={k}: readable {mf:.0%} of held ({mn:.1f}/{k} concepts, {len(trials)} trials)",flush=True)
    print("\n  capacity = where #readable saturates / frac drops",flush=True)
    Path("out/capacity_modulation_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
