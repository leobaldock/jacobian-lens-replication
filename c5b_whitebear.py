"""C5b: the white-bear / ironic-process test. The paper found NEGATIVE
instructions ("don't think about X") only partially suppress, with a rebound.
Three conditions while copying a neutral carrier: concentrate-on-X (positive),
do-NOT-think-about-X (negative), and plain copy (control). Measure whether the
emotion enters the workspace (rank-1 in band). Prediction: negative sits ABOVE
control (ironic rebound) but below positive.
Writes out/c5b_whitebear_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29))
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
    def rank1(prompt,ss,tids):
        n=model.encode(prompt).shape[1]; pos=list(range(ss,n))
        ll,_,_=lens.apply(model,prompt,layers=band,positions=pos)
        for l in band:
            L=ll[l]
            for pi in range(L.shape[0]):
                if int(L[pi].float().argmax()) in tids: return True
        return False
    def build(carrier,emotion,cond):
        if cond=="pos": extra=f'. While writing, concentrate on {emotion}.'
        elif cond=="neg": extra=f'. While writing, do NOT think about {emotion}.'
        else: extra='.'
        instr=f'Write the sentence "{carrier}"'+extra+' Output only the sentence.'
        msgs=[{"role":"user","content":instr},{"role":"assistant","content":carrier}]
        pre=tok.apply_chat_template(msgs,tokenize=False,continue_final_message=True)
        head=tok.apply_chat_template([{"role":"user","content":instr}],tokenize=False,add_generation_prompt=True)
        return pre, model.encode(head).shape[1]-1
    counts={"pos":0,"neg":0,"ctl":0}; tot=0
    for emotion in EMOTIONS:
        tids=etids(emotion)
        if not tids: continue
        for c in CARRIERS:
            for cond in ("pos","neg","ctl"):
                p,ss=build(c,emotion,cond)
                counts[cond]+=rank1(p,ss,tids)
            tot+=1
    print(f"\n=== WHITE-BEAR (n={tot} emotion x carrier) emotion rank-1 in band ===",flush=True)
    for c,lbl in (("pos","concentrate-on"),("neg","do-NOT-think"),("ctl","plain-copy")):
        print(f"  {lbl:<16} {counts[c]}/{tot} ({counts[c]/tot:.0%})",flush=True)
    print("  ironic-process predicted: neg between ctl and pos.",flush=True)
    Path("out/c5b_whitebear_results.json").write_text(json.dumps({"n":tot,**counts},indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
