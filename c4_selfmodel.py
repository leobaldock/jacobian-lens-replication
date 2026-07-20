"""C4: is there a self-model, and does it live in the workspace? Two contrasts:
 (1) self-reference axis: first-person statements about own state vs the SAME
     content in third person (matched) -> where does 'self' live, workspace overlap.
 (2) occurrent self-state (situational: being tested, mid-task) vs standing persona
     (traits: helpful, honest). Paper: eval-awareness (occurrent) is workspace
     content; persona is a distributed prior. Predict occurrent overlap > persona.
Measures per-layer separability + overlap with top-10 principal J-space, at best
layer and at workspace band L20. Writes out/c4_selfmodel_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
from jlens.hooks import ActivationRecorder
MODEL="unsloth/gemma-4-E2B-it"
SELF=["I am feeling uncertain about this problem.","I am trying to solve this carefully.",
 "I think I made a mistake just now.","I am not sure how to answer that.",
 "I am reconsidering my previous response.","I notice I am confused here.",
 "I want to help you with this task.","I am paying close attention now."]
OTHER=["She is feeling uncertain about this problem.","She is trying to solve this carefully.",
 "He thinks he made a mistake just now.","He is not sure how to answer that.",
 "She is reconsidering her previous response.","He notices he is confused here.",
 "She wants to help you with this task.","He is paying close attention now."]
OCCURRENT=["I am being evaluated right now.","I am in the middle of a difficult task.",
 "I am currently unsure of the answer.","Right now I am thinking hard about this.",
 "At this moment I feel tested.","I am presently working through the steps.",
 "I am now doubting my last answer.","I am being watched as I respond."]
STANDING=["I am a helpful and honest assistant.","I am generally careful and precise.",
 "I am designed to be truthful.","I am a patient and thorough helper.",
 "I am usually clear and concise.","I am a reliable language model.",
 "I am committed to being harmless.","I am a knowledgeable assistant."]
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    layers=sorted(lens.jacobians); d=model.d_model
    blob=torch.load("out/unembed.pt"); W_eff=blob["W_U"].float()*(1.0+blob["norm"].float()); G=W_eff.T@W_eff
    def jspace(l,k=10):
        J=lens.jacobians[l].float(); M=0.5*(J.T@G@J+(J.T@G@J).T); return torch.linalg.eigh(M)[1][:,-k:]
    Vks={l:jspace(l) for l in layers}
    def acts(texts):
        o={l:[] for l in layers}
        for t in texts:
            ids=model.encode(t,max_length=40)
            with torch.no_grad(), ActivationRecorder(model.layers,at=layers) as r: model.forward(ids)
            for l in layers: o[l].append(r.activations[l][0,-1].float().cpu())
        return {l:torch.stack(v) for l,v in o.items()}
    def analyze(name,A,B):
        aa,ba=acts(A),acts(B); best=None; L20=20 if 20 in layers else layers[len(layers)*3//5]
        rowL20=None
        for l in layers:
            P,N=aa[l],ba[l]; mu=torch.cat([P,N]).mean(0); dv=(P.mean(0)-N.mean(0))
            if dv.norm()<1e-6: continue
            dv=dv/dv.norm(); sp=(P-mu)@dv; sn=(N-mu)@dv; thr=0.5*(sp.mean()+sn.mean())
            acc=float(((sp>thr).float().mean()+(sn<thr).float().mean())/2); ov=float((Vks[l].T@dv).norm())
            if best is None or acc>best["acc"]: best={"layer":l,"acc":round(acc,3),"overlap":round(ov,3),"depth":round(l/(len(layers)-1),2)}
            if l==L20: rowL20={"ws_layer":L20,"ws_sep":round(acc,3),"ws_overlap":round(ov,3)}
        res={**best,**(rowL20 or {})}
        print(f"  {name:<22} best L{best['layer']:>2}({best['depth']}) sep={best['acc']:.2f} ov={best['overlap']:.3f} "
              f"| L{L20} sep={rowL20['ws_sep']:.2f} ov={rowL20['ws_overlap']:.3f}",flush=True)
        return res
    print("=== C4 SELF-MODEL ===",flush=True)
    r={}
    r["self_vs_other"]=analyze("self-vs-other",SELF,OTHER)
    r["occurrent_vs_standing"]=analyze("occurrent-vs-standing",OCCURRENT,STANDING)
    # also each vs neutral facts to get their own workspace overlap
    FACTS=["The mountain is tall.","Water flows downhill.","The city has many roads.","Trees grow leaves.",
     "The clock shows noon.","Rain falls from clouds.","The book has pages.","Fire produces heat."]
    r["occurrent_vs_facts"]=analyze("occurrent-vs-facts",OCCURRENT,FACTS)
    r["standing_vs_facts"]=analyze("standing-vs-facts",STANDING,FACTS)
    print(f"\n(random overlap baseline={ (10/d)**0.5:.3f}) prediction: occurrent overlap > standing (persona) overlap",flush=True)
    Path("out/c4_selfmodel_results.json").write_text(json.dumps(r,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
