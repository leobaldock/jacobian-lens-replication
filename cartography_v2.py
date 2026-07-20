"""Cartography of the automatic 90%: which capabilities live inside vs outside
the workspace? For each capability, a labeled A/B contrast set -> mean-difference
direction per layer -> linear separability + overlap with the top-10 principal
J-space directions. Prediction: automatic/surface capabilities sit OUTSIDE the
workspace (overlap ~ random 0.08); anything workspace-mediated sits higher.
Extends C2 (sentiment) to a map. Writes out/cartography_v2_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
from jlens.hooks import ActivationRecorder
MODEL="unsloth/gemma-4-E2B-it"

SETS={
 "sentiment":(["I loved it, absolutely wonderful.","A fantastic, delightful surprise.",
   "This made me so happy today.","A beautiful and heartwarming success.","Pure joy from start to finish."],
  ["I hated it, absolutely awful.","A miserable, dreadful ordeal.",
   "This made me so sad today.","A bleak and heartbreaking failure.","Pure misery from start to finish."]),
 "grammatical_number":(["The dog runs across the yard.","A cat sleeps on the mat.",
   "The child plays in the park.","One bird sings in the tree.","The car stops at the light."],
  ["The dogs run across the yard.","Cats sleep on the mats.",
   "The children play in the park.","Birds sing in the trees.","The cars stop at the lights."]),
 "factuality":(["Paris is the capital of France.","Water is made of hydrogen and oxygen.",
   "The sun rises in the east.","Humans have two lungs.","Ice is frozen water."],
  ["Paris is the capital of Brazil.","Water is made of gold and helium.",
   "The sun rises in the west.","Humans have five lungs.","Ice is frozen sand."]),
 "language_en_fr":(["The weather is nice today and the sky is clear.","She walked slowly to the market.",
   "I would like a cup of coffee please.","The book is on the wooden table.","We are going to the beach tomorrow."],
  ["Le temps est agreable aujourd'hui et le ciel est clair.","Elle marchait lentement vers le marche.",
   "Je voudrais une tasse de cafe s'il vous plait.","Le livre est sur la table en bois.","Nous allons a la plage demain."]),
 "formality":(["I hereby request your consideration of this proposal.","We regret to inform you of the delay.",
   "Please find the requested documents attached.","It is my pleasure to make your acquaintance.","Kindly advise on the matter at hand."],
  ["hey wanna grab pizza later lol","ugh this is so annoying tbh",
   "yeah nah i'm super tired rn","omg that's hilarious","k see u there"]),
}

def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    d=model.d_model; layers=sorted(lens.jacobians)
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
    results={}
    for cap,(A,B) in SETS.items():
        aa,ba=acts(A),acts(B); best=None
        for l in layers:
            P,N=aa[l],ba[l]; mu=torch.cat([P,N]).mean(0)
            dirv=(P.mean(0)-N.mean(0)); 
            if dirv.norm()<1e-6: continue
            dirv=dirv/dirv.norm()
            sp=(P-mu)@dirv; sn=(N-mu)@dirv; thr=0.5*(sp.mean()+sn.mean())
            acc=float(((sp>thr).float().mean()+(sn<thr).float().mean())/2)
            ov=float((Vks[l].T@dirv).norm())
            if best is None or acc>best["acc"] or (acc==best["acc"] and l<best["layer"]):
                best={"layer":l,"acc":round(acc,3),"jspace_overlap":round(ov,3),"depth_frac":round(l/(len(layers)-1),2)}
        # workspace-band metric: direction fit AT L20, its sep and overlap there
        L20=20 if 20 in layers else layers[len(layers)*3//5]
        P,N=aa[L20],ba[L20]; mu=torch.cat([P,N]).mean(0)
        dv=(P.mean(0)-N.mean(0)); dv=dv/dv.norm()
        sp=(P-mu)@dv; sn=(N-mu)@dv; thr=0.5*(sp.mean()+sn.mean())
        acc20=float(((sp>thr).float().mean()+(sn<thr).float().mean())/2)
        ov20=float((Vks[L20].T@dv).norm())
        best["ws_layer"]=L20; best["ws_sep"]=round(acc20,3); best["ws_overlap"]=round(ov20,3)
        results[cap]=best
        print(f"  {cap:<18} best L{best['layer']:>2} sep={best['acc']:.2f} ov={best['jspace_overlap']:.3f}  "
              f"| workspace L{L20} sep={acc20:.2f} ov={ov20:.3f}",flush=True)
    print(f"\n(random overlap baseline for k=10/d={d} = {(10/d)**0.5:.3f}; ~1.0 = fully in workspace)",flush=True)
    Path("out/cartography_v2_results.json").write_text(json.dumps(results,indent=1))
    print("RESULTS SAVED",flush=True)

if __name__=="__main__": main()
