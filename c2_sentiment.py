"""C2: where does sentiment live, and is it outside the workspace?

Paper: ablating the J-space leaves sentiment classification intact -> sentiment
is automatic (specialist), not workspace. Test on E2B:
  1. Locate: mean-difference sentiment direction + linear separability per layer.
  2. Overlap: cosine of the sentiment direction with the top-k principal J-space
     directions (right-singular vecs of W_eff@J_L) at each layer. Predict LOW
     (sentiment lives in the complement of the workspace).
Writes out/c2_sentiment_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
from jlens.hooks import ActivationRecorder

MODEL = "unsloth/gemma-4-E2B-it"
POS = ["I absolutely loved this, it was wonderful.","What a fantastic and delightful day.",
 "This is the best meal I have ever had.","She felt joyful and deeply grateful.",
 "The movie was brilliant and moving.","An outstanding performance, truly superb.",
 "I'm so happy and excited about this.","A beautiful, heartwarming success.",
 "Everything went perfectly and we celebrated.","He was thrilled with the great result.",
 "The team did an amazing job today.","Pure bliss, I couldn't be more pleased.",
 "A charming, uplifting little story.","They welcomed us warmly and kindly.",
 "This gift made me incredibly grateful.","The sunrise was gorgeous and serene.",
 "I feel wonderful and optimistic now.","A triumphant, glorious victory for all.",
 "Such a generous and lovely gesture.","The concert was spectacular and joyful."]
NEG = ["I hated this, it was awful.","What a miserable and dreadful day.",
 "This is the worst meal I have ever had.","She felt hopeless and deeply sad.",
 "The movie was boring and painful.","A terrible performance, truly dreadful.",
 "I'm so angry and upset about this.","A bleak, heartbreaking failure.",
 "Everything went wrong and we despaired.","He was furious with the poor result.",
 "The team did a horrible job today.","Pure agony, I couldn't be more disappointed.",
 "A grim, depressing little story.","They treated us coldly and cruelly.",
 "This loss made me utterly wretched.","The storm was ugly and menacing.",
 "I feel awful and pessimistic now.","A humiliating, crushing defeat for all.",
 "Such a selfish and hateful gesture.","The concert was disastrous and grim."]

def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok)
    lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    d=model.d_model
    blob=torch.load("out/unembed.pt"); W_eff=(blob["W_U"].float()*(1.0+blob["norm"].float()))
    G=W_eff.T@W_eff
    layers=sorted(lens.jacobians)

    def acts(texts):
        out={l:[] for l in layers}
        for t in texts:
            ids=model.encode(t,max_length=32)
            with torch.no_grad(), ActivationRecorder(model.layers,at=layers) as r:
                model.forward(ids)
            for l in layers: out[l].append(r.activations[l][0,-1].float().cpu())
        return {l:torch.stack(v) for l,v in out.items()}
    pa,na=acts(POS),acts(NEG)

    def jspace(l,k):
        J=lens.jacobians[l].float(); M=J.T@G@J; M=0.5*(M+M.T)
        return torch.linalg.eigh(M)[1][:,-k:]

    rows=[]
    for l in layers:
        P,N=pa[l],na[l]
        mu=torch.cat([P,N]).mean(0)
        dirv=(P.mean(0)-N.mean(0)); dirv=dirv/dirv.norm()
        # separability: project onto dir, threshold at midpoint
        sp=(P-mu)@dirv; sn=(N-mu)@dirv
        thr=0.5*(sp.mean()+sn.mean())
        acc=((sp>thr).float().mean()+ (sn<thr).float().mean())/2
        Vk=jspace(l,10)
        overlap=float((Vk.T@dirv).norm())  # fraction of sentiment dir in top-10 J-space
        rows.append({"layer":l,"sep_acc":round(float(acc),3),
                     "jspace_overlap":round(overlap,3)})
        if l%4==0 or l==layers[-1]:
            print(f"L{l:>2} sentiment-sep acc={acc:.2f}  |proj onto top10 J-space|={overlap:.3f}",flush=True)
    best=max(rows,key=lambda r:r["sep_acc"])
    print(f"\nbest sentiment layer L{best['layer']} acc={best['sep_acc']} "
          f"J-space overlap={best['jspace_overlap']} (1.0=fully in workspace, ~0.13=random for k=10/d=1536)",flush=True)
    Path("out/c2_sentiment_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)

if __name__=="__main__": main()
