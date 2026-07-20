"""A1 v3: sharpen the double dissociation by splitting fluency into function-word
vs content-word next-token prediction. Concept-subspace ablation should hurt
multihop reasoning AND content-word prediction (both need concepts) but SPARE
function-word prediction (syntax, no concepts). If so, that isolates the concept/
reasoning machinery from the syntactic machinery — a clean within-fluency
dissociation the v2 clean-sentence metric couldn't show. Writes out/ablation_v3_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"; torch.manual_seed(0)
NOUNS=("river mountain city country ocean island forest desert village harbor bridge castle "
 "market garden temple doctor teacher farmer soldier artist lawyer engineer painter dancer "
 "singer writer baker hunter sailor pilot copper silver iron gold marble granite oxygen carbon "
 "guitar violin piano trumpet apple orange banana lemon cherry tiger elephant dolphin eagle "
 "salmon spider rabbit horse camel wolf").split()
# function words (targets that should NOT need the concept subspace)
FUNC=set("the of and to a in that is was for it with as his on be at by he this had not are but "
 "from or her she they you which we an been has their said would there what so up out if about who "
 "them then she them into more its".split())
TEXT=["The result of the process was that it did not work as they had hoped, and so they went back to it.",
 "She said that if it were up to her, they would have done it a long time ago, but there was no way.",
 "He had been to the place before, and he knew that it would be there when they came back for it.",
 "It is not that they were wrong about it, but rather that the way in which they said it was off.",
 "They looked at each other and then at the thing on the table, unsure of what it was or why."]
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    d=model.d_model; blob=torch.load("out/unembed.pt"); W_U=blob["W_U"].float(); ns=1.0+blob["norm"].float()
    G=(W_U*ns).T@(W_U*ns); BAND=list(range(18,29))
    def tid(w):
        for v in (" "+w,w):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: return e[0]
        return None
    ntids=[t for t in (tid(w) for w in set(NOUNS)) if t is not None]
    def concept_dirs(L,k):
        Dm=torch.stack([lens.jacobians[L].T@(W_U[t]*ns) for t in ntids]); Dm=Dm/Dm.norm(dim=1,keepdim=True)
        return torch.linalg.svd(Dm,full_matrices=False)[2][:k].T
    def random_dirs(L,k):
        Q,_=torch.linalg.qr(torch.randn(d,d)); return Q[:,:k]
    def ablhook(V):
        Vm=V.to("mps")
        def h(m,i,o):
            x=o if torch.is_tensor(o) else o[0]; xf=x.float(); xf=xf-(xf@Vm)@Vm.T
            x2=xf.to(x.dtype); return x2 if torch.is_tensor(o) else (x2,*o[1:])
        return h
    def hooks(fn,k): return [model.layers[L].register_forward_hook(ablhook(fn(L,k))) for L in BAND]
    multihop=json.load(open("data/evaluations/lens-eval-multihop.json"))["items"]
    def ttids(w): return [e[0] for v in (" "+w,w,w.capitalize()) for e in [tok.encode(v,add_special_tokens=False)] if len(e)==1]
    def mh_logP():
        tot=n=0
        for it in multihop:
            ts=ttids(it["target"])
            if not ts: continue
            ids=model.encode(it["prompt"],max_length=64)
            with torch.no_grad(): lg=hf(ids).logits[0,-1].float()
            tot+=max(torch.log_softmax(lg,-1)[t].item() for t in ts); n+=1
        return tot/n
    def split_nll():
        fn_tot=fn_n=ct_tot=ct_n=0
        for s in TEXT:
            ids=model.encode(s,max_length=48)
            with torch.no_grad(): lg=hf(ids).logits[0].float()
            lp=torch.log_softmax(lg[:-1],-1); tg=ids[0,1:]
            for i,t in enumerate(tg.tolist()):
                w=tok.decode([t]).strip().lower(); nll=-lp[i,t].item()
                if w in FUNC: fn_tot+=nll; fn_n+=1
                elif w.isalpha() and len(w)>2: ct_tot+=nll; ct_n+=1
        return fn_tot/max(fn_n,1), ct_tot/max(ct_n,1)
    def measure(label,fn=None,k=0):
        hs=hooks(fn,k) if fn else []
        try: mh=mh_logP(); fnll,cnll=split_nll()
        finally:
            for h in hs: h.remove()
        print(f"  {label:<20} multihop logP={mh:+.2f}  func-word NLL={fnll:.2f}  content-word NLL={cnll:.2f}",flush=True)
        return {"label":label,"multihop_logP":mh,"func_nll":fnll,"content_nll":cnll}
    print("=== ABLATION v3 (function vs content fluency) k=16 @ L18-28 ===",flush=True)
    rows=[measure("baseline")]
    rows.append(measure("concept k=16",concept_dirs,16))
    rows.append(measure("random k=16",random_dirs,16))
    b=rows[0]
    print("\n  Δ from baseline (positive=worse):",flush=True)
    for r in rows[1:]:
        print(f"    {r['label']:<14} Δmultihop={b['multihop_logP']-r['multihop_logP']:+.2f}  "
              f"Δfunc={r['func_nll']-b['func_nll']:+.2f}  Δcontent={r['content_nll']-b['content_nll']:+.2f}",flush=True)
    Path("out/ablation_v3_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
