"""S2: variance-matched ablation control. Rebut 'concept ablation hurts reasoning
only because it removes higher-variance directions.' At band L18-28 compare three
k=16 ablations: (concept) top-k of noun J-lens readout dirs; (actPC) top-k principal
components of the ACTIVATION covariance = the MOST variance-removing k-dim ablation;
(random) k random orthonormal. For each: multihop logP damage AND activation-variance
removed. Concept-specificity holds if concept has the highest multihop-damage-PER-
unit-variance (and ideally beats actPC on reasoning despite removing less variance).
Writes out/ablation_varmatched_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
from jlens.hooks import ActivationRecorder
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29)); K=16; torch.manual_seed(0)
NOUNS=("river mountain city country ocean island forest desert village harbor bridge castle market "
 "garden temple doctor teacher farmer soldier artist copper silver iron gold oxygen carbon guitar "
 "violin piano apple orange banana tiger elephant dolphin eagle spider rabbit horse camel wolf").split()
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    d=model.d_model; blob=torch.load("out/unembed.pt"); W_U=blob["W_U"].float(); ns=1.0+blob["norm"].float()
    def tid(w):
        for v in (" "+w,w):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: return e[0]
        return None
    ntids=[t for t in (tid(w) for w in set(NOUNS)) if t is not None]
    multihop=json.load(open("data/evaluations/lens-eval-multihop.json"))["items"]
    from jlens.examples import load_wikitext_prompts
    harvest=[it["prompt"] for it in multihop[:20]]+load_wikitext_prompts(20,min_chars=300)
    # harvest band-layer activations -> per-layer mean + covariance
    sums={l:torch.zeros(d) for l in BAND}; cov={l:torch.zeros(d,d) for l in BAND}; cnt=0
    for txt in harvest:
        ids=model.encode(txt,max_length=64)
        with torch.no_grad(), ActivationRecorder(model.layers,at=BAND) as r: model.forward(ids)
        for l in BAND:
            h=r.activations[l][0].float().cpu()  # [seq,d]
            sums[l]+=h.sum(0); cov[l]+=h.T@h; cnt+=h.shape[0] if l==BAND[0] else 0
    ntok=cnt
    C={}; totvar={}
    for l in BAND:
        mu=sums[l]/ntok; C[l]=cov[l]/ntok-torch.outer(mu,mu); totvar[l]=float(torch.diagonal(C[l]).sum())
    def concept_sub(l):
        D=torch.stack([lens.jacobians[l].float().T@(W_U[t]*ns) for t in ntids]); D=D/D.norm(dim=1,keepdim=True)
        return torch.linalg.svd(D,full_matrices=False)[2][:K].T
    def actpc_sub(l): return torch.linalg.eigh(0.5*(C[l]+C[l].T))[1][:,-K:]
    def rand_sub(l): return torch.linalg.qr(torch.randn(d,d))[0][:,:K]
    def var_removed(V,l): return float((V.T@C[l]@V).diagonal().sum())
    def ablhook(V):
        Vm=V.to("mps")
        def h(m,i,o):
            x=o if torch.is_tensor(o) else o[0]; xf=x.float(); xf=xf-(xf@Vm)@Vm.T
            x2=xf.to(x.dtype); return x2 if torch.is_tensor(o) else (x2,*o[1:])
        return h
    def ttids(w): return [e[0] for v in (" "+w,w,w.capitalize()) for e in [tok.encode(v,add_special_tokens=False)] if len(e)==1]
    def mh_logP(subfn=None):
        hs=[model.layers[l].register_forward_hook(ablhook(subfn(l))) for l in BAND] if subfn else []
        try:
            tot=n=0
            for it in multihop:
                ts=ttids(it["target"])
                if not ts: continue
                ids=model.encode(it["prompt"],max_length=64)
                with torch.no_grad(): lg=hf(ids).logits[0,-1].float()
                tot+=max(torch.log_softmax(lg,-1)[t].item() for t in ts); n+=1
            return tot/n
        finally:
            for h in hs: h.remove()
    base=mh_logP()
    print(f"baseline multihop logP={base:.2f}; total band activation variance={sum(totvar.values()):.0f}",flush=True)
    res={"baseline_logP":base}
    for name,fn in [("concept",concept_sub),("actPC",actpc_sub),("random",rand_sub)]:
        subs={l:fn(l) for l in BAND}
        vr=sum(var_removed(subs[l],l) for l in BAND)
        dmg=base-mh_logP(lambda l:subs[l])
        res[name]={"multihop_damage":round(dmg,2),"variance_removed":round(vr,0),
                   "damage_per_1000var":round(1000*dmg/vr,3) if vr>0 else None,
                   "frac_var_removed":round(vr/sum(totvar.values()),3)}
        print(f"  {name:<8} Δmultihop={dmg:+.2f}  var_removed={vr:.0f} ({res[name]['frac_var_removed']:.1%})  "
              f"damage/1000var={res[name]['damage_per_1000var']}",flush=True)
    print("\n  concept-specific if concept has highest damage/var (esp. vs actPC which removes MOST var)",flush=True)
    Path("out/ablation_varmatched_results.json").write_text(json.dumps(res,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
