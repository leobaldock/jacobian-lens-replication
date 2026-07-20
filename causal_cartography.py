"""Causal cartography (the fix S1 pointed to): is a capability INSIDE or OUTSIDE the
workspace, causally? Ablate the concept J-space at band L18-28, then measure whether
each capability's linear separability SURVIVES (→ outside/automatic) or DROPS
(→ inside/workspace). Control: multihop bridge readability (known workspace content)
should DROP. Real dynamic range, unlike the geometric-overlap metric.
Writes out/causal_cartography_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
from jlens.hooks import ActivationRecorder
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29)); K=32
SETS={
 "sentiment":(["I loved it, absolutely wonderful.","A fantastic delightful day.","So happy and grateful today.","A beautiful heartwarming success.","Pure joy from start to finish.","An outstanding superb result."],
   ["I hated it, absolutely awful.","A miserable dreadful day.","So angry and upset today.","A bleak heartbreaking failure.","Pure misery from start to finish.","A terrible dreadful result."]),
 "grammatical_number":(["The dog runs.","A cat sleeps.","The child plays.","One bird sings.","The car stops.","A man walks."],
   ["The dogs run.","Cats sleep.","The children play.","Birds sing.","The cars stop.","Men walk."]),
 "formality":(["I hereby request your consideration.","We regret to inform you.","Please find attached.","It is my pleasure.","Kindly advise.","I remain at your disposal."],
   ["hey wanna grab food lol","ugh so annoying tbh","yeah nah im tired","omg hilarious","k see ya","lemme know"]),
}
NOUNS=("river mountain city ocean forest gold oxygen guitar apple tiger doctor bridge temple copper violin eagle").split()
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
    def concept_sub(l):
        D=torch.stack([lens.jacobians[l].float().T@(W_U[t]*ns) for t in ntids]); D=D/D.norm(dim=1,keepdim=True)
        return torch.linalg.svd(D,full_matrices=False)[2][:K].T
    subs={l:concept_sub(l) for l in BAND}
    def ablhook(V):
        Vm=V.to("mps")
        def h(m,i,o):
            x=o if torch.is_tensor(o) else o[0]; xf=x.float(); xf=xf-(xf@Vm)@Vm.T
            x2=xf.to(x.dtype); return x2 if torch.is_tensor(o) else (x2,*o[1:])
        return h
    ABL_LAYERS=BAND  # ablate concept J-space at band
    def acts_at(texts,layer,ablate):
        hs=[model.layers[l].register_forward_hook(ablhook(subs[l])) for l in ABL_LAYERS] if ablate else []
        out=[]
        try:
            for t in texts:
                ids=model.encode(t,max_length=40)
                with torch.no_grad(), ActivationRecorder(model.layers,at=[layer]) as r: model.forward(ids)
                out.append(r.activations[layer][0,-1].float().cpu())
        finally:
            for h in hs: h.remove()
        return torch.stack(out)
    def sep(P,N):
        mu=torch.cat([P,N]).mean(0); dv=(P.mean(0)-N.mean(0));
        if dv.norm()<1e-6: return 0.5
        dv=dv/dv.norm(); sp=(P-mu)@dv; sn=(N-mu)@dv; thr=0.5*(sp.mean()+sn.mean())
        return float(((sp>thr).float().mean()+(sn<thr).float().mean())/2)
    L=24  # measure at a workspace-band layer (post-ablation activations there)
    rows=[]
    for cap,(A,B) in SETS.items():
        acc0=sep(acts_at(A,L,False),acts_at(B,L,False))
        acc1=sep(acts_at(A,L,True), acts_at(B,L,True))
        rows.append({"capability":cap,"sep_noablate":round(acc0,3),"sep_ablated":round(acc1,3),"drop":round(acc0-acc1,3)})
        print(f"  {cap:<18} sep no-ablate={acc0:.2f} -> ablated={acc1:.2f}  drop={acc0-acc1:+.2f}",flush=True)
    # control: multihop bridge readability (workspace content) with vs without ablation
    mh=json.load(open("data/evaluations/lens-eval-multihop.json"))["items"][:30]
    band=[l for l in BAND if l in lens.jacobians]
    def bridge_readable(ablate):
        hs=[model.layers[l].register_forward_hook(ablhook(subs[l])) for l in ABL_LAYERS] if ablate else []
        hit=n=0
        try:
            for it in mh:
                br=it["intermediates"][0]; ts=[tid(br)] if tid(br) else []
                if not ts: continue
                ll,_,_=lens.apply(model,it["prompt"],layers=band,positions=[-1])
                best=min(int((ll[l][0].float()>ll[l][0].float()[ts[0]]).sum())+1 for l in band)
                hit+=(best<=10); n+=1
        finally:
            for h in hs: h.remove()
        return hit/n
    r0=bridge_readable(False); r1=bridge_readable(True)
    print(f"\n  CONTROL multihop-bridge readable(rank<=10): no-ablate={r0:.0%} -> ablated={r1:.0%} drop={r0-r1:+.0%}",flush=True)
    print("  automatic if capability sep PRESERVED under ablation while bridge readability DROPS",flush=True)
    rows.append({"control_bridge_readable_noablate":round(r0,3),"control_bridge_readable_ablated":round(r1,3)})
    Path("out/causal_cartography_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
