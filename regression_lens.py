"""Methodological challenge: is the AVERAGED-JACOBIAN construction special, or does any
learned linear transport h_L->h_final read out as well? Fit a least-squares "regression
lens" A_L (closed-form: A_L = Σ h_final h_L^T (Σ h_L h_L^T)^-1) from wikitext, apply as
unembed(A_L h_L), and compare readout to the J-lens on the multihop eval (per-layer
rank<=10 rate + min-over-layers pass@k). Normal equations accumulated incrementally
(memory-light). If regression-lens ≈ J-lens, the specific J construction isn't
privileged (any transport works); if J-lens wins, its construction matters.
Writes out/regression_lens_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
from jlens.hooks import ActivationRecorder
MODEL="unsloth/gemma-4-E2B-it"
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    layers=sorted(lens.jacobians); nL=model.n_layers; d=model.d_model; tgt=nL-1
    from jlens.examples import load_wikitext_prompts
    prompts=load_wikitext_prompts(60,min_chars=400)
    # accumulate normal equations per layer: Sxx[l]=Σ h_l h_l^T, Sxy[l]=Σ h_final h_l^T
    Sxx={l:torch.zeros(d,d,dtype=torch.float64) for l in layers}
    Sxy={l:torch.zeros(d,d,dtype=torch.float64) for l in layers}
    SKIP=16
    for i,txt in enumerate(prompts):
        ids=model.encode(txt,max_length=128)
        with torch.no_grad(), ActivationRecorder(model.layers,at=layers+[tgt]) as r:
            model.forward(ids)
        hf_=r.activations[tgt][0].cpu().double()  # [seq,d]
        n=hf_.shape[0]
        if n<=SKIP+1: continue
        hf_=hf_[SKIP:n-1]
        for l in layers:
            hl=r.activations[l][0].cpu().double()[SKIP:n-1]
            Sxx[l]+=hl.T@hl; Sxy[l]+=hf_.T@hl
        if (i+1)%20==0: print(f"  harvested {i+1}/{len(prompts)}",flush=True)
    # solve A_l = Sxy Sxx^-1 (ridge for stability)
    A={}
    for l in layers:
        reg=1e-2*torch.trace(Sxx[l])/d*torch.eye(d,dtype=torch.float64)
        A[l]=(Sxy[l]@torch.linalg.inv(Sxx[l]+reg)).float()
    print("solved regression lens",flush=True)
    # compare readout on multihop: per-layer rank<=10 rate + min-over-layers rank
    mh=json.load(open("data/evaluations/lens-eval-multihop.json"))["items"]
    def tid(w):
        for v in (" "+w,w):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: return e[0]
        return None
    W=hf.lm_head.weight.detach().float(); norm=model._final_norm
    def unembed(h):  # h: [d] -> logits
        with torch.no_grad():
            return (norm(h.to("mps")[None].to(torch.bfloat16))[0].float()@W.T.to("mps")).cpu()
    def ranks_for(transport):  # dict l->[d,d]
        passk={1:0,10:0,100:0}; n=0
        for it in mh:
            t=tid(it["intermediates"][0])
            if t is None: continue
            n+=1
            ids=model.encode(it["prompt"],max_length=64)
            with torch.no_grad(), ActivationRecorder(model.layers,at=layers) as r: model.forward(ids)
            best=10**9
            for l in layers:
                h=r.activations[l][0,-1].float()
                lg=unembed(transport[l].to("mps")@h.to("mps")).float()
                best=min(best,int((lg>lg[t]).sum())+1)
            for k in passk:
                passk[k]+= (best<=k)
        return {k:passk[k]/n for k in passk}, n
    jl={l:lens.jacobians[l].float() for l in layers}
    print("scoring J-lens...",flush=True); pj,n=ranks_for(jl)
    print("scoring regression-lens...",flush=True); pr,_=ranks_for(A)
    print(f"\n=== J-LENS vs REGRESSION-LENS (multihop bridge readout, n={n}) ===",flush=True)
    print(f"  J-lens:          pass@1={pj[1]:.2f} pass@10={pj[10]:.2f} pass@100={pj[100]:.2f}",flush=True)
    print(f"  regression-lens: pass@1={pr[1]:.2f} pass@10={pr[10]:.2f} pass@100={pr[100]:.2f}",flush=True)
    print("  J construction special if J-lens >> regression; interchangeable if ~equal",flush=True)
    Path("out/regression_lens_results.json").write_text(json.dumps({"jlens":pj,"regression":pr,"n":n},indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
