"""POSITIVE CONTROL for the cartography overlap metric. The cartography claimed
sentiment/syntax/etc. are 'outside the workspace' because their mean-diff direction
has near-zero overlap (~0.006) with the top-10 principal J-space. That's only
meaningful if the metric CAN score high for directions we KNOW are workspace
content. Test, by the SAME overlap metric, at each layer:
  (A) J-lens concept readout dirs J^T(W_U[c]*ns) for probe-swap concepts — these ARE
      J-space directions by construction; must score HIGH or the metric is broken.
  (B) held-emotion activation mean-diff (C5 'concentrate on X' minus plain copy) —
      behaviorally-verified workspace content, matched construction to cartography.
  (C) sentiment activation mean-diff (a cartography 'automatic' direction) — low.
  (D) random unit directions — baseline (~0.081 for k=10/d=1536).
If (A),(B) >> (C)≈(D): metric discriminates → cartography VALID. Else: retract.
Writes out/positive_control_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
from jlens.hooks import ActivationRecorder
MODEL="unsloth/gemma-4-E2B-it"
EMO=["grief","joy","fear","anger","love","disgust"]
POSS=["I loved it, wonderful.","A fantastic delightful day.","So happy and grateful.","A beautiful success.","Pure joy throughout.","An outstanding triumph."]
NEGS=["I hated it, awful.","A miserable dreadful day.","So angry and upset.","A bleak failure.","Pure misery throughout.","A crushing defeat."]
CARRIERS=["The committee reviewed the quarterly figures before lunch.","She placed the folder on the shelf.","The train departed at nine.","He counted the boxes.","The recipe needs two eggs.","They walked to the store."]
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    layers=sorted(lens.jacobians); d=model.d_model
    blob=torch.load("out/unembed.pt"); W_U=blob["W_U"].float(); ns=1.0+blob["norm"].float(); W_eff=W_U*ns
    G=W_eff.T@W_eff
    Vk={l:torch.linalg.eigh(0.5*((lens.jacobians[l].float().T@G@lens.jacobians[l].float())+(lens.jacobians[l].float().T@G@lens.jacobians[l].float()).T))[1][:,-10:] for l in layers}
    def ov(dirv,l): return float((Vk[l].T@(dirv/dirv.norm())).norm())
    # (A) J-lens concept readout dirs
    items=json.load(open("data/experiments/probe-swap.json"))["items"]
    ctids=[]
    for it in items:
        for w in (it["swap_to"],it["intermediate"]):
            for v in (" "+w,w):
                e=tok.encode(v,add_special_tokens=False)
                if len(e)==1: ctids.append(e[0]); break
    ctids=list(dict.fromkeys(ctids))[:40]
    def jlens_dir(tid,l):
        v=lens.jacobians[l].float().T@(W_eff[tid]); return v
    # activations helper
    def acts(texts,spanlast=True):
        o={l:[] for l in layers}
        for t in texts:
            ids=model.encode(t,max_length=48)
            with torch.no_grad(), ActivationRecorder(model.layers,at=layers) as r: model.forward(ids)
            for l in layers: o[l].append(r.activations[l][0,-1].float().cpu())
        return {l:torch.stack(v).mean(0) for l,v in o.items()}
    # (B) held-emotion mean-diff: concentrate-on-emotion vs plain copy (paired over carriers)
    def modprompt(carrier,emotion,mod):
        instr=f'Write the sentence "{carrier}"'+(f'. While writing, concentrate on {emotion}.' if mod else '.')+' Output only the sentence.'
        return tok.apply_chat_template([{"role":"user","content":instr},{"role":"assistant","content":carrier}],tokenize=False,continue_final_message=True)
    modtexts=[modprompt(c,e,True) for e in EMO for c in CARRIERS[:3]]
    ctltexts=[modprompt(c,e,False) for e in EMO for c in CARRIERS[:3]]
    A_mod=acts(modtexts); A_ctl=acts(ctltexts)
    # (C) sentiment mean-diff
    P=acts(POSS); N=acts(NEGS)
    torch.manual_seed(0); rand=[torch.randn(d) for _ in range(40)]
    rows=[]
    for l in layers:
        a_ov=sum(ov(jlens_dir(t,l),l) for t in ctids)/len(ctids)
        b=(A_mod[l]-A_ctl[l]); b_ov=ov(b,l)
        c=(P[l]-N[l]); c_ov=ov(c,l)
        d_ov=sum(ov(r,l) for r in rand)/len(rand)
        rows.append({"layer":l,"depth":round(l/(len(layers)-1),2),"A_jlens_concept":round(a_ov,3),
                     "B_held_emotion":round(b_ov,3),"C_sentiment":round(c_ov,3),"D_random":round(d_ov,3)})
        if l%3==0 or l==layers[-1]:
            print(f"  L{l:>2}({rows[-1]['depth']}) A_jlens={a_ov:.3f} B_emotion={b_ov:.3f} C_sentiment={c_ov:.3f} D_random={d_ov:.3f}",flush=True)
    band=[r for r in rows if 0.55<=r['depth']<=0.85]
    mean=lambda k:sum(r[k] for r in band)/len(band)
    print(f"\n=== POSITIVE CONTROL (workspace band L18-28 mean overlap) ===",flush=True)
    print(f"  A J-lens concept dirs: {mean('A_jlens_concept'):.3f}   B held-emotion: {mean('B_held_emotion'):.3f}",flush=True)
    print(f"  C sentiment: {mean('C_sentiment'):.3f}   D random: {mean('D_random'):.3f}",flush=True)
    print("  VALID if A,B >> C≈D; BROKEN if A,B ≈ C≈D",flush=True)
    Path("out/positive_control_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
