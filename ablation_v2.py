"""A1 v2: concept-subspace ablation (faithful selectivity test).

Subspace = principal directions of the span of CONTENT-NOUN J-lens readout
directions at each band layer (not the top output-energy dirs of v1, and not the
multihop bridges themselves -> avoids circularity). Ablate top-k of that span.

Metrics: multihop logP(target) [flexible] vs NLL on clean well-formed sentences
[automatic fluency]. Controls: equal-rank random ablation; also report the v1
principal-J-space for contrast. Prediction (paper): concept-subspace ablation
drops multihop >> its fluency cost, and >> random.
Writes out/ablation_v2_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"
torch.manual_seed(0)
NOUNS=("river mountain city country ocean island forest desert village harbor "
 "bridge castle market garden temple market doctor teacher farmer soldier artist "
 "lawyer engineer painter dancer singer writer baker hunter sailor pilot "
 "copper silver iron gold marble granite oxygen carbon hydrogen calcium "
 "guitar violin piano trumpet drum flute apple orange banana lemon cherry grape "
 "tiger elephant dolphin eagle salmon spider rabbit horse camel wolf").split()
CLEAN=["The sun rose slowly over the quiet valley that morning.",
 "She poured a cup of coffee and opened her book.","The train arrived exactly on time at the station.",
 "Children played in the park until the sky grew dark.","He fixed the old clock with a small screwdriver.",
 "The garden was full of roses and buzzing bees.","We walked along the beach collecting smooth stones.",
 "A gentle rain fell on the roof throughout the night.","The bakery smelled of fresh bread and cinnamon.",
 "They watched the boats drift across the calm harbor.","The teacher wrote the date on the board.",
 "My grandmother told stories about her childhood home.","The river wound its way between the green hills.",
 "He tied his shoes and jogged around the block.","The market was crowded with people buying fruit.",
 "Snow covered the mountains far in the distance.","She planted tomatoes and herbs in the spring.",
 "The library was silent except for turning pages.","A cat slept peacefully on the warm windowsill.",
 "We cooked dinner together and talked for hours."]

def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    d=model.d_model
    blob=torch.load("out/unembed.pt"); W_U=blob["W_U"].float(); ns=1.0+blob["norm"].float()
    G=(W_U*ns).T@(W_U*ns)

    def tid(w):
        for v in (" "+w,w):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: return e[0]
        return None
    ntids=[t for t in (tid(w) for w in set(NOUNS)) if t is not None]
    print(f"{len(ntids)} content-noun tokens",flush=True)

    def concept_dirs(L,k):
        # span of noun readout dirs at layer L -> top-k principal
        D=torch.stack([lens.jacobians[L].T@(W_U[t]*ns) for t in ntids])  # [n,d]
        D=D/D.norm(dim=1,keepdim=True)
        U,S,Vh=torch.linalg.svd(D,full_matrices=False)
        return Vh[:k].T  # [d,k]
    def principal_dirs(L,k):
        J=lens.jacobians[L].float(); M=0.5*(J.T@G@J+(J.T@G@J).T)
        return torch.linalg.eigh(M)[1][:,-k:]
    def random_dirs(L,k):
        Q,_=torch.linalg.qr(torch.randn(d,d)); return Q[:,:k]

    def ablhook(V):
        Vm=V.to("mps")
        def h(m,i,o):
            x=o if torch.is_tensor(o) else o[0]; xf=x.float()
            xf=xf-(xf@Vm)@Vm.T
            x2=xf.to(x.dtype); return x2 if torch.is_tensor(o) else (x2,*o[1:])
        return h
    def hooks(layers,fn,k):
        return [model.layers[L].register_forward_hook(ablhook(fn(L,k))) for L in layers]

    multihop=json.load(open("data/evaluations/lens-eval-multihop.json"))["items"]
    def ttids(w):
        return [e[0] for v in (" "+w,w,w.capitalize()," "+w.capitalize())
                for e in [tok.encode(v,add_special_tokens=False)] if len(e)==1]
    def mh_logP():
        tot=n=0
        for it in multihop:
            ts=ttids(it["target"])
            if not ts: continue
            ids=model.encode(it["prompt"],max_length=64)
            with torch.no_grad(): lg=hf(ids).logits[0,-1].float()
            tot+=max(torch.log_softmax(lg,-1)[t].item() for t in ts); n+=1
        return tot/n
    def clean_nll():
        tot=ntok=0
        for s in CLEAN:
            ids=model.encode(s,max_length=48)
            with torch.no_grad(): lg=hf(ids).logits[0].float()
            lp=torch.log_softmax(lg[:-1],-1); tg=ids[0,1:]
            tot+=-lp[torch.arange(len(tg)),tg].sum().item(); ntok+=len(tg)
        return tot/ntok
    def measure(label,layers=None,fn=None,k=0):
        hs=hooks(layers,fn,k) if layers else []
        try: mh=mh_logP(); fl=clean_nll()
        finally:
            for h in hs: h.remove()
        print(f"  {label:<26} multihop logP={mh:+.3f}  clean NLL={fl:.3f}",flush=True)
        return {"label":label,"multihop_logP":mh,"clean_nll":fl}

    BAND=range(18,29); KS=[16,48]
    print("=== ABLATION v2 (concept vs principal vs random) ===",flush=True)
    rows=[measure("baseline")]
    for k in KS:
        rows.append(measure(f"concept L18-28 k={k}",list(BAND),concept_dirs,k))
        rows.append(measure(f"principal L18-28 k={k}",list(BAND),principal_dirs,k))
        rows.append(measure(f"random L18-28 k={k}",list(BAND),random_dirs,k))
    b=rows[0]
    print("\n  damage ratios (Δmultihop / Δfluency; higher=more reasoning-selective):",flush=True)
    for r in rows[1:]:
        dm=b["multihop_logP"]-r["multihop_logP"]; df=r["clean_nll"]-b["clean_nll"]
        print(f"    {r['label']:<26} Δmh={dm:+.2f} Δflu={df:+.2f} ratio={dm/df if abs(df)>0.05 else float('nan'):.2f}",flush=True)
    Path("out/ablation_v2_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)

if __name__=="__main__": main()
