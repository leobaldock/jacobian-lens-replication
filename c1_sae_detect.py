"""C1: SAE as a DETECTION instrument (the fair SAE test).

sae_steer showed SAE features steer weakly. But detection is the SAE's real job:
when the model processes a multihop/probe-swap prompt, is the BRIDGE concept's SAE
feature active at L12? Each concept's feature = top contrastive feature over
templates. For each item, encode L12 activation at the answer position -> SAE
feature acts; compare the bridge feature's activation percentile to the mean
percentile of OTHER concepts' features (control). If bridge >> control, the SAE
reads the computed intermediate even though it can't steer with it.
Writes out/c1_sae_detect_results.json.
"""
import glob, json, re
from pathlib import Path
import torch, transformers, jlens
from jlens.hooks import ActivationRecorder
from sae_lens.saes.sae import SAE

MODEL="unsloth/gemma-4-E2B-it"; LAYER=12
TEMPLATES=[" An article about {w}"," I keep thinking about {w}"," The lecture was about {w}",
           " A story about {w}"," Here is some information about {w}"]
def newest():
    c=[p for p in glob.glob("out/sae-l12/**/",recursive=True) if glob.glob(p+"*.safetensors")]
    return sorted(c,key=lambda p:int(re.findall(r"(\d+)",p)[-1]))[-1]

def main():
    sae=SAE.load_from_disk(newest(),device="mps").to(torch.float32)
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok)
    def l12_last(text):
        ids=model.encode(text,max_length=64)
        with torch.no_grad(), ActivationRecorder(model.layers,at=[LAYER]) as r: model.forward(ids)
        return r.activations[LAYER][0,-1].float()
    items=json.load(open("data/experiments/probe-swap.json"))["items"]
    concepts=sorted({it[k] for it in items for k in ("intermediate","swap_to")})
    # concept feature = top contrastive feature
    prof={}; allf=[]
    with torch.no_grad():
        for w in concepts:
            fs=[sae.encode(l12_last(t.format(w=w)).to("mps")).detach().float().cpu() for t in TEMPLATES]
            prof[w]=torch.stack(fs).mean(0); allf.append(prof[w])
        grand=torch.stack(allf).mean(0)
    feat={w:int((prof[w]-grand).argmax()) for w in concepts}
    # for each item, is the bridge feature active at the answer position?
    rows=[]; nfeat=sae.cfg.d_sae
    for it in items:
        br=it["intermediate"]
        if br not in feat: continue
        with torch.no_grad():
            acts=sae.encode(l12_last(it["prompt"].rstrip()).to("mps")).detach().float().cpu()
        # percentile of the bridge feature's activation among all features
        def pct(f): return float((acts< acts[f]).float().mean())
        bp=pct(feat[br])
        others=[c for c in concepts if c!=br]
        cp=sum(pct(feat[c]) for c in others[:20])/min(20,len(others))
        rows.append({"name":it["name"],"bridge":br,"bridge_pct":round(bp,3),"control_pct":round(cp,3),
                     "bridge_active":acts[feat[br]].item()>0})
    n=len(rows)
    bp=sum(r["bridge_pct"] for r in rows)/n; cp=sum(r["control_pct"] for r in rows)/n
    win=sum(r["bridge_pct"]>r["control_pct"] for r in rows); act=sum(r["bridge_active"] for r in rows)
    print(f"\n=== SAE DETECTION at L12 (n={n}) ===",flush=True)
    print(f"  bridge feature activation percentile: {bp:.2f}  vs control concepts: {cp:.2f}",flush=True)
    print(f"  bridge feature nonzero (in TopK): {act}/{n} ({act/n:.0%})",flush=True)
    print(f"  bridge > control percentile: {win}/{n} ({win/n:.0%})  (50%=chance)",flush=True)
    Path("out/c1_sae_detect_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)

if __name__=="__main__": main()
