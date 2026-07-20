"""B2: geometry scale curve across model sizes (lens-only: no model load).
For each available lens, compute ||J|| and effective-rank vs depth-fraction.
Tests whether the workspace rank-expansion / regime structure sharpens or shifts
with scale. cos(jlens,unembed) needs embeddings (only have gemma-E2B + qwen-4B) so
it's reported where available. Writes out/b2_scale_curve_results.json.
"""
import glob, json, os
from pathlib import Path
import torch, jlens
HUB=os.path.expanduser("~/.cache/huggingface/hub/models--neuronpedia--jacobian-lens/snapshots")
LENSES={
 "gemma-E2B-2.3B":"out/gemma4-e2b-it.jlens.pt",
 "qwen3.5-0.8B":glob.glob(f"{HUB}/*/qwen3.5-0.8b/*/*/Qwen3.5-0.8B_jacobian_lens.pt"),
 "qwen3-1.7B":glob.glob(f"{HUB}/*/qwen3-1.7b/*/*/Qwen3-1.7B_jacobian_lens.pt"),
 "qwen3.5-4B":glob.glob(f"{HUB}/*/qwen3.5-4b/*/*/Qwen3.5-4B_jacobian_lens.pt"),
 "qwen3-8B":glob.glob(f"{HUB}/*/qwen3-8b/*/*/Qwen3-8B_jacobian_lens.pt"),
}
def effrank(s): p=s/s.sum(); return float(1/(p*p).sum())
def main():
    out={}
    for name,path in LENSES.items():
        p=path if isinstance(path,str) else (path[0] if path else None)
        if not p or not os.path.exists(p): print(f"  {name}: lens not present, skip",flush=True); continue
        lens=jlens.JacobianLens.from_pretrained(p); layers=sorted(lens.jacobians); nL=max(layers)+1
        rows=[]
        for l in layers:
            J=lens.jacobians[l].float(); sv=torch.linalg.svdvals(J)
            rows.append({"layer":l,"depth":round(l/(nL-1),3),"J_fro":round(float(J.norm()),1),
                         "eff_rank":round(effrank(sv),1),"eff_rank_frac":round(effrank(sv)/J.shape[0],3)})
        out[name]=rows
        # summarize: effrank_frac early vs late, and whether ||J|| has a mid dead-zone
        early=[r for r in rows if r["depth"]<0.35]; mid=[r for r in rows if 0.4<=r["depth"]<0.7]; late=[r for r in rows if r["depth"]>0.7]
        er_e=sum(r["eff_rank_frac"] for r in early)/len(early); er_l=sum(r["eff_rank_frac"] for r in late)/len(late)
        jmid_min=min(r["J_fro"] for r in mid); jmax=max(r["J_fro"] for r in rows)
        deadzone=jmid_min/jmax  # small => Gemma-like dead zone
        print(f"  {name:<16} d={J.shape[0]} layers={nL}  effrank_frac early={er_e:.2f} late={er_l:.2f}  "
              f"mid||J||/max={deadzone:.3f} {'(DEAD-ZONE)' if deadzone<0.1 else '(smooth)'}",flush=True)
    Path("out/b2_scale_curve_results.json").write_text(json.dumps(out,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
