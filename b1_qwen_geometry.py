"""B1 (geometry-only, cross-family): three-regime signature on Qwen3.5-4B.

Uses the public pre-fitted lens (already downloaded) + Qwen's embedding matrix
extracted from shard 1 via safe_open (no full model load). Computes per-layer
cos(jlens_dir, unembed_dir), effrank(J), ||J|| — testing whether the early-
orthogonal / mid-low-gain / late-aligned structure generalizes beyond Gemma.
norm_scale approximated as 1 (Qwen final-norm weight lives in the big shard;
the cos TRANSITION is robust to per-dim reweighting — noted as a caveat).
Writes out/b1_qwen_geometry.json.
"""
import glob, json
from pathlib import Path
import torch
from safetensors import safe_open
import jlens

LENS=glob.glob(str(Path.home())+"/.cache/huggingface/hub/models--neuronpedia--jacobian-lens/snapshots/*/qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens.pt")[0]
SHARD=glob.glob(str(Path.home())+"/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/model.safetensors-00001-of-00002.safetensors")

def main():
    if not SHARD:
        print("shard 1 not present yet"); return
    with safe_open(SHARD[0],framework="pt",device="cpu") as f:
        keys=[k for k in f.keys() if "embed_tokens" in k and "per_layer" not in k]
        print("embed key:",keys[0])
        W_U=f.get_tensor(keys[0]).float()
    lens=jlens.JacobianLens.from_pretrained(LENS)
    layers=sorted(lens.jacobians); d=W_U.shape[1]; nL=max(layers)+1
    print(f"Qwen3.5-4B: d={d}, lens layers={len(layers)}, vocab={W_U.shape[0]}",flush=True)
    # sample frequent-ish tokens: use a spread of vocab ids
    torch.manual_seed(0)
    idx=torch.randint(1000,min(100000,W_U.shape[0]),(300,))
    U=W_U[idx]; Un=U/U.norm(dim=1,keepdim=True)
    def effrank(s): p=s/s.sum(); return float(1/(p*p).sum())
    rows=[]
    for l in layers:
        J=lens.jacobians[l].float()
        S=(J.T@U.T).T; Sn=S/S.norm(dim=1,keepdim=True)
        cos=float((Sn*Un).sum(1).mean())
        sv=torch.linalg.svdvals(J)
        rows.append({"layer":l,"depth_frac":round(l/(nL-1),2),"cos":round(cos,3),
                     "J_fro":round(float(J.norm()),1),"eff_rank":round(effrank(sv),1)})
    for r in rows:
        if r["layer"]%3==0 or r["layer"]==rows[-1]["layer"]:
            print(f"  L{r['layer']:>2}({r['depth_frac']}) cos={r['cos']:+.3f} ||J||={r['J_fro']:>7.1f} effrank={r['eff_rank']:>7.1f}",flush=True)
    Path("out/b1_qwen_geometry.json").write_text(json.dumps(rows,indent=1))
    # summarize regime structure
    early=[r for r in rows if r["depth_frac"]<0.35]; late=[r for r in rows if r["depth_frac"]>0.7]
    print(f"\n  early cos mean={sum(r['cos'] for r in early)/len(early):+.3f}  "
          f"late cos mean={sum(r['cos'] for r in late)/len(late):+.3f}  "
          f"(Gemma: early~0, late~0.5 => three-regime if late>>early)",flush=True)
    print("RESULTS SAVED",flush=True)

if __name__=="__main__": main()
