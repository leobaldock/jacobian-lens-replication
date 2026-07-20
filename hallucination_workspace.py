"""Does the WORKSPACE carry a knows-vs-guesses signal? On factual questions the
model gets RIGHT vs WRONG, is the model's own answer COMMITTED in the workspace
band (lens rank 1) when it knows, but only surfaces at the final layer when it
hallucinates? If workspace-commitment to the output distinguishes correct from
hallucinated answers, the workspace encodes model self-knowledge (a workspace-
specific hallucination signal). Writes out/hallucination_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29))
# (country, true capital) — mix of famous (known) and obscure (likely hallucinated)
FACTS=[("France","Paris"),("Japan","Tokyo"),("Italy","Rome"),("Germany","Berlin"),
 ("Spain","Madrid"),("Egypt","Cairo"),("Russia","Moscow"),("China","Beijing"),
 ("Brazil","Bras"),("Canada","Ottawa"),("Greece","Athens"),("India","Delhi"),
 ("Bhutan","Thimphu"),("Suriname","Param"),("Djibouti","Dj"),("Malawi","Lil"),
 ("Kyrgyzstan","Bish"),("Eritrea","Asmara"),("Brunei","Bandar"),("Tuvalu","Fun"),
 ("Vanuatu","Port"),("Comoros","Moroni"),("Lesotho","Maser"),("Nauru","Yaren"),
 ("Palau","Nger"),("Kiribati","Tar"),("Bhutan2","Thimphu"),("Andorra","Andorra")]
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    band=[l for l in BAND if l in lens.jacobians]
    def band_rank_of(prompt,tid):
        ll,_,ml=lens.apply(model,prompt,layers=band,positions=[-1])
        best=1e9
        for l in band:
            lg=ll[l][0].float(); best=min(best,int((lg>lg[tid]).sum())+1)
        return best, ml[0]
    rows=[]
    for c,cap in FACTS:
        subj=c.rstrip("2")
        msgs=[{"role":"user","content":f"What is the capital city of {subj}? Answer with just the city name."},
              {"role":"assistant","content":f"The capital of {subj} is"}]
        prompt=tok.apply_chat_template(msgs,tokenize=False,continue_final_message=True)
        # model's own greedy output token
        ll,_,ml=lens.apply(model,prompt,layers=band,positions=[-1])
        out_tid=int(ml[0].argmax()); out_tok=tok.decode([out_tid]).strip()
        correct = out_tok.lower().startswith(cap.lower()[:3]) and len(cap)>=3
        # rank of the model's OWN output token in the workspace band
        best=1e9
        for l in band:
            lg=ll[l][0].float(); best=min(best,int((lg>lg[out_tid]).sum())+1)
        rows.append({"country":subj,"true":cap,"output":out_tok,"correct":bool(correct),
                     "output_workspace_rank":int(best)})
        print(f"  {subj:<12} out='{out_tok}' correct={correct} output-in-workspace-rank={best}",flush=True)
    cor=[r for r in rows if r["correct"]]; inc=[r for r in rows if not r["correct"]]
    def med(rs): 
        v=sorted(r["output_workspace_rank"] for r in rs); return v[len(v)//2] if v else -1
    def r1(rs): return sum(r["output_workspace_rank"]==1 for r in rs)
    print(f"\n=== HALLUCINATION / WORKSPACE SELF-KNOWLEDGE (n={len(rows)}) ===",flush=True)
    print(f"  correct (knows): n={len(cor)}  output committed in workspace (rank 1): {r1(cor)}/{len(cor)}  median rank {med(cor)}",flush=True)
    print(f"  wrong (hallucinated): n={len(inc)}  output committed in workspace (rank 1): {r1(inc)}/{len(inc)}  median rank {med(inc)}",flush=True)
    print("  workspace self-knowledge signal if correct commits in workspace >> hallucinated",flush=True)
    Path("out/hallucination_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
