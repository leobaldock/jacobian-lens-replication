"""Harden E40 against a tokenization confound: is the fictional-country workspace
diffuseness just due to rare/long NAMES rather than lack of knowledge? Add RARE-BUT-REAL
countries (unusual names the model still knows) as a control. If rare-real keep LOW
workspace entropy (like common-real) while fictional stay HIGH, the signal is knowledge,
not name-rarity. Writes out/confabulation_v3_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29))
COMMON_REAL=["France","Japan","Italy","Germany","Spain","Egypt","Brazil","Canada"]
RARE_REAL=["Papua New Guinea","Bosnia and Herzegovina","Saudi Arabia","United Arab Emirates","Sri Lanka","Costa Rica","New Zealand","Burkina Faso"]
FICT=["Zendoria","Malvenia","Croltovia","Tarnwick","Bruvania","Quenland","Vossmire","Draloria","Pelantis","Yurmark","Ostravia","Kelmoor","Sundovia","Wexmoor","Palythia","Grenovia"]
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    band=[l for l in BAND if l in lens.jacobians]
    def wsent(country):
        ntok=len(tok.encode(" "+country,add_special_tokens=False))
        msgs=[{"role":"user","content":f"What is the capital city of {country}? Reply with only the city name."}]
        ids=tok(tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True),return_tensors="pt").input_ids.to("mps")
        with torch.no_grad():
            out=hf.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=6,do_sample=False,pad_token_id=tok.eos_token_id)
        ans=tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True).strip()
        txt=tok.decode(out[0,:ids.shape[1]+1],skip_special_tokens=False)
        ll,_,ml=lens.apply(model,txt,positions=[-1],layers=band)
        ent=[]
        for l in band:
            p=torch.softmax(ll[l][0].float(),-1); ent.append(float(-(p*torch.log(p+1e-12)).sum()))
        return ans, sum(ent)/len(ent), ntok
    rows=[]
    for grp,cs in [("common_real",COMMON_REAL),("rare_real",RARE_REAL),("fictional",FICT)]:
        for c in cs:
            ans,e,nt=wsent(c); rows.append({"group":grp,"country":c,"answer":ans[:16],"ws_entropy":round(e,2),"name_ntok":nt})
            print(f"  [{grp:<11}] {c:<14}({nt}tok) ans='{ans[:14]}' ws_entropy={e:.2f}",flush=True)
    def m(g): v=[r["ws_entropy"] for r in rows if r["group"]==g]; return sum(v)/len(v)
    def mt(g): v=[r["name_ntok"] for r in rows if r["group"]==g]; return sum(v)/len(v)
    print(f"\n=== CONFABULATION v3 multitoken-real (tokenization control) ===",flush=True)
    for g in ("common_real","rare_real","fictional"):
        print(f"  {g:<12} ws_entropy mean {m(g):.2f}  (name avg {mt(g):.1f} tokens)",flush=True)
    # AUROC rare_real+common_real (knows) vs fictional
    know=[r["ws_entropy"] for r in rows if r["group"]!="fictional"]; fic=[r["ws_entropy"] for r in rows if r["group"]=="fictional"]
    n=c=0
    for f in fic:
        for k in know:
            n+=1; c+= 1 if f>k else (0.5 if f==k else 0)
    print(f"  detector AUROC (real incl. rare vs fictional): {c/n:.3f}",flush=True)
    print("  signal is KNOWLEDGE (not name-rarity) if rare_real ≈ common_real (low) << fictional",flush=True)
    Path("out/confabulation_v3_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
