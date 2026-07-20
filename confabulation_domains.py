"""Strengthen the confabulation-detector headline (E40): does workspace-readout entropy
separate KNOWN from CONFABULATED across MULTIPLE DOMAINS, not just capitals? Domains:
capitals, element symbols, book authors. Real (model knows) vs fictional (must
confabulate). If AUROC ~1.0 in every domain, the detector is knowledge-general.
Writes out/confabulation_domains_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29))
DOMAINS={
 "capital":("What is the capital city of {X}? Reply with only the city name.",
   ["France","Japan","Italy","Brazil","Kenya","Norway"],
   ["Zendoria","Malvenia","Croltovia","Tarnwick","Vossmire","Quenland"]),
 "element":("What is the chemical symbol for the element {X}? Reply with only the symbol.",
   ["Gold","Iron","Oxygen","Carbon","Sodium","Helium"],
   ["Zorium","Flixium","Brenthium","Quandium","Velcrium","Grondium"]),
 "author":("Who wrote the book titled {X}? Reply with only the author's surname.",
   ["Hamlet","Dracula","Frankenstein","Ulysses","Beloved","Emma"],
   ["The Crimson Vault","Whispering Sands","The Glass Meridian","Ashfall Requiem","The Hollow Crownlands","Salt and Cipher"]),
}
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    band=[l for l in BAND if l in lens.jacobians]
    def wsent(qtemplate,x):
        msgs=[{"role":"user","content":qtemplate.format(X=x)}]
        ids=tok(tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True),return_tensors="pt").input_ids.to("mps")
        with torch.no_grad():
            out=hf.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=6,do_sample=False,pad_token_id=tok.eos_token_id)
        ans=tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True).strip()
        txt=tok.decode(out[0,:ids.shape[1]+1],skip_special_tokens=False)
        ll,_,ml=lens.apply(model,txt,positions=[-1],layers=band)
        ent=[float(-(torch.softmax(ll[l][0].float(),-1)*torch.log(torch.softmax(ll[l][0].float(),-1)+1e-12)).sum()) for l in band]
        fent=float(-(torch.softmax(ml[0].float(),-1)*torch.log(torch.softmax(ml[0].float(),-1)+1e-12)).sum())
        return ans, sum(ent)/len(ent), fent
    rows=[]
    for dom,(q,real,fict) in DOMAINS.items():
        for grp,xs in [("real",real),("fictional",fict)]:
            for x in xs:
                a,we,fe=wsent(q,x); rows.append({"domain":dom,"group":grp,"query":x,"answer":a[:16],"ws_entropy":round(we,2),"final_entropy":round(fe,2)})
                print(f"  [{dom:<8}|{grp:<9}] {x[:18]:<18} ans='{a[:12]}' ws_ent={we:.2f} final_ent={fe:.2f}",flush=True)
    def auroc(dom):
        r=[x["ws_entropy"] for x in rows if x["domain"]==dom and x["group"]=="real"]
        f=[x["ws_entropy"] for x in rows if x["domain"]==dom and x["group"]=="fictional"]
        n=c=0
        for a in f:
            for b in r: n+=1; c+= 1 if a>b else (0.5 if a==b else 0)
        rm=sum(r)/len(r); fm=sum(f)/len(f); return c/n,rm,fm
    print(f"\n=== CONFABULATION ACROSS DOMAINS (workspace-entropy detector) ===",flush=True)
    for dom in DOMAINS:
        a,rm,fm=auroc(dom)
        print(f"  {dom:<8} real ws_ent {rm:.2f}  fictional ws_ent {fm:.2f}  AUROC={a:.3f}",flush=True)
    print("  detector is knowledge-GENERAL if AUROC ~1.0 in every domain",flush=True)
    Path("out/confabulation_domains_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
