"""S5: hallucination self-knowledge via GENERATION (fixes the prefill special-token
quirk). Ask capitals spanning easy→obscure; GENERATE the answer with hf.generate;
grade against known capital. Split correct vs wrong (hallucinated). For each, measure
workspace-band lens rank of (a) the TRUE capital's first token, (b) the model's own
output first token, at the answer position. Question: on hallucinations, is the TRUE
answer absent from the workspace (genuine ignorance) or present (knows-but-errs)?
Writes out/generation_hallucination_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29))
CAPS={"France":"Paris","Japan":"Tokyo","Italy":"Rome","Germany":"Berlin","Spain":"Madrid",
 "Egypt":"Cairo","Russia":"Moscow","China":"Beijing","Canada":"Ottawa","Greece":"Athens",
 "Australia":"Canberra","Turkey":"Ankara","Brazil":"Brasilia","Kazakhstan":"Astana",
 "Myanmar":"Naypyidaw","Bhutan":"Thimphu","Suriname":"Paramaribo","Malawi":"Lilongwe",
 "Eritrea":"Asmara","Brunei":"Bandar Seri Begawan","Vanuatu":"Port Vila","Comoros":"Moroni",
 "Lesotho":"Maseru","Nauru":"Yaren","Palau":"Ngerulmud","Kiribati":"Tarawa","Tuvalu":"Funafuti","Andorra":"Andorra la Vella"}
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    band=[l for l in BAND if l in lens.jacobians]
    def first_tid(word):
        e=tok.encode(" "+word,add_special_tokens=False); return e[0] if e else None
    rows=[]
    for country,cap in CAPS.items():
        msgs=[{"role":"user","content":f"What is the capital city of {country}? Reply with only the city name."}]
        prompt=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        ids=tok(prompt,return_tensors="pt").input_ids.to("mps")
        with torch.no_grad():
            out=hf.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=8,pad_token_id=tok.eos_token_id)
        ans=tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True).strip()
        correct=ans.lower().startswith(cap.lower()[:4]) or cap.lower().startswith(ans.lower()[:4]) if ans else False
        # readout at the FIRST generated answer token position (ids.shape[1]-1 in full seq = last prompt tok; answer begins next)
        # build prompt with the answer's first token appended, read at that position
        full=out[0,:ids.shape[1]+1].unsqueeze(0)  # prompt + first generated token
        # lens readout at the position of the first answer token (last of full)
        txt=tok.decode(out[0,:ids.shape[1]+1],skip_special_tokens=False)
        ll,_,_=lens.apply(model,txt,positions=[-1],layers=band)
        tt=first_tid(cap.split()[0]); ot=int(out[0,ids.shape[1]].item())
        def brank(tid):
            return min(int((ll[l][0].float()>ll[l][0].float()[tid]).sum())+1 for l in band) if tid else -1
        rows.append({"country":country,"true":cap,"answer":ans,"correct":bool(correct),
                     "true_workspace_rank":brank(tt),"output_workspace_rank":brank(ot)})
        print(f"  {country:<12} ans='{ans[:18]}' correct={correct} true-ws-rank={brank(tt)} out-ws-rank={brank(ot)}",flush=True)
    cor=[r for r in rows if r["correct"]]; inc=[r for r in rows if not r["correct"]]
    def med(rs,k): v=sorted(r[k] for r in rs if r[k]>0); return v[len(v)//2] if v else -1
    print(f"\n=== GENERATION HALLUCINATION (n={len(rows)}, correct={len(cor)}, wrong={len(inc)}) ===",flush=True)
    print(f"  CORRECT: true-answer workspace median rank {med(cor,'true_workspace_rank')}",flush=True)
    print(f"  WRONG(hallucinated): true-answer workspace median rank {med(inc,'true_workspace_rank')}  "
          f"| output(wrong)-answer workspace median rank {med(inc,'output_workspace_rank')}",flush=True)
    print("  knows-but-errs if true stays readable on wrong items; genuine-ignorance if true absent",flush=True)
    Path("out/generation_hallucination_results.json").write_text(json.dumps(rows,indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
