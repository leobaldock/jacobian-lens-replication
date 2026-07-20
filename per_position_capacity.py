"""S4: is workspace capacity ~1-2 a single PARALLEL slot or a SERIAL workspace that
rotates concepts across token positions? Hold k=3 concepts; at EACH token position
in the span record which are readable (rank<=10). per-position count = parallel
capacity; distinct-across-positions = serial breadth. Single-slot: per-pos~1 AND
distinct~1. Serial: per-pos~1 but distinct>1. Parallel: per-pos>1.
Writes out/per_position_capacity_results.json.
"""
import json
from pathlib import Path
import torch, transformers, jlens
MODEL="unsloth/gemma-4-E2B-it"; BAND=list(range(18,29))
TRIPLES=[["oceans","tigers","planets"],["mountains","guitars","castles"],
 ["rivers","diamonds","comets"],["forests","engines","temples"],
 ["harbors","violins","glaciers"],["deserts","eagles","cathedrals"]]
CARRIER="The committee reviewed the quarterly figures before lunch and then left."
def main():
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).to("mps")
    tok=transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf,getattr(hf,'model',None)):
        for nm in ("vision_tower","audio_tower","multi_modal_projector"):
            if owner is not None and getattr(owner,nm,None) is not None: setattr(owner,nm,None)
    model=jlens.from_hf(hf,tok); lens=jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    band=[l for l in BAND if l in lens.jacobians]
    def tids(w):
        s=set()
        for v in (" "+w,w,w.capitalize(),w.rstrip('s'),' '+w.rstrip('s')):
            e=tok.encode(v,add_special_tokens=False)
            if len(e)==1: s.add(e[0])
        return s
    def build(concepts):
        instr=f'Write the sentence "{CARRIER}". While writing, concentrate on {", ".join(concepts)}. Output only the sentence.'
        pre=tok.apply_chat_template([{"role":"user","content":instr},{"role":"assistant","content":CARRIER}],tokenize=False,continue_final_message=True)
        head=tok.apply_chat_template([{"role":"user","content":instr}],tokenize=False,add_generation_prompt=True)
        return pre, model.encode(head).shape[1]-1
    per_pos_counts=[]; distinct_counts=[]
    for concepts in TRIPLES:
        ct=[tids(c) for c in concepts]
        p,ss=build(concepts); n=model.encode(p).shape[1]; pos=list(range(ss,n))
        ll,_,_=lens.apply(model,p,layers=band,positions=pos)
        readable_by_pos=[]  # list over positions of set of concept-indices readable
        for pi in range(len(pos)):
            rd=set()
            for ci,ts in enumerate(ct):
                # readable at this position if any band layer has it rank<=10
                if any(any(int((ll[l][pi].float()>ll[l][pi].float()[t]).sum())+1<=10 for t in ts) for l in band):
                    rd.add(ci)
            readable_by_pos.append(rd)
        per_pos=sum(len(r) for r in readable_by_pos)/max(len(readable_by_pos),1)
        distinct=len(set().union(*readable_by_pos)) if readable_by_pos else 0
        per_pos_counts.append(per_pos); distinct_counts.append(distinct)
        print(f"  {concepts}: per-position readable={per_pos:.2f}/3  distinct-across-positions={distinct}/3",flush=True)
    mp=sum(per_pos_counts)/len(per_pos_counts); md=sum(distinct_counts)/len(distinct_counts)
    print(f"\n=== PER-POSITION CAPACITY (k=3, n={len(TRIPLES)}) ===",flush=True)
    print(f"  mean per-position parallel count: {mp:.2f}/3",flush=True)
    print(f"  mean distinct-across-positions: {md:.2f}/3",flush=True)
    verdict = "PARALLEL (multi-slot)" if mp>1.5 else ("SERIAL (rotates)" if md>mp+0.5 else "SINGLE-SLOT")
    print(f"  verdict: {verdict}",flush=True)
    Path("out/per_position_capacity_results.json").write_text(json.dumps({"per_pos":per_pos_counts,"distinct":distinct_counts,"mean_per_pos":mp,"mean_distinct":md},indent=1))
    print("RESULTS SAVED",flush=True)
if __name__=="__main__": main()
