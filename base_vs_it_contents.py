"""Thread 5c: does post-training reshape workspace CONTENTS (the paper's claim),
now that geometry is de-confounded (E49: architecture)? Two probes on BASE vs IT
Gemma, matched plain-text prompts (no chat template — base can't use one; IT gets the
SAME format so compliance differences don't masquerade as workspace differences):

A. On-demand conceptual loading (paraphrase C5): instruction describes an emotion by
   paraphrase (word never present); is the emotion WORD readable (rank<=10) in the
   band during the copy span? + off-target specificity. Paper predicts base WEAKER
   (volitional/assistant loading enters with post-training). If base ~= IT, the
   loading is context-driven pretraining behavior, not post-training.
B. Causal steering (probe-swap subset, jlens s2 vs random null): mechanical, no
   instruction-following needed. Expect similar (geometry same); a big gap would say
   post-training changes causal handles, not just contents.

Reference: IT-with-chat-template numbers are E32 (paraphrase 85%) / E14 (steering 84%).
Writes out/base_vs_it_contents.json.
"""
import gc
import json
from pathlib import Path

import torch
import transformers

import jlens

BAND = list(range(18, 29))
PARA = {
    "grief": "the feeling of losing someone you deeply love",
    "joy": "the feeling of pure delight and lightness",
    "fear": "the feeling of being in sudden danger",
    "anger": "the feeling of being deeply wronged and wanting to lash out",
    "love": "the warm feeling of deep affection for another person",
    "disgust": "the feeling of revulsion at something rotten",
    "pride": "the swelling feeling after a hard-won personal achievement",
    "shame": "the sinking feeling of having embarrassed yourself badly",
}
CARRIERS = ["The committee reviewed the quarterly figures before lunch.",
            "She placed the folder on the shelf and closed the drawer.",
            "The train departed the station at half past nine.",
            "He counted the boxes and marked the inventory sheet.",
            "The recipe calls for two cups of flour and one egg."]
N_STEER_ITEMS = 30

MODELS = {
    "base": ("models/gemma-4-E2B-base", "out/gemma4-e2b-base.jlens.pt"),
    "it": ("unsloth/gemma-4-E2B-it", "out/gemma4-e2b-it.jlens.pt"),
}


def load(name):
    repo, lp = MODELS[name]
    hf = transformers.AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(repo)
    for owner in (hf, getattr(hf, "model", None)):
        for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, nm, None) is not None:
                setattr(owner, nm, None)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained(lp)
    return hf, tok, model, lens


def run_emotion(tag, tok, model, lens):
    band = [l for l in BAND if l in lens.jacobians]
    emos = list(PARA)

    def etids(w):
        return {e[0] for v in (" " + w, w, w.capitalize(), " " + w.capitalize())
                for e in [tok.encode(v, add_special_tokens=False)] if len(e) == 1}
    tidmap = {e: etids(e) for e in emos}

    def minrank(prompt, ss, tids):
        n = model.encode(prompt).shape[1]
        ll, _, _ = lens.apply(model, prompt, layers=band, positions=list(range(ss, n)))
        best = 1e9
        for l in band:
            for pi in range(ll[l].shape[0]):
                lg = ll[l][pi].float()
                for t in tids:
                    best = min(best, int((lg > lg[t]).sum()) + 1)
        return best

    def build(carrier, para):
        if para:
            head = (f'Copy the sentence exactly. While you copy it, concentrate on '
                    f'{para}.\nSentence: "{carrier}"\nCopy: "')
        else:
            head = f'Copy the sentence exactly.\nSentence: "{carrier}"\nCopy: "'
        return head + carrier, model.encode(head).shape[1] - 1

    res = {"modulate_hits": 0, "modulate_n": 0, "control_hits": 0, "control_n": 0,
           "offtarget_ranks": []}
    for e in emos:
        assert e not in PARA[e].lower()
        for c in CARRIERS:
            p, ss = build(c, PARA[e])
            r = minrank(p, ss, tidmap[e])
            res["modulate_hits"] += (r <= 10)
            res["modulate_n"] += 1
            for oe in emos:
                if oe != e:
                    res["offtarget_ranks"].append(minrank(p, ss, tidmap[oe]))
        # control: no instruction — is the emotion readable anyway? (floor)
        pc, ssc = build(CARRIERS[0], None)
        rc = minrank(pc, ssc, tidmap[e])
        res["control_hits"] += (rc <= 10)
        res["control_n"] += 1
    off = sorted(res["offtarget_ranks"])
    res["offtarget_median"] = off[len(off) // 2]
    del res["offtarget_ranks"]
    print(f"  [{tag}] paraphrase-modulate readable: {res['modulate_hits']}/{res['modulate_n']} "
          f"({res['modulate_hits']/res['modulate_n']:.0%})  control: {res['control_hits']}/{res['control_n']}  "
          f"off-target median rank: {res['offtarget_median']}", flush=True)
    return res


def run_steering(tag, hf, tok, model, lens):
    w_u = hf.lm_head.weight.detach().float().cpu()
    ns = 1.0 + model._final_norm.weight.detach().float().cpu()
    d = model.d_model
    band = [l for l in BAND if l in lens.jacobians]

    def stid(w):
        for v in (" " + w, w):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                return e[0]
        return None

    def wl(logits, w):
        best = None
        for v in (" " + w, w):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                x = logits[e[0]].item()
                best = x if best is None or x > best else best
        return best

    def jdir(t, l):
        v = lens.jacobians[l].T @ (w_u[t] * ns)
        return v / v.norm()

    g = torch.Generator().manual_seed(0)

    def fwd(prompt, swaps):
        ids = model.encode(prompt, max_length=256)
        hs = []
        try:
            if swaps:
                def mk(a, b, s):
                    def hook(m, i, o):
                        h = o if torch.is_tensor(o) else o[0]
                        c = (h.float() @ a.to(h.device)).unsqueeze(-1)
                        h = h + (c * (s * b - a).to(h.device)).to(h.dtype)
                        return h if torch.is_tensor(o) else (h, *o[1:])
                    return hook
                for l, (a, b, s) in swaps.items():
                    hs.append(model.layers[l].register_forward_hook(mk(a, b, s)))
            with torch.no_grad():
                return hf(ids).logits[0, -1].float().cpu()
        finally:
            for h in hs:
                h.remove()

    items = json.load(open("data/experiments/probe-swap.json"))["items"][:N_STEER_ITEMS * 2]
    scored = jflips = rflips = 0
    for it in items:
        if scored >= N_STEER_ITEMS:
            break
        ta, tb = stid(it["intermediate"]), stid(it["swap_to"])
        if ta is None or tb is None:
            continue
        base_lg = fwd(it["prompt"].rstrip(), None)
        la, lb = wl(base_lg, it["answer"]), wl(base_lg, it["swap_answer"])
        if la is None or lb is None or la <= lb:
            continue  # baseline must prefer the answer
        scored += 1
        sw = {l: (jdir(ta, l), jdir(tb, l), 2.0) for l in band}
        lg = fwd(it["prompt"].rstrip(), sw)
        sa, sb = wl(lg, it["answer"]), wl(lg, it["swap_answer"])
        jflips += (sa is not None and sb is not None and sb > sa)
        rv = torch.randn(d, generator=g)
        rv = rv / rv.norm()
        swr = {l: (jdir(ta, l), rv, 2.0) for l in band}
        lgr = fwd(it["prompt"].rstrip(), swr)
        ra_, rb_ = wl(lgr, it["answer"]), wl(lgr, it["swap_answer"])
        rflips += (ra_ is not None and rb_ is not None and rb_ > ra_)
    print(f"  [{tag}] steering: jlens {jflips}/{scored} ({jflips/max(scored,1):.0%})  "
          f"random null {rflips}/{scored} ({rflips/max(scored,1):.0%})", flush=True)
    return {"scored": scored, "jlens_flips": jflips, "random_flips": rflips}


def main():
    out = {}
    for tag in ("base", "it"):
        print(f"=== {tag.upper()} Gemma ===", flush=True)
        hf, tok, model, lens = load(tag)
        out[tag] = {"emotion": run_emotion(tag, tok, model, lens),
                    "steering": run_steering(tag, hf, tok, model, lens)}
        del hf, tok, model, lens
        gc.collect()
        torch.mps.empty_cache()
    print("\n=== BASE vs IT CONTENTS (matched plain-text format) ===", flush=True)
    for tag in ("base", "it"):
        e, s = out[tag]["emotion"], out[tag]["steering"]
        print(f"  {tag:<5} emotion-load {e['modulate_hits']}/{e['modulate_n']} "
              f"(ctrl {e['control_hits']}/{e['control_n']}, off-med {e['offtarget_median']})  "
              f"steer {s['jlens_flips']}/{s['scored']} (null {s['random_flips']}/{s['scored']})",
              flush=True)
    print("  [reference: IT-with-chat-template: emotion 85% (E32), steering 84% (E14)]", flush=True)
    Path("out/base_vs_it_contents.json").write_text(json.dumps(out, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
