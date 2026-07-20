"""SAE as a third steering basis at L12 (output-orthogonal early regime).

Find each swap concept's SAE feature from ACTIVATIONS (contrastive: mean feature
activation on concept-bearing contexts minus grand mean), then run the probe-swap
single-layer at L12 using SAE decoder directions (a_hat=bridge feature, b_hat=
target feature), strength 2, same preference-flip metric. Compare to jlens_L12
(53%) and unembed_L12 (10%); check the 14 items NEITHER j-lens nor unembed flipped
(complementarity prediction, Entry 3).

Writes out/sae_steer_results.json.
"""
import glob
import json
import re
from pathlib import Path

import torch
import transformers

import jlens
from jlens.hooks import ActivationRecorder
from sae_lens.saes.sae import SAE

MODEL = "unsloth/gemma-4-E2B-it"
LAYER = 12
STRENGTH = 2.0
TEMPLATES = [" An article about {w}", " I keep thinking about {w}",
             " The lecture was about {w}", " A story about {w}",
             " Here is some information about {w}"]


def newest_sae_dir():
    cands = [p for p in glob.glob("out/sae-l12/**/", recursive=True)
             if glob.glob(p + "*.safetensors")]
    return sorted(cands, key=lambda p: int(re.findall(r"(\d+)", p)[-1]))[-1]


def main():
    sae = SAE.load_from_disk(newest_sae_dir(), device="mps").to(torch.float32)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf, getattr(hf, "model", None)):
        for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, nm, None) is not None:
                setattr(owner, nm, None)
    model = jlens.from_hf(hf, tok)
    W_dec = sae.W_dec.detach().float().cpu()  # [d_sae, d]

    def tid(w):
        for v in (" " + w, w):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                return e[0]
        return None

    def l12_act_last(text):
        ids = model.encode(text, max_length=64)
        with torch.no_grad(), ActivationRecorder(model.layers, at=[LAYER]) as r:
            model.forward(ids)
        return r.activations[LAYER][0, -1].float()  # [d]

    # concept feature: contrastive top feature (concept contexts vs grand mean)
    items = json.load(open("data/experiments/probe-swap.json"))["items"]
    concepts = sorted({it[k] for it in items for k in ("intermediate", "swap_to")})
    prof = {}
    with torch.no_grad():
        allf = []
        for w in concepts:
            fs = []
            for t in TEMPLATES:
                a = l12_act_last(t.format(w=w)).to("mps")
                fs.append(sae.encode(a).detach().float().cpu())
            prof[w] = torch.stack(fs).mean(0)
            allf.append(prof[w])
        grand = torch.stack(allf).mean(0)
    feat = {w: int((prof[w] - grand).argmax()) for w in concepts}

    def sae_dir(w):
        v = W_dec[feat[w]]
        return v / v.norm()

    def forward_logits(prompt, a=None, b=None):
        ids = model.encode(prompt, max_length=256)
        h = []
        try:
            if a is not None:
                def hook(m, i, o):
                    x = o if torch.is_tensor(o) else o[0]
                    coef = (x.float() @ a.to(x.device)).unsqueeze(-1)
                    x = x + (coef * (STRENGTH * b - a).to(x.device)).to(x.dtype)
                    return x if torch.is_tensor(o) else (x, *o[1:])
                h.append(model.layers[LAYER].register_forward_hook(hook))
            with torch.no_grad():
                hid = model.forward(ids)
                hid = hid if torch.is_tensor(hid) else hid[0]
                return model.unembed(hid[:, -1])[0].float().cpu()
        finally:
            for x in h:
                x.remove()

    def wl(logits, w):
        best = None
        for v in (" " + w, w):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                x = logits[e[0]].item()
                best = x if best is None or x > best else best
        return best

    ps2 = {r["name"]: r for r in json.load(open("out/probe_swap2_results.json"))}
    alt = {r["name"]: r for r in json.load(open("out/probe_swap_altdirs_results.json"))}
    rows = []
    for idx, it in enumerate(items):
        p = it["prompt"].rstrip()
        if it["intermediate"] not in feat or it["swap_to"] not in feat:
            continue
        base = forward_logits(p)
        la, lb = wl(base, it["answer"]), wl(base, it["swap_answer"])
        if la is None or lb is None or la <= lb:
            continue
        logits = forward_logits(p, sae_dir(it["intermediate"]), sae_dir(it["swap_to"]))
        sa, sb = wl(logits, it["answer"]), wl(logits, it["swap_answer"])
        nm = it["name"]
        jl = ps2.get(nm, {}).get("workspace_L18-28@s2", {}).get("prefers_swap")
        un = alt.get(nm, {}).get("unembed")
        rows.append({"name": nm, "sae_flip": sb is not None and sb > sa,
                     "jl_flip": bool(jl), "un_flip": bool(un)})
        if (idx + 1) % 15 == 0:
            print(f"progress {idx+1}/{len(items)}", flush=True)

    n = len(rows)
    sae_f = sum(r["sae_flip"] for r in rows)
    neither = [r for r in rows if not r["jl_flip"] and not r["un_flip"]]
    sae_saves = sum(r["sae_flip"] for r in neither)
    print(f"\n=== SAE STEER at L12 (n={n}, s={STRENGTH:g}; refs jlens_L12~53%, "
          f"unembed_L12~10%)", flush=True)
    print(f"  SAE-feature swap flip rate: {sae_f}/{n} ({sae_f/n:.0%})", flush=True)
    print(f"  on the {len(neither)} items neither jlens nor unembed flipped: "
          f"SAE flips {sae_saves}", flush=True)
    Path("out/sae_steer_results.json").write_text(json.dumps(rows, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
