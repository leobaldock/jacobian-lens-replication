"""Ignition via baseline-NORMALIZED logit-difference (fixes the g3-1b instrument
floor). The winner-fraction metric fails when a constant contextual prior outweighs
the blend signal (France > Germany at every alpha => no 0.5 crossing => pair
filtered). This metric cancels additive priors exactly:

  delta_l(alpha) = mean over carriers of [logit_A - logit_B] at layer l, position {W}
  s_l(alpha)     = (delta_l(alpha) - delta_l(0)) / (delta_l(1) - delta_l(0))
  width_l        = alpha(s=0.75) - alpha(s=0.25)   (linear mixing => ~0.5; step => small)

Per pair: median width over late-band layers with adequate signal
(|delta(1)-delta(0)| > 1.0 logit — tiny-signal layers are noise). Report mean over
coherent pairs + scrambled control.

Usage: python ignition_delta.py <size-key>   (keys from ignition_scale.CFG)
Writes out/ignition_delta_<key>.json.
"""
import glob
import json
import os
import sys
from pathlib import Path
from statistics import median

import torch
import transformers

import jlens
from ignition_scale import CFG, HUB

KEY = sys.argv[1]
ALPHAS = [round(a * 0.1, 2) for a in range(11)]
N_CARRIERS = 8
MIN_SIGNAL = 1.0  # logits


def cross(y, xs, ys):
    for i in range(len(ys) - 1):
        lo, hi = min(ys[i], ys[i + 1]), max(ys[i], ys[i + 1])
        if lo < y <= hi and ys[i + 1] != ys[i]:
            return xs[i] + (y - ys[i]) / (ys[i + 1] - ys[i]) * (xs[i + 1] - xs[i])
    return None


def main():
    repo, pat = CFG[KEY]
    lp = pat.split("LOCAL:", 1)[1] if pat.startswith("LOCAL:") else glob.glob(f"{HUB}/*/{pat}")[0]
    hf = transformers.AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(repo)
    for owner in (hf, getattr(hf, "model", None)):
        for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, nm, None) is not None:
                setattr(owner, nm, None)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained(lp)
    layers = sorted(lens.jacobians)
    nL = model.n_layers
    late0 = int(0.72 * (nL - 1))
    emb = hf.get_input_embeddings()
    data = json.load(open("data/experiments/ignition.json"))
    print(f"{KEY}: {repo} nL={nL} late>=L{late0}", flush=True)

    def stid(w):
        for v in (" " + w, w):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                return e[0]
        return None

    placeholder = ptid = None
    for cand in (" Sweden", " France", " Japan", " apple", " table"):
        e = tok.encode(cand, add_special_tokens=False)
        if len(e) == 1:
            placeholder, ptid = cand, e[0]
            break

    countries = data["countries_12"]
    pairs = [("country", countries[i], countries[(i + 1) % 12]) for i in range(12)]
    pairs += [("idiom", a, b) for a, b in data["idiom_pairs"][:4]]
    pairs += [("scrambled", a, b) for a, b in data["scrambled_pairs"][:4]]
    carriers = data["ctx_templates"][:N_CARRIERS]

    per_pair = []
    for kind, wa, wb in pairs:
        ta, tb = stid(wa), stid(wb)
        if ta is None or tb is None:
            continue
        ea, eb = emb.weight[ta].detach().clone(), emb.weight[tb].detach().clone()
        # delta[l][alpha] accumulated over carriers
        acc = {l: [0.0] * len(ALPHAS) for l in layers}
        used = 0
        for carrier in carriers:
            prompt = carrier.format(W=placeholder.strip())
            ids = model.encode(prompt)
            wp = (ids[0] == ptid).nonzero(as_tuple=True)[0]
            if len(wp) != 1:
                continue
            used += 1
            wp = int(wp[0])
            for ai, alpha in enumerate(ALPHAS):
                blend = (alpha * ea + (1 - alpha) * eb).to(emb.weight.dtype)

                def hook(m, i, o):
                    o = o.clone()
                    o[0, wp] = blend
                    return o

                h = emb.register_forward_hook(hook)
                try:
                    ll, _, _ = lens.apply(model, prompt, layers=layers, positions=[wp])
                finally:
                    h.remove()
                for l in layers:
                    v = ll[l][0].float()
                    acc[l][ai] += float(v[ta] - v[tb])
        if used == 0:
            continue
        widths = []
        for l in layers:
            if l < late0:
                continue
            d = [x / used for x in acc[l]]
            span = d[-1] - d[0]
            if abs(span) < MIN_SIGNAL:
                continue  # no usable signal at this layer
            s = [(x - d[0]) / span for x in d]
            a25, a75 = cross(0.25, ALPHAS, s), cross(0.75, ALPHAS, s)
            if a25 is None or a75 is None:
                continue
            widths.append(abs(a75 - a25))
        lw = median(widths) if widths else None
        per_pair.append({"kind": kind, "a": wa, "b": wb, "width": lw,
                         "n_layers": len(widths)})
        print(f"  {kind}:{wa}/{wb} width={None if lw is None else round(lw, 3)} "
              f"(n_layers={len(widths)})", flush=True)

    def agg(kinds):
        ws = [p["width"] for p in per_pair if p["kind"] in kinds and p["width"] is not None]
        return (round(sum(ws) / len(ws), 3), len(ws)) if ws else (None, 0)

    coh_w, coh_n = agg(("country", "idiom"))
    scr_w, scr_n = agg(("scrambled",))
    print(f"\n=== DELTA-IGNITION {KEY}: coherent width = {coh_w} (n={coh_n}); "
          f"scrambled = {scr_w} (n={scr_n}) ===", flush=True)
    print("(normalized logit-difference 25-75%; ~0.5 = linear mixing, small = step)", flush=True)
    Path(f"out/ignition_delta_{KEY}.json").write_text(json.dumps(
        {"key": KEY, "coherent_width": coh_w, "coherent_n": coh_n,
         "scrambled_width": scr_w, "per_pair": per_pair}, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
