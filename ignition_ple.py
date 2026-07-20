"""Thread 6a: PLE-blend ignition control on Gemma-4-E2B-it.

Gemma-4 injects PER-LAYER embeddings: every decoder layer receives a fresh input
keyed to the TOKEN ID via embed_tokens_per_layer (gated in: per_layer_input_gate *
per_layer_input -> per_layer_projection). Our E45/E48 ignition runs blended ONLY the
layer-0 embedding, so the placeholder token's identity kept being re-injected at all
35 layers — plausibly anchoring the readout and smearing the alpha-transition
(Qwen has no PLE; its blend is pure). This control blends BOTH paths:
  emb(W)      <- alpha*emb(A)      + (1-alpha)*emb(B)
  emb_PLE(W)  <- alpha*emb_PLE(A)  + (1-alpha)*emb_PLE(B)
Same winner-fraction 25-75% width metric as ignition_scale.py, full 20-pair protocol.

Pre-registered reads:
  width drops to ~Qwen's 0.08  => Gemma's "gradual ignition" was a PROTOCOL ARTIFACT
    (PLE anchoring); retract the E48 family-dynamics contrast, reframe as a methods
    finding: input-blend ignition probes are invalid on PLE models unless all input
    paths are blended.
  width stays ~0.36            => gradualness is real dynamics; family contrast stands
    (and PLE anchoring is not the mechanism).
Reference: IT-Gemma blend-embed-only width = 0.355 (E48), base 0.405 (E49),
Qwen base 0.8/1.7/4B ~0.08.
Writes out/ignition_ple_results.json.
"""
import json
from pathlib import Path
from statistics import median

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
LENS = "out/gemma4-e2b-it.jlens.pt"
ALPHAS = [round(a * 0.1, 2) for a in range(11)]
N_CARRIERS = 8


def cross(y, xs, ys):
    for i in range(len(ys) - 1):
        if ys[i] < y <= ys[i + 1] and ys[i + 1] != ys[i]:
            return xs[i] + (y - ys[i]) / (ys[i + 1] - ys[i]) * (xs[i + 1] - xs[i])
    return None


def width_of(wf):
    if wf[0] >= 0.5 or wf[-1] <= 0.5:
        return None
    a25, a75 = cross(0.25, ALPHAS, wf), cross(0.75, ALPHAS, wf)
    if a25 is None or a75 is None or a75 <= a25:
        return None
    return a75 - a25


def main():
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf, getattr(hf, "model", None)):
        for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, nm, None) is not None:
                setattr(owner, nm, None)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained(LENS)
    layers = sorted(lens.jacobians)
    nL = model.n_layers
    late0 = int(0.72 * (nL - 1))
    emb = hf.get_input_embeddings()
    # per-layer embedding module (the PLE path)
    if hasattr(hf, "get_per_layer_input_embeddings"):
        ple = hf.get_per_layer_input_embeddings()
    else:
        ple = hf.model.embed_tokens_per_layer
    ple_vocab = ple.weight.shape[0]
    print(f"PLE module: weight {tuple(ple.weight.shape)} (vocab {ple_vocab})", flush=True)
    data = json.load(open("data/experiments/ignition.json"))

    def stid(w):
        for v in (" " + w, w):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                return e[0]
        return None

    placeholder = ptid = None
    for cand in (" Sweden", " France", " Japan", " apple", " table"):
        e = tok.encode(cand, add_special_tokens=False)
        if len(e) == 1 and e[0] < ple_vocab:
            placeholder, ptid = cand, e[0]
            break
    assert placeholder is not None

    countries = data["countries_12"]
    pairs = [("country", countries[i], countries[(i + 1) % 12]) for i in range(12)]
    pairs += [("idiom", a, b) for a, b in data["idiom_pairs"][:4]]
    pairs += [("scrambled", a, b) for a, b in data["scrambled_pairs"][:4]]
    carriers = data["ctx_templates"][:N_CARRIERS]

    per_pair = []
    for kind, wa, wb in pairs:
        ta, tb = stid(wa), stid(wb)
        if ta is None or tb is None or ta >= ple_vocab or tb >= ple_vocab:
            continue
        ea, eb = emb.weight[ta].detach().clone(), emb.weight[tb].detach().clone()
        pa, pb = ple.weight[ta].detach().clone(), ple.weight[tb].detach().clone()
        win = {l: [0] * len(ALPHAS) for l in layers}
        tot = {l: [0] * len(ALPHAS) for l in layers}
        for carrier in carriers:
            prompt = carrier.format(W=placeholder.strip())
            ids = model.encode(prompt)
            wp = (ids[0] == ptid).nonzero(as_tuple=True)[0]
            if len(wp) != 1:
                continue
            wp = int(wp[0])
            for ai, alpha in enumerate(ALPHAS):
                eblend = (alpha * ea + (1 - alpha) * eb).to(emb.weight.dtype)
                pblend = (alpha * pa + (1 - alpha) * pb).to(ple.weight.dtype)

                def ehook(m, i, o):
                    o = o.clone()
                    o[0, wp] = eblend
                    return o

                def phook(m, i, o):
                    o = o.clone()
                    o[0, wp] = pblend
                    return o

                h1 = emb.register_forward_hook(ehook)
                h2 = ple.register_forward_hook(phook)
                try:
                    ll, _, _ = lens.apply(model, prompt, layers=layers, positions=[wp])
                finally:
                    h1.remove()
                    h2.remove()
                for l in layers:
                    v = ll[l][0].float()
                    ra = int((v > v[ta]).sum())
                    rb = int((v > v[tb]).sum())
                    tot[l][ai] += 1
                    if ra < rb:
                        win[l][ai] += 1
        late_widths = []
        for l in layers:
            if l < late0 or min(tot[l]) == 0:
                continue
            wf = [win[l][ai] / tot[l][ai] for ai in range(len(ALPHAS))]
            w = width_of(wf)
            if w is not None:
                late_widths.append(w)
        lw = median(late_widths) if late_widths else None
        per_pair.append({"kind": kind, "a": wa, "b": wb, "late_width": lw,
                         "n_layers": len(late_widths)})
        print(f"  {kind}:{wa}/{wb} late_width={lw} (n_layers={len(late_widths)})", flush=True)

    def agg(kinds):
        ws = [p["late_width"] for p in per_pair
              if p["kind"] in kinds and p["late_width"] is not None]
        return (round(sum(ws) / len(ws), 3), len(ws)) if ws else (None, 0)

    coh_w, coh_n = agg(("country", "idiom"))
    scr_w, scr_n = agg(("scrambled",))
    print(f"\n=== IGNITION 2.3B-it, BOTH-PATH BLEND (PLE control): coherent width = "
          f"{coh_w} (n={coh_n}); scrambled = {scr_w} ===", flush=True)
    print("  [embed-only blend reference: IT 0.355 / base 0.405 / Qwen ~0.08]", flush=True)
    verdict = ("ARTIFACT: PLE anchoring caused the gradualness — width collapsed toward Qwen"
               if coh_w is not None and coh_w < 0.18 else
               "REAL DYNAMICS: gradualness survives both-path blending — family contrast stands")
    print(f"  verdict: {verdict}", flush=True)
    Path("out/ignition_ple_results.json").write_text(json.dumps(
        {"coherent_width": coh_w, "coherent_n": coh_n, "scrambled_width": scr_w,
         "per_pair": per_pair, "verdict": verdict}, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
