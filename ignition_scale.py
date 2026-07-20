"""Ignition across scale, ROBUST metric (v2 of the runner). Tests whether concept
resolution sharpens with scale (supporting "scale buys ignition") or is gradual at
all scales (discrediting it).

Protocol (paper-faithful): {W} embedding = alpha*emb(A)+(1-alpha)*emb(B), alpha 0->1.
Readout metric = WINNER FRACTION: over carriers, the fraction where A (the alpha=1
concept) out-ranks B in the lens readout at {W}. Per (pair, layer) this is a curve in
alpha. A real transition rises from <0.5 (low alpha) to >0.5 (high alpha). Each pair
is aligned to ITS OWN threshold and we measure the 25%->75% transition WIDTH there:

  width ~0.5  => linear blend tracking (gradual, NO ignition)
  width <0.25 => sharp winner-take-all step (ignition)

Robust because winner-fraction is a bounded binary statistic and per-pair threshold
alignment avoids smearing pairs with different baseline asymmetries. Late-band width
per pair = median width over transitioning late-band layers; report mean across
coherent (country+idiom) pairs, plus a scrambled control.

Usage: python ignition_scale.py <size>  in {0.8B,1.7B,4B,8B}. One model/process.
Writes out/ignition_scale_<size>.json.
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

SIZE = sys.argv[1] if len(sys.argv) > 1 else "0.8B"
HUB = os.path.expanduser("~/.cache/huggingface/hub/models--neuronpedia--jacobian-lens/snapshots")
CFG = {
    # Gemma-2.3B included so its point uses the IDENTICAL metric (its old checkpoint
    # only stored averaged share, not per-carrier winner counts). Local lens path.
    "2.3B": ("unsloth/gemma-4-E2B-it", "LOCAL:out/gemma4-e2b-it.jlens.pt"),
    "2.3B-base": ("models/gemma-4-E2B-base", "LOCAL:out/gemma4-e2b-base.jlens.pt"),
    # Thread 6b/6c: dense-Gemma control + third family (fit via fit_small.py)
    "g3-1b": ("unsloth/gemma-3-1b-pt", "LOCAL:out/g3-1b.jlens.pt"),
    "llama-1b": ("unsloth/Llama-3.2-1B", "LOCAL:out/llama-1b.jlens.pt"),
    "0.8B": ("Qwen/Qwen3.5-0.8B", "qwen3.5-0.8b/*/*/Qwen3.5-0.8B_jacobian_lens.pt"),
    "1.7B": ("Qwen/Qwen3-1.7B", "qwen3-1.7b/*/*/Qwen3-1.7B_jacobian_lens.pt"),
    "4B": ("Qwen/Qwen3.5-4B", "qwen3.5-4b/*/*/Qwen3.5-4B_jacobian_lens.pt"),
    "8B": ("Qwen/Qwen3-8B", "qwen3-8b/*/*/Qwen3-8B_jacobian_lens.pt"),
}
ALPHAS = [round(a * 0.1, 2) for a in range(11)]  # 0,0.1,...,1.0
# reduced mode for slow models (8B swaps at the 24GB ceiling; full 20x8 protocol
# would take days): IG_REDUCED=1 -> 8 pairs x 4 carriers (~8x less work)
REDUCED = os.environ.get("IG_REDUCED") == "1"
N_CARRIERS = 4 if REDUCED else 8


def cross(y, xs, ys):
    """First alpha where the curve crosses level y (rising), linear-interpolated."""
    for i in range(len(ys) - 1):
        if ys[i] < y <= ys[i + 1] and ys[i + 1] != ys[i]:
            return xs[i] + (y - ys[i]) / (ys[i + 1] - ys[i]) * (xs[i + 1] - xs[i])
    return None


def width_of(winfrac):
    """25%->75% transition width for a rising winner-fraction curve, else None."""
    if winfrac[0] >= 0.5 or winfrac[-1] <= 0.5:
        return None  # not a clean low->high transition (baseline-saturated pair)
    a25, a75 = cross(0.25, ALPHAS, winfrac), cross(0.75, ALPHAS, winfrac)
    if a25 is None or a75 is None or a75 <= a25:
        return None
    return a75 - a25


def main():
    repo, pat = CFG[SIZE]
    lp = pat.split("LOCAL:", 1)[1] if pat.startswith("LOCAL:") else glob.glob(f"{HUB}/*/{pat}")[0]
    hf = transformers.AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(repo)
    # strip Gemma's vision/audio towers to save memory (text-only readout)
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
    print(f"{SIZE}: {repo} nL={nL} late-band>=L{late0}", flush=True)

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
    assert placeholder is not None

    countries = data["countries_12"]
    pairs = [("country", countries[i], countries[(i + 1) % 12]) for i in range(12)]
    pairs += [("idiom", a, b) for a, b in data["idiom_pairs"][:4]]
    pairs += [("scrambled", a, b) for a, b in data["scrambled_pairs"][:4]]
    if REDUCED:
        pairs = ([p for p in pairs if p[0] == "country"][:4]
                 + [p for p in pairs if p[0] == "idiom"][:2]
                 + [p for p in pairs if p[0] == "scrambled"][:2])
        print(f"REDUCED mode: {len(pairs)} pairs x {N_CARRIERS} carriers", flush=True)
    carriers = data["ctx_templates"][:N_CARRIERS]

    per_pair = []  # {kind, a, b, late_width, n_layers}
    for kind, wa, wb in pairs:
        ta, tb = stid(wa), stid(wb)
        if ta is None or tb is None:
            continue
        ea, eb = emb.weight[ta].detach().clone(), emb.weight[tb].detach().clone()
        # win[layer][alpha] = count of carriers where A(wa) out-ranks B(wb)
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
                    ra = int((v > v[ta]).sum())
                    rb = int((v > v[tb]).sum())
                    tot[l][ai] += 1
                    if ra < rb:  # A ranks better (smaller rank index)
                        win[l][ai] += 1
        # per-layer winner fraction, then late-band widths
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
    out = {"size": SIZE, "n_layers": nL, "late_band_from": late0,
           "coherent_late_width": coh_w, "coherent_n_pairs": coh_n,
           "scrambled_late_width": scr_w, "scrambled_n_pairs": scr_n,
           "per_pair": per_pair}
    Path(f"out/ignition_scale_{SIZE}.json").write_text(json.dumps(out, indent=1))
    print(f"\n=== IGNITION {SIZE}: coherent late-band 25-75%% width = {coh_w} "
          f"(n={coh_n} pairs); scrambled = {scr_w} (n={scr_n}) ===", flush=True)
    print("(width ~0.5 = gradual/linear; <0.25 = sharp step/ignition)", flush=True)
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
