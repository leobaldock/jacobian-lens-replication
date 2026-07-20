"""Tier 2 (E55 pre-registered): layer-RESOLVED ignition with the delta metric and
HELD-OUT-carrier thresholds. Fixes both tier-1 caveats:
  1. share-metric rank-crossing artifact -> delta = logit_A - logit_B (normalized),
     which moves smoothly under linear mixing and has no intrinsic steepness at
     crossings;
  2. threshold circularity -> per-pair threshold from carrier half A, sharpness
     measured on carrier half B.
Per (pair, layer): near-threshold max |ds/dalpha| (|alpha-t|<=0.15) vs far (>0.30)
on the half-B curve. Threshold-locked switching = near/far >> 1. Saves FULL curves.

Pre-registered reads (E55): (a) E2B locked switching at ~35% depth survives;
(b) sharp models (0.8B, llama-1b) show locking onset ~35-40% depth; (c) if the
paper's signature is universal, locking persists through their aligned band and
fades at the last layers.

Usage: python ignition_tier2.py <key in {2.3B,0.8B,llama-1b}>
Writes out/ignition_tier2_<key>.json.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers

import jlens
from ignition_scale import CFG, HUB

KEY = sys.argv[1]
ALPHAS = [round(a * 0.05, 2) for a in range(21)]
N_CARRIERS = 8  # split 4/4 into threshold-half and measure-half
MIN_SIGNAL = 1.0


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
    emb = hf.get_input_embeddings()
    data = json.load(open("data/experiments/ignition.json"))
    print(f"{KEY}: {repo} nL={nL}", flush=True)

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
    carriers = data["ctx_templates"][:N_CARRIERS]
    halfA, halfB = carriers[0::2], carriers[1::2]

    results = {"key": KEY, "n_layers": nL, "alphas": ALPHAS, "pairs": {}}
    for kind, wa, wb in pairs:
        ta, tb = stid(wa), stid(wb)
        if ta is None or tb is None:
            continue
        ea, eb = emb.weight[ta].detach().clone(), emb.weight[tb].detach().clone()

        def collect(carrier_set):
            acc = {l: np.zeros(len(ALPHAS)) for l in layers}
            used = 0
            for carrier in carrier_set:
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
            return acc, used

        accA, usedA = collect(halfA)
        accB, usedB = collect(halfB)
        if usedA == 0 or usedB == 0:
            continue

        # threshold from half A: normalized mean curve over adequate-signal layers
        curvesA = {}
        for l in layers:
            d = accA[l] / usedA
            span = d[-1] - d[0]
            if abs(span) >= MIN_SIGNAL:
                curvesA[l] = (d - d[0]) / span
        if not curvesA:
            print(f"  {kind}:{wa}/{wb} no-signal, skip", flush=True)
            continue
        meanA = np.mean(list(curvesA.values()), axis=0)
        t = cross(0.5, ALPHAS, meanA)
        if t is None:
            print(f"  {kind}:{wa}/{wb} no threshold crossing on half A, skip", flush=True)
            continue

        # per-layer near/far locking on half B
        per_layer = {}
        for l in layers:
            d = accB[l] / usedB
            span = d[-1] - d[0]
            if abs(span) < MIN_SIGNAL:
                continue
            s = (d - d[0]) / span
            sl = np.abs(np.diff(s) / 0.05)
            mids = (np.array(ALPHAS[:-1]) + np.array(ALPHAS[1:])) / 2
            mn = np.abs(mids - t) <= 0.15
            mf = np.abs(mids - t) > 0.30
            near = float(np.max(sl[mn])) if mn.sum() >= 2 else None
            far = float(np.max(sl[mf])) if mf.sum() >= 2 else None
            per_layer[l] = {"curve": [round(x, 4) for x in s], "near": near, "far": far}
        results["pairs"][f"{kind}:{wa}/{wb}"] = {
            "kind": kind, "threshold_haA": round(t, 3), "layers": per_layer}
        print(f"  {kind}:{wa}/{wb} t={t:.2f} layers-with-signal={len(per_layer)}", flush=True)

    # summary: per-layer median near/far ratio across coherent pairs
    ratio_prof = {}
    for l in layers:
        rs = []
        for rec in results["pairs"].values():
            pl = rec["layers"].get(l) or rec["layers"].get(str(l))
            if pl and pl["near"] and pl["far"] and pl["far"] > 0:
                rs.append(pl["near"] / pl["far"])
        if rs:
            ratio_prof[l] = round(float(np.median(rs)), 2)
    results["locking_ratio_profile"] = ratio_prof
    locked = [l for l, r in ratio_prof.items() if r > 1.5]
    print(f"\n=== TIER2 {KEY}: threshold-LOCKED layers (near/far>1.5): {locked} ===", flush=True)
    print("  profile:", {f"L{l}": r for l, r in sorted(ratio_prof.items())}, flush=True)
    if locked:
        print(f"  locking onset depth: {min(locked) / (nL - 1):.2f}", flush=True)
    Path(f"out/ignition_tier2_{KEY}.json").write_text(json.dumps(results, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
