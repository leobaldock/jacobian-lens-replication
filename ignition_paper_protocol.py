"""Paper-faithful ignition analysis (tier 1, offline): re-analyze the E2B ignition
checkpoint with the PAPER's method instead of our late-band variants.

Paper protocol (per the shipped README + paper): a pair's threshold is the alpha
where A's reciprocal-rank share crosses 0.5; figures are (a) share heatmap over
layer x (alpha - threshold), (b) per-layer 10->90 transition width, (c) share
histogram at threshold. Signature in Claude: sharpness appears AT workspace onset,
persists THROUGH the workspace, disappears early AND late.

Question here: layer-RESOLVED, where does whatever sharpness Gemma-E2B has live,
relative to the aligned-band onset (L24)? Writes out/ignition_paper_e2b.json and
figs/F6_ignition_paper_protocol.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ALPHAS = np.array([round(a * 0.05, 2) for a in range(21)])
ONSET = 24  # aligned-band onset in Gemma-E2B (L24 of 0-34)


def cross(y, xs, ys):
    for i in range(len(ys) - 1):
        lo, hi = ys[i], ys[i + 1]
        if lo < y <= hi and hi != lo:
            return xs[i] + (y - lo) / (hi - lo) * (xs[i + 1] - xs[i])
    return None


def main():
    d = json.load(open("out/ignition_v2_ckpt.json"))
    pairs = d.get("pairs", d)
    # orient every pair's share so A wins at alpha=1, per layer
    per_pair = {}
    for key, rec in pairs.items():
        if rec.get("skipped") or rec.get("kind") not in ("country", "idiom"):
            continue
        curves = {}
        for lstr, row in rec["layers"].items():
            s = np.array(row["share"], dtype=float)
            if s[-1] < s[0]:
                s = 1 - s
            curves[int(lstr)] = s
        per_pair[key] = curves

    layers = sorted(next(iter(per_pair.values())).keys())

    # PAPER STEP 1: per-pair threshold = alpha where share crosses 0.5, using the
    # pair's most-responsive layer band (mean share over layers with rise > 0.25;
    # falls back to the single max-rise layer). Pairs with no crossing are dropped
    # and counted.
    thresholds = {}
    dropped = 0
    for key, curves in per_pair.items():
        rises = {l: c[-1] - c[0] for l, c in curves.items()}
        good = [l for l, r in rises.items() if r > 0.25]
        if not good:
            good = [max(rises, key=rises.get)]
        mean_curve = np.mean([curves[l] for l in good], axis=0)
        t = cross(0.5, ALPHAS, mean_curve)
        if t is None:
            dropped += 1
            continue
        thresholds[key] = t

    # PAPER STEP 2: heatmap over layer x (alpha - threshold), mean share across pairs
    rel_bins = np.arange(-0.5, 0.525, 0.05)
    heat = np.full((len(layers), len(rel_bins)), np.nan)
    for li, l in enumerate(layers):
        acc = np.zeros(len(rel_bins))
        cnt = np.zeros(len(rel_bins))
        for key, t in thresholds.items():
            rel = ALPHAS - t
            s = per_pair[key][l]
            for bi, b in enumerate(rel_bins):
                m = np.abs(rel - b) <= 0.025
                if m.any():
                    acc[bi] += s[m].mean()
                    cnt[bi] += 1
        heat[li] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)

    # PAPER STEP 3: per-layer sharpness. Use the threshold-aligned mean curve's
    # max local slope (per unit alpha); ALSO 10->90 width where the curve spans it.
    slope = []
    width = []
    for li, l in enumerate(layers):
        c = heat[li]
        ok = ~np.isnan(c)
        xs, ys = rel_bins[ok], c[ok]
        if len(xs) < 3:
            slope.append(np.nan)
            width.append(None)
            continue
        sl = np.max(np.abs(np.diff(ys) / np.diff(xs)))
        slope.append(float(sl))
        a10, a90 = cross(0.30, xs, ys), cross(0.70, xs, ys)  # 30/70 (share rarely spans 10/90)
        width.append(round(a90 - a10, 3) if a10 is not None and a90 is not None and a90 > a10 else None)

    out = {"n_pairs": len(thresholds), "n_dropped": dropped,
           "thresholds": {k: round(v, 3) for k, v in thresholds.items()},
           "layers": layers,
           "per_layer_max_slope": [round(s, 2) if not np.isnan(s) else None for s in slope],
           "per_layer_3070_width": width}
    Path("out/ignition_paper_e2b.json").write_text(json.dumps(out, indent=1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4),
                                   gridspec_kw={"width_ratios": [1.4, 1]})
    im = ax1.imshow(heat, aspect="auto", origin="lower", cmap="RdBu_r",
                    vmin=0.2, vmax=0.8,
                    extent=[rel_bins[0], rel_bins[-1], layers[0], layers[-1]])
    ax1.axhline(ONSET, color="black", ls="--", lw=1)
    ax1.text(rel_bins[0] + 0.02, ONSET + 0.5, "aligned-band onset L24", fontsize=8)
    ax1.axhline(13, color="gray", ls=":", lw=1)
    ax1.text(rel_bins[0] + 0.02, 13.5, "dead zone starts L13", fontsize=8, color="gray")
    ax1.set_xlabel("alpha - pair threshold")
    ax1.set_ylabel("layer")
    ax1.set_title("Gemma-E2B: share heatmap, paper protocol", loc="left", fontsize=10)
    fig.colorbar(im, ax=ax1, label="mean share of concept A")
    ax2.plot(slope, layers, "o-", ms=3, color="#1d4ed8")
    ax2.axhline(ONSET, color="black", ls="--", lw=1)
    ax2.axhline(13, color="gray", ls=":", lw=1)
    ax2.set_xlabel("max local slope at threshold (sharpness)")
    ax2.set_title("Per-layer sharpness profile", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig("figs/F6_ignition_paper_protocol.png", dpi=200)

    # console read
    print(f"pairs used {len(thresholds)}, dropped {dropped}", flush=True)
    for lo, hi, name in [(0, 12, "early"), (13, 23, "dead"), (24, 33, "aligned")]:
        sl = [s for l, s in zip(layers, slope) if lo <= l <= hi and s and not np.isnan(s)]
        print(f"  {name:>8} L{lo}-{hi}: mean max-slope {np.mean(sl):.2f} (n={len(sl)})", flush=True)
    print("RESULTS SAVED (out/ignition_paper_e2b.json, figs/F6_...)", flush=True)


if __name__ == "__main__":
    main()
