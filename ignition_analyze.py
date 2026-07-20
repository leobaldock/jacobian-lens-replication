"""Recompute ignition sharpness from the collected share curves (out/ignition_v2
checkpoint) WITHOUT re-running the GPU sweep. The 10->90 alpha width fails here
because (a) the reciprocal-rank share rarely spans 0.1-0.9 and (b) per-pair baseline
readability asymmetry offsets the curve. Both are handled by a SHAPE metric:

  sharpness = max local slope (per unit alpha) / average slope over [0,1]

Linear input-blend tracking => share rises at a constant rate => sharpness ~1.
Attractor/ignition => a step near threshold => max local slope >> average => sharpness>>1.
Offset-invariant (ignores baseline asymmetry) and works when share spans only ~0.4-0.8.

Ignition signature = sharpness PEAKS in the workspace band vs early/linear, and is
higher for coherent pairs (country, idiom) than scrambled controls. Reads
out/ignition_v2_ckpt.json (or _results.json), writes out/ignition_sharpness.json.
"""
import json
from pathlib import Path

CKPT = Path("out/ignition_v2_ckpt.json")
RES = Path("out/ignition_v2_results.json")
ALPHAS = [round(a * 0.05, 2) for a in range(21)]
GROUPS = {"early_L5-12": range(5, 13), "mid_L13-23": range(13, 24),
          "late_L24-33": range(24, 34)}


def sharpness(share):
    n = len(share)
    if n < 3:
        return None
    total_rise = abs(share[-1] - share[0])
    avg_slope = total_rise / (ALPHAS[-1] - ALPHAS[0]) if total_rise > 0 else None
    dif = [abs(share[i + 1] - share[i]) / (ALPHAS[i + 1] - ALPHAS[i])
           for i in range(n - 1)]
    max_slope = max(dif)
    if avg_slope is None or avg_slope == 0:
        return {"max_slope": round(max_slope, 3), "avg_slope": 0.0,
                "sharpness": None, "total_rise": round(total_rise, 3)}
    return {"max_slope": round(max_slope, 3), "avg_slope": round(avg_slope, 3),
            "sharpness": round(max_slope / avg_slope, 2),
            "total_rise": round(total_rise, 3)}


def main():
    src = CKPT if CKPT.exists() else RES
    data = json.load(open(src))
    pairs = data.get("pairs", data) if isinstance(data, dict) else data
    by_kind = {}
    for key, rec in pairs.items():
        if rec.get("skipped"):
            continue
        kind = rec["kind"]
        for lstr, row in rec["layers"].items():
            l = int(lstr)
            sh = sharpness(row["share"])
            if sh is None or sh["sharpness"] is None:
                continue
            for gname, grange in GROUPS.items():
                if l in grange:
                    by_kind.setdefault(kind, {}).setdefault(gname, []).append(
                        (sh["sharpness"], sh["total_rise"]))

    print("=== IGNITION SHARPNESS (max_slope / avg_slope; 1=linear, >>1=step) ===",
          flush=True)
    print(f"{'kind':<11}{'early_L5-12':>16}{'mid_L13-23':>16}{'late_L24-33':>16}",
          flush=True)
    summary = {}
    for kind in ("country", "altword", "idiom", "scrambled"):
        if kind not in by_kind:
            continue
        line = f"{kind:<11}"
        summary[kind] = {}
        for gname in GROUPS:
            vals = by_kind[kind].get(gname, [])
            # only count layers with meaningful rise (>0.05) so flat-noise layers
            # don't inflate sharpness with a spurious tiny bump
            sig = [s for s, rise in vals if rise > 0.05]
            m = sum(sig) / len(sig) if sig else None
            summary[kind][gname] = {"mean_sharpness": round(m, 2) if m else None,
                                    "n_layers": len(sig)}
            line += f"{(f'{m:.2f} (n={len(sig)})' if m else 'n/a'):>16}"
        print(line, flush=True)

    # headline: coherent (country+idiom) late-band sharpness vs scrambled late-band
    def band_mean(kinds, gname):
        vals = [s for k in kinds for s, rise in by_kind.get(k, {}).get(gname, [])
                if rise > 0.05]
        return sum(vals) / len(vals) if vals else None
    coh_late = band_mean(["country", "idiom"], "late_L24-33")
    scr_late = band_mean(["scrambled"], "late_L24-33")
    coh_early = band_mean(["country", "idiom"], "early_L5-12")
    print(f"\n  coherent late-band sharpness: {coh_late}", flush=True)
    print(f"  coherent early-band sharpness: {coh_early}", flush=True)
    print(f"  scrambled late-band sharpness: {scr_late}", flush=True)
    verdict = ("SHARP RESOLUTION late (ignition-like)" if coh_late and coh_early
               and coh_late > 1.5 * coh_early
               else "NO sharp late resolution (gradual/linear blend tracking)")
    print(f"  verdict: {verdict}", flush=True)
    Path("out/ignition_sharpness.json").write_text(json.dumps(
        {"summary": summary, "coherent_late": coh_late, "coherent_early": coh_early,
         "scrambled_late": scr_late, "verdict": verdict}, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
