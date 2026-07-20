"""Assemble the ignition scale curve from out/ignition_scale_<size>.json across
Gemma-2.3B + Qwen 0.8B/1.7B/4B/8B (all run through the IDENTICAL winner-fraction
25-75%% width metric). Prints the curve and writes out/ignition_scale_curve.json.

width ~0.5 = gradual/linear blend tracking (no ignition); <0.25 = sharp step.
Verdict: if coherent late-band width stays ~0.5 (gradual) and does NOT shrink with
scale, "scale buys sharp ignition" is unsupported by this range. If width shrinks
monotonically toward <0.25 with scale, it is supported.
"""
import json
from pathlib import Path

ORDER = [("2.3B", "Gemma"), ("0.8B", "Qwen"), ("1.7B", "Qwen"),
         ("4B", "Qwen"), ("8B", "Qwen")]


def main():
    points = []
    for sz, fam in ORDER:
        p = Path(f"out/ignition_scale_{sz}.json")
        if not p.exists():
            print(f"  {sz}: not done yet, skip", flush=True)
            continue
        d = json.load(open(p))
        points.append({"size": f"{sz}({fam})",
                       "coherent_late_width": d["coherent_late_width"],
                       "coherent_n_pairs": d["coherent_n_pairs"],
                       "scrambled_late_width": d["scrambled_late_width"],
                       "n_layers": d["n_layers"]})

    print("\n=== IGNITION SCALE CURVE (coherent late-band 25-75%% width) ===", flush=True)
    print("(width ~0.5 = gradual/linear; <0.25 = sharp step/ignition)", flush=True)
    print(f"{'size':<13}{'coherent width':>15}{'n pairs':>9}{'scrambled ctrl':>16}", flush=True)
    for p in points:
        print(f"{p['size']:<13}{str(p['coherent_late_width']):>15}"
              f"{p['coherent_n_pairs']:>9}{str(p['scrambled_late_width']):>16}", flush=True)

    # sort by numeric scale for trend (Gemma 2.3, Qwen 0.8/1.7/4/8) -> use effective B
    def bnum(s):
        return float(s.split("(")[0].replace("B", ""))
    ordered = sorted([p for p in points if p["coherent_late_width"] is not None],
                     key=lambda p: bnum(p["size"]))
    ws = [p["coherent_late_width"] for p in ordered]
    if len(ws) >= 3:
        shrink = ws[-1] < ws[0] - 0.1
        allgrad = all(w > 0.35 for w in ws)
        if allgrad and not shrink:
            verdict = ("GRADUAL at every scale 0.8B-8B, no shrink with scale => "
                       "'scale buys sharp ignition' UNSUPPORTED in this range; "
                       "resolution is gradual, not scale-limited. Reword E45.")
        elif shrink and ws[-1] < 0.3:
            verdict = "width SHRINKS toward a sharp step with scale => supports scale-buys-ignition"
        else:
            verdict = (f"width range {min(ws):.2f}-{max(ws):.2f}; "
                       f"{'mild shrink' if shrink else 'flat'}, no clean sharp-step regime reached")
        print(f"\n  VERDICT: {verdict}", flush=True)
    else:
        verdict = "insufficient points"
    Path("out/ignition_scale_curve.json").write_text(json.dumps(
        {"points": points, "verdict": verdict}, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
