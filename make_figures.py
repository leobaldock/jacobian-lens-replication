"""Generate POST 1 figures F0-F5 as PNGs into figs/ from existing out/*.json.
CPU-only. Style: clean matplotlib defaults, consistent regime colors, 200 dpi.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGS = Path("figs")
FIGS.mkdir(exist_ok=True)
C_EARLY, C_DEAD, C_LATE = "#dbeafe", "#fee2e2", "#dcfce7"  # shorthand/dead/English
ACCENT = "#1d4ed8"


def load(p):
    return json.load(open(p))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0, c - hw), min(1, c + hw))


# ---------------- F0: hook table ----------------
def f0():
    d = load("out/f0_eiffel.json")
    rows = {r["layer"]: r["top5"] for r in d["rows"]}
    show = [l for l in [0, 4, 8, 12, 16, 20, 24, 26, 28, 30, 32, 33] if l in rows]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(show) + 1.2))
    ax.axis("off")
    ax.set_title(f'What the lens sees, layer by layer\nprompt: "{d["prompt"]}"',
                 fontsize=11, loc="left")
    paris = ("paris", "parisian", "巴黎", "パリ", "parís")
    for i, l in enumerate(show):
        band = C_EARLY if l < 13 else (C_DEAD if l < 24 else C_LATE)
        y = len(show) - i - 1
        ax.text(0.02, y + 0.5, f"L{l}", va="center", ha="left", fontsize=9,
                fontweight="bold", transform=ax.transData)
        for j, t in enumerate(rows.get(l, [""] * 5)):
            hit = t.strip().lower().strip("'\" ") in paris or "paris" in t.lower() or "巴黎" in t or "パリ" in t
            ax.add_patch(plt.Rectangle((0.10 + j * 0.18, y + 0.05), 0.17, 0.9,
                                       color="#86efac" if hit else band, ec="white"))
            txt = t.strip()[:12]
            # Arial Unicode MS covers CJK/kana/Thai etc; DejaVu for plain ASCII
            fam = "DejaVu Sans" if txt.isascii() else "Arial Unicode MS"
            ax.text(0.10 + j * 0.18 + 0.085, y + 0.5, txt, va="center",
                    ha="center", fontsize=8, fontfamily=fam)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, len(show))
    fig.text(0.10, 0.01, "shorthand (L0-12)", fontsize=8, color="#1e40af")
    fig.text(0.42, 0.01, "dead zone (L13-23)", fontsize=8, color="#b91c1c")
    fig.text(0.75, 0.01, "English (L24-33)", fontsize=8, color="#15803d")
    fig.savefig(FIGS / "F0_hook_eiffel.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------- F1: geometry hero ----------------
def f1():
    rows = load("out/geometry_analysis.json")
    L = [r["layer"] for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
    for ax in axes:
        ax.axvspan(min(L), 12.5, color=C_EARLY, alpha=0.6)
        ax.axvspan(12.5, 23.5, color=C_DEAD, alpha=0.6)
        ax.axvspan(23.5, max(L), color=C_LATE, alpha=0.6)
    axes[0].semilogy(L, [r["J_fro"] for r in rows], "o-", color=ACCENT, ms=3)
    axes[0].set_ylabel("gain  ||J|| (log)")
    axes[1].plot(L, [r["eff_rank"] / 1536 for r in rows], "o-", color=ACCENT, ms=3)
    axes[1].set_ylabel("effective rank / d")
    axes[2].plot(L, [r["cos_jlens_unembed_mean"] for r in rows], "o-", color=ACCENT, ms=3)
    axes[2].set_ylabel("cos(lens dir, unembed dir)")
    axes[2].set_xlabel("layer")
    axes[0].set_title("Gemma-4-E2B: the three regimes of the fitted Jacobian", loc="left")
    axes[0].text(5, 150, "shorthand", fontsize=9, color="#1e40af")
    axes[0].text(15.5, 150, "dead zone", fontsize=9, color="#b91c1c")
    axes[0].text(27, 150, "English", fontsize=9, color="#15803d")
    fig.tight_layout()
    fig.savefig(FIGS / "F1_geometry_hero.png", dpi=200)
    plt.close(fig)


# ---------------- F2: lens vs logit lens ----------------
def f2():
    def pass1(path):
        d = load(path)
        out = {}
        for suite, items in d.items():
            # some items have None ranks (multi-token targets); count as miss
            k = sum(1 for it in items
                    if any(v is not None and v["rank"] == 1 for v in it["ranks"].values()))
            out[suite.replace("lens-eval-", "")] = k / len(items)
        return out
    j = pass1("out/lens_eval_results.json")
    g = pass1("out/lens_eval_results_logitlens.json")
    suites = ["typo", "order-ops", "multihop", "multilingual", "association", "poetry"]
    x = range(len(suites))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar([i - 0.2 for i in x], [j.get(s, 0) for s in suites], 0.38,
           label="Jacobian lens", color=ACCENT)
    ax.bar([i + 0.2 for i in x], [g.get(s, 0) for s in suites], 0.38,
           label="logit lens", color="#9ca3af")
    ax.set_xticks(list(x), suites, rotation=15)
    ax.set_ylabel("pass@1")
    ax.legend(frameon=False)
    ax.set_title("Reading intermediate layers: transported vs raw decoding", loc="left")
    fig.tight_layout()
    fig.savefig(FIGS / "F2_lens_vs_logitlens.png", dpi=200)
    plt.close(fig)


# ---------------- F3: causal handles ----------------
def f3():
    rows = [r for r in load("out/causal_fixed_results.json")
            if not r.get("skipped") and r.get("baseline_prefers_answer")]
    conds = [("jlens_full_s2", "J-lens"), ("unembed_full_s2", "unembed"),
             ("concept_full_s2", "concept"), ("random_full_s2", "random")]
    n = len(rows)
    ks = [sum(r[c] for r in rows) for c, _ in conds]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for i, ((c, name), k) in enumerate(zip(conds, ks)):
        lo, hi = wilson(k, n)
        p = k / n
        ax.bar(i, p, color=ACCENT if i == 0 else "#9ca3af")
        ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], color="black", capsize=3, lw=1)
        ax.text(i, p + 0.06, f"{p:.0%}", ha="center", fontsize=9)
    ax.set_xticks(range(4), [nm for _, nm in conds])
    ax.set_ylabel(f"preference flips (n={n})")
    ax.set_ylim(0, 1)
    ax.set_title("Same target, four steering handles, matched norm", loc="left")
    fig.tight_layout()
    fig.savefig(FIGS / "F3_handles.png", dpi=200)
    plt.close(fig)


# ---------------- F4: ablation two-panel ----------------
def f4():
    a = load("out/ablation_varmatched_results.json")
    c = load("out/causal_cartography_results.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    names = ["concept", "actPC", "random"]
    vals = [a[nm]["damage_per_1000var"] for nm in names]
    ax1.bar(names, vals, color=[ACCENT, "#9ca3af", "#d1d5db"])
    for i, v in enumerate(vals):
        ax1.text(i, v + 0.4, f"{v:.1f}", ha="center", fontsize=9)
    ax1.set_ylabel("reasoning damage per 1000 units variance")
    ax1.set_title("Damage is concept-specific, not energy", loc="left", fontsize=10)
    caps = [r for r in c if "capability" in r]
    ctrl = next((r for r in c if "control_bridge_readable_noablate" in r), None)
    labels = [r["capability"] for r in caps]
    before = [r["sep_noablate"] for r in caps]
    after = [r["sep_ablated"] for r in caps]
    if ctrl:
        labels.append("reasoning bridge\n(the control)")
        before.append(ctrl["control_bridge_readable_noablate"])
        after.append(ctrl["control_bridge_readable_ablated"])
    x = range(len(labels))
    ax2.bar([i - 0.2 for i in x], before, 0.38, label="before ablation", color="#9ca3af")
    ax2.bar([i + 0.2 for i in x], after, 0.38, label="workspace ablated", color=ACCENT)
    ax2.set_xticks(list(x), labels, rotation=20, fontsize=8)
    ax2.set_ylabel("decodability / readability")
    ax2.legend(frameon=False, fontsize=8)
    ax2.set_title("Only reasoning content lives inside", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "F4_ablation.png", dpi=200)
    plt.close(fig)


# ---------------- F5: universality small multiples ----------------
def f5():
    series = {}
    g = load("out/geometry_analysis.json")
    series["Gemma-E2B (it)"] = [(r["layer"] / 34, r["cos_jlens_unembed_mean"]) for r in g]
    b = load("out/base_vs_it_geometry.json")
    series["Gemma-E2B (base)"] = [(r["depth"], r["cos"]) for r in b["rows"]]
    for name, path in [("Gemma-3-1B", "out/geometry_g3-1b.json"),
                       ("Llama-3.2-1B", "out/geometry_llama-1b.json")]:
        d = load(path)
        series[name] = [(r["depth"], r["cos"]) for r in d["rows"]]
    q = load("out/b2_cos_scale_results.json")
    for k, rows in q.items():
        series[k] = [(r["depth"], r["cos"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, pts in series.items():
        pts = sorted(pts)
        gemma = "Gemma-E2B" in name
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                lw=2 if gemma else 1.2, alpha=0.95 if gemma else 0.7,
                label=name, color=ACCENT if gemma else None)
    ax.set_xlabel("depth (layer / n_layers)")
    ax.set_ylabel("cos(lens dir, unembed dir)")
    ax.set_title("Every model rotates into the output basis the same way", loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGS / "F5_universality.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for fn in (f0, f1, f2, f3, f4, f5):
        try:
            fn()
            print(f"{fn.__name__} OK", flush=True)
        except Exception as e:
            print(f"{fn.__name__} FAILED: {type(e).__name__} {e}", flush=True)
