"""Figure for the comparisons scored without the rarely firing latents (experiments/r2_job_rows.py and r2_job_rows2.py).

(a, b) The equal-power gap (null minus real) at the eight Gemma-2-2B layers in the two bulk windows, on all live
       latents and with the latents that fire on fewer than 0.01% of tokens left out of both SAEs.
(c, d) Real, equal-power and power-matched SAEs at layers 0 and 13, scored both ways, with the remainder N - R
       shaded and printed.

Every value is at 4,096 rows, SAE seed 0, and is read unchanged from results/r2_rows/rows_summary.json and
results/r2_rows2/rows_summary.json (written by experiments/r2_rows_summary.py and r2_rows2_summary.py).

Writes paper/figures/fig16_rare_r2.{pdf,png}.
Run from anywhere:  python paper/figures/make_fig_rare_r2.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import OI, RES, WIN_LABEL, panel_tag, plt, save  # noqa: E402

BULK = ["(30, 450)", "(100, 1000)"]
FLOOR = 0.05  # notes/prereg_rare_rows_layers.md: real counts as flatter if the gap is at least this


def load():
    gaps, saes = {}, {}
    for d in ("r2_rows", "r2_rows2"):
        res = json.load(open(RES / d / "rows_summary.json"))
        for k, v in res["layers"].items():
            if "gap" in v and "FIRING" in v["gap"]:
                gaps[int(k)] = {"ALL": v["gap"]["ALL"], "FIRING": v["gap"]["FIRING"]}
        for e in res["saes"].values():
            if e["kind"] == "Z" and not e.get("rho"):
                continue  # the rho = 0 run is not part of this figure
            saes[(e["kind"], e["layer"])] = {p: e["pools"][p]["gamma"][2:] for p in ("ALL", "FIRING")}
    return gaps, saes


def main():
    gaps, saes = load()
    layers = sorted(gaps)
    fig, axes = plt.subplots(1, 4, figsize=(7.3, 1.85), gridspec_kw={"width_ratios": [1.2, 1.2, 1, 1], "wspace": 0.5})

    for j, w in enumerate(BULK):
        ax = axes[j]
        a = [gaps[L]["ALL"][j] for L in layers]
        f = [gaps[L]["FIRING"][j] for L in layers]
        ax.fill_between(layers, f, a, color=OI["grey"], alpha=0.22, lw=0)
        ax.axhline(0, color="black", lw=0.5)
        ax.axhline(FLOOR, color=OI["grey"], lw=0.6, ls=":")
        ax.text(24.6, FLOOR + 0.012, f"{FLOOR:.2f}", fontsize=5.6, color="#555555", ha="right", va="bottom")
        ax.plot(layers, a, "--", color="#555555", lw=0.8, marker="o", mfc="white", mec="#333333", mew=0.8, ms=3.6,
                label="gap, all live latents")
        ax.plot(layers, f, "-", color="black", lw=1.0, marker="o", ms=3.4, label="gap, rare latents left out")
        ax.set_xticks(layers)
        ax.tick_params(axis="y", labelsize=6.2)
        ax.tick_params(axis="x", labelsize=5.4)
        ax.set_xlim(-1.5, 25.5)
        ax.set_ylim(-0.08, 0.56)
        ax.set_xlabel("layer", fontsize=7, labelpad=1.5)
        ax.set_title(WIN_LABEL[w], fontsize=7.5)
        if j == 0:
            ax.set_ylabel(r"equal-variance gap in $\gamma$" "\n(null minus real)", fontsize=7)
        panel_tag(ax, "ab"[j], x=-0.08)

    cols = [(0, "ALL"), (0, "FIRING"), (13, "ALL"), (13, "FIRING")]
    xs = [0.0, 1.0, 2.35, 3.35]
    for j, w in enumerate(BULK):
        ax = axes[2 + j]
        for i, (L, pool) in enumerate(cols):
            xi = xs[i]
            R, Z, N = (saes[(k, L)][pool][j] for k in ("R", "Z", "N"))
            lo, hi = min(R, N), max(R, N)
            ax.add_patch(plt.Rectangle((xi - 0.2, lo), 0.4, hi - lo, color=OI["verm"], alpha=0.2, lw=0))
            ax.plot([xi], [R], "o", color=OI["blue"], ms=3.6, zorder=3, label="real" if i == 0 else None)
            ax.plot([xi], [Z], "^", mfc="white", mec=OI["green"], mew=0.9, ms=4.0, zorder=3,
                    label="equal-variance null" if i == 0 else None)
            ax.plot([xi], [N], "D", color=OI["verm"], ms=3.2, zorder=4, label="variance-matched null" if i == 0 else None)
            ax.text(xi, min(R, Z, N) - 0.045, f"{N - R:.2f}".replace("-", "\u2212"), ha="center", va="top",
                    fontsize=5.6, color=OI["verm"])
        ax.axvline((xs[1] + xs[2]) / 2, color=OI["grey"], lw=0.5, ls=":")
        ax.set_xticks(xs)
        ax.set_xticklabels(["all\nlive", "rare\nout"] * 2, fontsize=5.8, linespacing=0.9)
        for g, name in enumerate(("layer 0", "layer 13")):
            ax.text((xs[2 * g] + xs[2 * g + 1]) / 2, -0.2, name, transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=6.4)
        ax.tick_params(axis="y", labelsize=6.2)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
        ax.set_ylim(0.22, 1.3)
        ax.set_title(WIN_LABEL[w], fontsize=7.5)
        if j == 0:
            ax.set_ylabel(r"$\gamma$ at 4,096 rows", fontsize=7)
        panel_tag(ax, "cd"[j], x=-0.08)

    from matplotlib.patches import Patch
    h1, l1 = axes[0].get_legend_handles_labels()
    h1.append(Patch(color=OI["grey"], alpha=0.3, lw=0))
    l1.append("part carried by rare latents")
    h2, l2 = axes[2].get_legend_handles_labels()
    h2.append(Patch(color=OI["verm"], alpha=0.25, lw=0))
    l2.append(r"remainder $N-R$ (printed)")
    kw = dict(fontsize=6.0, frameon=False, handletextpad=0.35, columnspacing=0.9, borderaxespad=0)
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.31, -0.17), ncol=2, **kw)
    fig.legend(h2, l2, loc="upper center", bbox_to_anchor=(0.745, -0.17), ncol=2, **kw)
    save(fig, "fig16_rare_r2")
    print("wrote fig16_rare_r2")
    for L in layers:
        print(f"  layer {L:>2}: all {gaps[L]['ALL'][0]:+.3f} / {gaps[L]['ALL'][1]:+.3f}; rare out "
              f"{gaps[L]['FIRING'][0]:+.3f} / {gaps[L]['FIRING'][1]:+.3f}")
    for (L, pool) in cols:
        print(f"  layer {L:>2} {pool:6s}: " + "; ".join(
            f"{k} {saes[(k, L)][pool][0]:.3f} / {saes[(k, L)][pool][1]:.3f}" for k in ("R", "Z", "N")))


if __name__ == "__main__":
    main()
