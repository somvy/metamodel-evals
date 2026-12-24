"""Reproduce all 6 quantitative figures from the post "On metamodel evals" from results/*.json.

Usage:
    python plot_all.py
    python plot_all.py --results-dir results --out-dir figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_BLUE = "#2457d6"
C_PALE = "#96b5f2"
C_CONN = "#c4d5f8"
C_CHAR = "#434854"
C_GRID = "#e6e8ec"
C_ZERO = "#b6bcc4"
C_TEXT = "#1f2328"
C_MUTE = "#656d76"


def clean_axes(ax):
    for sp in ax.spines.values():
        sp.set_visible(False)


def plot_fig1_lastk(res_dir: Path, out_dir: Path):
    data = json.loads((res_dir / "lastk_restore.json").read_text())
    ks = data["ks"]
    x = np.arange(len(ks))
    colors = ["#14a36d", "#eb6a38", "#2457d6"]

    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=300)
    fig.subplots_adjust(left=0.09, right=0.77, top=0.90, bottom=0.18)

    for y in [-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]:
        ax.axhline(y, color=C_ZERO if y == 0 else C_GRID, linewidth=1.1 if y == 0 else 0.9, zorder=1)

    for m, col in zip(data["models"], colors):
        ys = [m["r2_raw"][str(k)] for k in ks]
        ax.plot(x, ys, color=col, linewidth=2.1, marker="o", markersize=5.2, label=m["label"], zorder=3)

    ax.text(len(ks) - 1, -0.09, "below 0: worse than the mean activation", ha="right", va="top", fontsize=8.8, color=C_MUTE)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in ks], fontsize=9.2, color=C_MUTE)
    ax.set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["-0.5", "-0.25", "0", "0.25", "0.5", "0.75", "1"], fontsize=9.2, color=C_MUTE)
    ax.set_ylim(-0.58, 1.05)
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel("last K tokens kept (log scale; 1024 = full context)", fontsize=9.5, color=C_MUTE, labelpad=8)
    ax.text(-0.55, 1.08, "variance restored ($R^2$)", fontsize=9.8, color=C_TEXT, ha="left", va="bottom")
    clean_axes(ax)

    ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=9.4, labelcolor=C_TEXT, handlelength=2.2)
    out = out_dir / "fig1_lastk_restore.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


def plot_fig2_quote_fve(res_dir: Path, out_dir: Path):
    data = json.loads((res_dir / "quote_ablation.json").read_text())
    models = data["models"]
    n = len(models)
    x = np.arange(n)
    w = 0.19

    fig, ax = plt.subplots(figsize=(9.0, 4.1), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.80, bottom=0.17)

    for y in [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]:
        ax.axhline(y, color=C_ZERO if y == 0 else C_GRID, linewidth=1.1 if y == 0 else 0.9, zorder=1)

    bars_spec = [
        ("full",           "full explanation",                         "#c5c4bc"),
        ("rand_del_prose", "random non-quote words deleted (same count)", "#e2e2dc"),
        ("drop_past",      "PastLens quotes deleted",                  "#94b8f2"),
        ("quote_strip",    "all quotes deleted",                       "#1d66d2"),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    handles = []
    for (key, label, col), off in zip(bars_spec, offsets):
        vals = [m["fve"][key] for m in models]
        ax.bar(x + off, vals, width=w * 0.92, color=col, zorder=3)
        handles.append(mpatches.Patch(color=col, label=label))
        if key == "quote_strip":
            for xi, v in zip(x + off, vals):
                dy = 0.025 if v >= 0 else -0.025
                va = "bottom" if v >= 0 else "top"
                ax.text(xi, v + dy, f"{v:.2f}", ha="center", va=va, fontsize=8.8, color=C_TEXT)

    ax.set_xticks(x)
    ax.set_xticklabels([m["label"] for m in models], fontsize=9.2, color=C_TEXT)
    ax.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["-0.4", "-0.2", "0", "0.2", "0.4", "0.6", "0.8"], fontsize=9.0, color=C_MUTE)
    ax.set_ylim(-0.42, 0.86)
    ax.tick_params(length=0, pad=7)
    ax.text(-0.55, 0.84, "FVE", fontsize=9.6, color=C_MUTE, ha="right", va="bottom")
    ax.text(3, -0.53, "model used in WSB", ha="center", va="top", fontsize=8.6, color=C_MUTE)
    clean_axes(ax)

    # Column-major 2x2 legend matching post layout
    fig.legend(
        handles=[handles[0], handles[2], handles[1], handles[3]],
        loc="upper left",
        bbox_to_anchor=(0.06, 0.97),
        ncol=2,
        frameon=False,
        fontsize=9.2,
        columnspacing=3.0,
        labelcolor=C_TEXT,
    )
    out = out_dir / "fig2_quote_fve.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


def plot_fig3_pastlens_decay(res_dir: Path, out_dir: Path):
    data = json.loads((res_dir / "quote_ablation.json").read_text())
    models = data["models"]
    js = [1, 2, 3, 4, 5, 6]
    colors = ["#4e3fa5", "#2d8a2d", "#c85b8f", "#2f74d0", "#d96c6c"]

    ns = [m["pastlens_decay"][str(j)]["n"] for m in models for j in js]

    fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=300)
    fig.subplots_adjust(left=0.08, right=0.75, top=0.87, bottom=0.20)

    for y in [0.0, 0.25, 0.5, 0.75, 1.0]:
        ax.axhline(y, color=C_ZERO if y == 0 else C_GRID, linewidth=1.1 if y == 0 else 0.9, zorder=1)

    for m, col in zip(models, colors):
        ys = [m["pastlens_decay"][str(j)]["exact"] for j in js]
        ax.plot(js, ys, color=col, linewidth=2.0, marker="o", markersize=5.4, label=m["label"], zorder=3)
    ax.scatter([1], [1.0], s=42, facecolors="white", edgecolors="#d96c6c", linewidths=1.6, zorder=5)

    ax.set_xticks(js)
    ax.set_xticklabels([str(j) for j in js], fontsize=9.2, color=C_MUTE)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=9.2, color=C_MUTE)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlim(0.95, 6.1)
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel("words back from the read token (word 1 always matches: that is how PastLens quotes are picked)",
                  fontsize=9.1, color=C_MUTE, labelpad=8)
    ax.text(0.55, 1.10, f"Among PastLens quotes at least j words long; n = {min(ns):,} to {max(ns):,} per point.",
            fontsize=9.4, color=C_MUTE, ha="left", va="bottom")
    clean_axes(ax)

    ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.56), frameon=False, fontsize=9.2, labelcolor=C_TEXT, handlelength=2.2)
    out = out_dir / "fig3_pastlens_decay.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


def plot_fig4_continuations(res_dir: Path, out_dir: Path):
    data = json.loads((res_dir / "continuations.json").read_text())
    rows = data["families"]
    y_pos = np.arange(len(rows))[::-1].astype(float)

    fig, ax = plt.subplots(figsize=(8.6, 3.9), dpi=300)
    fig.subplots_adjust(left=0.25, right=0.95, top=0.79, bottom=0.16)

    for x in [0.0, 0.25, 0.5, 0.75, 1.0]:
        ax.axvline(x, color=C_ZERO if x == 0 else C_GRID, linewidth=1.0, zorder=1)

    for y, r in zip(y_pos, rows):
        p1, p11, nla, olens = r["cont_pass1"], r["cont_pass11"], r["nla_l42"], r["olens_any11"]
        ax.plot([p1, p11], [y, y], color=C_CONN, linewidth=2.0, zorder=2)
        ax.scatter([p1], [y], s=62, marker="o", facecolors="white", edgecolors=C_BLUE, linewidths=1.8, zorder=4)
        ax.scatter([p11], [y], s=76, marker="o", facecolors=C_BLUE, edgecolors="white", linewidths=0.7, zorder=5)
        ax.scatter([nla], [y], s=60, marker="s", facecolors="white", edgecolors=C_CHAR, linewidths=1.8, zorder=4)
        ax.scatter([olens], [y], s=66, marker="s", facecolors=C_CHAR, edgecolors="white", linewidths=0.6, zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["family"] for r in rows], fontsize=9.6, color=C_TEXT)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=9.4, color=C_MUTE)
    ax.set_xlim(-0.015, 1.02)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.tick_params(length=0, pad=9)
    ax.set_xlabel("pass rate (any sample)", fontsize=9.5, color=C_MUTE, labelpad=8)
    clean_axes(ax)

    h1 = mlines.Line2D([], [], color="none", marker="o", markersize=7.4, markerfacecolor="white", markeredgecolor=C_BLUE, markeredgewidth=1.8, label="1 continuation (~100 tokens)")
    h2 = mlines.Line2D([], [], color="none", marker="s", markersize=7.0, markerfacecolor="white", markeredgecolor=C_CHAR, markeredgewidth=1.7, label="NLA, 1 explanation at L42 (~170 tokens)")
    h3 = mlines.Line2D([], [], color="none", marker="o", markersize=7.8, markerfacecolor=C_BLUE, markeredgecolor="white", markeredgewidth=0.6, label="11 continuations (~1,080 tokens)")
    h4 = mlines.Line2D([], [], color="none", marker="s", markersize=7.2, markerfacecolor=C_CHAR, markeredgecolor="white", markeredgewidth=0.5, label="oracle lens, 11 layers (~1,100 tokens)")
    fig.legend(handles=[h1, h2, h3, h4], loc="upper left", bbox_to_anchor=(0.03, 0.98), ncol=2, frameon=False, fontsize=9.2, columnspacing=3.0, labelcolor=C_TEXT)

    out = out_dir / "fig4_continuations.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


def plot_fig5_text_reader(res_dir: Path, out_dir: Path):
    data = json.loads((res_dir / "text_reader.json").read_text())
    rows = data["families"]
    split_idx = 15  # 15 families >= 0.84, 4 families < 0.80

    y_pos = []
    for i in range(len(rows)):
        gap = 0.85 if i >= split_idx else 0.0
        y_pos.append(len(rows) - 1 - i + (0.85 - gap))
    y_pos = np.array(y_pos, dtype=float)
    div_y = 0.5 * (y_pos[split_idx - 1] + y_pos[split_idx])

    fig, ax = plt.subplots(figsize=(8.8, 6.6), dpi=300)
    fig.subplots_adjust(left=0.25, right=0.90, top=0.89, bottom=0.10)

    for x in [0.0, 0.25, 0.5, 0.75, 1.0]:
        ax.axvline(x, color=C_ZERO if x == 0 else C_GRID, linewidth=1.0, zorder=1)
    for y in y_pos:
        ax.axhline(y, color="#f3f4f6", linewidth=0.8, zorder=0)
    ax.axhline(div_y, color=C_ZERO, linestyle="--", linewidth=1.0, zorder=1)
    ax.text(0.01, div_y - 0.16, "4 families below 0.80", ha="left", va="top", fontsize=8.6, color=C_MUTE)

    for y, r in zip(y_pos, rows):
        fl, bench, check = r["qwen_floor"], r["deepseek_bench"], r["deepseek_checklist"]
        if fl is not None:
            ax.plot([fl, bench], [y, y], color="#c2c6cc", linewidth=1.6, zorder=2)
            ax.plot([fl, fl], [y - 0.28, y + 0.28], color="#7a818a", linewidth=2.3, solid_capstyle="round", zorder=3)
        ax.plot([bench, check], [y, y], color=C_CONN, linewidth=2.0, zorder=2)
        ax.scatter([bench], [y], s=54, marker="o", facecolors="white", edgecolors=C_BLUE, linewidths=1.7, zorder=4)
        ax.scatter([check], [y], s=58, marker="o", facecolors=C_BLUE, edgecolors="white", linewidths=0.6, zorder=5)
        ax.text(1.04, y, f"{check:.2f}", ha="left", va="center", fontsize=9.0, color=C_MUTE)

    ax.text(1.04, y_pos[0] + 0.65, "checklist", ha="left", va="bottom", fontsize=8.6, color=C_MUTE)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["family"] + ("*" if r["stale_floor"] else "") for r in rows], fontsize=9.3, color=C_TEXT)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=9.3, color=C_MUTE)
    ax.set_xlim(-0.015, 1.02)
    ax.set_ylim(y_pos[-1] - 0.65, y_pos[0] + 0.75)
    ax.tick_params(length=0, pad=8)
    ax.set_xlabel("pass rate (judge or regex)", fontsize=9.4, color=C_MUTE, labelpad=8)
    clean_axes(ax)

    h_fl = mlines.Line2D([], [], color="none", marker="|", markersize=11, markeredgecolor="#7a818a", markeredgewidth=2.3, label="stock Qwen-27B prompt-only (WSB floor)")
    h_bn = mlines.Line2D([], [], color="none", marker="o", markersize=7.0, markerfacecolor="white", markeredgecolor=C_BLUE, markeredgewidth=1.7, label="DeepSeek, bench template")
    h_ch = mlines.Line2D([], [], color="none", marker="o", markersize=7.4, markerfacecolor=C_BLUE, markeredgecolor="white", markeredgewidth=0.6, label="DeepSeek, checklist")
    fig.legend(handles=[h_fl, h_bn, h_ch], loc="upper left", bbox_to_anchor=(0.02, 0.97), ncol=3, frameon=False, fontsize=9.0, columnspacing=1.6, handletextpad=0.4, labelcolor=C_TEXT)

    out = out_dir / "fig5_text_reader.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


def plot_fig6_layer_inflation(res_dir: Path, out_dir: Path):
    data = json.loads((res_dir / "layer_inflation.json").read_text())
    rows = data["families"]
    y_pos = np.arange(len(rows))[::-1].astype(float)

    fig, ax = plt.subplots(figsize=(8.6, 4.1), dpi=300)
    fig.subplots_adjust(left=0.255, right=0.905, top=0.77, bottom=0.155)

    for x in [0.0, 0.25, 0.5, 0.75, 1.0]:
        ax.axvline(x, color=C_GRID, linewidth=1.0, zorder=1)
    for y in y_pos:
        ax.axhline(y, color="#f3f4f6", linewidth=0.8, zorder=0)

    dy_o, dy_n = 0.12, -0.15
    for y, r in zip(y_pos, rows):
        yo, yn = y + dy_o, y + dy_n
        l40, l44, best1, any11, nla = r["olens_l40"], r["olens_l44"], r["olens_best1"], r["olens_any11"], r["nla_l42"]
        ax.plot([min(l40, l44, best1, any11), max(l40, l44, best1, any11)], [yo, yo], color=C_CONN, linewidth=2.0, solid_capstyle="round", zorder=2)
        ax.scatter([l40, l44], [yo, yo], s=36, color=C_PALE, edgecolors="white", linewidths=0.8, zorder=3)
        ax.scatter([best1], [yo], s=60, marker="o", facecolors="white", edgecolors=C_BLUE, linewidths=1.9, zorder=4)
        ax.scatter([any11], [yo], s=78, marker="o", facecolors=C_BLUE, edgecolors="white", linewidths=0.8, zorder=5)
        ax.scatter([nla], [yn], s=58, marker="s", facecolors="white", edgecolors=C_CHAR, linewidths=1.8, zorder=5)
        ax.text(1.035, y, f"{any11:.2f}", va="center", ha="left", fontsize=9.4, color=C_MUTE)

    ax.text(1.035, y_pos[0] + 0.56, "any of 11", va="bottom", ha="left", fontsize=8.5, color=C_MUTE)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["family"] for r in rows], fontsize=9.8, color=C_TEXT)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=9.5, color=C_MUTE)
    ax.set_xlim(-0.015, 1.015)
    ax.set_ylim(-0.62, len(rows) - 0.35)
    ax.tick_params(length=0, pad=9)
    ax.set_xlabel("pass rate (regex)", fontsize=9.5, color=C_MUTE, labelpad=8)
    clean_axes(ax)

    h_l40 = mlines.Line2D([], [], color="none", marker="o", markersize=6.0, markerfacecolor=C_PALE, markeredgecolor="white", markeredgewidth=0.7, label="oracle lens at L40 & L44")
    h_any = mlines.Line2D([], [], color="none", marker="o", markersize=7.8, markerfacecolor=C_BLUE, markeredgecolor="white", markeredgewidth=0.6, label="oracle lens, any of 11 layers (published rule)")
    h_best = mlines.Line2D([], [], color="none", marker="o", markersize=7.2, markerfacecolor="white", markeredgecolor=C_BLUE, markeredgewidth=1.8, label="oracle lens, best single layer")
    h_nla = mlines.Line2D([], [], color="none", marker="s", markersize=7.0, markerfacecolor="white", markeredgecolor=C_CHAR, markeredgewidth=1.7, label="NLA at L42 (1 layer)")
    fig.legend(handles=[h_l40, h_any, h_best, h_nla], loc="upper left", bbox_to_anchor=(0.04, 0.975), ncol=2, frameon=False, fontsize=9.4, columnspacing=2.6, handletextpad=0.5, labelcolor=C_TEXT)

    out = out_dir / "fig6_layer_inflation.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fn in [
        plot_fig1_lastk,
        plot_fig2_quote_fve,
        plot_fig3_pastlens_decay,
        plot_fig4_continuations,
        plot_fig5_text_reader,
        plot_fig6_layer_inflation,
    ]:
        path = fn(res_dir, out_dir)
        print(f"Rendered {path}")


if __name__ == "__main__":
    main()
