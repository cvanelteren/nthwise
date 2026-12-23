"""Generate interactive Plotato HTML embeds for the Information Theory tutorials.

Run from the repository root:
    micromamba run -n ultraplot-dev python docs/scripts/render_tutorial_figures.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import plotato as plt

ROOT = Path(__file__).resolve().parents[2]
EMBEDS_DIR = ROOT / "docs" / "src" / "data" / "embeds"
RUNTIME_PATH = ROOT / "docs" / "public" / "js" / "plotato-embed-runtime.js"
PREVIEW_DIR = ROOT / "docs" / ".previews"

# Match nthwise's warm editorial paper palette (docs/src/styles/global.css)
PAPER = "#FDFBF7"
INK = "#1E1926"
MUTED = "#585064"
GRID = "#DFD8CB"
INDIGO = "#290C56"
ORANGE = "#FD5F00"
TEAL = "#1D6F63"
GOLD = "#C88A1A"
SLATE = "#7A7188"


def h2(p: float | np.ndarray) -> np.ndarray:
    """Binary Shannon entropy H_2(p) in bits."""
    arr = np.asarray(p, dtype=float)
    out = np.zeros_like(arr)
    mask = (arr > 0.0) & (arr < 1.0)
    pm = arr[mask]
    out[mask] = -(pm * np.log2(pm) + (1.0 - pm) * np.log2(1.0 - pm))
    return out


def style_axes(ax, grid_axis: str = "y") -> None:
    """Editorial hairline axes: hide top/right spines, subtle grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(direction="out", length=3.2, width=0.65, color=MUTED, labelcolor=MUTED)
    if grid_axis == "y":
        ax.format(xgrid=False, ygrid=True)
    elif grid_axis == "x":
        ax.format(xgrid=True, ygrid=False)
    elif grid_axis == "both":
        ax.format(xgrid=True, ygrid=True)
    else:
        ax.format(xgrid=False, ygrid=False)


def export_embed(fig, name: str) -> None:
    EMBEDS_DIR.mkdir(parents=True, exist_ok=True)
    RUNTIME_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    html = fig.to_embed_html(include_js=False, facecolor=PAPER)
    (EMBEDS_DIR / f"{name}.html").write_text(html, encoding="utf-8")
    RUNTIME_PATH.write_text(plt.embed_html_runtime_js(), encoding="utf-8")
    fig.save(PREVIEW_DIR / f"{name}.png", dpi=180, facecolor=PAPER)
    plt.close(fig)


def render_gate_entropy() -> None:
    """Part 1: Binary entropy H(X) and gate output vs. conditional entropy."""
    fig, axs = plt.subplots(
        ncols=2,
        refwidth=3.6,
        refaspect=1.35,
        share=False,
        wspace=3.4,
        facecolor=PAPER,
    )

    # Panel (a): Binary entropy curve H(X)
    ax = axs[0]
    ax.format(facecolor=PAPER)
    p = np.linspace(0.0, 1.0, 201)
    h = h2(p)
    ax.plot(p, h, color=INDIGO, linewidth=2.2)
    ax.scatter([0.25], [float(h2(0.25))], color=ORANGE, s=44, zorder=5)
    ax.scatter([0.5], [1.0], color=INDIGO, s=44, zorder=5)
    ax.annotate(
        "AND output ($p = 0.25$, 0.811 bits)",
        xy=(0.25, float(h2(0.25))),
        xytext=(0.30, 0.42),
        fontsize=8.0,
        color=ORANGE,
        arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 0.9},
    )
    ax.text(
        0.5,
        1.07,
        "Fair coin / XOR (1.0 bit)",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=INDIGO,
    )
    ax.format(
        abc="(a)",
        abcloc="l",
        title="Binary entropy",
        titleloc="l",
        xlabel="Outcome probability ($p$)",
        ylabel="Entropy ($H$, bits)",
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.24),
        yticks=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    style_axes(ax, "y")

    # Panel (b): Gate output entropy H(Y) vs remaining H(Y | X_0)
    ax = axs[1]
    ax.format(facecolor=PAPER)
    gates = ["RED", "UNQ", "AND", "XOR"]
    x = np.arange(len(gates))
    h_y = np.array([1.0, 1.0, float(h2(0.25)), 1.0])
    h_y_given_x0 = np.array([0.0, 0.0, 0.5, 1.0])
    w = 0.34
    ax.bar(x - w / 2, h_y, width=w, color=INDIGO, label="Output $H(Y)$")
    ax.bar(x + w / 2, h_y_given_x0, width=w, color=ORANGE, label="After $X_0$: $H(Y \\mid X_0)$")
    ax.legend(loc="uc", frameon=False, ncols=2, fontsize=7.8)
    ax.format(
        abc="(b)",
        abcloc="l",
        title="Uncertainty before and after one input",
        titleloc="l",
        xlabel="Logic gate",
        ylabel="Entropy ($H$, bits)",
        xticks=x,
        xticklabels=gates,
        ylim=(0.0, 1.24),
        yticks=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    style_axes(ax, "y")

    export_embed(fig, "gate-entropy")


def render_gate_mutual_info() -> None:
    """Part 2: Pairwise vs. joint mutual information and the interaction gap."""
    fig, axs = plt.subplots(
        ncols=2,
        refwidth=3.6,
        refaspect=1.35,
        share=False,
        wspace=3.4,
        facecolor=PAPER,
    )

    gates = ["RED", "UNQ", "AND", "XOR"]
    x = np.arange(len(gates))
    h_and = float(h2(0.25))
    i_x0 = np.array([1.0, 1.0, h_and - 0.5, 0.0])
    i_x1 = np.array([1.0, 0.0, h_and - 0.5, 0.0])
    i_joint = np.array([1.0, 1.0, h_and, 1.0])

    # Panel (a): Pairwise vs Joint mutual information
    ax = axs[0]
    ax.format(facecolor=PAPER)
    w = 0.25
    ax.bar(x - w, i_x0, width=w, color=TEAL, label="$I(X_0; Y)$")
    ax.bar(x, i_x1, width=w, color=GOLD, label="$I(X_1; Y)$")
    ax.bar(x + w, i_joint, width=w, color=INDIGO, label="$I(X_0, X_1; Y)$")
    ax.legend(loc="uc", frameon=False, ncols=3, fontsize=7.6)
    ax.format(
        abc="(a)",
        abcloc="l",
        title="Pairwise vs. joint information",
        titleloc="l",
        xlabel="Logic gate",
        ylabel="Mutual information ($I$, bits)",
        xticks=x,
        xticklabels=gates,
        ylim=(0.0, 1.24),
        yticks=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    style_axes(ax, "y")

    # Panel (b): Interaction gap Delta = I(X0,X1; Y) - I(X0; Y) - I(X1; Y)
    ax = axs[1]
    ax.format(facecolor=PAPER)
    delta = i_joint - i_x0 - i_x1
    colors = [TEAL if d < 0 else (SLATE if abs(d) < 1e-9 else ORANGE) for d in delta]
    ax.axhline(0.0, color=INK, linewidth=0.8)
    ax.bar(x, delta, width=0.52, color=colors)
    for xi, d in zip(x, delta):
        offset = 0.08 if d >= 0 else -0.11
        label = "0.000" if abs(d) < 1e-9 else f"{d:+.3f}"
        ax.text(
            xi,
            d + offset,
            label,
            ha="center",
            va="center",
            fontsize=8.0,
            color=INK,
        )
    ax.format(
        abc="(b)",
        abcloc="l",
        title="Whole minus sum of parts",
        titleloc="l",
        xlabel="Logic gate",
        ylabel="Interaction gap ($\\Delta$, bits)",
        xticks=x,
        xticklabels=gates,
        ylim=(-1.25, 1.25),
        yticks=[-1.0, -0.5, 0.0, 0.5, 1.0],
    )
    style_axes(ax, "y")

    export_embed(fig, "gate-mutual-info")


def render_gate_pid_synergy() -> None:
    """Part 3: PID atom decomposition across gates and noisy XOR synergy curve."""
    fig, axs = plt.subplots(
        ncols=2,
        refwidth=3.6,
        refaspect=1.35,
        share=False,
        wspace=3.4,
        facecolor=PAPER,
    )

    # Panel (a): Stacked PID atoms (Williams-Beer I_min, exact bits)
    ax = axs[0]
    ax.format(facecolor=PAPER)
    gates = ["RED", "UNQ", "AND", "XOR"]
    x = np.arange(len(gates))
    h_and = float(h2(0.25))
    red = np.array([1.0, 0.0, h_and - 0.5, 0.0])
    unq0 = np.array([0.0, 1.0, 0.0, 0.0])
    syn = np.array([0.0, 0.0, 0.5, 1.0])

    ax.bar(x, red, width=0.52, color=TEAL, label="Redundancy ($R$)")
    ax.bar(x, unq0, bottom=red, width=0.52, color=GOLD, label="Unique ($U_0$)")
    ax.bar(x, syn, bottom=red + unq0, width=0.52, color=ORANGE, label="Synergy ($S$)")
    ax.legend(loc="uc", frameon=False, ncols=3, fontsize=7.4)
    ax.format(
        abc="(a)",
        abcloc="l",
        title="PID atoms by gate ($I_{\\min}$)",
        titleloc="l",
        xlabel="Logic gate",
        ylabel="Information ($I$, bits)",
        xticks=x,
        xticklabels=gates,
        ylim=(0.0, 1.24),
        yticks=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    style_axes(ax, "y")

    # Panel (b): Noisy XOR synergy decay S(eta) = 1 - H_2(eta)
    ax = axs[1]
    ax.format(facecolor=PAPER)
    eta = np.linspace(0.0, 0.5, 201)
    syn_curve = 1.0 - h2(eta)
    pair_curve = np.zeros_like(eta)
    ax.plot(eta, syn_curve, color=ORANGE, linewidth=2.2, label="Synergy $S(\\eta)$")
    ax.plot(eta, pair_curve, color=INDIGO, linewidth=1.6, linestyle="--", label="Pairwise $I(X_i; Y)$")
    ax.scatter([0.0, 0.1, 0.25], [1.0, float(1.0 - h2(0.1)), float(1.0 - h2(0.25))], color=ORANGE, s=34, zorder=5)
    ax.legend(loc="ur", frameon=False, fontsize=8.0)
    ax.format(
        abc="(b)",
        abcloc="l",
        title="Noisy XOR: synergy survives noise",
        titleloc="l",
        xlabel="Output flip rate ($\\eta$)",
        ylabel="Information ($I$, bits)",
        xlim=(0.0, 0.5),
        ylim=(-0.05, 1.15),
        yticks=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    style_axes(ax, "y")

    export_embed(fig, "gate-pid-synergy")


def main() -> None:
    plt.rc["font.sans-serif"] = ["Plus Jakarta Sans", "DejaVu Sans"]
    plt.rc["axes.edgecolor"] = INK
    plt.rc["grid.color"] = GRID
    plt.rc["grid.linestyle"] = "--"
    plt.rc["grid.linewidth"] = 0.55
    plt.rc["grid.alpha"] = 0.85

    render_gate_entropy()
    render_gate_mutual_info()
    render_gate_pid_synergy()
    print("Generated 3 Plotato embeds and shared runtime in docs/.")


if __name__ == "__main__":
    main()
