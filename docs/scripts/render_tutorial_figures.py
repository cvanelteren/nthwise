"""Generate light and dark SVG figures for the Information Theory tutorials.

Run from the repository root:
    micromamba run -n ultraplot-dev python docs/scripts/render_tutorial_figures.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotato as plt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "public" / "tutorials"

THEMES = {
    "light": {
        "suffix": "",
        "bg": "#FDFBF7",
        "ink": "#1E1926",
        "muted": "#585064",
        "grid": "#DFD8CB",
        "indigo": "#290C56",
        "orange": "#FD5F00",
        "teal": "#1D6F63",
        "gold": "#C88A1A",
        "slate": "#7A7188",
    },
    "dark": {
        "suffix": "-dark",
        "bg": "#1A1722",
        "ink": "#F2EEE7",
        "muted": "#B2AABF",
        "grid": "#2C2738",
        "indigo": "#C3A8FF",
        "orange": "#FF741F",
        "teal": "#4ECDC4",
        "gold": "#F0B44C",
        "slate": "#8E869E",
    },
}


def h2(p: float | np.ndarray) -> np.ndarray:
    """Binary Shannon entropy H_2(p) in bits."""
    arr = np.asarray(p, dtype=float)
    out = np.zeros_like(arr)
    mask = (arr > 0.0) & (arr < 1.0)
    pm = arr[mask]
    out[mask] = -(pm * np.log2(pm) + (1.0 - pm) * np.log2(1.0 - pm))
    return out


def style_axes(ax, theme: dict[str, str], grid_axis: str = "y") -> None:
    """Editorial hairline axes: hide top/right spines, subtle dashed grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(theme["ink"])
    ax.spines["bottom"].set_color(theme["ink"])
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(
        direction="out",
        length=3.2,
        width=0.65,
        color=theme["muted"],
        labelcolor=theme["muted"],
    )
    ax.format(
        xlabelcolor=theme["ink"],
        ylabelcolor=theme["ink"],
        titlecolor=theme["ink"],
        abccolor=theme["ink"],
        gridcolor=theme["grid"],
        xgrid=(grid_axis in ("x", "both")),
        ygrid=(grid_axis in ("y", "both")),
    )


def save_svg(fig, name: str, theme: dict[str, str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}{theme['suffix']}.svg"
    fig.save(path, transparent=True)
    plt.close(fig)
    if theme["suffix"] == "-dark":
        svg = path.read_text(encoding="utf-8")
        # Plotato 0.5.0 SVG export currently writes legend labels with #000000.
        svg = svg.replace('fill="#000000"', f'fill="{theme["ink"].lower()}"')
        path.write_text(svg, encoding="utf-8")


def render_gate_entropy(theme: dict[str, str]) -> None:
    """Part 1: Binary entropy H(X) and gate output vs. conditional entropy."""
    fig, axs = plt.subplots(
        ncols=2,
        refwidth=3.6,
        refaspect=1.35,
        share=False,
        wspace=3.4,
        facecolor="none",
    )

    # Panel (a): Binary entropy curve H(X)
    ax = axs[0]
    ax.format(facecolor="none")
    p = np.linspace(0.0, 1.0, 201)
    h = h2(p)
    ax.plot(p, h, color=theme["indigo"], linewidth=2.2)
    ax.scatter([0.25], [float(h2(0.25))], color=theme["orange"], s=44, zorder=5)
    ax.scatter([0.5], [1.0], color=theme["indigo"], s=44, zorder=5)
    ax.annotate(
        "AND output ($p = 0.25$, 0.811 bits)",
        xy=(0.25, float(h2(0.25))),
        xytext=(0.30, 0.42),
        fontsize=8.0,
        color=theme["orange"],
        arrowprops={"arrowstyle": "->", "color": theme["orange"], "lw": 0.9},
    )
    ax.text(
        0.5,
        1.07,
        "Fair coin / XOR (1.0 bit)",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=theme["indigo"],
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
    style_axes(ax, theme, "y")

    # Panel (b): Gate output entropy H(Y) vs remaining H(Y | X_0)
    ax = axs[1]
    ax.format(facecolor="none")
    gates = ["RED", "UNQ", "AND", "XOR"]
    x = np.arange(len(gates))
    h_y = np.array([1.0, 1.0, float(h2(0.25)), 1.0])
    h_y_given_x0 = np.array([0.0, 0.0, 0.5, 1.0])
    w = 0.34
    ax.bar(
        x - w / 2,
        h_y,
        width=w,
        color=theme["indigo"],
        edgecolor=theme["bg"],
        linewidth=0.6,
        label="Output $H(Y)$",
    )
    ax.bar(
        x + w / 2,
        h_y_given_x0,
        width=w,
        color=theme["orange"],
        edgecolor=theme["bg"],
        linewidth=0.6,
        label="After $X_0$: $H(Y \\mid X_0)$",
    )
    leg = ax.legend(loc="uc", frameon=False, ncols=2, fontsize=7.8)
    for txt in leg.get_texts():
        txt.set_color(theme["ink"])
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
    style_axes(ax, theme, "y")

    save_svg(fig, "gate-entropy", theme)


def render_gate_mutual_info(theme: dict[str, str]) -> None:
    """Part 2: Pairwise vs. joint mutual information and the interaction gap."""
    fig, axs = plt.subplots(
        ncols=2,
        refwidth=3.6,
        refaspect=1.35,
        share=False,
        wspace=3.4,
        facecolor="none",
    )

    gates = ["RED", "UNQ", "AND", "XOR"]
    x = np.arange(len(gates))
    h_and = float(h2(0.25))
    i_x0 = np.array([1.0, 1.0, h_and - 0.5, 0.0])
    i_x1 = np.array([1.0, 0.0, h_and - 0.5, 0.0])
    i_joint = np.array([1.0, 1.0, h_and, 1.0])

    # Panel (a): Pairwise vs Joint mutual information
    ax = axs[0]
    ax.format(facecolor="none")
    w = 0.25
    ax.bar(x - w, i_x0, width=w, color=theme["teal"], edgecolor=theme["bg"], linewidth=0.6, label="$I(X_0; Y)$")
    ax.bar(x, i_x1, width=w, color=theme["gold"], edgecolor=theme["bg"], linewidth=0.6, label="$I(X_1; Y)$")
    ax.bar(x + w, i_joint, width=w, color=theme["indigo"], edgecolor=theme["bg"], linewidth=0.6, label="$I(X_0, X_1; Y)$")
    leg = ax.legend(loc="uc", frameon=False, ncols=3, fontsize=7.6)
    for txt in leg.get_texts():
        txt.set_color(theme["ink"])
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
    style_axes(ax, theme, "y")

    # Panel (b): Interaction gap Delta = I(X0,X1; Y) - I(X0; Y) - I(X1; Y)
    ax = axs[1]
    ax.format(facecolor="none")
    delta = i_joint - i_x0 - i_x1
    colors = [theme["teal"] if d < 0 else (theme["slate"] if abs(d) < 1e-9 else theme["orange"]) for d in delta]
    ax.axhline(0.0, color=theme["ink"], linewidth=0.8)
    ax.bar(x, delta, width=0.52, color=colors, edgecolor=theme["bg"], linewidth=0.6)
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
            color=theme["ink"],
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
    style_axes(ax, theme, "y")

    save_svg(fig, "gate-mutual-info", theme)


def render_gate_pid_synergy(theme: dict[str, str]) -> None:
    """Part 3: PID atom decomposition across gates and noisy XOR synergy curve."""
    fig, axs = plt.subplots(
        ncols=2,
        refwidth=3.6,
        refaspect=1.35,
        share=False,
        wspace=3.4,
        facecolor="none",
    )

    # Panel (a): Stacked PID atoms (Williams-Beer I_min, exact bits)
    ax = axs[0]
    ax.format(facecolor="none")
    gates = ["RED", "UNQ", "AND", "XOR"]
    x = np.arange(len(gates))
    h_and = float(h2(0.25))
    red = np.array([1.0, 0.0, h_and - 0.5, 0.0])
    unq0 = np.array([0.0, 1.0, 0.0, 0.0])
    syn = np.array([0.0, 0.0, 0.5, 1.0])

    ax.bar(x, red, width=0.52, color=theme["teal"], edgecolor=theme["bg"], linewidth=0.6, label="Redundancy ($R$)")
    ax.bar(x, unq0, bottom=red, width=0.52, color=theme["gold"], edgecolor=theme["bg"], linewidth=0.6, label="Unique ($U_0$)")
    ax.bar(x, syn, bottom=red + unq0, width=0.52, color=theme["orange"], edgecolor=theme["bg"], linewidth=0.6, label="Synergy ($S$)")
    leg = ax.legend(loc="uc", frameon=False, ncols=3, fontsize=7.4)
    for txt in leg.get_texts():
        txt.set_color(theme["ink"])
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
    style_axes(ax, theme, "y")

    # Panel (b): Noisy XOR synergy decay S(eta) = 1 - H_2(eta)
    ax = axs[1]
    ax.format(facecolor="none")
    eta = np.linspace(0.0, 0.5, 201)
    syn_curve = 1.0 - h2(eta)
    pair_curve = np.zeros_like(eta)
    ax.plot(eta, syn_curve, color=theme["orange"], linewidth=2.2, label="Synergy $S(\\eta)$")
    ax.plot(eta, pair_curve, color=theme["indigo"], linewidth=1.6, linestyle="--", label="Pairwise $I(X_i; Y)$")
    ax.scatter(
        [0.0, 0.1, 0.25],
        [1.0, float(1.0 - h2(0.1)), float(1.0 - h2(0.25))],
        color=theme["orange"],
        s=34,
        zorder=5,
    )
    leg = ax.legend(loc="ur", frameon=False, fontsize=8.0)
    for txt in leg.get_texts():
        txt.set_color(theme["ink"])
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
    style_axes(ax, theme, "y")

    save_svg(fig, "gate-pid-synergy", theme)


def main() -> None:
    plt.rc["font.sans-serif"] = ["Plus Jakarta Sans", "DejaVu Sans"]
    plt.rc["grid.linestyle"] = "--"
    plt.rc["grid.linewidth"] = 0.55
    plt.rc["grid.alpha"] = 0.85

    for theme in THEMES.values():
        plt.rc["axes.edgecolor"] = theme["ink"]
        plt.rc["grid.color"] = theme["grid"]
        plt.rc["text.color"] = theme["ink"]
        render_gate_entropy(theme)
        render_gate_mutual_info(theme)
        render_gate_pid_synergy(theme)
    print(f"Generated light and dark SVG figures in {OUT_DIR}.")


if __name__ == "__main__":
    main()
