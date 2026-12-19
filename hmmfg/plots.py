"""Figures used in the notebook and the README."""

import matplotlib.pyplot as plt
import numpy as np

from .robot import COLOR_OF, COLORS, POSITIONS, SIZE, to_grid

FILL = {"r": "#d9694f", "g": "#6aa66a", "b": "#5b87c5", "y": "#e5c04e"}
NAMES = {"r": "red", "g": "green", "b": "blue", "y": "yellow"}
INK, MUTED, WALL = "#222222", "#777777", "#3b3b3b"


def _grid_axes(ax):
    ax.set(xlim=(-0.5, SIZE - 0.5), ylim=(SIZE - 0.5, -0.5), xticks=[], yticks=[], aspect="equal")
    for position in POSITIONS:
        if position not in COLOR_OF:
            column, row = _cell(position)
            ax.add_patch(plt.Rectangle((column - 0.5, row - 0.5), 1, 1, color=WALL, lw=0))


def _cell(position):
    x, y = map(int, position.split(":"))
    return x - 1, SIZE - y


def belief_over_time(walk, filtered, smoothed, steps):
    """World and true position, filtered belief and smoothed belief at some time steps."""
    fig, axes = plt.subplots(3, len(steps), figsize=(1.35 * len(steps) + 1.6, 5.1),
                             layout="constrained")
    for column, t in enumerate(steps):
        position, seen = walk[t - 1]
        wrong = seen != COLOR_OF[position]
        world, *beliefs = axes[:, column]
        _grid_axes(world)
        for place, color in COLOR_OF.items():
            c, r = _cell(place)
            world.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color=FILL[color], lw=0))
        world.set_title(f"t = {t}\nsees {NAMES[seen]}{' (wrong)' if wrong else ''}",
                        fontsize=9, color=INK)
        for ax, belief in zip(beliefs, (filtered[t - 1], smoothed[t - 1])):
            image = ax.imshow(to_grid(belief), cmap="Blues", vmin=0, vmax=1)
            _grid_axes(ax)
        for ax in axes[:, column]:
            ax.plot(*_cell(position), "o", ms=10, mfc="none", mec="white", mew=3.5)
            ax.plot(*_cell(position), "o", ms=10, mfc="none", mec=INK, mew=1.6)
    labels = ["World", "Filtering\n$p(h_t\\,|\\,v_{1:t})$", "Smoothing\n$p(h_t\\,|\\,v_{1:T})$"]
    for ax, label in zip(axes[:, 0], labels):
        ax.set_ylabel(label, fontsize=10, color=INK)
    fig.colorbar(image, ax=axes[1:, :], shrink=0.7, pad=0.01, label="Probability")
    return fig


def accuracy_by_step(estimates, truth, max_step=40):
    """Share of walks located correctly at every step, at the start of the walk."""
    fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
    steps = np.arange(1, max_step + 1)
    styles = {"smoothing": "#2a5ea8", "filtering": "#d07a2d", "color only": MUTED}
    for name, color in styles.items():
        curve = (estimates[name] == truth).mean(axis=0)[:max_step]
        ax.plot(steps, curve, color=color, lw=2)
        ax.annotate(name.capitalize(), (max_step, curve[-5:].mean()), xytext=(6, 0),
                    textcoords="offset points", va="center", color=color, fontsize=9)
    ax.set(xlabel="Step", ylabel="Correct positions", ylim=(0, 1), xlim=(1, max_step))
    ax.yaxis.set_major_formatter("{x:.0%}")
    _clean(ax)
    return fig


def typo_errors(rates):
    """Wrong letters before and after correction for growing error rates."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    x = np.array([float(r) for r in rates])
    styles = {"before": ("As typed", MUTED), "letter_only": ("Letter by letter", "#d07a2d"),
              "after": ("HMM (Viterbi)", "#2a5ea8")}
    offset = {"before": 5, "letter_only": -5, "after": 0}
    for key, (label, color) in styles.items():
        mean = np.array([r[key]["mean"] for r in rates.values()])
        std = np.array([r[key]["std"] for r in rates.values()])
        ax.errorbar(x, mean, yerr=std, color=color, lw=2, marker="o", ms=5)
        ax.annotate(label, (x[-1], mean[-1]), xytext=(9, offset[key]), textcoords="offset points",
                    va="center", color=color, fontsize=9)
    ax.set(xlabel="Probability of a typo per letter", ylabel="Wrong letters", ylim=(0, 0.32))
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    _clean(ax)
    return fig


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
