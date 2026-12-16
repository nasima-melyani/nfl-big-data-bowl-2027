"""Figures, drawn only from results.json.

This module computes nothing. Every number it draws is read from the results file
produced by the confirmatory run. That rule exists because the previous version of this
project hard-coded figures, and a figure that contradicts a table destroys a jury's
trust in everything else.
"""
import json
import os

import matplotlib
import matplotlib.pyplot as plt

from config.config import FIGURES_DIR, RESULTS_JSON

matplotlib.use("Agg")

INK: str = "#1b1b1b"
ACCENT: str = "#c2410c"
MUTED: str = "#9ca3af"


def load_results(path: str = RESULTS_JSON) -> dict:
    """Read the single source of every published number.

    Args:
        path: Location of results.json.

    Returns:
        The parsed result tree.

    Raises:
        FileNotFoundError: If the confirmatory run has not produced the file yet.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run src/models/confirmatory.py first")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save(fig: plt.Figure, name: str) -> str:
    """Write a figure to the figures folder.

    Args:
        fig: The figure to write.
        name: File name without extension.

    Returns:
        The path written.
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, f"{name}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def figure_effect_with_interval(results: dict, name: str = "fig4_confirmatory_effect") -> str:
    """The confirmatory coefficients with their bootstrap intervals.

    The interval is the point of this figure, not the estimate: with a variance
    inflation factor near eight, the width is the result as much as the centre.

    Args:
        results: Output of load_results.
        name: File name without extension.

    Returns:
        The path written.
    """
    labels, centres, lows, highs = [], [], [], []
    for key, title in (("h1", "H1: game top speed"), ("h2", "H2: pre-snap cushion")):
        if key not in results:
            continue
        boot = results[key]["bootstrap"]
        labels.append(f"{title}\n(n = {results[key]['n']}, {results[key]['units']})")
        centres.append(boot["estimate"])
        lows.append(boot["estimate"] - boot["ci_low"])
        highs.append(boot["ci_high"] - boot["estimate"])

    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.errorbar(centres, range(len(centres)), xerr=[lows, highs], fmt="o",
                color=ACCENT, ecolor=INK, elinewidth=1.4, capsize=5, markersize=7)
    ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_xlabel("Effect of Combine sensor peak speed, per yd/s, with 95% interval", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    return save(fig, name)


def figure_sensor_vs_stopwatch(results: dict, name: str = "fig3_sensor_vs_stopwatch") -> str:
    """How much the sensor and the stopwatch overlap, as a single annotated bar.

    Args:
        results: Output of load_results.
        name: File name without extension.

    Returns:
        The path written.
    """
    shared = results["combine"]["pearson_forty_vs_sensor"] ** 2 * 100
    unique = 100 - shared
    fig, ax = plt.subplots(figsize=(7.5, 1.9))
    ax.barh([0], [shared], color=MUTED, height=0.5)
    ax.barh([0], [unique], left=[shared], color=ACCENT, height=0.5)
    ax.text(shared / 2, 0, f"shared with the stopwatch\n{shared:.1f}%", ha="center", va="center",
            fontsize=9, color="white")
    ax.text(shared + unique / 2, 0, f"sensor only\n{unique:.1f}%", ha="center", va="center",
            fontsize=9, color="white")
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel("Variance of Combine sensor peak speed, WR and TE", fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    return save(fig, name)


def main() -> None:
    """Draw every figure the writeup needs."""
    results = load_results()
    for path in (figure_sensor_vs_stopwatch(results), figure_effect_with_interval(results)):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
