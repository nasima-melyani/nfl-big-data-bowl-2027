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

from config.config import EXPLORATORY_JSON, FIGURES_DIR, RESULTS_JSON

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


# Models drawn in each panel: (key in results.json, label, is_confirmatory).
SPEED_MODELS: tuple[tuple[str, str, bool], ...] = (
    ("h1", "H1 (primary)", True),
    ("sensitivity_h1_no_draft", "Without draft position", False),
)
CUSHION_MODELS: tuple[tuple[str, str, bool], ...] = (
    ("h2", "H2 (secondary)", True),
    ("sensitivity_h2_no_draft", "Without draft position", False),
    ("placebo_short_pass", "Placebo: short passes", False),
    ("secondary_seasons_2_3", "Seasons 2 and 3 (same receivers)", False),
)


def _forest_panel(ax: plt.Axes, results: dict, models: tuple, title: str, unit: str) -> None:
    """Draw one panel of coefficients with their bootstrap intervals.

    Args:
        ax: Axes to draw on.
        results: Output of load_results.
        models: Rows to draw, as (key, label, is_confirmatory).
        title: Panel title.
        unit: Unit of the coefficient, used as the x label.
    """
    rows = [(key, label, main) for key, label, main in models if key in results]
    for i, (key, label, main) in enumerate(rows):
        boot = results[key]["bootstrap"]
        colour = ACCENT if main else INK
        ax.errorbar(boot["estimate"], i,
                    xerr=[[boot["estimate"] - boot["ci_low"]], [boot["ci_high"] - boot["estimate"]]],
                    fmt="o" if main else "s", color=colour, ecolor=colour, elinewidth=1.6,
                    capsize=4, markersize=7 if main else 5.5,
                    markerfacecolor=colour if main else "white", markeredgewidth=1.4)
        ax.annotate(f"{boot['estimate']:+.2f}  [{boot['ci_low']:+.2f}, {boot['ci_high']:+.2f}]",
                    (boot["ci_high"], i), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_yticks(range(len(rows)), [f"{label}\nn = {results[key]['n']}" for key, label, _ in rows],
                  fontsize=8.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    ax.set_xlabel(unit, fontsize=8.5)
    ax.margins(x=0.45)
    ax.spines[["top", "right"]].set_visible(False)


def figure_effect_with_interval(results: dict, name: str = "fig2_confirmatory_effect") -> str:
    """The confirmatory coefficients and their checks, with 95% bootstrap intervals.

    The two outcomes have different units, so each gets its own panel and its own axis.
    The interval is the point of this figure, not the estimate: with a variance inflation
    factor near eight, the width is the result as much as the centre.

    Args:
        results: Output of load_results.
        name: File name without extension.

    Returns:
        The path written.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6),
                                      gridspec_kw={"width_ratios": [1, 1.35]})
    _forest_panel(left, results, SPEED_MODELS, "Game top speed", "yd/s of game top speed per 1 yd/s of sensor peak speed")
    _forest_panel(right, results, CUSHION_MODELS, "Pre-snap cushion", "yd of cushion per 1 yd/s of sensor peak speed")
    fig.suptitle("Effect of Combine sensor peak speed, holding the 40-yard time fixed (95% bootstrap interval)",
                 fontsize=10.5, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    return save(fig, name)


def figure_class_stability(results: dict, name: str = "fig3_class_stability") -> str:
    """The sensor coefficient when each draft class is left out in turn.

    Args:
        results: Output of load_results.
        name: File name without extension.

    Returns:
        The path written.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
    for ax, key, title in ((axes[0], "h1", "H1: game top speed"), (axes[1], "h2", "H2: pre-snap cushion")):
        block = results[key]
        classes = block["leave_one_class_out"]
        xs = [str(c["held_out_class"]) for c in classes]
        ys = [c["beta_without_this_class"] for c in classes]
        colour = ACCENT if key == "h1" else INK
        ax.axhline(block["beta"], color=colour, linewidth=1, linestyle=":")
        ax.axhline(0, color=MUTED, linewidth=1, linestyle="--")
        ax.plot(xs, ys, "o", color=colour, markersize=7)
        for x, y in zip(xs, ys):
            below = y < block["beta"]
            ax.annotate(f"{y:+.2f}", (x, y), xytext=(0, -16 if below else 9),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_xlabel("Draft class left out", fontsize=8.5)
        ax.set_ylabel("Sensor coefficient without that class", fontsize=8.5)
        ax.text(0.98, 0.97, f"all classes: {block['beta']:+.2f} (dotted line)", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=INK)
        top = max(max(ys), block["beta"], 0)
        ax.set_ylim(min(min(ys), 0) - 0.1, top * 1.25 + 0.1)
        ax.margins(x=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return save(fig, name)


def figure_sensor_vs_stopwatch(results: dict, name: str = "fig1_sensor_vs_stopwatch") -> str:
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


def figure_added_variable(exploratory: dict, name: str = "fig4_added_variable") -> str:
    """The part of the sensor the stopwatch does not explain, against game top speed.

    Both axes are residuals after removing the 40-yard time, draft pick and undrafted
    status. The slope of the line is the confirmatory H1 coefficient. Receivers carry
    anonymous ids and no label, so no point can be read as a named player.

    Args:
        exploratory: Output of load_exploratory.
        name: File name without extension.

    Returns:
        The path written.
    """
    block = exploratory["added_variable"]
    xs = [p["x"] for p in block["points"]]
    ys = [p["y"] for p in block["points"]]
    lo, hi = min(xs), max(xs)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(xs, ys, s=26, facecolors="white", edgecolors=INK, linewidths=1.1, zorder=3)
    ax.plot([lo, hi], [block["slope"] * lo, block["slope"] * hi], color=ACCENT, linewidth=2.2, zorder=4)
    ax.axhline(0, color=MUTED, linewidth=0.8, linestyle="--")
    ax.axvline(0, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set_xlabel("Sensor peak speed not explained by 40 time and draft position (yd/s)", fontsize=8.5)
    ax.set_ylabel("Game top speed not explained by the same (yd/s)", fontsize=8.5)
    ax.set_title(f"n = {block['n']} rookie receivers; line slope {block['slope']:+.2f} (the H1 coefficient)",
                 fontsize=9.5, loc="left", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return save(fig, name)


def figure_out_of_class(exploratory: dict, name: str = "fig5_out_of_class_error") -> str:
    """Prediction error on a draft class the model never saw, without and with the sensor.

    Args:
        exploratory: Output of load_exploratory.
        name: File name without extension.

    Returns:
        The path written.
    """
    block = exploratory["out_of_class"]
    rows = [(f"Class {year}", v["rmse_without_sensor"], v["rmse_with_sensor"], v["n"])
            for year, v in sorted(block["per_class"].items())]
    rows.append(("All three", block["rmse_without_sensor"], block["rmse_with_sensor"], block["n"]))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, (label, without, with_, n) in enumerate(rows):
        ax.plot([without, with_], [i, i], color=MUTED, linewidth=1.6, zorder=2)
        ax.plot(without, i, "o", markerfacecolor="white", markeredgecolor=INK, markersize=8, zorder=3)
        ax.plot(with_, i, "o", color=ACCENT, markersize=8, zorder=3)
    ax.set_yticks(range(len(rows)), [f"{label}\nn = {n}" for label, _, _, n in rows], fontsize=8.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("Prediction error (RMSE, yd/s): hollow = without the sensor, filled = with it", fontsize=8.5)
    ax.set_title("Error on a draft class left out of the fit", fontsize=10, loc="left", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return save(fig, name)


def load_exploratory(path: str = EXPLORATORY_JSON) -> dict | None:
    """Read the exploratory results if the follow-up has been run.

    Args:
        path: Location of exploratory.json.

    Returns:
        The parsed tree, or None when the file does not exist.
    """
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    """Draw every figure the writeup needs."""
    results = load_results()
    paths = [figure_sensor_vs_stopwatch(results), figure_effect_with_interval(results),
             figure_class_stability(results)]
    exploratory = load_exploratory()
    if exploratory is None:
        print("no exploratory.json: the two exploratory figures were not drawn")
    else:
        paths += [figure_added_variable(exploratory), figure_out_of_class(exploratory)]
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
