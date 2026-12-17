"""Figures for study 2 (post-result, descriptive; not part of the frozen protocol).

Reads the result of record (results_2.json) and rebuilds the analysis sample with the frozen
pipeline (confirmatory_2.py). Six anonymous figures, no player identifier is ever drawn:
    figure_1_link.png            schematic of the link between the Combine sensor and game get-off.
    figure_2_sample.png          sample composition by position (numbers from results_2.json).
    figure_3_sensor_vs_stopwatch.png  drill peak speed against the 40-yard time (one point per player).
    figure_4_forest.png          coefficient and 95 % CI of the primary model and of the
                                 robustness analyses that have a CI (numbers from results_2.json).
    figure_5_added_variable.png  adjusted get-off vs adjusted drill peak (Frisch-Waugh residuals).
    figure_6_class_stability.png coefficient when each draft class is left out (results_2.json).
Integrity checks: the slope of figure 5 must equal the primary coefficient, and the correlation of
figure 3 must equal the one recorded in the predictor audit of results_2.json.

Usage:
    python figures_2.py --results results/results_2.json --outdir figures
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

import confirmatory_2 as c2  # noqa: E402

BLUE: str = "#0072B2"
ORANGE: str = "#D55E00"
INK: str = "#1f2937"
GREY: str = "#6b7280"
LIGHT: str = "#d1d5db"
SLOPE_TOL: float = 1e-9
CORR_TOL: float = 5.1e-5  # the audit stores correlations rounded to 4 decimals
DPI: int = 200
FOREST_ROWS: tuple = (
    ("Primary model (H1)", "primary"),
    ("40-yard sensor peak (R1)", "R1_forty_sensor_peak"),
    ("Without draft terms (R3)", "R3_lean_no_draft_terms"),
    ("Defensive line only (R5)", "R5_dl_only"),
)


def load_results(path: str) -> dict:
    """Read results_2.json."""
    with open(path) as fh:
        return json.load(fh)


def pick_block(res: dict, key: str) -> dict:
    """Return the primary block or a robustness block of results_2.json."""
    return res["primary"] if key == "primary" else res["robustness"][key]


def style_axes(ax) -> None:
    """Quiet axes: no top/right spines, light grid, ink-coloured text."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LIGHT)
    ax.tick_params(colors=GREY, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def forest_figure(res: dict, out: Path) -> None:
    """Figure 1: coefficient and percentile 95 % CI, one row per analysis."""
    rows = [(label, pick_block(res, key)) for label, key in FOREST_ROWS]
    fig, ax = plt.subplots(figsize=(8.2, 3.7))
    fig.subplots_adjust(left=0.25, right=0.70, top=0.86, bottom=0.27)
    lo_all = min(b["ci95_percentile"][0] for _, b in rows)
    hi_all = max(b["ci95_percentile"][1] for _, b in rows)
    margin = 0.12 * (hi_all - lo_all)
    ax.set_xlim(min(lo_all, 0) - margin, max(hi_all, 0) + margin)
    for i, (label, b) in enumerate(rows):
        y = len(rows) - 1 - i
        lo, hi = b["ci95_percentile"]
        main = i == 0
        ax.plot([lo, hi], [y, y], color=BLUE, lw=2.6 if main else 1.6, solid_capstyle="round")
        ax.plot(b["coef"], y, "o", color=BLUE, ms=8 if main else 6, mec="white", mew=1.2, zorder=3)
        ax.text(1.03, y, f"{b['coef']:+.3f}  [{lo:+.3f}, {hi:+.3f}]  n={b['n']}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK, clip_on=False)
    ax.axvline(0, color=GREY, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _ in reversed(rows)], fontsize=9.5, color=INK)
    ax.set_xlabel("Seconds of get-off per yard/s of drill peak speed\n"
                  "negative = faster drill goes with faster get-off (expected direction)", fontsize=9)
    ax.set_title("Drill peak speed and game get-off: coefficient and 95% CI",
                 loc="left", fontsize=11, color=INK, pad=10)
    style_axes(ax)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def residualize(v: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Residuals of v after least squares on z (z includes the constant)."""
    beta, *_ = np.linalg.lstsq(z, v, rcond=None)
    return v - z @ beta


def added_variable_data(d) -> tuple:
    """Frisch-Waugh residuals of get-off and drill peak on the adjustment covariates.

    Returns:
        (x residuals, y residuals, slope).
    """
    covariates = [p for p in c2.PREDICTORS if p != c2.TARGET]
    z = c2.design(d, covariates)
    rx = residualize(d[c2.TARGET].to_numpy(float), z)
    ry = residualize(d["y"].to_numpy(float), z)
    return rx, ry, float(rx @ ry / (rx @ rx))


def added_variable_figure(d, res: dict, out: Path) -> float:
    """Figure 2: adjusted get-off against adjusted drill peak, with the fitted slope."""
    rx, ry, slope = added_variable_data(d)
    coef = res["primary"]["coef"]
    if abs(slope - coef) > SLOPE_TOL:
        raise ValueError(f"slope {slope} differs from the recorded coefficient {coef}")
    lo, hi = res["primary"]["ci95_percentile"]
    edge = d["edge"].to_numpy(bool)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.scatter(rx[~edge], ry[~edge], s=34, color=ORANGE, marker="s", edgecolor="white", lw=0.8,
               label="Interior line (DT, NT)", zorder=3)
    ax.scatter(rx[edge], ry[edge], s=38, color=BLUE, marker="o", edgecolor="white", lw=0.8,
               label="Edge (DE, OLB)", zorder=3)
    xs = np.array([rx.min(), rx.max()])
    ax.plot(xs, slope * xs, color=INK, lw=1.8, zorder=2)
    ax.axhline(0, color=LIGHT, lw=0.8)
    ax.axvline(0, color=LIGHT, lw=0.8)
    ax.set_xlabel("Drill peak speed, adjusted (yard/s)", fontsize=9.5)
    ax.set_ylabel("Get-off time, adjusted (s)", fontsize=9.5)
    ax.set_title(f"Adjusted get-off vs adjusted drill peak ({len(d)} players)\n"
                 f"slope {slope:+.3f} s per yard/s, 95% CI [{lo:+.3f}, {hi:+.3f}]",
                 loc="left", fontsize=10.5, color=INK, pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return slope


def link_figure(out: Path) -> None:
    """Figure 1: illustrative schematic of the Combine-to-game link (no data)."""
    plt.rcParams["font.family"] = "DejaVu Sans"  # the font of the Kaggle images, wider than most
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc="white", ec=color, lw=1.8))
        ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="center", fontsize=10, weight="bold", color=color)
        ax.text(x + w / 2, y + h / 2 - 3, body, ha="center", va="center", fontsize=8.6, color=INK, linespacing=1.5)

    box(2, 14, 38, 26, "Combine, pass rush drill",
        "10 Hz sensor tracking\npeak speed per attempt\n(mean of the first\ntwo attempts)", BLUE)
    box(60, 14, 38, 26, "Regular-season games",
        "10 Hz game tracking\nget-off: seconds from the snap\nto the line of scrimmage\n(lower = faster)", ORANGE)
    ax.add_patch(FancyArrowPatch((41.5, 27), (58.5, 27), arrowstyle="-|>", mutation_scale=18, lw=2, color=INK))
    ax.text(50, 31.5, "predicts?", ha="center", fontsize=9.5, color=INK)
    ax.text(50, 6.5, "beyond: 40-yard time, 10-yard time, draft position, edge or interior role",
            ha="center", fontsize=8.8, color=GREY)
    ax.set_title("From the Combine sensor to game performance (illustrative schematic)",
                 loc="left", fontsize=11, color=INK, pad=6)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def sample_figure(res: dict, out: Path) -> None:
    """Figure 2: players per position, from the predictor audit of results_2.json."""
    audit = res["predictor_audit"]
    order = ["DE", "OLB", "DT", "NT"]
    counts = [audit["positions"][p] for p in order]
    colors = [BLUE if p in ("DE", "OLB") else ORANGE for p in order]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ypos = np.arange(len(order))[::-1]
    ax.barh(ypos, counts, color=colors, height=0.62)
    for y, c in zip(ypos, counts):
        ax.text(c + 0.4, y, str(c), va="center", fontsize=9.5, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels(order, fontsize=10, color=INK)
    ax.set_xlim(0, max(counts) * 1.15)
    ax.set_xlabel("Number of players", fontsize=9.5)
    ax.set_title(f"Analysis sample: {audit['n']} players  (edge {audit['edge']}, interior {audit['interior']}, "
                 f"undrafted {audit['undrafted']})", loc="left", fontsize=10.5, color=INK, pad=10)
    ax.text(0.99, 0.06, "Blue: edge (DE, OLB)    Orange: interior (DT, NT)", transform=ax.transAxes,
            ha="right", fontsize=8.3, color=GREY)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def sensor_vs_stopwatch_figure(d, res: dict, out: Path) -> float:
    """Figure 3: drill peak speed against the 40-yard time; checks the recorded correlation."""
    x = d["forty"].to_numpy(float)
    y = d[c2.TARGET].to_numpy(float)
    r = float(np.corrcoef(x, y)[0, 1])
    recorded = res["predictor_audit"]["correlations"][c2.TARGET]["forty"]
    if abs(r - recorded) > CORR_TOL:
        raise ValueError(f"correlation {r} differs from the recorded {recorded}")
    edge = d["edge"].to_numpy(bool)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.scatter(x[~edge], y[~edge], s=34, color=ORANGE, marker="s", edgecolor="white", lw=0.8,
               label="Interior line (DT, NT)", zorder=3)
    ax.scatter(x[edge], y[edge], s=38, color=BLUE, marker="o", edgecolor="white", lw=0.8,
               label="Edge (DE, OLB)", zorder=3)
    slope, icpt = np.polyfit(x, y, 1)
    xs = np.array([x.min(), x.max()])
    ax.plot(xs, icpt + slope * xs, color=INK, lw=1.6, zorder=2)
    ax.set_xlabel("Official 40-yard dash time (s)", fontsize=9.5)
    ax.set_ylabel("Drill peak speed, centered by draft year (yard/s)", fontsize=9.5)
    ax.set_title(f"Drill peak speed against the 40-yard time\n"
                 f"correlation {r:+.2f} across {len(d)} players", loc="left", fontsize=10.5, color=INK, pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return r


def stability_figure(res: dict, out: Path) -> None:
    """Figure 6: coefficient with each draft class left out, against the primary interval."""
    lo, hi = res["primary"]["ci95_percentile"]
    folds = res["robustness"]["R4_leave_one_draft_class_out"]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    fig.subplots_adjust(left=0.22, right=0.82, top=0.86, bottom=0.22)
    ax.axvspan(lo, hi, color=BLUE, alpha=0.12, lw=0)
    ax.axvline(0, color=GREY, lw=1, ls=(0, (4, 3)))
    ax.axvline(res["primary"]["coef"], color=BLUE, lw=1.2)
    years = sorted(folds)
    for i, yr in enumerate(years):
        y = len(years) - 1 - i
        b = folds[yr]
        ax.plot(b["coef"], y, "o", color=BLUE, ms=8, mec="white", mew=1.2, zorder=3)
        label = f"{b['coef']:+.3f}" + (f"   n={b['n']}" if "n" in b else "")
        ax.text(1.03, y, label, transform=ax.get_yaxis_transform(), va="center", fontsize=8.8,
                color=INK, clip_on=False)
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels([f"Without class {yr}" for yr in reversed(years)], fontsize=9.5, color=INK)
    ax.set_ylim(-0.6, len(years) - 0.2)
    ax.set_xlim(min(lo, 0) - 0.01, max(hi, 0) + 0.01)
    ax.set_xlabel("Coefficient (seconds per yard/s). Shaded: 95% interval of the primary model", fontsize=9)
    ax.set_title("The coefficient when each draft class is left out", loc="left", fontsize=11, color=INK, pad=10)
    style_axes(ax)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point. Returns 0 on success."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=c2.OUT_DEFAULT)
    ap.add_argument("--base", default=c2.BASE_DEFAULT)
    ap.add_argument("--outdir", default="figures")
    a = ap.parse_args(argv)
    t0 = time.time()
    print("START figures_2")
    res = load_results(a.results)
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    link_figure(outdir / "figure_1_link.png")
    sample_figure(res, outdir / "figure_2_sample.png")
    d = c2.build_sample(c2.load_inputs(a.base))
    r = sensor_vs_stopwatch_figure(d, res, outdir / "figure_3_sensor_vs_stopwatch.png")
    print(f"correlation check passed ({r:+.4f} matches the recorded audit)")
    forest_figure(res, outdir / "figure_4_forest.png")
    slope = added_variable_figure(d, res, outdir / "figure_5_added_variable.png")
    print(f"slope check passed ({slope:+.6f} equals the recorded coefficient)")
    stability_figure(res, outdir / "figure_6_class_stability.png")
    print(f"END figures_2 ({time.time() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
