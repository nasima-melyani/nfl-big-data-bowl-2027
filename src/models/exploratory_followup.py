"""NFL Big Data Bowl 2027 - exploratory follow-up to the confirmatory run.

STATUS: post hoc and exploratory. Nothing here belongs to the frozen protocol
(docs/decisions.md) and nothing here can change, replace or re-rank its result. It
answers three questions the confirmatory run left open, using the same data and the
same construction of the analytic table:

1. Added-variable data: the part of sensor peak speed that the 40-yard time, draft
   pick and undrafted status do not explain, against the part of game top speed that
   they do not explain. Its slope equals the confirmatory H1 coefficient by
   construction (Frisch-Waugh), and the script checks it. Receivers get anonymous ids.
2. Out-of-class prediction: does adding the sensor to the model reduce the error made
   on a draft class the model never saw, compared with the same model without it?
3. Selection: do the receivers who reached 20 routes differ from the other Combine
   receivers on the Combine measures and on draft position?

It rebuilds the analytic table with the functions of confirmatory.py, imported as a
module, so confirmatory.py must sit in the folder named by NFL_SCRIPT_DIR (default
/kaggle/working). Importing does not run the test: main() there is guarded.

Run it AFTER the confirmatory run, in the same Kaggle session or any session where
/kaggle/working/results.json is still present, so the script can check that it
reproduces the confirmatory H1 sample size and coefficient.
"""
import json
import os
import sys
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.environ.get("NFL_SCRIPT_DIR", "/kaggle/working"))
import confirmatory as cf  # noqa: E402  (path set just above)

# ----------------------------------------------------------------------------- settings
OUT_JSON: str = os.environ.get("NFL_EXPLORATORY_JSON", "/kaggle/working/exploratory.json")
OUT_TXT: str = os.environ.get("NFL_EXPLORATORY_TXT", "/kaggle/working/exploratory_report.txt")
OUT_LOG: str = os.environ.get("NFL_EXPLORATORY_LOG", "/kaggle/working/exploratory.log")
CONFIRMATORY_JSON: str = os.environ.get("NFL_RESULTS_JSON", "/kaggle/working/results.json")
TOTAL_STEPS: int = 4
SEED_OFFSET: int = 1                 # separate random stream from the confirmatory seed
N_BOOTSTRAP: int = cf.N_BOOTSTRAP
BETA_TOLERANCE: float = 1e-6
SELECTION_COLUMNS: tuple[str, ...] = ("forty", "sensor_peak", "draft_pick", "undrafted")
STATUS: str = "post_hoc_exploratory: not part of the frozen protocol, cannot change its result"


# ----------------------------------------------------------------------------- table
def build_h1_frame(rep: cf.Report) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rebuild the H1 analytic table exactly as confirmatory.py steps 1 to 5 do.

    Args:
        rep: Report receiving the progress lines.

    Returns:
        The Combine predictors, the player metadata, and the H1 table (one row per
        receiver with game top speed adjusted for the routes run).
    """
    root = cf.discover_root()
    plays, meta = cf.build_cohort(root, rep)
    rookie = plays[plays.season_in_league == cf.ROOKIE_SEASON]
    combine = cf.combine_predictors(root)
    keys = set(map(tuple, rookie[["game_id", "play_id", "nfl_id"]].drop_duplicates().to_numpy()))
    peaks = cf.game_peak_speed(root, keys, rep)
    peaks = peaks.merge(rookie[["game_id", "play_id", "nfl_id", "route_ran"]].drop_duplicates(),
                        on=["game_id", "play_id", "nfl_id"], how="left")
    y1 = cf.adjusted_mean(peaks, "peak", ["route_ran"], cf.MIN_ROUTES_H1)
    context = rookie.assign(
        zone=(rookie.team_coverage_man_zone == "ZONE_COVERAGE").astype(float),
        slot=(rookie.lined_up_position == "SLOT_WR").astype(float),
    ).groupby("nfl_id").agg(share_zone=("zone", "mean"), share_slot=("slot", "mean"),
                            mean_yards_to_go=("yards_to_go", "mean")).reset_index()
    base = (combine.dropna(subset=["sensor_peak", "forty"])
            .merge(meta[["nfl_id", "draft_year", "draft_pick", "undrafted"]], on="nfl_id")
            .merge(context, on="nfl_id"))
    return combine, meta, base.merge(y1, on="nfl_id")


def reproduction_check(frame: pd.DataFrame) -> dict[str, Any]:
    """Compare the rebuilt H1 table with the stored confirmatory result.

    Args:
        frame: The rebuilt H1 table.

    Returns:
        The rebuilt sample size and coefficient, and whether they match the stored ones.
        If results.json is absent the check is reported as not run.
    """
    fit = cf.ols(frame.peak_adj.to_numpy(), frame[["sensor_peak", *cf.H1_CONTROLS]].to_numpy())
    out: dict[str, Any] = {"n": int(len(frame)), "beta": float(fit["beta"][1])}
    if not os.path.exists(CONFIRMATORY_JSON):
        out["checked"] = False
        return out
    with open(CONFIRMATORY_JSON, encoding="utf-8") as fh:
        stored = json.load(fh)["h1"]
    out.update({"checked": True, "stored_n": stored["n"], "stored_beta": stored["beta"],
                "matches": bool(stored["n"] == len(frame)
                                and abs(stored["beta"] - fit["beta"][1]) < BETA_TOLERANCE)})
    return out


# ----------------------------------------------------------------------------- analyses
def residualise(y: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """Remove from y what a linear model on the controls explains.

    Args:
        y: Vector of length n.
        controls: Matrix of shape (n, k), without the intercept.

    Returns:
        The residuals of y.
    """
    design = np.column_stack([np.ones(len(y)), controls])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def added_variable(frame: pd.DataFrame, rng: np.random.Generator) -> dict[str, Any]:
    """Data for the added-variable plot of sensor peak speed.

    Args:
        frame: The H1 table.
        rng: Random generator used only to assign anonymous ids.

    Returns:
        The slope, the residual spread of the sensor measure, and one anonymous point
        per receiver. Ids are assigned in a random order so that they rank no one.
    """
    controls = frame[list(cf.H1_CONTROLS)].to_numpy()
    x_res = residualise(frame.sensor_peak.to_numpy(), controls)
    y_res = residualise(frame.peak_adj.to_numpy(), controls)
    slope = float(x_res @ y_res / (x_res @ x_res))
    order = rng.permutation(len(frame))
    points = [{"id": f"REC-{rank + 1:02d}", "x": float(x_res[row]), "y": float(y_res[row]),
               "draft_class": int(frame.draft_year.iloc[row])} for rank, row in enumerate(order)]
    return {"n": int(len(frame)), "slope": slope,
            "sensor_peak_sd": float(frame.sensor_peak.std(ddof=1)),
            "sensor_peak_residual_sd": float(x_res.std(ddof=1)),
            "game_speed_residual_sd": float(y_res.std(ddof=1)),
            "points": points}


def out_of_class_gain(frame: pd.DataFrame, rng: np.random.Generator) -> dict[str, Any]:
    """Compare out-of-class prediction error with and without the sensor.

    For each draft class, both models are fitted on the other classes and used to
    predict the held-out class. The reduced model has the confirmatory controls only;
    the full model adds the sensor.

    Args:
        frame: The H1 table.
        rng: Random generator for the bootstrap.

    Returns:
        Pooled errors, the share of receivers predicted better with the sensor, a
        bootstrap interval for the gain in mean squared error, and per-class errors.
    """
    reduced, full = list(cf.H1_CONTROLS), ["sensor_peak", *cf.H1_CONTROLS]
    actual, pred_r, pred_f, classes = [], [], [], []
    for year in sorted(frame.draft_year.unique()):
        train, test = frame[frame.draft_year != year], frame[frame.draft_year == year]
        for cols, store in ((reduced, pred_r), (full, pred_f)):
            fit = cf.ols(train.peak_adj.to_numpy(), train[cols].to_numpy())
            store.extend(np.column_stack([np.ones(len(test)), test[cols].to_numpy()]) @ fit["beta"])
        actual.extend(test.peak_adj)
        classes.extend([int(year)] * len(test))
    actual, pred_r, pred_f, classes = map(np.asarray, (actual, pred_r, pred_f, classes))
    se_r, se_f = (actual - pred_r) ** 2, (actual - pred_f) ** 2
    gain = se_r - se_f                                   # positive: the sensor helped
    draws = rng.integers(0, len(gain), size=(N_BOOTSTRAP, len(gain)))
    means = gain[draws].mean(axis=1)
    per_class = {str(y): {"n": int((classes == y).sum()),
                          "rmse_without_sensor": float(np.sqrt(se_r[classes == y].mean())),
                          "rmse_with_sensor": float(np.sqrt(se_f[classes == y].mean()))}
                 for y in sorted(set(classes))}
    return {"n": int(len(gain)),
            "rmse_without_sensor": float(np.sqrt(se_r.mean())),
            "rmse_with_sensor": float(np.sqrt(se_f.mean())),
            "rmse_change_pct": float((np.sqrt(se_f.mean()) / np.sqrt(se_r.mean()) - 1) * 100),
            "mean_squared_error_gain": float(gain.mean()),
            "gain_ci_low": float(np.percentile(means, 2.5)),
            "gain_ci_high": float(np.percentile(means, 97.5)),
            "share_predicted_better_with_sensor": float((gain > 0).mean()),
            "spearman_without_sensor": float(stats.spearmanr(pred_r, actual).statistic),
            "spearman_with_sensor": float(stats.spearmanr(pred_f, actual).statistic),
            "per_class": per_class}


def selection_check(combine: pd.DataFrame, meta: pd.DataFrame, included: set[int]) -> dict[str, Any]:
    """Compare Combine receivers who entered H1 with those who did not.

    Args:
        combine: Combine predictors for every WR and TE.
        meta: Player metadata with draft pick and undrafted status.
        included: The nfl_id of the receivers in the H1 table.

    Returns:
        For each measure: both means, the standardised difference and a Mann-Whitney p.
    """
    frame = (combine.dropna(subset=["sensor_peak", "forty"])
             .merge(meta[["nfl_id", "draft_pick", "undrafted"]], on="nfl_id", how="left"))
    frame["in_h1"] = frame.nfl_id.isin(included)
    out: dict[str, Any] = {"n_included": int(frame.in_h1.sum()), "n_excluded": int((~frame.in_h1).sum())}
    for col in SELECTION_COLUMNS:
        a, b = frame.loc[frame.in_h1, col].dropna(), frame.loc[~frame.in_h1, col].dropna()
        if len(a) < 3 or len(b) < 3:
            out[col] = {"skipped": True}
            continue
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        out[col] = {"mean_included": float(a.mean()), "mean_excluded": float(b.mean()),
                    "standardised_difference": float((a.mean() - b.mean()) / pooled) if pooled else float("nan"),
                    "mann_whitney_p": float(stats.mannwhitneyu(a, b).pvalue)}
    return out


# ----------------------------------------------------------------------------- main
def main() -> dict[str, Any]:
    """Run the exploratory follow-up and write exploratory.json.

    Returns:
        The JSON result tree.
    """
    cf.RESULTS_JSON, cf.RESULTS_TXT, cf.RUN_LOG, cf.TOTAL_STEPS = OUT_JSON, OUT_TXT, OUT_LOG, TOTAL_STEPS
    rng = np.random.default_rng(cf.RANDOM_SEED + SEED_OFFSET)
    rep = cf.Report()
    rep.line("=" * 78)
    rep.line(f"EXPLORATORY FOLLOW-UP / SUITE EXPLORATOIRE - {datetime.now():%Y-%m-%d %H:%M:%S}")
    rep.line("Post hoc. Not part of the frozen protocol. Cannot change its result.")
    rep.line(f"{TOTAL_STEPS} steps | bootstrap draws: {N_BOOTSTRAP:,} | log: {OUT_LOG}")
    rep.line("=" * 78)
    rep.put("status", STATUS)

    with cf.timed(rep, "1. Rebuild the H1 table and check it against the confirmatory run"):
        combine, meta, frame = build_h1_frame(rep)
        check = reproduction_check(frame)
        rep.put("reproduction", check)
        if check.get("checked"):
            rep.line(f"  rebuilt n = {check['n']} (stored {check['stored_n']}) | "
                     f"beta {check['beta']:+.6f} (stored {check['stored_beta']:+.6f}) | "
                     f"{'MATCH' if check['matches'] else 'MISMATCH - stop and investigate'}")
        else:
            rep.line(f"  rebuilt n = {check['n']}, beta {check['beta']:+.6f}; no results.json to compare")

    with cf.timed(rep, "2. Added-variable data for the sensor"):
        av = added_variable(frame, rng)
        rep.put("added_variable", av)
        rep.line(f"  slope {av['slope']:+.4f} (the H1 coefficient) | sensor peak SD {av['sensor_peak_sd']:.3f} yd/s"
                 f" | SD of its part not explained by the controls {av['sensor_peak_residual_sd']:.3f} yd/s")
        rep.line(f"  one such SD goes with {av['slope'] * av['sensor_peak_residual_sd']:+.3f} yd/s of game top speed")

    with cf.timed(rep, "3. Out-of-class prediction with and without the sensor"):
        gain = out_of_class_gain(frame, rng)
        rep.put("out_of_class", gain)
        rep.line(f"  RMSE without sensor {gain['rmse_without_sensor']:.4f} | with sensor {gain['rmse_with_sensor']:.4f}"
                 f" | change {gain['rmse_change_pct']:+.2f}%")
        rep.line(f"  mean squared-error gain {gain['mean_squared_error_gain']:+.5f}"
                 f" | 95% interval [{gain['gain_ci_low']:+.5f}, {gain['gain_ci_high']:+.5f}]"
                 f" | {gain['share_predicted_better_with_sensor'] * 100:.0f}% of receivers predicted better with it")

    with cf.timed(rep, "4. Who reached 20 routes"):
        sel = selection_check(combine, meta, set(frame.nfl_id))
        rep.put("selection", sel)
        rep.line(f"  included {sel['n_included']} | other Combine receivers {sel['n_excluded']}")
        for col in SELECTION_COLUMNS:
            row = sel[col]
            if row.get("skipped"):
                rep.line(f"  {col:12s} skipped (too few)")
                continue
            rep.line(f"  {col:12s} included {row['mean_included']:.3f} | other {row['mean_excluded']:.3f}"
                     f" | standardised diff {row['standardised_difference']:+.2f} | p {row['mann_whitney_p']:.3f}")

    rep.timing_summary()
    rep.save()
    rep.line("Saved:", OUT_JSON, ",", OUT_TXT, "and", OUT_LOG)
    return rep.data


if __name__ == "__main__":
    main()
