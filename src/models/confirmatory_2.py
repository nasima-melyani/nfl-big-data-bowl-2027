"""Confirmatory analysis for study 2 (protocol: docs/decisions_2.md).

Question: does peak speed in the Combine pass rush drill predict regular-season
`player_get_off` (seconds from snap until the rusher crosses the line of scrimmage,
lower = faster), beyond official 40-yard and 10-yard times, draft position and
edge/interior role?

Two modes:
    audit          builds the sample and audits the predictors only (counts, correlations,
                   VIF, design rank, coding equivalence on placeholder noise). The outcome
                   is never regressed on any predictor.
    confirmatory   computes the primary model, the bootstrap CI and the robustness analyses.
                   Refuses to run without an explicit freeze acknowledgement, and refuses to
                   overwrite an existing results file (the test is run once).

Usage (Kaggle or local):
    python confirmatory_2.py --mode audit
    python confirmatory_2.py --mode confirmatory --freeze-ack COMMITTED-HASHED-PUBLISHED
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------- constants
BASE_DEFAULT: str = "/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/"
OUT_DEFAULT: str = "results/results_2.json"
LOG_DEFAULT: str = "logs/confirmatory_2.log"
FREEZE_ACK: str = "COMMITTED-HASHED-PUBLISHED"
SEED: int = 20261217
N_BOOT: int = 10_000
MIN_OBS: int = 30
MIN_ATTEMPTS: int = 2
POSITIONS: tuple = ("DE", "DT", "NT", "OLB")
EDGE_POSITIONS: tuple = ("DE", "OLB")
DL_POSITIONS: tuple = ("DE", "DT", "NT")
DRILL: str = "PASS_RUSH_DRILL"
DRILL_40: str = "FORTY_YARD_DASH"
TOL: float = 1e-8
MAX_REJECT_FRAC: float = 0.01
UNDRAFTED_STANDIN: float = 300.0
RIDGE_GRID: tuple = tuple(float(v) for v in np.logspace(-3, 3, 25))
PREDICTORS: list = ["drill_peak", "forty", "ten_yd_split", "draft_pick", "undrafted", "edge"]
LEAN_PREDICTORS: list = ["drill_peak", "forty", "ten_yd_split", "edge"]
TARGET: str = "drill_peak"
SEASONS: tuple = (2023, 2024, 2025)

log = logging.getLogger("confirmatory_2")


# ----------------------------------------------------------------------------- data building
def role_removed_outcome(pp: pd.DataFrame, min_obs: int = MIN_OBS) -> pd.DataFrame:
    """Per-player mean of role-removed get-off.

    Role removal centers get-off within cells of `lined_up_position` x `is_pass`
    (`is_pass` = `pass_result` not null). Cell means use every row with a non-missing
    value and are computed before any individual mean.

    Args:
        pp: Regular-season player-play rows with columns nfl_id, player_get_off,
            lined_up_position, pass_result.
        min_obs: Minimum number of non-missing get-off rows per player.

    Returns:
        DataFrame with nfl_id, y (mean residual) and n_obs, for players with >= min_obs rows.
    """
    d = pp.dropna(subset=["player_get_off"]).copy()
    d["is_pass"] = d["pass_result"].notna()
    d["cell"] = d["lined_up_position"].fillna("UNK").astype(str) + "|" + d["is_pass"].astype(str)
    d["resid"] = d["player_get_off"] - d.groupby("cell")["player_get_off"].transform("mean")
    out = d.groupby("nfl_id").agg(y=("resid", "mean"), n_obs=("resid", "size")).reset_index()
    return out[out["n_obs"] >= min_obs].reset_index(drop=True)


def require_unique(df: pd.DataFrame, key: str, name: str) -> None:
    """Raise if `key` is duplicated in `df` (guards the one-row-per-player joins)."""
    dup = int(df[key].duplicated().sum())
    if dup:
        raise ValueError(f"{name}: {dup} duplicated {key}")


def drill_peak_table(ct: pd.DataFrame, drill: str, draft_year: pd.Series) -> pd.DataFrame:
    """Year-centered peak speed of a Combine drill.

    Peak = mean over the first two attempts (ordered by attempt number) of the per-attempt
    maximum speed `s`. Only players with at least two attempts are kept. The draft-year mean
    is computed over all such players, all positions.

    Args:
        ct: combine_tracking rows (nfl_id, entity_type, drill_name, attempt, time, s).
        drill: Drill name.
        draft_year: Series indexed by nfl_id.

    Returns:
        DataFrame with nfl_id, peak and drill_peak (year-centered).

    Raises:
        ValueError: If duplicated (nfl_id, attempt, time) rows suggest merged attempts.
    """
    c = ct[ct["entity_type"].eq("PLAYER") & ct["drill_name"].eq(drill)]
    if c["attempt"].isna().any() or not pd.api.types.is_numeric_dtype(c["attempt"]):
        raise ValueError("attempt numbers must be non-missing and numeric")
    if (c["attempt"] < 0).any() or (c["attempt"] % 1 != 0).any():
        raise ValueError("attempt numbers must be non-negative integers")
    if int(c.duplicated(["nfl_id", "attempt", "time"]).sum()) > 0:
        raise ValueError("duplicated (nfl_id, attempt, time) rows: attempts are not unique")
    pk = c.groupby(["nfl_id", "attempt"])["s"].max().reset_index().sort_values(["nfl_id", "attempt"])
    pk = pk[pk.groupby("nfl_id")["attempt"].transform("size") >= MIN_ATTEMPTS]
    peak = pk.groupby("nfl_id").head(2).groupby("nfl_id")["s"].mean().rename("peak").reset_index()
    peak["draft_year"] = peak["nfl_id"].map(draft_year)
    peak = peak.dropna(subset=["draft_year"]).copy()
    peak[TARGET] = peak["peak"] - peak.groupby("draft_year")["peak"].transform("mean")
    return peak[["nfl_id", "peak", TARGET]]


def assemble_sample(outcome: pd.DataFrame, peak: pd.DataFrame, players: pd.DataFrame,
                    cr: pd.DataFrame, positions: Sequence[str] = POSITIONS) -> pd.DataFrame:
    """Join outcome, predictor and covariates; drop incomplete players (no imputation).

    Draft coding: `undrafted` = 1 if `draft_overall_pick` is missing; `draft_pick` is the pick
    centered on the drafted players of the sample and set to 0 for undrafted players.
    `draft_pick_standin` keeps study 1's stand-in rank (300) for the equivalence check.

    Returns:
        One row per player with y, drill_peak, forty, ten_yd_split, draft_pick, undrafted, edge.
    """
    for name, df in (("outcome", outcome), ("peak", peak), ("players", players), ("combine_results", cr)):
        require_unique(df, "nfl_id", name)
    d = outcome.merge(players[["nfl_id", "nfl_position", "draft_overall_pick"]], on="nfl_id", validate="one_to_one")
    d = d[d["nfl_position"].isin(positions)]
    d = d.merge(peak[["nfl_id", TARGET]], on="nfl_id", validate="one_to_one")
    d = d.merge(cr[["nfl_id", "draft_year", "forty", "ten_yd_split"]], on="nfl_id", validate="one_to_one")
    d = d.dropna(subset=["y", TARGET, "forty", "ten_yd_split"]).reset_index(drop=True)
    d["edge"] = d["nfl_position"].isin(EDGE_POSITIONS).astype(int)
    d["undrafted"] = d["draft_overall_pick"].isna().astype(int)
    drafted_mean = d.loc[d["undrafted"].eq(0), "draft_overall_pick"].mean()
    d["draft_pick"] = (d["draft_overall_pick"] - drafted_mean).where(d["undrafted"].eq(0), 0.0)
    d["draft_pick_standin"] = d["draft_overall_pick"].fillna(UNDRAFTED_STANDIN)
    return d


# ----------------------------------------------------------------------------- statistics
def design(d: pd.DataFrame, predictors: Sequence[str]) -> np.ndarray:
    """Design matrix with a leading constant column."""
    return np.column_stack([np.ones(len(d))] + [d[p].to_numpy(float) for p in predictors])


def fit_ols(x: np.ndarray, y: np.ndarray) -> tuple:
    """Least squares fit. Returns (beta, fitted, residuals)."""
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ beta
    return beta, fitted, y - fitted


def ols_summary(d: pd.DataFrame, predictors: Sequence[str]) -> dict:
    """OLS on the full sample: coefficient of the target, SE, descriptive t-test p, R2, partial r."""
    x, y = design(d, predictors), d["y"].to_numpy(float)
    n, k = x.shape
    if np.linalg.matrix_rank(x) < k:
        raise ValueError("rank-deficient design matrix: estimation stopped")
    beta, fitted, resid = fit_ols(x, y)
    df = n - k
    sigma2 = float(resid @ resid) / df
    r_inv = np.linalg.inv(np.linalg.qr(x, mode="r"))          # QR: no direct inversion of X'X
    se = np.sqrt(sigma2 * np.diag(r_inv @ r_inv.T))
    j = 1 + list(predictors).index(TARGET)
    t = float(beta[j] / se[j])
    r2 = 1.0 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
    return {"n": int(n), "parameters": int(k), "coef": float(beta[j]), "se": float(se[j]),
            "t": t, "p_ols_descriptive": float(2 * stats.t.sf(abs(t), df)),
            "r2": r2, "partial_r": float(t / np.sqrt(t ** 2 + df))}


def bootstrap_coef(d: pd.DataFrame, predictors: Sequence[str], n_valid: int, seed: int) -> dict:
    """Player-level bootstrap of the target coefficient.

    Players are drawn with replacement (a player drawn k times counts k times). A draw with a
    rank-deficient design is rejected and replaced; exactly `n_valid` valid draws are kept.

    Returns:
        Percentile 95 % CI and bookkeeping (seed, attempts, rejected, rejected fraction, flag).
    """
    x, y = design(d, predictors), d["y"].to_numpy(float)
    n, k = x.shape
    j = 1 + list(predictors).index(TARGET)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_valid)
    valid = attempts = rejected = 0
    while valid < n_valid:
        attempts += 1
        if attempts > 10 * n_valid + 100:
            raise RuntimeError("too many rejected bootstrap draws")
        idx = rng.integers(0, n, n)
        xb = x[idx]
        if np.linalg.matrix_rank(xb) < k:
            rejected += 1
            continue
        vals[valid] = np.linalg.lstsq(xb, y[idx], rcond=None)[0][j]
        valid += 1
    lo, hi = np.percentile(vals, [2.5, 97.5])
    frac = rejected / attempts
    return {"ci95_percentile": [float(lo), float(hi)], "valid_replications": int(valid),
            "seed": int(seed), "total_attempts": int(attempts), "rejected_draws": int(rejected),
            "rejected_fraction": float(frac), "rejection_flag_over_1pct": bool(frac > MAX_REJECT_FRAC),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def vif_table(x: pd.DataFrame) -> dict:
    """Variance inflation factors (predictors only)."""
    out = {}
    for c in x.columns:
        y = x[c].to_numpy(float)
        o = np.column_stack([np.ones(len(x)), x.drop(columns=c).to_numpy(float)])
        b, *_ = np.linalg.lstsq(o, y, rcond=None)
        r2 = 1 - ((y - o @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out[c] = float(1 / (1 - r2))
    return out


def predictor_audit(d: pd.DataFrame, predictors: Sequence[str]) -> dict:
    """Predictor-only audit: counts, correlations, VIF, condition number, rank. No outcome used."""
    x = d[list(predictors)]
    z = (x - x.mean()) / x.std(ddof=0)
    return {"n": int(len(d)), "parameters": int(len(predictors) + 1),
            "obs_per_parameter": float(len(d) / (len(predictors) + 1)),
            "positions": {k: int(v) for k, v in d["nfl_position"].value_counts().items()},
            "edge": int(d["edge"].sum()), "interior": int((1 - d["edge"]).sum()),
            "undrafted": int(d["undrafted"].sum()),
            "correlations": x.corr().round(4).to_dict(),
            "vif": {k: round(v, 3) for k, v in vif_table(x).items()},
            "condition_number": float(np.linalg.cond(z.to_numpy(float))),
            "design_rank": int(np.linalg.matrix_rank(design(d, predictors)))}


def coding_equivalence(d: pd.DataFrame, predictors: Sequence[str], seed: int = SEED) -> dict:
    """Check that centered and stand-in (300) draft codings are equivalent.

    Uses a placeholder noise outcome so that no outcome-predictor association is computed.
    """
    y = np.random.default_rng(seed).normal(size=len(d))
    x1 = design(d, predictors)
    x2 = design(d.assign(draft_pick=d["draft_pick_standin"]), predictors)
    j = 1 + list(predictors).index(TARGET)
    b1, f1, r1 = fit_ols(x1, y)
    b2, f2, r2 = fit_ols(x2, y)
    diffs = {"target_coef": abs(float(b1[j] - b2[j])), "fitted": float(np.abs(f1 - f2).max()),
             "residuals": float(np.abs(r1 - r2).max())}
    ranks = [int(np.linalg.matrix_rank(x1)), int(np.linalg.matrix_rank(x2))]
    return {"max_abs_differences": diffs, "ranks": ranks, "tolerance": TOL,
            "passed": bool(all(v <= TOL for v in diffs.values()) and ranks[0] == ranks[1])}


def ridge_fit(d: pd.DataFrame, predictors: Sequence[str]) -> dict:
    """Ridge on standardized predictors; penalty by leave-one-out CV over RIDGE_GRID."""
    xp = d[list(predictors)].to_numpy(float)
    mu, sd = xp.mean(0), xp.std(0, ddof=0)
    z = (xp - mu) / sd
    y = d["y"].to_numpy(float)
    yc = y - y.mean()
    n, p = z.shape
    best = None
    for lam in RIDGE_GRID:
        a = np.linalg.inv(z.T @ z + lam * np.eye(p))
        h = z @ a @ z.T
        res = yc - h @ yc
        lev = np.diag(h) + 1.0 / n
        loo = float(np.mean((res / (1 - lev)) ** 2))
        if best is None or loo < best[1]:
            best = (lam, loo, a @ z.T @ yc)
    j = list(predictors).index(TARGET)
    return {"lambda": float(best[0]), "loo_mse": float(best[1]),
            "coef_original_units": float(best[2][j] / sd[j])}


# ----------------------------------------------------------------------------- orchestration
def load_inputs(base: str) -> dict:
    """Read the raw competition files (never redistributed)."""
    pp = pd.read_csv(base + "player_play.csv", usecols=[
        "game_id", "play_id", "nfl_id", "player_get_off", "lined_up_position", "pass_result"])
    cols = pd.read_csv(base + "games.csv", nrows=0).columns
    games = pd.read_csv(base + "games.csv", usecols=["game_id", "season_type"] + (["season"] if "season" in cols else []))
    require_unique(games, "game_id", "games")
    checks = {"season_column_present": bool("season" in games.columns), "n_games_in_file": int(len(games)),
              "game_id_min": int(games["game_id"].min()), "game_id_max": int(games["game_id"].max()),
              "seasons_in_file": sorted(int(v) for v in games["season"].unique()) if "season" in games.columns else None,
              "season_types_in_file": sorted(str(v) for v in games["season_type"].unique())}
    if "season" in games.columns:
        games = games[games["season"].isin(SEASONS)]
    else:
        log.warning("games.csv has no season column: the 2023-2025 window rests on the competition files")
    pp = pp.merge(games, on="game_id", validate="many_to_one")
    pp = pp[pp["season_type"].eq("REG")].dropna(subset=["player_get_off"])
    checks["n_games_regular_season_used"] = int(pp["game_id"].nunique())
    checks["n_player_play_rows_used"] = int(len(pp))
    return {"pp": pp, "checks": checks,
            "players": pd.read_csv(base + "players.csv", usecols=["nfl_id", "nfl_position", "draft_overall_pick"]),
            "cr": pd.read_csv(base + "combine_results.csv", usecols=["nfl_id", "draft_year", "forty", "ten_yd_split"]),
            "ct": pd.read_csv(base + "combine_tracking.csv", usecols=[
                "nfl_id", "entity_type", "drill_name", "attempt", "time", "s"])}


def build_sample(inp: dict, drill: str = DRILL, positions: Sequence[str] = POSITIONS) -> pd.DataFrame:
    """Full pipeline from raw tables to the analysis sample."""
    year = inp["cr"].drop_duplicates("nfl_id").set_index("nfl_id")["draft_year"]
    peak = drill_peak_table(inp["ct"], drill, year)
    outcome = role_removed_outcome(inp["pp"])
    return assemble_sample(outcome, peak, inp["players"], inp["cr"], positions)


def run_robustness(inp: dict, primary: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Descriptive robustness analyses R1 to R5 (never change the decision).

    Each analysis is isolated: a failure is recorded as an error string and does not
    stop the others or the writing of the primary result.
    """
    def guarded(fn) -> dict:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - recorded, never silenced
            log.error("robustness analysis failed: %s", exc)
            return {"error": str(exc)}

    def r1() -> dict:
        s = build_sample(inp, drill=DRILL_40)
        return {**ols_summary(s, PREDICTORS), **bootstrap_coef(s, PREDICTORS, n_boot, seed)}

    def r3() -> dict:
        return {**ols_summary(primary, LEAN_PREDICTORS), **bootstrap_coef(primary, LEAN_PREDICTORS, n_boot, seed)}

    def r4() -> dict:
        res = {}
        for yr in sorted(primary["draft_year"].unique()):
            sub = primary[primary["draft_year"] != yr]
            res[str(int(yr))] = {"n": int(len(sub)), "coef": ols_summary(sub, PREDICTORS)["coef"]}
        return res

    def r5() -> dict:
        s = primary[primary["nfl_position"].isin(DL_POSITIONS)].reset_index(drop=True)
        return {**ols_summary(s, PREDICTORS), **bootstrap_coef(s, PREDICTORS, n_boot, seed)}

    return {"note": "descriptive only; sample sizes may differ; never changes the decision",
            "R1_forty_sensor_peak": guarded(r1),
            "R2_ridge": guarded(lambda: ridge_fit(primary, PREDICTORS)),
            "R3_lean_no_draft_terms": guarded(r3),
            "R4_leave_one_draft_class_out": guarded(r4),
            "R5_dl_only": guarded(r5)}


def to_jsonable(o):
    """Convert numpy types for json.dump."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point. Returns 0 on success."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["audit", "confirmatory"], default="audit")
    ap.add_argument("--base", default=BASE_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--log", default=LOG_DEFAULT)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--freeze-ack", default="")
    a = ap.parse_args(argv)
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(a.log), logging.StreamHandler(sys.stdout)], force=True)
    t0 = time.time()
    log.info("START confirmatory_2 mode=%s", a.mode)
    if a.mode == "confirmatory":
        if a.freeze_ack != FREEZE_ACK:
            log.error("refused: confirmatory mode needs --freeze-ack %s after commit, SHA-256 and gist", FREEZE_ACK)
            return 2
        if a.n_boot != N_BOOT:
            log.error("refused: the protocol fixes %d bootstrap draws", N_BOOT)
            return 2
        if Path(a.out).exists():
            log.error("refused: %s exists; the confirmatory test is run once", a.out)
            return 2
    inp = load_inputs(a.base)
    log.info("inputs loaded (%.1f s)", time.time() - t0)
    d = build_sample(inp)
    result: dict = {"mode": a.mode, "seed": SEED, "predictors": PREDICTORS, "input_checks": inp["checks"],
                    "predictor_audit": predictor_audit(d, PREDICTORS),
                    "coding_equivalence": coding_equivalence(d, PREDICTORS)}
    log.info("sample n=%d | audit and coding equivalence done (%.1f s)", len(d), time.time() - t0)
    if a.mode == "confirmatory":
        result["primary"] = {**ols_summary(d, PREDICTORS), **bootstrap_coef(d, PREDICTORS, a.n_boot, SEED)}
        result["robustness"] = run_robustness(inp, d, a.n_boot, SEED)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(result, fh, indent=2, default=to_jsonable)
        log.info("results written to %s", a.out)
    else:
        print(json.dumps(result, indent=2, default=to_jsonable))
    log.info("END (%.1f s)", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
