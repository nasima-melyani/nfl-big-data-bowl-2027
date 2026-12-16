"""NFL Big Data Bowl 2027 - the single confirmatory test.

Runs the two pre-registered hypotheses of docs/decisions.md, frozen on 2026-12-16,
and writes every number the writeup will need to results.json. Nothing in this file
chooses a measure, a window or a threshold: those come from the frozen protocol.

H1 (primary)   Does Combine sensor peak speed predict route-adjusted game top speed
               over and above the official 40-yard time?
H2 (secondary) Does pre-snap cushion respond to sensor peak speed with the official
               time held constant?

Run this ONCE, after docs/decisions.md is committed. The commit timestamp is the
proof that the protocol preceded the test.

Paste into one Kaggle cell and run. Override any setting with an environment
variable of the same name, for example NFL_DATA_ROOT.
"""
import glob
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------- frozen protocol
DATA_ROOT: str | None = os.environ.get("NFL_DATA_ROOT")
RESULTS_JSON: str = os.environ.get("NFL_RESULTS_JSON", "/kaggle/working/results.json")
RESULTS_TXT: str = os.environ.get("NFL_RESULTS_TXT", "/kaggle/working/results_report.txt")
SEASONS: tuple[int, ...] = (2023, 2024, 2025)
RANDOM_SEED: int = 20261216
N_BOOTSTRAP: int = int(os.environ.get("NFL_N_BOOTSTRAP", "10000"))
ALPHA: float = 0.05
POSITIONS: tuple[str, ...] = ("WR", "TE")
ROOKIE_SEASON: int = 1
MIN_ROUTES_H1: int = 20
MIN_PLAYS_H2: int = 30
MIN_COMBINE_FRAMES: int = 20
MIN_ROUTE_FRAMES: int = 20
PEAK_WINDOW_S: float = 4.0
MAX_PLAUSIBLE_SPEED: float = 12.0
EXCLUDED_GAME_IDS: tuple[int, ...] = (2023100108,)
SHORT_PASS_YARDS: float = 10.0
CHUNK_ROWS: int = 1_000_000
PROGRESS_EVERY_CHUNKS: int = 10
CUSHION_ADJUST: tuple[str, ...] = ("team_coverage_type", "lined_up_position", "down")
H1_CONTROLS: tuple[str, ...] = ("forty", "draft_pick", "undrafted")
H2_CONTROLS: tuple[str, ...] = ("forty", "draft_pick", "undrafted", "share_zone",
                                "share_slot", "mean_yards_to_go")
UNDRAFTED_PICK: float = 300.0          # stand-in rank for undrafted players, flagged separately
TRACKING_COLUMNS: tuple[str, ...] = ("game_id", "play_id", "nfl_id", "time", "x", "y", "s", "event")
RUN_LOG: str = os.environ.get("NFL_RUN_LOG", "/kaggle/working/confirmatory.log")
TOTAL_STEPS: int = 9


# ----------------------------------------------------------------------------- reporting
@dataclass
class Report:
    """Collects printed lines and the JSON result tree."""

    lines: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    started: float = field(default_factory=time.perf_counter)
    step_index: int = 0

    def line(self, *parts: Any) -> None:
        """Print a line, keep it for the report, and append it to the run log.

        The log is flushed on every line, so a run that crashes halfway still leaves a
        complete record of what it had done.

        Args:
            *parts: Values joined with spaces.
        """
        msg = " ".join(str(p) for p in parts)
        print(msg, flush=True)
        self.lines.append(msg)
        try:
            os.makedirs(os.path.dirname(RUN_LOG) or ".", exist_ok=True)
            with open(RUN_LOG, "a", encoding="utf-8") as fh:
                fh.write(f"{datetime.now():%H:%M:%S}  {msg}\n")
        except OSError:
            pass                                    # logging must never stop the run

    def log(self, *parts: Any) -> None:
        """Write a progress line, indented and stamped with the elapsed time.

        Args:
            *parts: Values joined with spaces.
        """
        elapsed = time.perf_counter() - self.started
        self.line(f"      [{elapsed:6.1f}s]", *parts)

    def timing_summary(self) -> None:
        """Print how long every step took, longest first."""
        if not self.timings:
            return
        total = sum(self.timings.values())
        self.line("\nSTEP TIMINGS / DUREE DE CHAQUE ETAPE")
        for label, seconds in sorted(self.timings.items(), key=lambda kv: -kv[1]):
            share = seconds / total * 100 if total else 0.0
            bar = "#" * max(1, round(share / 4))
            self.line(f"  {label:42s} {seconds:7.1f} s  {share:5.1f}%  {bar}")
        self.line(f"  {'TOTAL':42s} {total:7.1f} s")

    def put(self, path: str, value: Any) -> None:
        """Store a value in the JSON tree at a dotted path.

        Args:
            path: Dotted location, for example "h1.beta".
            value: JSON-serialisable value.
        """
        node = self.data
        *head, last = path.split(".")
        for key in head:
            node = node.setdefault(key, {})
        node[last] = value

    def save(self) -> None:
        """Write results.json and the text report."""
        payload = {**self.data, "timings_s": self.timings, "random_seed": RANDOM_SEED,
                   "generated_at": datetime.now().isoformat(timespec="seconds")}
        for target, text in ((RESULTS_JSON, json.dumps(payload, indent=2, default=_json_default)),
                             (RESULTS_TXT, "\n".join(self.lines))):
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(text)


@contextmanager
def timed(rep: Report, label: str) -> Iterator[None]:
    """Announce a step, then its elapsed time.

    Args:
        rep: Report receiving the messages.
        label: Short name of the step.

    Yields:
        Control to the body of the with block.
    """
    start = time.perf_counter()
    rep.step_index += 1
    rep.line(f"\n[START {rep.step_index}/{TOTAL_STEPS}] {label}"
             f" | {datetime.now():%H:%M:%S}"
             f" | {start - rep.started:.1f} s depuis le debut")
    failed = False
    try:
        yield
    except Exception as exc:                        # noqa: BLE001 - the log must record it
        failed = True
        rep.line(f"[FAIL  {rep.step_index}/{TOTAL_STEPS}] {label} | {type(exc).__name__}: {exc}")
        raise
    finally:
        elapsed = time.perf_counter() - start
        rep.timings[label] = round(elapsed, 1)
        if not failed:
            rep.line(f"[END   {rep.step_index}/{TOTAL_STEPS}] {label}"
                     f" | duree {elapsed:.1f} s"
                     f" | total {time.perf_counter() - rep.started:.1f} s")


def _json_default(obj: Any) -> Any:
    """Serialise numpy scalars for json.dumps.

    Args:
        obj: Object json cannot serialise natively.

    Returns:
        A JSON-compatible representation.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (set, tuple)):
        return sorted(obj) if isinstance(obj, set) else list(obj)
    return str(obj)


# ----------------------------------------------------------------------------- io
def discover_root(explicit: str | None = DATA_ROOT) -> str:
    """Locate the competition data folder.

    Args:
        explicit: Folder given by the user, or None to search /kaggle/input.

    Returns:
        Path of the folder containing combine_results.csv.

    Raises:
        FileNotFoundError: If no such folder is found.
    """
    if explicit:
        return explicit
    for dirpath, _, files in os.walk("/kaggle/input"):
        if "combine_results.csv" in files:
            return dirpath
    raise FileNotFoundError("combine_results.csv not found under /kaggle/input; set NFL_DATA_ROOT")


def read_table(root: str, name: str) -> pd.DataFrame:
    """Read one competition CSV.

    Args:
        root: Data folder.
        name: File name without extension.

    Returns:
        The table as a DataFrame.
    """
    return pd.read_csv(os.path.join(root, f"{name}.csv"), low_memory=False)


# ----------------------------------------------------------------------------- Combine side
def combine_predictors(root: str) -> pd.DataFrame:
    """Build X1 and X2 for every Combine WR and TE.

    X1 is the maximum speed recorded by the sensor in the player's best valid
    40-yard dash attempt. X2 is the official 40-yard time. Attempts shorter than
    MIN_COMBINE_FRAMES frames are discarded, as are attempts containing a frame gap
    over one second.

    Args:
        root: Data folder.

    Returns:
        One row per player: nfl_id, sensor_peak (yards per second), forty (seconds),
        n_attempts.
    """
    results = read_table(root, "combine_results")
    wrte = set(results.loc[results.combine_position.isin(POSITIONS), "nfl_id"])
    ct = read_table(root, "combine_tracking")
    ct = ct[(ct.entity_type == "PLAYER") & (ct.drill_name == "FORTY_YARD_DASH") & ct.nfl_id.isin(wrte)].copy()
    ct["time"] = pd.to_datetime(ct.time, format="ISO8601")
    ct = ct.sort_values("time")
    keys = ["nfl_id", "attempt"]
    gap = ct.groupby(keys, sort=False).time.diff().dt.total_seconds()
    bad = set(map(tuple, ct.loc[gap > 1.0, keys].drop_duplicates().to_numpy()))
    size = ct.groupby(keys).size()
    peak = ct.groupby(keys).s.max()
    keep = [k for k in peak.index if k not in bad and size[k] >= MIN_COMBINE_FRAMES]
    per_attempt = peak.loc[keep].reset_index()
    out = per_attempt.groupby("nfl_id").agg(sensor_peak=("s", "max"), n_attempts=("attempt", "nunique"))
    return out.reset_index().merge(results[["nfl_id", "forty"]], on="nfl_id", how="left")


# ----------------------------------------------------------------------------- cohort
def build_cohort(root: str, rep: Report) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the eligible play set and the player table.

    Applies every exclusion rule of the frozen protocol: regular season only, the
    excluded game, plays nullified by penalty, and Combine WR or TE only. Adds the
    season in the league so the rookie window can be selected.

    Args:
        root: Data folder.
        rep: Report receiving the counts.

    Returns:
        The eligible player_play rows, and one row per player with draft metadata.
    """
    results = read_table(root, "combine_results")
    players = read_table(root, "players")
    games = read_table(root, "games")
    pp = read_table(root, "player_play")

    wrte = results.loc[results.combine_position.isin(POSITIONS), ["nfl_id", "combine_position"]]
    reg = games.loc[games.season_type == "REG", ["game_id", "season"]]
    reg = reg[~reg.game_id.isin(EXCLUDED_GAME_IDS)]
    meta = players[["nfl_id", "draft_year", "draft_overall_pick"]].copy()
    meta["undrafted"] = meta.draft_overall_pick.isna().astype(int)
    meta["draft_pick"] = meta.draft_overall_pick.fillna(UNDRAFTED_PICK)

    plays = (pp[pp.nfl_id.isin(set(wrte.nfl_id)) & (pp.play_nullified_by_penalty != "Y")]
             .merge(reg, on="game_id").merge(meta[["nfl_id", "draft_year"]], on="nfl_id"))
    plays["season_in_league"] = plays.season - plays.draft_year + 1
    rep.line(f"  eligible WR/TE plays: {len(plays):,} | players: {plays.nfl_id.nunique()}")
    rep.line(f"  rookie-window plays : {int((plays.season_in_league == ROOKIE_SEASON).sum()):,}")
    return plays, meta.merge(wrte, on="nfl_id")


# ----------------------------------------------------------------------------- game side, Y1
def game_peak_speed(root: str, play_keys: set[tuple[int, int, int]], rep: Report) -> pd.DataFrame:
    """Peak speed per route, read from the game tracking files in chunks.

    For every eligible (game, play, player) the maximum speed within PEAK_WINDOW_S
    seconds of the snap is taken. Frames above MAX_PLAUSIBLE_SPEED are dropped as
    sensor errors, routes with fewer than MIN_ROUTE_FRAMES frames are discarded, and
    so are plays carrying more than one ball_snap timestamp.

    Args:
        root: Data folder.
        play_keys: The (game_id, play_id, nfl_id) triples to keep.
        rep: Report receiving progress lines.

    Returns:
        One row per route: game_id, play_id, nfl_id, peak.
    """
    frames: list[pd.DataFrame] = []
    wanted_games = {k[0] for k in play_keys}
    wanted_players = {k[2] for k in play_keys}
    for season in SEASONS:
        path = os.path.join(root, f"game_tracking_{season}.csv")
        if not os.path.exists(path):
            rep.log(f"tracking {season}: file absent, skipped")
            continue
        size_mb = os.path.getsize(path) / 1e6
        rep.log(f"tracking {season}: reading {size_mb:,.0f} MB in chunks of {CHUNK_ROWS:,} rows")
        start, kept, read = time.perf_counter(), 0, 0
        available = [c for c in TRACKING_COLUMNS if c in pd.read_csv(path, nrows=1).columns]
        for i, chunk in enumerate(pd.read_csv(path, usecols=available, chunksize=CHUNK_ROWS)):
            read += len(chunk)
            chunk = chunk[chunk.game_id.isin(wanted_games) & chunk.nfl_id.isin(wanted_players)]
            if len(chunk):
                frames.append(chunk)
                kept += len(chunk)
            if i and i % PROGRESS_EVERY_CHUNKS == 0:
                rate = read / max(1e-9, time.perf_counter() - start)
                rep.log(f"tracking {season}: {read:,} rows read, {kept:,} kept, {rate:,.0f} rows/s")
        rep.log(f"tracking {season}: done, {read:,} rows read, {kept:,} kept"
                f" in {time.perf_counter() - start:.1f} s")

    rep.log(f"concatenating {len(frames)} chunks")
    track = pd.concat(frames, ignore_index=True)
    del frames
    keys = ["game_id", "play_id", "nfl_id"]
    rep.log(f"restricting {len(track):,} rows to the {len(play_keys):,} eligible routes")
    index = pd.MultiIndex.from_tuples(sorted(play_keys), names=keys)
    track = track.set_index(keys).loc[track.set_index(keys).index.intersection(index)].reset_index()
    rep.log(f"parsing timestamps on {len(track):,} rows")
    track["time"] = pd.to_datetime(track.time, format="ISO8601")

    rep.log("locating the snap and applying the clean-route rules")
    snaps = track[track.event == "ball_snap"].groupby(keys).time.nunique()
    single = set(map(tuple, snaps[snaps == 1].index.to_frame().to_numpy()))
    t0 = track[track.event == "ball_snap"].groupby(keys).time.min().rename("t0").reset_index()
    track = track.merge(t0, on=keys)
    track = track[track.set_index(keys).index.isin(single)]
    window = track[(track.time >= track.t0) & (track.time <= track.t0 + pd.Timedelta(seconds=PEAK_WINDOW_S))]
    n_frames = window.groupby(keys).size().rename("frames")
    window = window.merge(n_frames, on=keys)
    window = window[(window.frames >= MIN_ROUTE_FRAMES)]
    too_fast = window.groupby(keys).s.max()
    ok = set(map(tuple, too_fast[too_fast <= MAX_PLAUSIBLE_SPEED].index.to_frame().to_numpy()))
    window = window[window.set_index(keys).index.isin(ok)]
    rep.line(f"  routes with a usable peak: {window.groupby(keys).ngroups:,}")
    return window.groupby(keys).s.max().rename("peak").reset_index()


# ----------------------------------------------------------------------------- outcomes
def adjusted_mean(df: pd.DataFrame, value: str, by: list[str], min_obs: int) -> pd.DataFrame:
    """Per-player mean of an outcome after removing group means.

    Args:
        df: Rows with nfl_id, the value column and the grouping columns.
        value: Outcome column.
        by: Columns whose means are removed before averaging.
        min_obs: Minimum observations a player must have.

    Returns:
        One row per player: nfl_id, the adjusted mean, and n_obs.
    """
    sub = df.dropna(subset=[value]).copy()
    present = [c for c in by if c in sub.columns]
    if present:
        sub[value] = sub[value] - sub.groupby(present)[value].transform("mean")
    out = sub.groupby("nfl_id")[value].agg(["mean", "size"])
    out.columns = [f"{value}_adj", "n_obs"]
    return out[out.n_obs >= min_obs].reset_index()


def split_half(df: pd.DataFrame, value: str, min_obs: int) -> tuple[float, int]:
    """Odd and even halves reliability of a per-player mean, Spearman-Brown corrected.

    Args:
        df: Rows with nfl_id and the value column.
        value: Outcome column.
        min_obs: Minimum observations per player.

    Returns:
        The corrected reliability and the number of players it rests on.
    """
    sub = df.dropna(subset=[value]).copy()
    sub["half"] = sub.groupby("nfl_id").cumcount() % 2
    counts = sub.groupby("nfl_id").size()
    sub = sub[sub.nfl_id.isin(counts[counts >= min_obs].index)]
    pair = sub.pivot_table(index="nfl_id", columns="half", values=value, aggfunc="mean").dropna()
    if len(pair) < 15:
        return float("nan"), len(pair)
    r = float(stats.spearmanr(pair[0], pair[1]).statistic)
    return 2 * r / (1 + r), len(pair)


# ----------------------------------------------------------------------------- regression
def ols(y: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    """Ordinary least squares with an intercept, computed from the normal equations.

    Args:
        y: Outcome vector of length n.
        x: Design matrix of shape (n, k), without the intercept column.

    Returns:
        Coefficients (intercept first), standard errors, residual variance, R squared,
        degrees of freedom and the number of observations.
    """
    design = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    dof = len(y) - design.shape[1]
    sigma2 = float(resid @ resid / dof)
    cov = sigma2 * np.linalg.pinv(design.T @ design)
    total = float(((y - y.mean()) ** 2).sum())
    return {"beta": beta, "se": np.sqrt(np.diag(cov)), "sigma2": sigma2, "dof": dof,
            "r2": 1 - float(resid @ resid) / total if total else float("nan"), "n": len(y),
            "rss": float(resid @ resid)}


def variance_inflation(x: np.ndarray, j: int) -> float:
    """Variance inflation factor of column j of a design matrix.

    Args:
        x: Design matrix without the intercept.
        j: Column index.

    Returns:
        The variance inflation factor, or 1.0 when there is nothing to inflate.
    """
    if x.shape[1] < 2:
        return 1.0
    others = np.delete(x, j, axis=1)
    fit = ols(x[:, j], others)
    return 1.0 / max(1e-12, 1.0 - fit["r2"])


def bootstrap_beta(y: np.ndarray, x: np.ndarray, index: int, rng: np.random.Generator) -> dict[str, float]:
    """Percentile confidence interval of one coefficient, resampling players.

    Args:
        y: Outcome vector.
        x: Design matrix without the intercept.
        index: Column index of the coefficient of interest within x.
        rng: Random generator.

    Returns:
        The point estimate and the bounds of the 95 percent interval.
    """
    point = float(ols(y, x)["beta"][index + 1])
    draws = np.empty(N_BOOTSTRAP)
    n = len(y)
    for b in range(N_BOOTSTRAP):
        pick = rng.integers(0, n, n)
        try:
            draws[b] = ols(y[pick], x[pick])["beta"][index + 1]
        except np.linalg.LinAlgError:
            draws[b] = np.nan
    lo, hi = np.nanpercentile(draws, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return {"estimate": point, "ci_low": float(lo), "ci_high": float(hi),
            "bootstrap_sd": float(np.nanstd(draws))}


def nested_test(y: np.ndarray, reduced: np.ndarray, full: np.ndarray) -> dict[str, float]:
    """F-test of adding predictors, plus the partial R squared.

    Args:
        y: Outcome vector.
        reduced: Design matrix of the reduced model, without the intercept.
        full: Design matrix of the full model, without the intercept.

    Returns:
        The F statistic, its p-value and the partial R squared.
    """
    a, b = ols(y, reduced), ols(y, full)
    added = full.shape[1] - reduced.shape[1]
    f = ((a["rss"] - b["rss"]) / added) / (b["rss"] / b["dof"])
    return {"f": float(f), "p_value": float(stats.f.sf(f, added, b["dof"])),
            "partial_r2": float((a["rss"] - b["rss"]) / a["rss"]),
            "r2_reduced": a["r2"], "r2_full": b["r2"]}


def minimum_detectable_effect(y: np.ndarray, x: np.ndarray, index: int) -> float:
    """Smallest coefficient the sample could have detected at ALPHA, two-sided, 80 percent power.

    Args:
        y: Outcome vector.
        x: Design matrix without the intercept.
        index: Column index of the coefficient of interest.

    Returns:
        The minimum detectable effect, in the units of the outcome per unit of the predictor.
    """
    fit = ols(y, x)
    se = float(fit["se"][index + 1])
    return float((stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(0.80)) * se)


def holm(p_values: dict[str, float]) -> dict[str, dict[str, Any]]:
    """Holm-Bonferroni correction over a family of tests.

    Args:
        p_values: Test name to raw p-value.

    Returns:
        For each test, the raw p-value, its threshold and whether it is rejected.
    """
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out, still = {}, True
    for rank, (name, p) in enumerate(ordered):
        threshold = ALPHA / (m - rank)
        still = still and p <= threshold
        out[name] = {"p_value": p, "threshold": threshold, "rejected": bool(still)}
    return out


def leave_one_class_out(frame: pd.DataFrame, outcome: str, predictors: list[str]) -> list[dict[str, Any]]:
    """Refit on two draft classes and check the held-out class, three times.

    Args:
        frame: One row per player, with draft_year.
        outcome: Outcome column.
        predictors: Predictor columns, the first being the one of interest.

    Returns:
        One record per held-out class: its size, the coefficient fitted without it,
        and the correlation between prediction and outcome on the held-out players.
    """
    out = []
    for year in sorted(frame.draft_year.unique()):
        train, test = frame[frame.draft_year != year], frame[frame.draft_year == year]
        if len(test) < 10 or len(train) < len(predictors) + 3:
            out.append({"held_out_class": int(year), "n_test": len(test), "skipped": True})
            continue
        fit = ols(train[outcome].to_numpy(), train[predictors].to_numpy())
        pred = np.column_stack([np.ones(len(test)), test[predictors].to_numpy()]) @ fit["beta"]
        rho = float(stats.spearmanr(pred, test[outcome]).statistic) if len(test) > 2 else float("nan")
        out.append({"held_out_class": int(year), "n_train": len(train), "n_test": len(test),
                    "beta_without_this_class": float(fit["beta"][1]),
                    "spearman_pred_vs_actual": rho})
    return out


def ridge_beta(y: np.ndarray, x: np.ndarray, index: int, penalty: float = 1.0) -> float:
    """Ridge coefficient on standardised predictors, as a robustness check only.

    Args:
        y: Outcome vector.
        x: Design matrix without the intercept.
        index: Column index of the coefficient of interest.
        penalty: Ridge penalty applied to the standardised predictors.

    Returns:
        The coefficient, returned to the original units of the predictor.
    """
    mu, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
    sd = np.where(sd == 0, 1.0, sd)
    z = (x - mu) / sd
    beta = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return float(beta[index] / sd[index])


# ----------------------------------------------------------------------------- hypotheses
def run_hypothesis(rep: Report, label: str, frame: pd.DataFrame, outcome: str,
                   predictors: list[str], units: str, rng: np.random.Generator) -> float:
    """Fit one pre-registered hypothesis and record every reported quantity.

    Args:
        rep: Report receiving the output.
        label: "h1" or "h2".
        frame: One row per player.
        outcome: Outcome column.
        predictors: Predictor columns, the first being sensor_peak.
        units: Units of the outcome, for the printed report.
        rng: Random generator for the bootstrap.

    Returns:
        The raw p-value of the coefficient of interest, for the Holm correction.
    """
    frame = frame.dropna(subset=[outcome] + predictors).copy()
    y = frame[outcome].to_numpy(dtype=float)
    x = frame[predictors].to_numpy(dtype=float)
    rep.log(f"{label}: fitting on {len(y)} players, {x.shape[1]} predictors")
    fit = ols(y, x)
    t = float(fit["beta"][1] / fit["se"][1])
    p = float(2 * stats.t.sf(abs(t), fit["dof"]))
    rep.log(f"{label}: bootstrapping {N_BOOTSTRAP:,} player-level resamples")
    boot = bootstrap_beta(y, x, 0, rng)
    rep.log(f"{label}: bootstrap done, running the leave-one-class-out validation")
    vif = variance_inflation(x, 0)
    mde = minimum_detectable_effect(y, x, 0)
    nested = nested_test(y, x[:, 1:], x) if x.shape[1] > 1 else {}

    rep.line(f"\n  {label.upper()} | n = {fit['n']} players | outcome {outcome} ({units})")
    rep.line(f"    predictors: {', '.join(predictors)}")
    rep.line(f"    beta(sensor_peak) = {fit['beta'][1]:+.4f} {units} per yd/s"
             f" | SE {fit['se'][1]:.4f} | t {t:+.2f} | p {p:.4f}")
    rep.line(f"    bootstrap 95% CI  = [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]"
             f" ({N_BOOTSTRAP:,} player-level draws)")
    rep.line(f"    VIF(sensor_peak)  = {vif:.2f} | SE inflated by {np.sqrt(vif):.2f}")
    rep.line(f"    minimum detectable effect at 80% power = {mde:.4f} {units} per yd/s")
    rep.line(f"    model R2 = {fit['r2']:.3f}")
    if nested:
        rep.line(f"    nested F-test vs model without sensor_peak: F = {nested['f']:.2f},"
                 f" p = {nested['p_value']:.4f}, partial R2 = {nested['partial_r2']:.4f}")
    rep.line(f"    ridge check (standardised, penalty 1) = {ridge_beta(y, x, 0):+.4f}")

    rep.put(f"{label}.n", fit["n"])
    rep.put(f"{label}.outcome", outcome)
    rep.put(f"{label}.units", f"{units} per yd/s")
    rep.put(f"{label}.predictors", predictors)
    rep.put(f"{label}.beta", float(fit["beta"][1]))
    rep.put(f"{label}.se", float(fit["se"][1]))
    rep.put(f"{label}.t", t)
    rep.put(f"{label}.p_value_raw", p)
    rep.put(f"{label}.bootstrap", boot)
    rep.put(f"{label}.vif_sensor_peak", vif)
    rep.put(f"{label}.minimum_detectable_effect", mde)
    rep.put(f"{label}.r2", fit["r2"])
    rep.put(f"{label}.nested_test", nested)
    rep.put(f"{label}.ridge_beta", ridge_beta(y, x, 0))
    rep.put(f"{label}.coefficients", {name: float(b) for name, b in zip(["intercept"] + predictors, fit["beta"])})
    rep.put(f"{label}.leave_one_class_out", leave_one_class_out(frame, outcome, predictors))
    rep.put(f"{label}.draft_classes", frame.draft_year.value_counts().sort_index().to_dict())
    return p


# ----------------------------------------------------------------------------- orchestration
def main() -> dict[str, Any]:
    """Run the confirmatory test once and write results.json.

    Returns:
        The JSON result tree.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(RANDOM_SEED)
    rep = Report()
    root = discover_root()
    rep.line("=" * 78)
    rep.line(f"CONFIRMATORY TEST / TEST CONFIRMATOIRE - {datetime.now():%Y-%m-%d %H:%M:%S}")
    rep.line("Protocol frozen 2026-12-16 in docs/decisions.md. This script runs ONCE.")
    rep.line(f"{TOTAL_STEPS} steps | bootstrap draws: {N_BOOTSTRAP:,} | seed: {RANDOM_SEED}")
    rep.line(f"Log written live to: {RUN_LOG}")
    rep.line("=" * 78)
    rep.line("ROOT:", root)
    rep.line("FILES:", sorted(os.path.basename(f) for f in glob.glob(os.path.join(root, "*.csv"))))

    with timed(rep, "1. Cohort and exclusions"):
        plays, meta = build_cohort(root, rep)
        rookie = plays[plays.season_in_league == ROOKIE_SEASON]
        rep.put("cohort.eligible_plays", len(plays))
        rep.put("cohort.rookie_plays", len(rookie))
        rep.put("cohort.excluded_game_ids", list(EXCLUDED_GAME_IDS))

    with timed(rep, "2. Combine predictors"):
        combine = combine_predictors(root)
        r_pearson = float(np.corrcoef(combine.dropna().forty, combine.dropna().sensor_peak)[0, 1])
        rep.line(f"  players with sensor peak: {combine.sensor_peak.notna().sum()}"
                 f" | with official time: {int(combine.forty.notna().sum())}")
        rep.line(f"  Pearson r(forty, sensor_peak) = {r_pearson:.3f}"
                 f" | shared variance {r_pearson ** 2 * 100:.1f}%"
                 f" | unique to sensor {100 - r_pearson ** 2 * 100:.1f}%")
        rep.put("combine.n_sensor", int(combine.sensor_peak.notna().sum()))
        rep.put("combine.n_official", int(combine.forty.notna().sum()))
        rep.put("combine.pearson_forty_vs_sensor", r_pearson)
        rep.put("combine.unique_sensor_variance_pct", 100 - r_pearson ** 2 * 100)

    with timed(rep, "3. Y1 game peak speed from tracking"):
        keys = set(map(tuple, rookie[["game_id", "play_id", "nfl_id"]].drop_duplicates().to_numpy()))
        peaks = game_peak_speed(root, keys, rep)
        peaks = peaks.merge(rookie[["game_id", "play_id", "nfl_id", "route_ran"]].drop_duplicates(),
                            on=["game_id", "play_id", "nfl_id"], how="left")
        rel_y1, n_rel_y1 = split_half(peaks.assign(**{"peak_r": peaks.peak - peaks.groupby("route_ran").peak.transform("mean")}),
                                      "peak_r", MIN_ROUTES_H1)
        y1 = adjusted_mean(peaks, "peak", ["route_ran"], MIN_ROUTES_H1)
        rep.line(f"  Y1 players with >= {MIN_ROUTES_H1} routes: {len(y1)}"
                 f" | split-half reliability {rel_y1:.2f} on {n_rel_y1} players")
        rep.put("y1.reliability", rel_y1)
        rep.put("y1.reliability_players", n_rel_y1)
        rep.put("y1.players", len(y1))
        rep.put("y1.routes", len(peaks))

    with timed(rep, "4. Y2 pre-snap cushion"):
        rel_y2, n_rel_y2 = split_half(rookie, "cushion", MIN_PLAYS_H2)
        y2 = adjusted_mean(rookie, "cushion", list(CUSHION_ADJUST), MIN_PLAYS_H2)
        rep.line(f"  Y2 players with >= {MIN_PLAYS_H2} plays: {len(y2)}"
                 f" | split-half reliability {rel_y2:.2f} on {n_rel_y2} players")
        rep.put("y2.reliability", rel_y2)
        rep.put("y2.reliability_players", n_rel_y2)
        rep.put("y2.players", len(y2))

    with timed(rep, "5. Player-level table"):
        context = rookie.assign(
            zone=(rookie.team_coverage_man_zone == "ZONE_COVERAGE").astype(float),
            slot=(rookie.lined_up_position == "SLOT_WR").astype(float),
        ).groupby("nfl_id").agg(share_zone=("zone", "mean"), share_slot=("slot", "mean"),
                                mean_yards_to_go=("yards_to_go", "mean")).reset_index()
        base = (combine.dropna(subset=["sensor_peak", "forty"])
                .merge(meta[["nfl_id", "draft_year", "draft_pick", "undrafted"]], on="nfl_id")
                .merge(context, on="nfl_id"))
        h1_frame = base.merge(y1, on="nfl_id")
        h2_frame = base.merge(y2, on="nfl_id")
        rep.line(f"  H1 analytic sample: {len(h1_frame)} players"
                 f" {h1_frame.draft_year.value_counts().sort_index().to_dict()}")
        rep.line(f"  H2 analytic sample: {len(h2_frame)} players"
                 f" {h2_frame.draft_year.value_counts().sort_index().to_dict()}")

    with timed(rep, "6. Confirmatory hypotheses"):
        p1 = run_hypothesis(rep, "h1", h1_frame, "peak_adj", ["sensor_peak", *H1_CONTROLS], "yd/s", rng)
        p2 = run_hypothesis(rep, "h2", h2_frame, "cushion_adj", ["sensor_peak", *H2_CONTROLS], "yd", rng)
        correction = holm({"h1": p1, "h2": p2})
        rep.line(f"\n  Holm correction over H1 and H2: {json.dumps(correction, default=_json_default)}")
        rep.put("holm", correction)

    with timed(rep, "7. Sensitivity 1: without draft position"):
        lean_h1 = [p for p in ["sensor_peak", *H1_CONTROLS] if p not in ("draft_pick", "undrafted")]
        lean_h2 = [p for p in ["sensor_peak", *H2_CONTROLS] if p not in ("draft_pick", "undrafted")]
        run_hypothesis(rep, "sensitivity_h1_no_draft", h1_frame, "peak_adj", lean_h1, "yd/s", rng)
        run_hypothesis(rep, "sensitivity_h2_no_draft", h2_frame, "cushion_adj", lean_h2, "yd", rng)

    with timed(rep, "8. Placebo on short passes"):
        short = rookie[rookie.pass_length < SHORT_PASS_YARDS]
        y2_short = adjusted_mean(short, "cushion", list(CUSHION_ADJUST), MIN_PLAYS_H2)
        frame = base.merge(y2_short, on="nfl_id")
        if len(frame) >= 20:
            run_hypothesis(rep, "placebo_short_pass", frame, "cushion_adj",
                           ["sensor_peak", *H2_CONTROLS], "yd", rng)
        else:
            rep.line(f"  too few players ({len(frame)}) for the placebo; reported as not run")
            rep.put("placebo_short_pass.n", len(frame))

    with timed(rep, "9. Secondary: seasons 2 and 3"):
        later = plays[plays.season_in_league.isin([2, 3])]
        y2_later = adjusted_mean(later, "cushion", list(CUSHION_ADJUST), MIN_PLAYS_H2)
        frame = base.drop(columns=["share_zone", "share_slot", "mean_yards_to_go"]).merge(
            later.assign(zone=(later.team_coverage_man_zone == "ZONE_COVERAGE").astype(float),
                         slot=(later.lined_up_position == "SLOT_WR").astype(float))
            .groupby("nfl_id").agg(share_zone=("zone", "mean"), share_slot=("slot", "mean"),
                                   mean_yards_to_go=("yards_to_go", "mean")).reset_index(),
            on="nfl_id").merge(y2_later, on="nfl_id")
        if len(frame) >= 20:
            run_hypothesis(rep, "secondary_seasons_2_3", frame, "cushion_adj",
                           ["sensor_peak", *H2_CONTROLS], "yd", rng)
        else:
            rep.line(f"  too few players ({len(frame)}) in seasons 2 and 3; reported as not run")
            rep.put("secondary_seasons_2_3.n", len(frame))

    total = time.perf_counter() - t0
    rep.put("total_seconds", round(total, 1))
    rep.timing_summary()
    rep.line("=" * 78)
    rep.line(f"FINISHED / TERMINE at {datetime.now():%H:%M:%S}"
             f" - total {total:.1f} s ({total / 60:.1f} min)")
    rep.line("=" * 78)
    rep.save()
    rep.line("Saved:", RESULTS_JSON, ",", RESULTS_TXT, "and", RUN_LOG)
    return rep.data


if __name__ == "__main__":
    main()
