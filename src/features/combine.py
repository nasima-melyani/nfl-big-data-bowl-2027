"""Combine-side measures, one row per attempt or per player.

The predictor of the frozen protocol, X1, is built here: the peak speed of a player's
best valid 40-yard dash attempt.
"""
import pandas as pd

from config.config import UNDRAFTED_PICK
from src.data.filters import clean_combine_attempts
from src.features.kinematics import acceleration, cumulative_distance, gate_speeds, peak_speed

ATTEMPT_KEYS: list[str] = ["nfl_id", "drill_name", "attempt"]


def attempt_measures(ct: pd.DataFrame) -> pd.DataFrame:
    """Kinematic summary of every valid Combine attempt.

    Args:
        ct: combine_tracking rows for PLAYER entities, with a parsed time column.

    Returns:
        One row per (player, drill, attempt) with peak and mean speed, peak
        acceleration and deceleration, distance travelled, and the gate speeds.
    """
    ct = clean_combine_attempts(ct)
    rows = []
    for (nfl_id, drill, attempt), part in ct.sort_values("time").groupby(ATTEMPT_KEYS, sort=False):
        dv = acceleration(part.s)
        rows.append({"nfl_id": nfl_id, "drill_name": drill, "attempt": attempt,
                     "peak_s": peak_speed(part.s), "mean_s": float(part.s.mean()),
                     "peak_acc": float(dv.max()) if dv.size else float("nan"),
                     "peak_dec": float(dv.min()) if dv.size else float("nan"),
                     "dist": float(cumulative_distance(part.x, part.y)[-1]),
                     "frames": len(part), **gate_speeds(part)})
    return pd.DataFrame(rows)


def sensor_peak_speed(ct: pd.DataFrame, combine_results: pd.DataFrame) -> pd.DataFrame:
    """X1 and X2 of the frozen protocol, one row per player.

    X1 is the peak speed of the player's best valid 40-yard dash attempt. The best
    attempt is used rather than the mean of two, because requiring two attempts would
    cut the sample from 78 to 67 while test-retest reliability is already 0.93.

    Args:
        ct: combine_tracking rows for PLAYER entities, with a parsed time column.
        combine_results: The combine_results table, for the official time.

    Returns:
        nfl_id, sensor_peak (yd/s), n_attempts and forty (seconds).
    """
    dash = ct[ct.drill_name == "FORTY_YARD_DASH"]
    measures = attempt_measures(dash)
    per_player = measures.groupby("nfl_id").agg(sensor_peak=("peak_s", "max"),
                                                n_attempts=("attempt", "nunique")).reset_index()
    return per_player.merge(combine_results[["nfl_id", "forty"]], on="nfl_id", how="left")


def draft_metadata(players: pd.DataFrame) -> pd.DataFrame:
    """Draft standing, used as the reputation control of the frozen protocol.

    Undrafted players have no pick number, so they receive a stand-in rank and are
    flagged separately; the flag is what the model reads, the rank only orders the
    drafted players.

    Args:
        players: The players table.

    Returns:
        nfl_id, draft_year, draft_pick and undrafted.
    """
    out = players[["nfl_id", "draft_year", "draft_overall_pick"]].copy()
    out["undrafted"] = out.draft_overall_pick.isna().astype(int)
    out["draft_pick"] = out.draft_overall_pick.fillna(UNDRAFTED_PICK)
    return out.drop(columns=["draft_overall_pick"])
