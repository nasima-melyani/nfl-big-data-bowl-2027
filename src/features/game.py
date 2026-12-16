"""Game-side measures, one row per route or per player.

The outcomes of the frozen protocol are built here: Y1, route-adjusted game top speed,
and Y2, context-adjusted pre-snap cushion.
"""
import pandas as pd

from config.config import PEAK_WINDOW_S
from src.data.filters import PLAY_KEYS, clean_routes


def route_peak_speed(track: pd.DataFrame) -> pd.DataFrame:
    """Peak speed of each route, inside the window that follows the snap.

    Args:
        track: Tracking rows for the eligible plays, with a parsed time column.

    Returns:
        One row per route: the play keys and peak, in yards per second.
    """
    track = clean_routes(track)
    snap = track[track.event == "ball_snap"].groupby(PLAY_KEYS).time.min().rename("t0").reset_index()
    track = track.merge(snap, on=PLAY_KEYS)
    window = track[(track.time >= track.t0)
                   & (track.time <= track.t0 + pd.Timedelta(seconds=PEAK_WINDOW_S))]
    return window.groupby(PLAY_KEYS).s.max().rename("peak").reset_index()


def adjusted_mean(df: pd.DataFrame, value: str, by: list[str], min_obs: int) -> pd.DataFrame:
    """Per-player mean of an outcome after removing the mean of each context group.

    Removing the group means is what separates the player from his circumstances. For
    cushion the groups are the coverage, the alignment and the down, because zone
    coverage alone moves cushion by 1.6 yards, more than most effects worth measuring.

    Args:
        df: Rows with nfl_id, the value column and the grouping columns.
        value: Outcome column.
        by: Columns whose means are removed first; missing ones are ignored.
        min_obs: Minimum observations a player must have to be kept.

    Returns:
        One row per player: nfl_id, <value>_adj and n_obs.
    """
    sub = df.dropna(subset=[value]).copy()
    present = [c for c in by if c in sub.columns]
    if present:
        sub[value] = sub[value] - sub.groupby(present)[value].transform("mean")
    out = sub.groupby("nfl_id")[value].agg(["mean", "size"])
    out.columns = [f"{value}_adj", "n_obs"]
    return out[out.n_obs >= min_obs].reset_index()


def context_shares(plays: pd.DataFrame) -> pd.DataFrame:
    """Per-player context controls of the frozen protocol.

    Args:
        plays: Eligible plays with coverage, alignment and distance columns.

    Returns:
        nfl_id, share_zone, share_slot and mean_yards_to_go.
    """
    enriched = plays.assign(
        zone=(plays.team_coverage_man_zone == "ZONE_COVERAGE").astype(float),
        slot=(plays.lined_up_position == "SLOT_WR").astype(float),
    )
    return enriched.groupby("nfl_id").agg(share_zone=("zone", "mean"),
                                          share_slot=("slot", "mean"),
                                          mean_yards_to_go=("yards_to_go", "mean")).reset_index()
