"""Reliability: does a measure rank the same players the same way twice?

Reliability is checked before any modelling. A measure that does not rank players
consistently cannot predict anything, so testing it against an outcome would waste the
one confirmatory test the protocol allows.
"""
import pandas as pd
from scipy import stats


def spearman_brown(half_correlation: float) -> float:
    """Correct a half-length correlation to full length.

    Splitting a player's plays into two halves measures the reliability of half his
    data. This formula states what the full set would achieve.

    Args:
        half_correlation: Correlation between the two halves.

    Returns:
        The corrected reliability.
    """
    return 2 * half_correlation / (1 + half_correlation)


def split_half(df: pd.DataFrame, value: str, min_obs: int,
               group: str = "nfl_id") -> tuple[float, int]:
    """Odd and even observations reliability of a per-player mean.

    Odd and even rather than first and second half, so that a change over the season
    does not masquerade as unreliability.

    Args:
        df: Rows with the grouping column and the value column.
        value: Outcome column.
        min_obs: Minimum observations per player.
        group: Column identifying the player.

    Returns:
        The Spearman-Brown corrected reliability and the number of players behind it.
    """
    sub = df.dropna(subset=[value]).copy()
    sub["half"] = sub.groupby(group).cumcount() % 2
    counts = sub.groupby(group).size()
    sub = sub[sub[group].isin(counts[counts >= min_obs].index)]
    pair = sub.pivot_table(index=group, columns="half", values=value, aggfunc="mean").dropna()
    if len(pair) < 15:
        return float("nan"), len(pair)
    return spearman_brown(float(stats.spearmanr(pair[0], pair[1]).statistic)), len(pair)


def test_retest(attempts: pd.DataFrame, value: str, min_players: int = 20) -> tuple[float, int]:
    """Attempt one against attempt two of the same drill.

    This is the cleanest form of reliability, because the two measurements are of the
    same action repeated, not of two different actions.

    Args:
        attempts: One row per (player, attempt) with the value column.
        value: Measure to test.
        min_players: Minimum players having both attempts.

    Returns:
        The Spearman correlation and the number of players, or NaN when too few.
    """
    repeated = attempts[attempts.attempt.isin([1, 2])]
    counts = repeated.groupby("nfl_id").attempt.nunique()
    both = counts[counts == 2].index
    pair = (repeated[repeated.nfl_id.isin(both)]
            .pivot_table(index="nfl_id", columns="attempt", values=value).dropna())
    if len(pair) < min_players:
        return float("nan"), len(pair)
    return float(stats.spearmanr(pair[1], pair[2]).statistic), len(pair)
