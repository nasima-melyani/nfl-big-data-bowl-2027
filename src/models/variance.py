"""Variance decomposition: does a measure belong to the player or to his circumstances?

A measure can rank players reliably once averaged and still explain very little of any
single observation. Both facts matter and they are not in conflict: averaging removes
the circumstances, which is exactly what reliability demonstrates.
"""
import numpy as np
import pandas as pd


def eta_squared(df: pd.DataFrame, value: str, factor: str) -> dict[str, float]:
    """Share of an outcome's variance explained by one grouping factor.

    The raw share rises mechanically with the number of groups, so a version adjusted
    for the group count is returned beside it. A factor with hundreds of groups, such
    as the play, will look dominant on the raw figure alone.

    Args:
        df: Rows with the value and factor columns.
        value: Outcome column.
        factor: Grouping column.

    Returns:
        The raw share, the adjusted share, and the number of groups.
    """
    y = df[value]
    grand = y.mean()
    means = df.groupby(factor)[value].agg(["mean", "size"])
    between = float(((means["mean"] - grand) ** 2 * means["size"]).sum())
    total = float(((y - grand) ** 2).sum())
    k, n = len(means), len(df)
    eta = between / total if total else float("nan")
    adjusted = max(0.0, 1 - (1 - eta) * (n - 1) / (n - k)) if n > k else float("nan")
    return {"eta_squared": eta, "adjusted": adjusted, "groups": k}


def effective_sample_size(n: int, vif: float) -> float:
    """Sample size a design is worth once collinearity is accounted for.

    Multiplying a coefficient's variance by the variance inflation factor is
    equivalent, for that coefficient, to dividing the sample size by the same factor.
    A heuristic, but the right order of magnitude, and the honest number to report.

    Args:
        n: Number of observations.
        vif: Variance inflation factor of the coefficient of interest.

    Returns:
        The equivalent sample size.
    """
    return float(n) / float(vif) if vif else float(n)


def noise_on_mean(within_sd: float, n_obs: int) -> float:
    """Noise remaining on a player's mean after averaging n observations.

    Reliability takes off when this figure drops below the true spread between players.

    Args:
        within_sd: Standard deviation of the outcome within a player, play to play.
        n_obs: Observations averaged.

    Returns:
        The standard error of the player's mean.
    """
    return within_sd / np.sqrt(n_obs)
