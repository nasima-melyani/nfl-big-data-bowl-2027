"""Kinematic measures computed from raw positions.

Everything here works from the x and y columns. The `dis` column shipped with the
Combine tracking is NOT used: its values disagree with the positions (median ratio of
position step to `dis` is 2.148, and on the 40-yard dash the sum of `dis` is 36.74 yd
against a net displacement of 40.42 yd).
"""
import numpy as np
import pandas as pd

from config.config import FRAME_DT_S, GATES_YD, TURN_MIN_ARM_YD, TURN_WINDOW_FRAMES


def step_distance(x: pd.Series, y: pd.Series) -> np.ndarray:
    """Distance travelled between consecutive frames.

    Args:
        x: X positions of one attempt or route, in frame order.
        y: Y positions of the same.

    Returns:
        Distances in yards, with 0.0 for the first frame.
    """
    return np.hypot(x.diff(), y.diff()).fillna(0.0).to_numpy()


def cumulative_distance(x: pd.Series, y: pd.Series) -> np.ndarray:
    """Distance travelled since the first frame.

    Args:
        x: X positions in frame order.
        y: Y positions in frame order.

    Returns:
        Cumulative distance in yards.
    """
    return np.cumsum(step_distance(x, y))


def peak_speed(speed: pd.Series) -> float:
    """Highest instantaneous speed of an attempt or route.

    Args:
        speed: The s column, in yards per second.

    Returns:
        The maximum, in yards per second.
    """
    return float(speed.max())


def gate_speeds(part: pd.DataFrame, gates: tuple[float, ...] = GATES_YD) -> dict[str, float]:
    """Speed recorded at fixed distances travelled.

    Cutting the run by distance rather than by time is what makes a Combine attempt and
    a game route comparable: both are then measured at the same point of the run.

    Args:
        part: Rows of one attempt or route, in frame order, with x, y and s.
        gates: Distances in yards at which to read the speed.

    Returns:
        One entry per gate, named s_at_<gate>yd, NaN when the gate is never reached.
    """
    cum = cumulative_distance(part.x, part.y)
    speed = part.s.to_numpy()
    out: dict[str, float] = {}
    for gate in gates:
        reached = cum >= gate
        out[f"s_at_{int(gate)}yd"] = float(speed[int(np.argmax(reached))]) if reached.any() else float("nan")
    return out


def acceleration(speed: pd.Series, dt: float = FRAME_DT_S) -> np.ndarray:
    """Frame-to-frame acceleration.

    Args:
        speed: The s column, in yards per second.
        dt: Seconds between frames.

    Returns:
        Accelerations in yards per second squared; one shorter than the input.
    """
    return np.diff(speed.to_numpy()) / dt


def max_turn_angle(part: pd.DataFrame, window: int = TURN_WINDOW_FRAMES,
                   min_arm: float = TURN_MIN_ARM_YD) -> float:
    """Sharpest direction change of a trajectory, in degrees.

    The angle is taken between the displacement over the preceding `window` frames and
    the displacement over the following `window` frames. Comparing two displacement
    vectors makes the measure rotation invariant, so the trajectory does not need to be
    aligned with the direction of play first.

    Args:
        part: Rows of one route or attempt, in frame order, with x and y.
        window: Frames on each side of the candidate turn.
        min_arm: Minimum length in yards each side must have for the angle to be defined.

    Returns:
        The largest angle in degrees, or NaN if the trajectory is too short.
    """
    pos = part[["x", "y"]].to_numpy()
    if len(pos) < 2 * window + 1:
        return float("nan")
    best = float("nan")
    for i in range(window, len(pos) - window):
        before, after = pos[i] - pos[i - window], pos[i + window] - pos[i]
        n1, n2 = np.linalg.norm(before), np.linalg.norm(after)
        if n1 < min_arm or n2 < min_arm:
            continue
        cosine = float(np.clip(before @ after / (n1 * n2), -1.0, 1.0))
        angle = np.degrees(np.arccos(cosine))
        if np.isnan(best) or angle > best:
            best = angle
    return best
