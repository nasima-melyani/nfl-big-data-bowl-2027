"""Checks of the kinematic measures on cases whose answer is known in advance.

These are not statistical tests. They verify that the code computes what it claims, so
that a wrong number cannot reach the writeup through a silent bug.
"""
import numpy as np
import pandas as pd

from src.features.kinematics import cumulative_distance, gate_speeds, max_turn_angle, peak_speed


def test_cumulative_distance_on_a_straight_line() -> None:
    """A point moving one yard per frame along x has travelled n yards after n frames."""
    df = pd.DataFrame({"x": np.arange(0.0, 11.0), "y": np.zeros(11)})
    assert np.isclose(cumulative_distance(df.x, df.y)[-1], 10.0)


def test_cumulative_distance_counts_the_path_not_the_displacement() -> None:
    """Going out five yards and back travels ten yards but ends where it started."""
    x = pd.Series([0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0], dtype=float)
    y = pd.Series(np.zeros(11))
    assert np.isclose(cumulative_distance(x, y)[-1], 10.0)


def test_peak_speed_is_the_maximum() -> None:
    """Peak speed reads the largest value, not the last or the mean."""
    assert np.isclose(peak_speed(pd.Series([1.0, 9.5, 3.0])), 9.5)


def test_gate_speed_is_read_at_the_right_distance() -> None:
    """At a constant one yard per frame, the 10-yard gate falls on the 11th frame."""
    df = pd.DataFrame({"x": np.arange(0.0, 21.0), "y": np.zeros(21),
                       "s": np.arange(0.0, 21.0)})
    assert np.isclose(gate_speeds(df, gates=(10.0,))["s_at_10yd"], 10.0)


def test_gate_speed_is_nan_when_the_gate_is_never_reached() -> None:
    """A five-yard route has no 40-yard gate, and must say so rather than guess."""
    df = pd.DataFrame({"x": np.arange(0.0, 6.0), "y": np.zeros(6), "s": np.ones(6)})
    assert np.isnan(gate_speeds(df, gates=(40.0,))["s_at_40yd"])


def test_turn_angle_of_a_right_angle() -> None:
    """A trajectory turning ninety degrees reports about ninety degrees."""
    x = list(np.arange(0.0, 10.0)) + [9.0] * 10
    y = [0.0] * 10 + list(np.arange(1.0, 11.0))
    df = pd.DataFrame({"x": x, "y": y})
    assert 80.0 <= max_turn_angle(df) <= 100.0


def test_turn_angle_of_a_straight_line_is_near_zero() -> None:
    """A straight run has no turn to report."""
    df = pd.DataFrame({"x": np.arange(0.0, 30.0), "y": np.zeros(30)})
    assert max_turn_angle(df) < 5.0


def test_turn_angle_is_rotation_invariant() -> None:
    """Rotating the field does not change the angle, so no alignment step is needed."""
    x = np.array(list(np.arange(0.0, 10.0)) + [9.0] * 10)
    y = np.array([0.0] * 10 + list(np.arange(1.0, 11.0)))
    theta = np.radians(37.0)
    rotated = pd.DataFrame({"x": x * np.cos(theta) - y * np.sin(theta),
                            "y": x * np.sin(theta) + y * np.cos(theta)})
    straight = pd.DataFrame({"x": x, "y": y})
    assert np.isclose(max_turn_angle(rotated), max_turn_angle(straight), atol=1e-6)
