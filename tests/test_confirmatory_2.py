"""Synthetic-data tests for confirmatory_2.py. No real competition data is used.

Run: python -m pytest -q test_confirmatory_2.py   (or: python test_confirmatory_2.py)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "models"))
import confirmatory_2 as c2  # noqa: E402

N_SIMS: int = 300
SIM_BOOT: int = 1000
COVERAGE_RANGE: tuple = (0.88, 0.99)
NULL_REJECT_RANGE: tuple = (0.02, 0.10)


def synthetic_sample(rng: np.random.Generator, n: int = 61, effect: float = -0.05) -> pd.DataFrame:
    """Analysis-ready synthetic sample with known coefficient on drill_peak."""
    # Calibrated on the blind audit: corr(peak, forty) about -0.71, corr(forty, ten) about 0.94,
    # corr(forty, pick) about 0.14, 54 % edge players, 10 undrafted among 61.
    peak = rng.normal(0, 0.3, n)
    forty = 4.9 - 0.5 * peak + rng.normal(0, 0.148, n)
    ten = 1.7 + 0.35 * (forty - 4.9) + rng.normal(0, 0.027, n)
    edge = (rng.random(n) < 0.54).astype(int)
    pick = np.clip(130 + 120 * 0.14 * (forty - 4.9) / 0.211 + rng.normal(0, 70, n), 1, 259).round()
    pick[rng.choice(n, 10, replace=False)] = np.nan
    d = pd.DataFrame({"drill_peak": peak, "forty": forty, "ten_yd_split": ten, "edge": edge,
                      "draft_overall_pick": pick, "nfl_position": np.where(edge == 1, "DE", "DT"),
                      "draft_year": rng.choice([2023, 2024, 2025], n)})
    d["undrafted"] = d["draft_overall_pick"].isna().astype(int)
    m = d.loc[d["undrafted"].eq(0), "draft_overall_pick"].mean()
    d["draft_pick"] = (d["draft_overall_pick"] - m).where(d["undrafted"].eq(0), 0.0)
    d["draft_pick_standin"] = d["draft_overall_pick"].fillna(c2.UNDRAFTED_STANDIN)
    d["y"] = (effect * peak + 0.2 * (forty - 4.9) + 0.0005 * d["draft_pick"] - 0.02 * edge
              + rng.normal(0, 0.08, n))
    return d


def test_coding_equivalence() -> None:
    d = synthetic_sample(np.random.default_rng(1))
    res = c2.coding_equivalence(d, c2.PREDICTORS)
    assert res["passed"], res


def test_coding_equivalence_with_structured_synthetic_y() -> None:
    d = synthetic_sample(np.random.default_rng(2))
    y = d["y"].to_numpy()
    x1 = c2.design(d, c2.PREDICTORS)
    x2 = c2.design(d.assign(draft_pick=d["draft_pick_standin"]), c2.PREDICTORS)
    b1, f1, r1 = c2.fit_ols(x1, y)
    b2, f2, r2 = c2.fit_ols(x2, y)
    assert abs(b1[1] - b2[1]) <= c2.TOL
    assert np.abs(f1 - f2).max() <= c2.TOL and np.abs(r1 - r2).max() <= c2.TOL


def test_bootstrap_bookkeeping() -> None:
    d = synthetic_sample(np.random.default_rng(3))
    b = c2.bootstrap_coef(d, c2.PREDICTORS, 500, c2.SEED)
    assert b["valid_replications"] == 500 and b["seed"] == c2.SEED
    assert b["total_attempts"] == 500 + b["rejected_draws"]
    assert b["ci95_percentile"][0] < b["ci95_percentile"][1]


def test_coverage_and_type_one_error() -> None:
    """Over N_SIMS datasets: CI covers the true coefficient; zero effect is rejected ~5 %."""
    rng = np.random.default_rng(20261217)
    true = -0.05
    covered = rejected_null = 0
    for i in range(N_SIMS):
        d = synthetic_sample(rng, effect=true)
        lo, hi = c2.bootstrap_coef(d, c2.PREDICTORS, SIM_BOOT, i)["ci95_percentile"]
        covered += int(lo <= true <= hi)
        d0 = synthetic_sample(rng, effect=0.0)
        rejected_null += int(c2.bootstrap_coef(d0, c2.PREDICTORS, SIM_BOOT, 10_000 + i)["excludes_zero"])
    cov, rej = covered / N_SIMS, rejected_null / N_SIMS
    d_check = synthetic_sample(np.random.default_rng(0))
    print("generator check:", d_check[["drill_peak", "forty", "ten_yd_split", "draft_pick"]].corr().round(2).loc["drill_peak", "forty"],
          d_check[["forty", "ten_yd_split"]].corr().round(2).iloc[0, 1])
    print(f"coverage={cov:.3f} null_rejection={rej:.3f}")
    assert COVERAGE_RANGE[0] <= cov <= COVERAGE_RANGE[1], cov
    assert NULL_REJECT_RANGE[0] <= rej <= NULL_REJECT_RANGE[1], rej


def test_ridge_runs() -> None:
    d = synthetic_sample(np.random.default_rng(4), n=120, effect=-0.1)
    r = c2.ridge_fit(d, c2.PREDICTORS)
    assert r["lambda"] in c2.RIDGE_GRID and r["coef_original_units"] < 0


def write_raw_files(base: Path, rng: np.random.Generator, n: int = 150) -> None:
    """Tiny synthetic copies of the five raw files with a known effect (-0.1 per yd/s)."""
    pos = rng.choice(["DE", "DT", "NT", "OLB"], n, p=[0.3, 0.35, 0.05, 0.3])
    year = rng.choice([2023, 2024, 2025], n)
    ids = np.arange(1000, 1000 + n)
    true_peak = 7.7 + rng.normal(0, 0.3, n) + 0.1 * (year - 2023)
    pick = rng.integers(1, 260, n).astype(float)
    pick[rng.random(n) < 0.15] = np.nan
    pd.DataFrame({"nfl_id": ids, "nfl_position": pos, "draft_overall_pick": pick}).to_csv(base / "players.csv", index=False)
    forty = 4.9 + rng.normal(0, 0.2, n) - 0.3 * (true_peak - 7.7)
    pd.DataFrame({"nfl_id": ids, "draft_year": year, "forty": forty,
                  "ten_yd_split": 1.7 + 0.3 * (forty - 4.9) + rng.normal(0, 0.02, n)}).to_csv(base / "combine_results.csv", index=False)
    rows = []
    for i, pid in enumerate(ids):
        for att in (1, 2):
            sp = true_peak[i] + rng.normal(0, 0.1) - 0.2 * (year[i] - 2023) * 0.5
            for t in range(20):
                rows.append((pid, "PLAYER", "PASS_RUSH_DRILL", att, t, min(sp, sp * t / 10)))
                rows.append((pid, "PLAYER", "FORTY_YARD_DASH", att, t, 1.3 * min(sp, sp * t / 10)))
    pd.DataFrame(rows, columns=["nfl_id", "entity_type", "drill_name", "attempt", "time", "s"]).to_csv(base / "combine_tracking.csv", index=False)
    pd.DataFrame({"game_id": [1, 2], "season_type": ["REG", "REG"], "season": [2023, 2024]}).to_csv(base / "games.csv", index=False)
    rows = []
    for i, pid in enumerate(ids):
        for k in range(40):
            lp = rng.choice(["DE", "DT"])
            ps = rng.choice([np.nan, "C", "I"])
            go = 1.0 - 0.1 * (true_peak[i] - 7.7) + (0.1 if lp == "DT" else 0.0) + rng.normal(0, 0.25)
            rows.append((1 + k % 2, k, pid, go, lp, ps))
    pd.DataFrame(rows, columns=["game_id", "play_id", "nfl_id", "player_get_off", "lined_up_position", "pass_result"]).to_csv(base / "player_play.csv", index=False)


def test_end_to_end_synthetic_files() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "raw"
        base.mkdir()
        write_raw_files(base, np.random.default_rng(5))
        out, log = str(Path(tmp) / "res.json"), str(Path(tmp) / "log.txt")
        args = ["--base", str(base) + "/", "--out", out, "--log", log]
        assert c2.main(args + ["--mode", "audit"]) == 0
        assert not Path(out).exists()
        assert c2.main(args + ["--mode", "confirmatory"]) == 2          # no freeze acknowledgement
        assert c2.main(args + ["--mode", "confirmatory", "--freeze-ack", c2.FREEZE_ACK, "--n-boot", "100"]) == 2
        assert c2.main(args + ["--mode", "confirmatory", "--freeze-ack", c2.FREEZE_ACK]) == 0
        res = json.load(open(out))
        p = res["primary"]
        print("end-to-end:", {k: p[k] for k in ("n", "coef", "ci95_percentile", "valid_replications")})
        assert res["coding_equivalence"]["passed"]
        assert p["valid_replications"] == c2.N_BOOT and p["coef"] < 0
        assert p["ci95_percentile"][1] < 0
        assert "error" not in json.dumps(res["robustness"]), res["robustness"]
        assert c2.main(args + ["--mode", "confirmatory", "--freeze-ack", c2.FREEZE_ACK]) == 2   # run once


def test_join_uniqueness_raises() -> None:
    rng = np.random.default_rng(6)
    d = synthetic_sample(rng)
    outcome = pd.DataFrame({"nfl_id": np.arange(len(d)), "y": d["y"], "n_obs": 40})
    peak = pd.DataFrame({"nfl_id": np.arange(len(d)), "peak": 7.7, c2.TARGET: d[c2.TARGET]})
    players = pd.DataFrame({"nfl_id": np.arange(len(d)), "nfl_position": d["nfl_position"],
                            "draft_overall_pick": d["draft_overall_pick"]})
    cr = pd.DataFrame({"nfl_id": np.arange(len(d)), "draft_year": d["draft_year"],
                       "forty": d["forty"], "ten_yd_split": d["ten_yd_split"]})
    assert len(c2.assemble_sample(outcome, peak, players, cr)) == len(d)
    dup_players = pd.concat([players, players.iloc[[0]]], ignore_index=True)
    try:
        c2.assemble_sample(outcome, peak, dup_players, cr)
    except ValueError:
        return
    raise AssertionError("duplicated nfl_id was not rejected")


def test_rank_deficient_design_stops() -> None:
    d = synthetic_sample(np.random.default_rng(7))
    d["forty_copy"] = d["forty"]
    try:
        c2.ols_summary(d, c2.PREDICTORS + ["forty_copy"])
    except ValueError:
        return
    raise AssertionError("rank-deficient design was not rejected")


def test_attempt_checks() -> None:
    base = pd.DataFrame({"nfl_id": [1, 1, 2, 2], "entity_type": "PLAYER", "drill_name": c2.DRILL,
                         "attempt": [1, 2, 1, 2], "time": [0, 0, 0, 0], "s": [7.0, 7.1, 7.2, 7.3]})
    year = pd.Series({1: 2023, 2: 2023})
    assert len(c2.drill_peak_table(base, c2.DRILL, year)) == 2
    for bad in (base.assign(attempt=[1, np.nan, 1, 2]), base.assign(attempt=[1, 1.5, 1, 2]),
                base.assign(time=[0, 0, 0, 0], attempt=[1, 1, 1, 2])):
        try:
            c2.drill_peak_table(bad, c2.DRILL, year)
        except ValueError:
            continue
        raise AssertionError("bad attempt data accepted")


def test_audit_mode_never_regresses_the_outcome() -> None:
    from unittest import mock
    seen = []
    real_fit = c2.fit_ols

    def spy(x, y):
        seen.append(np.asarray(y).copy())
        return real_fit(x, y)

    def forbidden(*a, **k):
        raise AssertionError("association computed in audit mode")

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "raw"
        base.mkdir()
        write_raw_files(base, np.random.default_rng(8))
        real_y = c2.build_sample(c2.load_inputs(str(base) + "/"))["y"].to_numpy()
        args = ["--base", str(base) + "/", "--out", str(Path(tmp) / "r.json"), "--log", str(Path(tmp) / "l.txt"), "--mode", "audit"]
        with mock.patch.object(c2, "fit_ols", spy), mock.patch.object(c2, "ols_summary", forbidden), \
                mock.patch.object(c2, "bootstrap_coef", forbidden), mock.patch.object(c2, "ridge_fit", forbidden):
            assert c2.main(args) == 0
    assert seen, "coding equivalence did not run"
    for y in seen:
        assert not (len(y) == len(real_y) and np.allclose(np.sort(y), np.sort(real_y))), "real outcome used in audit"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
