"""Synthetic-data test for figures_2.py. No real competition data is used."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "models"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "visualization"))
import confirmatory_2 as c2  # noqa: E402
import figures_2 as f2  # noqa: E402
from test_confirmatory_2 import write_raw_files  # noqa: E402


def test_figures_and_slope_check() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "raw"
        base.mkdir()
        write_raw_files(base, np.random.default_rng(11))
        res_path = str(Path(tmp) / "results_2.json")
        args = ["--base", str(base) + "/", "--out", res_path, "--log", str(Path(tmp) / "log.txt")]
        assert c2.main(args + ["--mode", "confirmatory", "--freeze-ack", c2.FREEZE_ACK]) == 0
        outdir = Path(tmp) / "figs"
        assert f2.main(["--results", res_path, "--base", str(base) + "/", "--outdir", str(outdir)]) == 0
        for name in ("figure_1_link.png", "figure_2_sample.png", "figure_3_sensor_vs_stopwatch.png",
                     "figure_4_forest.png", "figure_5_added_variable.png", "figure_6_class_stability.png"):
            assert (outdir / name).stat().st_size > 10_000, name
        d = c2.build_sample(c2.load_inputs(str(base) + "/"))
        _, _, slope = f2.added_variable_data(d)
        assert abs(slope - f2.load_results(res_path)["primary"]["coef"]) < f2.SLOPE_TOL


if __name__ == "__main__":
    test_figures_and_slope_check()
    print("PASS test_figures_and_slope_check")
