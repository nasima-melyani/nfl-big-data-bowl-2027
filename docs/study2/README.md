# Study 2: pass rush drill speed and game get-off (pre-registered)

This file documents study 2. It is a separate study from study 1, which is described in the README at the repository root. Study 1 files are not modified by study 2. All paths below are relative to the repository root.

Question: does a defender's peak speed in the Combine pass rush drill (10 Hz sensor tracking) predict his regular-season `player_get_off`, beyond official 40-yard and 10-yard times, draft position and edge/interior role?

- Protocol, frozen before any result: `docs/decisions_2.md` (commit `3317f3e372e1ee8c88b3bfcc61b72b9946258ef7`, [public gist](https://gist.github.com/nasima-melyani/c0c6d9a353e88efb5763f4d4125e8826)).
- Frozen code: `src/models/confirmatory_2.py` (SHA-256 `aaa628a9e419b71a25fa64aa409bf62787bac26bd5d7ed168a4ba5f65ebd2305`) and its synthetic-data tests `tests/test_confirmatory_2.py`.
- Result of record, run once after the freeze: `results/results_2.json` (SHA-256 `4fbea3f66f45343a95c1e780ee55fcdefc0326c8fcc4a39fc086758082d3ec80`). The pre-registered result is inconclusive; every number is in that file.
- Post-result additions, descriptive and not part of the frozen protocol: `src/visualization/figures_2.py` (six anonymous figures drawn from the result of record and the analysis sample), `tests/test_figures_2.py` and `notebooks/study2_public_notebook.ipynb` (the public Kaggle notebook).
- Audit trail of study 2: `docs/validation_log_2.md`.
- Competition data are not redistributed: place them under the Kaggle input path used in the scripts.

## Kaggle environment

Study 2 confirmatory run (Kaggle notebook, 17 December 2026): Python 3.13.18, pandas 2.3.3, numpy 2.1.3, scipy 1.16.3, matplotlib 3.10.0. `requirements.txt` lists minimum versions only.

## Checking the code

On synthetic data (no competition data needed), from the repository root:

    PYTHONPATH=src/models:src/visualization python tests/test_confirmatory_2.py
    PYTHONPATH=src/models:src/visualization python tests/test_figures_2.py

Audit mode (counts and predictor checks only, never regresses the outcome): `python src/models/confirmatory_2.py --mode audit`.
