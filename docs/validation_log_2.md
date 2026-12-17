# Study 2 validation log

Audit trail of study 2 (pass rush drill speed and game get-off). Study 1 has its own log in `docs/validation_log.md`.

| Date | Check | Result |
| --- | --- | --- |
| 2026-12-17 | Study 2 protocol frozen | `docs/decisions_2.md` (SHA-256 `0a99de7b…`) committed in `3317f3e` with the confirmatory script and its tests, and published in a public gist, before any outcome-predictor calculation |
| 2026-12-17 | Study 2 confirmatory run (single execution, Kaggle) | Script SHA-256 `aaa628a9…`. n = 61, drill peak speed coefficient +0.0322, 95% bootstrap interval [-0.0465, +0.1040], 10,000 valid draws, 0 rejected: inconclusive. Result of record `results/results_2.json` (SHA-256 `4fbea3f6…`, commit `017289d`) |
| 2026-12-17 | Study 2 public notebook, Save & Run All in a fresh Kaggle session | Frozen script hash MATCH, record restored and checked, test recomputed, `Reproduction check: MATCH`, `Identical file: True`, six figures drawn, all 6 steps in 16.9 s. A reproduction of the single run, not a second test. Notebook `notebooks/study2_public_notebook.ipynb` (SHA-256 `179df613…`) |
| 2026-12-17 | Pull request 6 merged into develop (merge commit `ccbb8ca`) | The seven frozen-file SHA-256 values were recomputed after the merge and are all identical to the recorded ones. The PR changed 8 files, none from study 1 except the shared `README.md`, which only received the study 2 section |
