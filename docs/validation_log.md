# Validation log

Every check run on the data, with its date and its outcome. A check that failed stays in
this log: the failures are what justify the final design.

| Date | Check | Outcome |
| --- | --- | --- |
| 2026-12-16 | Full audit of the nine files: row counts, key uniqueness, null rates, referential integrity over 6 relations | No duplicate keys, no orphan ids, 0.1 s frame spacing in both sources. 65.7 s |
| 2026-12-16 | Game tracking contains only cohort players | Confirmed by id comparison: 156, 318 and 448 tracked players, none outside the cohort |
| 2026-12-16 | Game missing from the 2023 tracking | `2023100108`, missing from `player_play` as well, so excluded rather than reconciled |
| 2026-12-16 | `dis` column consistency with positions | Inconsistent: median step-to-`dis` ratio 2.148; 36.74 yd of summed `dis` against 40.42 yd net on the 40-yard dash. Distances computed from x and y instead |
| 2026-12-16 | Test-retest of Combine measures, by position | Only 40-yard peak speed clears 0.70: 0.91 for OL, 0.93 for WR/TE. Deceleration 0.40, pass-rush-drop deceleration -0.02 |
| 2026-12-16 | Agreement between the OL-specific drills | None: mirror versus pull gives 0.42 on peak speed and 0.01 on deceleration. OL excluded |
| 2026-12-16 | Novelty of each 40-yard segment measure versus the official time | Only the 20-to-40 yard gain is both reliable (0.74) and novel (84 percent) |
| 2026-12-16 | Can the 20-to-40 yard gain be measured in games? | No: only 4 percent of routes reach 40 yards, median route 23.6 yd. Game reliability 0.41 on 27 players. Measure abandoned |
| 2026-12-16 | Shorter gate variants, both sides | None reliable on both sides: Combine 0.45 to 0.61, game 0.47 to 0.72 |
| 2026-12-16 | Reliability of the game outcomes | Game top speed 0.91 to 0.94; cushion 0.86 to 0.88; cut angle 0.82; separation 0.80 raw but 0.64 once the route is removed |
| 2026-12-16 | Separation on deep routes | Not reliable: 0.50 raw, 0.64 net of cushion, on 82 players. Contrary to expectation |
| 2026-12-16 | Variance decomposition of cushion | Coverage 7.7 percent, game 4.9, defensive team 2.3, receiver 2.0. Reliability survives adjustment: 0.88 to 0.87 |
| 2026-12-16 | Opponent balance per receiver | Schedule explains 5.2 percent of the spread; each receiver faces a median of 13 defences; worst deviation 0.42 yd |
| 2026-12-16 | Rookie-window feasibility | 87 receivers with 30 or more cushion plays, 78 with the stopwatch and a usable sensor attempt, cushion reliability 0.82 |
| 2026-12-16 | Collinearity of the two predictors | Pearson -0.923, 85.1 percent shared. VIF 7.76 for H1 and 8.21 for H2; removing the draft controls only reaches 7.09 and 7.76 |
| 2026-12-16 | Protocol frozen | `docs/decisions.md` committed before the confirmatory script was run |
| 2026-12-16 | Confirmatory run (single execution, Kaggle, 248.8 s) | Completed without error. Script SHA-256 `005368dec328c3cb4c2ad1d768e077189a938e1c70af7f10a2417174eb7cd3ed`. Outputs stored in `results/`. Numbers are read from `results/results.json` only |
| 2026-12-16 | Sample sizes against the protocol | H1 analysed on 86 receivers and Y1 reliability on 96, against the 81 and 90 estimated in the protocol on a partial export. The protocol stated that the script recomputes both. H2 is 78 as stated |
| 2026-12-16 | Script differs from the version in the first commit | Logging, timing and the `RUN_LOG` constant were added after the protocol commit. No statistical step was changed. The committed script is now the one that ran |
| 2026-12-16 | `RuntimeWarning: invalid value encountered in sqrt` (`ols`, line 420) | Raised three times, only inside the bootstrap of H2, the short-pass placebo and seasons 2 and 3. The bootstrap uses the coefficient only. Standard errors reported come from the main fits, which raised no warning. Cause not yet verified. Script left unchanged and not rerun |
