# Decisions 2: Study 2 protocol (pre-registration, DRAFT until freeze)

Status: DRAFT. Becomes binding only when committed, hashed (SHA-256) and published in a public gist, all before the confirmatory run.
Author: Nasima MELYANI. Drafted 2026-12-17 with an AI assistant (Claude).
Does not modify `docs/decisions.md`, `src/models/confirmatory.py` or `results/results.json` (study 1 stays untouched).

## 1. Honest statement

- No Combine value has been linked to any game value for this study. Only counts, reliabilities and predictor-to-predictor correlations were looked at.
- The question was chosen after a systematic association-blind screening (candidates A to J, section 9): distributions and reliabilities of game outcomes were examined, but no Combine value was ever linked to a game value. Several screening choices were made after seeing earlier reliability results (section 9).
- This is a second, separate submission. It does not re-rank or change study 1.

## 2. Question

Does a defender's peak speed in the Combine pass rush drill (10 Hz sensor) predict how fast he gets off the ball in regular-season games (`player_get_off`), beyond his official 40-yard and 10-yard stopwatch times, draft position and edge/interior role?

## 3. Unit, population, window

- Unit: one row per player.
- Population: players listed as DE, DT, NT or OLB in `players.csv` (identified by `nfl_id`) with at least 30 non-missing `player_get_off` values in regular-season games (2023, 2024, 2025), and at least 2 attempts in `PASS_RUSH_DRILL` in `combine_tracking.csv`, and non-missing `forty` and `ten_yd_split`.
- Expected sample size from the blind audit: n = 61 (DE 22, DT 24, NT 4, OLB 11; edge 33, interior 28; undrafted 10). No imputation. Players with a missing required value are excluded. The final n is the number obtained after all joins and exclusions, reported whatever it is.

## 4. Variables

- Outcome Y: for each player, the mean of the role-removed `player_get_off` over all of his regular-season rows (2023 to 2025) with a non-missing value; the same rule for every player, no row dropped selectively. Role removal = centering within groups: subtract the mean `player_get_off` of the cell (`lined_up_position` x `is_pass`, where `is_pass` = `pass_result` not null), computed over all regular-season rows with `player_get_off`, before any individual mean is computed. Official definition: seconds from snap until the rusher crosses the line of scrimmage, so lower = faster get-off.
- Primary predictor X: `drill_peak`, the mean over the first two attempts (attempts ordered by attempt number, later attempts ignored) of the per-attempt maximum of `s` (yards/s) in `PASS_RUSH_DRILL`, entity PLAYER, then year removal by centering within group: minus the mean of `drill_peak` over all players of the same `draft_year` who have 2 or more attempts (all positions). Spearman-Brown reliability of this measure: 0.76 (year removed).
- Draft coding: `undrafted` = 1 if `draft_overall_pick` is missing; `draft_pick` = `draft_overall_pick` minus the mean pick of the drafted players of the analysis sample, and 0 for undrafted players. With the `undrafted` indicator in the model this is a reparametrization of study 1's stand-in rank of 300: the two codings must give numerically equivalent fits and `drill_peak` coefficients within a prespecified tolerance of 1e-8 (same observations and covariates; tested on synthetic data in the script tests before the freeze), and the collinearity between the two terms is much lower.
- `undrafted` is identified only by a missing `draft_overall_pick`; the script reports the count of undrafted players in the analysis sample (10 expected from the audit).
- The role and year transformations are computed without using the other variable: no Combine-to-game link is computed in that phase. The first two attempts are selected by attempt number, after checking that attempt numbers are unique per player and drill.
- Adjustments: `forty`, `ten_yd_split` (official stopwatch), `draft_pick` and `undrafted`, `edge` (1 = DE or OLB, 0 = DT or NT).
- Reliability of Y (split-half by chronological halves, role removed, Spearman-Brown): 0.809 (85 players, 30 or more observations).

## 5. Hypothesis and model

- H1 (the only confirmatory hypothesis, two-sided test): in the OLS model

  `Y_i = b0 + b1 drill_peak_i + b2 forty_i + b3 ten_yd_split_i + b4 draft_pick_i + b5 undrafted_i + b6 edge_i + e_i`

  the coefficient b1 is not zero. Expected sign: negative (faster drill peak, smaller = faster get-off time).
- No secondary hypothesis, so no multiplicity correction.
- Parameters: 7 including the constant (about 8.7 observations per parameter).
- Known collinearity (blind audit, predictors only): VIF of `drill_peak` 2.03; `forty` and `ten_yd_split` correlated at 0.94 (VIF about 9 to 11); `draft_pick` and `undrafted` correlated at 0.99 (VIF about 85). The last correlation was measured in the audit with an audit-only stand-in rank of 260 (study 1 used 300); with the centered coding of section 4 it was re-checked blind (predictors only) in the script's audit mode (record below). The strong collinearity between some adjustment variables may inflate their standard errors and, if they are associated with the primary predictor, affect the precision of the primary coefficient. The VIF of the primary predictor was 2.03 in the blind audit, which suggests moderate collinearity for the coefficient of interest. R3 is a descriptive robustness analysis of the sensitivity of the primary estimate to removing the draft-related terms; it does not correct collinearity. The value 2.03 comes from the preliminary blind audit and is not assumed to hold in the final sample. The final VIFs are recomputed and reported as a predictor audit (no outcome used) before the confirmatory coefficient is examined; whatever they show, the model is not changed.

- Audit record (script `audit` mode on the real files, 2026-12-17, no outcome regressed): n = 61 (DT 24, DE 22, OLB 11, NT 4; edge 33, interior 28; undrafted 10); 7 parameters, 8.7 observations per parameter; design rank 7; condition number 7.65. VIF: `drill_peak` 2.24, `forty` 10.85, `ten_yd_split` 8.77, `draft_pick` 1.08, `undrafted` 1.08, `edge` 2.62. Correlation `drill_peak` with `forty` -0.74, with `ten_yd_split` -0.67; `forty` with `ten_yd_split` 0.94; `draft_pick` with `undrafted` 0.00 (centered coding). Coding equivalence (placeholder noise outcome): largest absolute difference 2.4e-14, same rank. Inputs: 1,002 games in `games.csv` (PRE, REG, POST; seasons 2023 to 2025), 748 regular-season games and 33,937 player-play rows with a get-off value. The model is unchanged by these figures.

## 6. Inference and decision rules

- Player-level bootstrap (the n players are drawn with replacement, not game rows; a player drawn several times counts as several units), 10,000 draws, seed 20261217. 95 % percentile CI (2.5th and 97.5th percentiles; not BCa). The decision rule uses the percentile CI only. The conventional OLS t-test p-value is reported for descriptive reference only and does not determine the confirmatory conclusion. No bootstrap p-value is used. Confidence level 95 %. A draw whose design matrix is rank deficient is discarded and replaced by a new draw, so that exactly 10,000 valid replications are kept. The script records the seed, the total number of attempts and the number of rejected draws, and flags a rejection proportion above 1 % (also flagged in the writeup).
- Reported: the OLS coefficient fitted on the full sample (point estimate), the 95 % CI from the bootstrap replications, the OLS t-test p-value (descriptive), n, R-squared, and the partial correlation of `drill_peak` with Y.
- If the CI excludes 0 with a negative coefficient: association in the expected direction supported (statistical association, no causal claim).
- If the CI excludes 0 with a positive coefficient: reported as an association in the opposite direction to the expectation, not as support for the expected direction.
- If the CI includes 0: reported as **inconclusive**. Never reported as "no effect": with n = 61, only a partial correlation of about 0.36 or more is detectable (80 % power, 5 %), and equivalence cannot be shown.
- The decision depends only on H1 and the single primary model above.

## 7. Robustness (descriptive, never changes the decision)

Each analysis may have a different sample size; none changes the confirmatory decision.

- R1: replace `drill_peak` by the 40-yard dash sensor peak speed (players with 2 or more attempts).
- R2: Ridge regression (same predictors, standardized; penalty chosen by leave-one-out cross-validation over a fixed grid of 25 values, logspace(-3, 3)).
- R3: lean model without `draft_pick` and `undrafted`.
- R4: leave-one-draft-class-out.
- R5: DL only (DE, DT, NT).

## 8. Reproducibility and freeze

- New files only: `docs/decisions_2.md`, `src/models/confirmatory_2.py`, output `results/results_2.json`.
- The script is written and tested on synthetic data only, then committed together with this file on a new branch (PR to `develop`). SHA-256 of both files published in a new public gist before the run.
- Script tests on synthetic data (before the freeze), with criteria fixed here: (a) the stand-in-rank coding (300 plus `undrafted` indicator) and the centered coding must agree to an absolute tolerance of 1e-8 on the `drill_peak` coefficient, the fitted values and the residuals, with the same design-matrix rank, on the same observations and covariates; (b) over 300 simulated datasets of 61 players with a known effect, the 95 % bootstrap CI must cover the generating coefficient in 88 % to 99 % of them; (c) over 300 simulated datasets with zero effect, the CI must exclude 0 in 2 % to 10 % of them; (d) an end-to-end run on synthetic copies of the raw files must give 10,000 valid replications, a negative coefficient (the sign of the generating effect, fixed beforehand) and a CI excluding 0. The synthetic samples have 61 players, 10 undrafted, about 54 % edge players and collinearities calibrated on the blind audit; the bootstrap is by player. Seeds are fixed and no simulation is selected or discarded based on its result. The ranges in (b) and (c) are coarse bug detectors, not a guarantee of the statistical level: with 300 simulations the Monte Carlo standard error is about 1.3 points.
- Data integrity checks in the script: regular-season games of 2023 to 2025 only (filtered on `season` when the column exists, otherwise reported); every join validated as one row per `nfl_id`; attempt numbers checked to be non-missing, numeric, non-negative integers with no duplicated (`nfl_id`, `attempt`, `time`) rows; OLS computed by QR decomposition with a rank check that stops the run on a rank-deficient design. Tests (e): these checks reject bad inputs on synthetic data, and the `audit` mode never calls any outcome-predictor regression (checked by mocking).
- Run guards: the script has an `audit` mode that never regresses the outcome on a predictor (the coding-equivalence check uses placeholder noise as outcome), and a `confirmatory` mode that refuses to run without an explicit freeze acknowledgement, refuses a bootstrap size other than 10,000, and refuses to overwrite an existing results file.
- The confirmatory run is executed once, in a second, distinct public Kaggle notebook. No re-run as a new test.
- Every number in the writeup comes from `results_2.json`.
- Freeze record (to fill): commit SHA `[TO FILL]`, gist URL `[TO FILL]`, SHA-256 `decisions_2.md` `[TO FILL]`, SHA-256 `confirmatory_2.py` `[TO FILL]`, date and time `[TO FILL]`.

## 9. Declared candidate list and post hoc steps

Candidates examined association-blind: A cushion DB; B OL pressure and sack allowed; C DL sack and time to pressure; D WR/TE separation; E snap speed; F replication of study 1 on DBs (dropped by choice); G back-pedal vs snap speed; H back-pedal vs post-throw speed; I Gauntlet vs targets per route; J pass rush drill peak vs `player_get_off` (this study). A to E and G to I failed reliability or meaning checks; F was dropped by choice, not by failure. J passed.

Post hoc, decided after seeing earlier results: the 0.70 reliability rule, role removal, year removal, the widening to OLB (decided on counts and reliability only) and the choice of the single edge indicator (decided on counts only). The 30-observation threshold was kept after the 15-observation option was rejected on reliability.
