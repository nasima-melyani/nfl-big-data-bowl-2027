# Pre-registered confirmatory protocol

**Project:** NFL Big Data Bowl 2027, Open Track
**Author:** Nasima Melyani
**Frozen on:** 2026-12-16, before any Combine-to-game test was computed
**Status:** FROZEN. No line above the Amendments section may be changed once the
confirmatory test has been run. Any later change is recorded as a dated amendment,
stating what changed and why.

---

## 1. Question

The official 40-yard dash time is public and widely discussed. The peak speed a player
actually reaches during that same run, recorded by the Combine sensors at 10 Hz, is not.
For wide receivers and tight ends the two are correlated at r = -0.92 (Pearson), so the
sensor carries roughly 15 percent of information the stopwatch does not.

Two questions follow, in this order, and the order is deliberate.

**H1 (primary).** Does the sensor's peak speed predict the top speed a receiver actually
reaches in games, over and above the official 40-yard time?

**H2 (secondary).** Do defences set their pre-snap cushion according to the stopwatch, or
according to the speed the sensor measured?

**Why H1 comes first.** H2 only means something if the sensor's extra information predicts
anything on the field. If that 15 percent predicts no game speed, then asking whether
defences react to it is asking whether they react to noise. H1 establishes that the measure
is real; H2 asks whether the league has noticed. Both were specified before any test was
run, and Holm correction is applied across them.

## 2. Population and window

| Item | Value |
| --- | --- |
| Positions | `combine_position` is WR or TE |
| Season type | Regular season only (REG) |
| Window | Rookie season only, `season - draft_year + 1 == 1` |
| Combine requirement | Official 40-yard time AND at least one usable sensor attempt |
| H1 game requirement | At least 20 clean routes in the window |
| H2 game requirement | At least 30 plays with a non-null cushion in the window |
| **H1 sample** | **81 receivers** (2023: 31, 2024: 29, 2025: 21), estimated |
| **H2 sample** | **78 receivers** (2023: 30, 2024: 27, 2025: 21) |

The H2 sample comes from `player_play`, which was read in full, so 78 is exact. The H1
sample was estimated on a partial export covering 5 of the 12 route types (GO, HITCH, CROSS,
OUT, SLANT), so 81 is a lower bound: the confirmatory script recomputes it on the complete
tracking data and reports the actual figure. What is frozen here are the inclusion **rules**,
not the counts they produce.

A usable sensor attempt means at least 20 frames. The best attempt is used; requiring two
attempts would cut the sample to 67 without gain, since test-retest reliability is already
0.93.

**Why the rookie season only.** In a second or third season, the cushion a defence grants
reflects what it learned from NFL tape, not from the Combine. The rookie season is the only
window with no NFL tape. Seasons 2 and 3 are a pre-specified secondary analysis: does the
effect fade as tape accumulates?

## 3. Variables

| Symbol | Definition | Reliability |
| --- | --- | --- |
| X1 | Sensor peak speed: maximum `s` in the 40-yard dash, best attempt, yd/s | test-retest 0.93 (92 players) |
| X2 | Official 40-yard time from `combine_results`, seconds | not applicable |
| Y1 | Route-adjusted game top speed: per-route maximum `s` within 4 s of the snap, route-type mean removed, averaged per receiver | split-half 0.93 (rookie window, 90 players) |
| Y2 | Context-adjusted cushion: `cushion` with coverage, alignment and down means removed, averaged per receiver. Not adjusted for `route_ran` | split-half 0.81 at 30 plays, 0.86 at 50 (rookie window) |

X2 is a competing predictor, not a nuisance variable.

### 3.1 Exclusion rules, applied identically everywhere

- Exclude `game_id == 2023100108`: absent from both `player_play` and the tracking files.
- Exclude plays where `play_nullified_by_penalty == "Y"`.
- Exclude routes whose maximum speed exceeds 12 yd/s as implausible (5 routes in 26,969).
- Exclude routes with fewer than 20 frames in the window, or with more than one `ball_snap`
  timestamp.
- Combine distances are computed from x and y, never from `dis`, which disagrees with the
  positions (median step-to-`dis` ratio 2.148).
- Exclude Combine attempts with a frame gap over 1 second (9 attempts in the whole file).
- Position groups come from `combine_position`, not `players.nfl_position`.

## 4. Models

One row per receiver. The unit of analysis is the **receiver**, never the play: each
receiver has exactly one Combine value, so plays estimate his mean precisely but add no
receivers to compare. Treating plays as the sample would imply about 400 times more
precision than exists. That is pseudo-replication and this study does not commit it.

**H1, nested comparison on n = 81 (estimated, see section 2):**

```
reduced : Y1 ~ X2 + draft_overall_pick + undrafted
full    : Y1 ~ X2 + draft_overall_pick + undrafted + X1
```

Reported: the coefficient of X1 in yd/s with its 95 percent confidence interval, the partial
R-squared, and the F-test of the nested comparison.

**H2, on n = 78:**

```
Y2 ~ X1 + X2 + draft_overall_pick + undrafted
   + share_zone_coverage + share_slot_alignment + mean_yards_to_go
```

Reported: the coefficient of X1 in yards of cushion with its confidence interval.

### 4.1 The collinearity problem, stated in advance

X1 and X2 share 85 percent of their variance (Pearson r = -0.923 on 128 WR/TE). In any model
containing both, the variance inflation factor is **6.73**, which multiplies the standard
error of each coefficient by **2.59**. In the full models, which also contain draft position,
the inflation is higher still: **VIF 7.76 for H1 and 8.21 for H2**, multiplying the standard
errors by 2.79 and 2.87. A high draft pick is also a fast player, so draft position is itself
correlated with speed; the controls are necessary and they cost precision.

**What this costs, stated plainly.** Inflating the variance of a coefficient by a factor is
equivalent, for that coefficient alone, to dividing the sample size by the same factor. For
the coefficient of X1 the design therefore carries roughly the precision of
**81 / 7.76 ≈ 10 players for H1 and 78 / 8.21 ≈ 10 players for H2**. This is a heuristic, not
an exact equivalence, but it is the right order of magnitude and it governs what the study
can conclude: only a large effect will clear the threshold, and a non-significant result will
mean "not precise enough to tell", not "no effect".

This is a property of the data and no reformulation removes it. Orthogonalising X1 against
X2 gives the identical coefficient and the identical standard error; it changes the wording,
not the precision. The consequence is accepted and must be reported: confidence intervals
will be wide, and a null result will often mean "not enough precision to tell" rather than
"no effect". The power statement in section 6 exists for that reason.

For the same reason, H2 is **not** tested by comparing the standardised coefficients of X1
and X2 and declaring one larger. Under a correlation of -0.92 that comparison is badly
conditioned and its result would be close to arbitrary. H2 is tested by the coefficient of
X1 with X2 held in the model, which is a well-defined quantity.

### 4.2 Controls and why each is there

| Control | Reason | Measured magnitude |
| --- | --- | --- |
| X2, the official time | The direct competitor of the hypothesis | 85 percent shared variance with X1 |
| `draft_overall_pick`, `undrafted` | Reputation, the other competitor | 383 drafted, 127 undrafted of 510 |
| Share of zone coverage faced | Zone mechanically increases cushion | 4.91 yd in man versus 6.54 yd in zone |
| Share of slot alignment | Slot receivers are treated differently | to be reported |
| Mean yards to go | Down and distance change depth | to be reported |

The defensive schedule is deliberately **not** controlled: it accounts for only 5.2 percent
of the spread between receivers, because each faces a median of 13 different defences.

## 5. Pre-specified decision rules

| Element | Value fixed in advance |
| --- | --- |
| Uncertainty | 95 percent confidence interval, receiver-level bootstrap, 10,000 draws, seed 20261216 |
| Threshold | alpha 0.05, Holm correction across H1 and H2 |
| Out-of-sample validation | Leave one draft class out, three folds |
| Robustness | Ridge regression, reported, never used to decide |
| Placebo | The same H2 model on short passes, `pass_length < 10` |
| Secondary 1 | The same models in seasons 2 and 3 |
| Secondary 2 | Raw cushion, without the context adjustment |
| Sensitivity 1 | Both hypotheses refitted without `draft_pick` and `undrafted`. Measured beforehand, this lowers the VIF only from 7.76 to 7.09 for H1 and from 8.21 to 7.76 for H2, so it buys little: the collinearity is between the two speed measures themselves, not an artefact of the controls. Reported beside the primary result, never in place of it |
| Sensitivity 2 | H2 refitted on all three seasons, which raises the sample but reintroduces the NFL-tape confound. Reported, never primary |

## 6. Commitments

1. **The confirmatory test runs exactly once**, from `src/models/confirmatory.py`, after this
   file is committed to Git. The commit timestamp is the proof of order. A markdown cell in
   a notebook is not acceptable proof, because it can be edited afterwards without trace.
2. **A null result is published as the main result**, together with the power statement: the
   smallest effect the sample could have detected, in yd/s for H1 and in yards for H2.
3. **No measure, window, control or threshold changes after the result is seen.**
4. **Every number in the writeup, figures, notebook and presentation is read from
   `results/results.json`.** No number is typed by hand anywhere.
5. The study reports an **association, not a mechanism**. No data here records what a
   defensive coordinator knew or watched.
6. **No individual player is named as fast, slow, overrated or undervalued.** The effect is
   estimated across 78 to 81 receivers with wide intervals; applying it to one named player
   would be an individual claim the design cannot support. Illustrations use anonymised
   identifiers.

## 7. Considered and rejected, with evidence

| Rejected | Reason | Evidence |
| --- | --- | --- |
| DB profile | No defensive outcome exists, and tracking holds only cohort players, so the covered receiver is absent | `separation_at_pass_forward` null on all DB rows; tracked players 156/318/448, all in cohort |
| OL profile | Position-specific drills disagree with each other, and the only novel sprint measure is unreliable for them | mirror versus pull: deceleration 0.01, peak speed 0.42; gain 20-40 yd reliability 0.64 |
| Cut-angle measures | Reliable in games (0.82) but not at the Combine | Combine cut measures 0.14 to 0.32 across drills |
| Speed gained 20 to 40 yards | Reliable and novel at the Combine (0.74) but only 4 percent of routes reach 40 yards | game reliability 0.41 on 27 players; median route 23.6 yd |
| Shorter gate variants | Each fails on one side or the other, never both above 0.70 | Combine 0.45 to 0.61, game 0.47 to 0.72 |
| Separation, raw | Largely reflects which routes a player runs | 0.80 raw, 0.64 once the route type is removed |
| Separation on deep routes | Not reliable, contrary to expectation | 0.50 raw, 0.64 net of cushion, 82 players |
| Yards after catch | Available on 11.7 percent of rows | 37 players with at least 50 measurements |

---

## Amendments

**2026-12-16, before any test.** Two sensitivity analyses were added to section 5, after the
variance inflation factor of the full models was measured at 7.76 and 8.21, higher than the
6.73 of the two Combine predictors alone. Both are reported beside the primary result and
neither can replace it. The primary models, measures, window and thresholds are unchanged.

**2026-12-16, before any test.** H1 and H2 were reordered. Cushion was initially the primary
outcome and game top speed the secondary. The order was reversed because H2 is only
interpretable once H1 establishes that the sensor's extra information predicts something on
the field. No test had been run at the time of this change, and the exclusion rules,
measures, windows and thresholds were unchanged by it.
