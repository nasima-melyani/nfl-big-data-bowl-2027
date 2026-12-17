# NFL Big Data Bowl 2027 — what the Combine sensors add to the stopwatch

**Open Track entry.** Links 10 Hz NFL Combine tracking to regular-season game performance
for wide receivers and tight ends.

## The question

The official 40-yard dash time is public and discussed everywhere. The peak speed a player
actually reaches during that same run, recorded by the Combine sensors, is not. The two are
correlated at -0.92, so the sensor carries about 15 percent of information the stopwatch
does not. Two questions follow, in this order:

- **H1 (primary).** Does the sensor's peak speed predict the top speed a receiver actually
  reaches in games, over and above the official 40-yard time?
- **H2 (secondary).** Do defences set their pre-snap cushion by the stopwatch, or by the
  speed the sensor measured?

H1 comes first because H2 only means something once the sensor's extra information is shown
to predict something on the field.

## Status

The protocol was frozen in `docs/decisions.md` on 2026-12-16, before any Combine-to-game
test was computed. The confirmatory test runs exactly once, from
`src/models/confirmatory.py`. A null result is published as the main result.

## What this repository is careful about

- **One source of numbers.** Every figure in the writeup, the notebook and the slides is read
  from `results/results.json`. No number is typed by hand.
- **The receiver is the unit of analysis, never the play.** Each receiver has one Combine
  value; the 19,377 plays estimate his mean, they do not add receivers to compare. Treating
  plays as the sample size would imply roughly 400 times more precision than exists.
- **Failures are kept.** `docs/validation_log.md` records every check, including the six
  measures that were abandoned. They are what justifies the final design.
- **A declared weakness.** The two predictors share 85 percent of their variance, giving a
  variance inflation factor near 8. For that coefficient the design carries the precision of
  about ten players, not 78. This was computed and declared before the test.

## Layout

```text
config/config.py            every threshold and rule, defined once
data/                       empty; competition data is not redistributed
docs/decisions.md           the frozen protocol
docs/validation_log.md      every check, with its date and outcome
docs/writeup.md             the final writeup
notebooks/                  the public Kaggle notebook
results/results.json        the single source of every published number
src/data/loaders.py         reading the tables and the tracking, in chunks
src/data/filters.py         every exclusion rule, defined once
src/features/kinematics.py  distances, speeds and turn angles from x and y
src/features/combine.py     Combine-side measures
src/features/game.py        game-side measures
src/models/reliability.py   split-half and test-retest
src/models/variance.py      variance decomposition
src/models/confirmatory.py  the single confirmatory test
src/visualization/figures.py figures, drawn only from results.json
tests/                      checks of the measures on known cases
```

## Reproducing

```bash
pip install -r requirements.txt
export NFL_DATA_ROOT=/path/to/the/competition/csv/files
python -m pytest tests -q
python -m src.models.confirmatory
python -m src.visualization.figures
```

On Kaggle, set nothing: the data folder is found automatically under `/kaggle/input`.

## Data

Not included, per the competition rules. See `data/README.md`.

## Kaggle environment

Study 2 confirmatory run (Kaggle notebook, 17 December 2026): Python 3.13.18, pandas 2.3.3, numpy 2.1.3, scipy 1.16.3, matplotlib 3.10.0. `requirements.txt` lists minimum versions only.

## Study 2: pass rush drill speed and game get-off (pre-registered)

Question: does a defender's peak speed in the Combine pass rush drill (10 Hz sensor tracking) predict his regular-season `player_get_off`, beyond official 40-yard and 10-yard times, draft position and edge/interior role?

- Protocol, frozen before any result: `docs/decisions_2.md` (commit `3317f3e372e1ee8c88b3bfcc61b72b9946258ef7`, [public gist](https://gist.github.com/nasima-melyani/c0c6d9a353e88efb5763f4d4125e8826)).
- Frozen code: `src/models/confirmatory_2.py` (SHA-256 `aaa628a9e419b71a25fa64aa409bf62787bac26bd5d7ed168a4ba5f65ebd2305`) and its synthetic-data tests `tests/test_confirmatory_2.py`.
- Result of record, run once after the freeze: `results/results_2.json` (SHA-256 `4fbea3f66f45343a95c1e780ee55fcdefc0326c8fcc4a39fc086758082d3ec80`). The pre-registered result is inconclusive; every number is in that file.
- Post-result additions, descriptive and not part of the frozen protocol: `src/visualization/figures_2.py` (six anonymous figures drawn from the result of record and the analysis sample), `tests/test_figures_2.py` and `notebooks/study2_public_notebook.ipynb` (the public Kaggle notebook).
- Competition data are not redistributed: place them under the Kaggle input path used in the scripts.

Check the code on synthetic data (no competition data needed):

```
PYTHONPATH=src/models:src/visualization python tests/test_confirmatory_2.py
PYTHONPATH=src/models:src/visualization python tests/test_figures_2.py
```

Audit mode (counts and predictor checks only, never regresses the outcome): `python src/models/confirmatory_2.py --mode audit`.
