# Branching and review workflow

Two long-lived branches:

- **`main`** holds what is defensible in front of a jury. Nothing reaches it except through
  a reviewed pull request.
- **`develop`** holds work in progress.

## One-off setup

```bash
git init
git add .
git commit -m "Initial skeleton: config, modules, tests, frozen protocol"
git branch -M main
git remote add origin git@github.com:<user>/nfl-big-data-bowl-2027.git
git push -u origin main
git checkout -b develop
git push -u origin develop
```

## The ordering that matters

The proof that the protocol preceded the test is the commit timestamp of
`docs/decisions.md`. So that file is committed and pushed **before**
`src/models/confirmatory.py` is ever run. The order is: commit the protocol, push it, then
run the test. A markdown cell in a notebook is not proof, because it can be edited
afterwards without trace.

## Day-to-day

```bash
git checkout develop
git pull
git checkout -b feature/<short-name>
# work, then
python -m pytest tests -q
git add -A
git commit -m "<what changed and why>"
git push -u origin feature/<short-name>
```

Open the pull request against `develop`. When a milestone is defensible, open a pull request
from `develop` to `main`.

## What a pull request must satisfy

- `python -m pytest tests -q` passes.
- No number is hard-coded in a figure, the writeup or the notebook; each is read from
  `results/results.json`.
- No competition data file is included in the diff.
- If an exclusion rule, a threshold or a measure changed, `docs/decisions.md` carries a dated
  amendment saying what changed and why, and `docs/validation_log.md` has a new row.
- No individual player is named as fast, slow, overrated or undervalued.

## Suggested pull requests

| Branch | Content | Target |
| --- | --- | --- |
| `feature/protocol` | `docs/decisions.md`, `docs/validation_log.md` | `main`, before the test |
| `feature/pipeline` | `config/`, `src/data/`, `src/features/`, `tests/` | `develop` |
| `feature/confirmatory` | `src/models/` | `develop` |
| `feature/results` | `results/results.json`, `src/visualization/` | `develop` |
| `feature/writeup` | `docs/writeup.md`, `notebooks/` | `develop` |
