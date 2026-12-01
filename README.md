# shoplearn — a shop learner that remembers

Tabular Q-learning for the one-product shop of Lecture 11.1 (Lab 07), as a command-line program.
It trains, saves a **checkpoint**, and continues from it in a later session. Training in several
sessions gives exactly the same table, bit for bit, as training once, and resuming does not replay
the earlier days. `evaluate` scores the learned policy against value iteration's optimum, and
`compare` runs the three routes of Lab 07.

Everything is synthetic: an invented shop, invented prices (tenge), an invented demand.

## Requirements

- **Python 3.12** (the project pins it in `.python-version`)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended), **or** plain
  `pip` and `venv`
- git

## Install

From a fresh clone, in the repository root:

```bash
git clone https://github.com/duymeke/lab-08-AI-course-Dinmukhamed.git
cd lab-08-AI-course-Dinmukhamed
uv sync                      # creates .venv with Python 3.12 and the versions in uv.lock
```

Without uv:

```bash
python3.12 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

With uv, put `uv run` in front of every command below (`uv run python -m shoplearn ...`).
With pip, run them inside the activated virtual environment.

## Train, resume, evaluate

```bash
# 3,000 days in the shop with a delivery fee of 200 tenge, seed 0
uv run python -m shoplearn train --fee 200 --days 3000 --seed 0 --out shop.ckpt.json

# a later session: 7,000 more days, continuing where the first one stopped
uv run python -m shoplearn train --fee 200 --days 7000 --seed 0 --resume shop.ckpt.json --out shop.ckpt.json

# how good is the saved policy? (one JSON object on standard output)
uv run python -m shoplearn evaluate shop.ckpt.json
```

`evaluate` prints `days_trained`, `fee`, `seed`, the learner settings, `score` (exact
discounted return of the greedy policy from stock 5, γ = 0.95), `optimum` (value iteration),
`regret = optimum − score`, `policy` (the order for stock 0 … 10) and `q_sha256` (a fingerprint
of the table).

To check that sessions add up, train the same 10,000 days in one go and compare the fingerprints:

```bash
uv run python -m shoplearn train --fee 200 --days 10000 --seed 0 --out once.ckpt.json
uv run python -m shoplearn evaluate once.ckpt.json      # same q_sha256 as shop.ckpt.json
```

## Compare the three routes

```bash
uv run python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Runs the order-up-to sweep, value iteration and Q-learning (N days, seeds 0 … K−1) and prints one
JSON object with one entry per route (`regret_mean`, `score_sd`, …).

## Command reference

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee per order day | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step size halves after this many visits of a pair | > 0, or `inf` | 50 |
| `--epsilon` | exploration probability | [0, 1] | 0.2 |
| `--n-seeds` | seeds 0 … K−1 for `compare` | integer ≥ 2 | required |

With `--resume`, `--fee` and `--seed` must still be given and must match the checkpoint;
`--alpha`, `--half-life` and `--epsilon` may be left out (the saved values apply) and, if given,
must match. `--out` may be the same file as `--resume`.

## When something is wrong

A wrong or missing argument, a missing, damaged, truncated or unknown-version checkpoint, or a
resume whose settings do not match ends with **one line on standard error**, a non-zero exit code
(2 for argument errors, 1 for the others), no traceback, and **`--out` is not written**:

```text
$ uv run python -m shoplearn evaluate missing.json
shoplearn evaluate: error: checkpoint not found: missing.json
```

## Tests

```bash
uv run pytest            # or, with pip: python -m pytest
```

The tests check, above all, the part that remembers: one session equals the supplied
`run_q_learning`, and any split into sessions (including splits at the end of a 100-day episode)
gives the same table bit for bit, without replaying earlier days. They also cover the checkpoint
format, every error case above and the JSON output of `evaluate` and `compare`. GitHub Actions
runs them on every push (`.github/workflows/tests.yml`).

## Layout

```
shoplearn/
  __main__.py      python -m shoplearn
  cli.py           arguments, commands, error messages
  training.py      resumable Q-learning loop, evaluate
  checkpoint.py    JSON checkpoint: save (atomic), load (validated)
  learners.py      my three Lab 07 functions
  lab08_core.py    the supplied shop and harness (unchanged)
tests/             pytest suite
DESIGN.md          what is saved and why, tool choices, failure behaviour
```

Checkpoint files (`*.ckpt.json`) are ignored by git.
