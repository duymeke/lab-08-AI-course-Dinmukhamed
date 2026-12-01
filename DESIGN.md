# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Table `q` (11 × 11) | **Saved** (JSON numbers; `null` where the order does not fit) | It is what was learned. JSON floats are written with the shortest text that reads back to the same 64-bit value, so the table comes back bit for bit. `-inf` is not valid JSON, so it is stored as `null` and restored from the legality mask. |
| Visit counts per (stock, order), 11 × 11 integers | **Saved** | They set the step size `alpha / (1 + n / half_life)` of the next update. Without them the step sizes after a resume would differ and the table would drift from a one-session run. |
| Shop state: stock on the shelf, day in the current 100-day episode, demand-generator state | **Saved** (`InventoryEnv.get_state()`) | The next day's demand and the next episode cut depend on them. The day matters because a resume can fall in the middle of an episode. |
| Exploration-generator state (PCG64) | **Saved** | ε-greedy draws from its own generator; restoring it gives the same random orders as an uninterrupted run. |
| Settings: fee, seed, alpha, half-life, epsilon | **Saved** | To continue with the same settings, and to refuse a resume whose command line disagrees. |
| Total days trained | **Saved** | `evaluate` reports it; it is also checked against the sum of the visit counts. |
| Format name, version, SHA-256 of the payload | **Saved** | To recognise a file that is not ours, of an unknown version, or damaged. |
| Legality mask, shop parameters, transition table `P`, `R` | **Recomputed** | They follow from the fee alone; saving them would only add ways to disagree. |
| Greedy policy, score, optimum (value iteration), regret, `q_sha256` | **Recomputed** in `evaluate` | They follow from `q` and the fee in well under a second; a stored copy could go stale. |
| Current stock as the loop's `state` variable | **Recomputed** from the saved shop state | In the loop it always equals the stock on the shelf (also right after an episode reset), so a second copy is unnecessary. |

**Why not save only fee, seed and days and replay?** The program is deterministic, so replaying
from day 0 would reproduce the table. I do not, for three reasons:

- *Cost grows with history.* Each resume would redo all earlier days. On my machine 100,000 days of
  training took 1.8 s, while resuming that checkpoint for one more day took 0.16 s (most of it
  Python start-up); with replay every later session would pay for the whole history again.
- *It is fragile.* Replay gives the same table only if every piece of code and every library
  version is unchanged: a change in my functions, in the order of random draws, or in numpy's
  generator stream between sessions would silently produce a different table under the same
  "days trained". A saved state does not depend on how it was reached.
- *The assignment asks for it.* Resuming must not replay the earlier days: the point is that the
  program remembers.

The checkpoint for any number of days is about 2.7 KB (measured after 10,000 days).

## 2. Tools and storage

- **Checkpoint format: JSON** with a format name, a version number and a SHA-256 of the payload.
  *Alternative:* NumPy `.npz` (binary, exact, smaller for big arrays). I chose JSON because the
  shop's and the generator's states are already nested dicts of plain values (`get_state()` is
  designed for JSON), the tables are tiny (11 × 11), the file is readable in any editor, and
  `json` is in the standard library. Exactness is not lost: Python's float repr round-trips. I
  rejected `pickle` because loading a pickle can run code and it is tied to Python internals.
- **Command-line library: `argparse`** (standard library), with typed validators for each range
  and a one-line `error()`. *Alternative:* `click` / `typer`. They would add a dependency for no
  feature I need; with `argparse` the error format and exit codes are fully in my hands.
- **Test tool: `pytest`** (8.4.2). *Alternative:* `unittest`. pytest's `tmp_path`, `monkeypatch`
  and `parametrize` keep the many file and argument cases short; I use `monkeypatch` to count
  environment steps, which is how the "no replay" test is written.
- **Dependency pinning: `uv`** with `pyproject.toml`, `.python-version` (3.12) and a committed
  `uv.lock` (numpy 2.3.5, pytest 8.4.2). I also export a `requirements.txt` with `==` pins and
  `-e .` from the lock, so `pip install -r requirements.txt` works too. *Alternative:* only a
  hand-written `requirements.txt`. The lock file pins transitive dependencies as well, and
  `uv sync --locked` in CI fails if `pyproject.toml` and the lock disagree.
- **CI: GitHub Actions** (`.github/workflows/tests.yml`) on every push and pull request: install
  with `uv sync --locked --python 3.12`, run `pytest -v`, then run the README's train / resume /
  evaluate commands as a smoke test. *Alternative:* GitLab CI or a pre-commit hook only. The
  repository is on GitHub, so Actions needs no extra account, and the runs are visible next to
  each commit.

## 3. Failure behaviour

All of these exit non-zero with one line on standard error, no traceback, and do not write `--out`
(training happens in memory; the file is written only at the end, to a temporary name then
renamed).

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing argument, unknown command, value outside its range (`--days 0`, `--fee -1`, `--alpha 0`, `--alpha 1.5`, `--half-life 0`, `--half-life nan`, `--epsilon 1.1`, `--n-seeds 1`, non-integer) | exit 2, `shoplearn train: error: argument --days: must be >= 1, got 0` | `test_cli.py::test_bad_arguments_fail_cleanly_and_write_nothing` |
| Checkpoint missing or a directory | exit 1, `checkpoint not found: …` | `test_checkpoint.py::test_missing_file`, `test_cli.py::test_bad_checkpoint_fails_cleanly[missing]` |
| Checkpoint truncated, empty or not JSON | exit 1, `… is damaged or truncated (not valid JSON)` | `test_checkpoint.py::test_truncated_file`, `test_cli.py::test_bad_checkpoint_fails_cleanly[truncated/empty/garbage]` |
| Checkpoint of another format version | exit 1, `… has format version 2; this program reads version 1` | `test_checkpoint.py::test_unknown_version`, `test_cli.py::...[version]` |
| Checkpoint edited by hand (any value changed) | exit 1, `… is damaged (checksum does not match)` | `test_checkpoint.py::test_edited_value_is_caught_by_checksum` |
| Payload with a valid checksum that does not fit the shop (value on an order that does not fit, wrong shape, days ≠ visits) | exit 1, `… is damaged: q[10][5] has a value for an order that does not fit` | `test_checkpoint.py::test_consistent_but_invalid_payload_is_rejected` |
| Resume with a different fee, seed, alpha, half-life or epsilon | exit 1, `--fee 100 does not match the checkpoint (200)`; the checkpoint is left as it was | `test_cli.py::test_resume_with_mismatched_settings_is_refused`, `test_failed_resume_leaves_out_untouched` |
| `--out` in a folder that does not exist / cannot be written | exit 1, `cannot write …: No such file or directory` | `test_cli.py::test_unwritable_out_fails_cleanly` |
| Crash or Ctrl-C while saving | the old file under the real name stays intact; no temporary file is left | `test_checkpoint.py::test_failed_save_leaves_old_file_untouched` |

**Not handled: two programs writing the same `--out` at once.** Each write is atomic, so the file
is never half-written, but the last one to finish wins and the other session's days are lost
without a message. Handling it would take a lock file (created exclusively with `O_EXCL` next to
the checkpoint, removed on exit) or a check that the file on disk still has the `days_trained`
that was loaded before it is replaced.

## 4. AI-use declaration

I used **Claude** (Anthropic), working as a coding agent in the Claude app with access to a
cloud workspace and, later, to this repository folder on my computer.

- **What it produced:** the whole repository content in this commit history: the package
  `shoplearn/` (`cli.py`, `training.py`, `checkpoint.py`, `__main__.py`, `__init__.py`), the
  tests in `tests/`, the CI workflow, `pyproject.toml`, `uv.lock`, `requirements.txt`, this
  `README.md` and this `DESIGN.md`. The three functions in `shoplearn/learners.py` are my Lab 07
  functions; in Lab 07 their code was also written with Claude's help (declared there).
  `shoplearn/lab08_core.py` is the supplied file, moved unchanged.
- **What it did besides writing:** it ran the tests and the commands, checked that a split
  run matches the supplied `run_q_learning` bit for bit, and made the commits step by step in my
  clone, under my name.
- **What I did:** I chose to work this way, set up the repository from the template, connected
  the folder, reviewed the code and pushed the commits to GitHub. I went through each module with
  the explanations and can explain every line, in particular why the visit counts and both
  generator states must be saved for the bit-for-bit resume.
- **About the commit history:** the first 14 commits after "Initial commit" were made by the
  agent in one session and copied into my clone together, so they all carry almost the same
  time (within two seconds). I did not change their dates.
- **What I wrote myself:** the test `test_resume_with_constant_step_size_matches_one_run` in
  `tests/test_cli.py`, with hints from Claude on what to check, merged through pull request #1
  after CI passed; this note; and the test of pull request #2 (`compare` gives the same output
  twice).

Every number in this file is one the program printed on a run of this code.
