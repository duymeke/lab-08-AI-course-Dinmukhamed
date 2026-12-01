"""The program as a stranger runs it: ``python -m shoplearn ...`` in a subprocess."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EVALUATE_KEYS = {"days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"}


def run(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "shoplearn", *args], cwd=cwd,
                          capture_output=True, text=True, timeout=300)


def evaluate(path: Path) -> dict:
    out = run("evaluate", str(path), cwd=path.parent)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)  # exactly one JSON object, nothing else on stdout


def assert_clean_failure(out: subprocess.CompletedProcess[str]) -> None:
    assert out.returncode != 0
    assert out.stderr.strip(), "a failure must say what is wrong"
    assert "Traceback" not in out.stderr
    assert len(out.stderr.strip().splitlines()) <= 2, out.stderr


def test_train_then_evaluate(tmp_path) -> None:
    out = run("train", "--fee", "200", "--days", "2000", "--seed", "3", "--out", "c.json",
              cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    result = evaluate(tmp_path / "c.json")
    assert EVALUATE_KEYS <= result.keys()
    assert result["days_trained"] == 2000 and result["fee"] == 200 and result["seed"] == 3
    assert len(result["policy"]) == 11
    assert result["regret"] == pytest.approx(result["optimum"] - result["score"])
    assert result["regret"] >= -1e-6


def test_resume_through_the_command_line_matches_one_run(tmp_path) -> None:
    common = ["--fee", "100", "--seed", "9"]
    assert run("train", *common, "--days", "1500", "--out", "once.json", cwd=tmp_path).returncode == 0
    assert run("train", *common, "--days", "600", "--out", "s.json", cwd=tmp_path).returncode == 0
    resumed = run("train", *common, "--days", "900", "--resume", "s.json", "--out", "s.json",
                  cwd=tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    once, split = evaluate(tmp_path / "once.json"), evaluate(tmp_path / "s.json")
    assert split["days_trained"] == 1500
    assert split["q_sha256"] == once["q_sha256"]


def test_same_command_same_output(tmp_path) -> None:
    for name in ("a.json", "b.json"):
        run("train", "--fee", "0", "--days", "500", "--seed", "1", "--out", name, cwd=tmp_path)
    assert evaluate(tmp_path / "a.json") == evaluate(tmp_path / "b.json")


def test_compare_prints_three_routes(tmp_path) -> None:
    out = run("compare", "--fee", "200", "--days", "1000", "--n-seeds", "2", cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    result = json.loads(out.stdout)
    assert (result["fee"], result["days"], result["n_seeds"]) == (200, 1000, 2)
    names = [r["route"] for r in result["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for route in result["routes"]:
        assert {"runs", "regret_mean", "score_sd"} <= route.keys()
    assert result["routes"][1]["regret_mean"] == pytest.approx(0.0, abs=1e-9)


BAD_ARGUMENTS = [
    ["train", "--days", "10", "--seed", "0", "--out", "x.json"],                     # no --fee
    ["train", "--fee", "-1", "--days", "10", "--seed", "0", "--out", "x.json"],
    ["train", "--fee", "0", "--days", "0", "--seed", "0", "--out", "x.json"],
    ["train", "--fee", "0", "--days", "ten", "--seed", "0", "--out", "x.json"],
    ["train", "--fee", "0", "--days", "10", "--seed", "-3", "--out", "x.json"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "x.json", "--alpha", "0"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "x.json", "--alpha", "1.5"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "x.json", "--half-life", "0"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "x.json", "--half-life", "nan"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "x.json", "--epsilon", "1.1"],
    ["train", "--fee", "0", "--days", "10", "--seed", "0"],                          # no --out
    ["compare", "--fee", "0", "--days", "100", "--n-seeds", "1"],
    ["evaluate"],
    ["fly"],
]


@pytest.mark.parametrize("args", BAD_ARGUMENTS, ids=lambda a: " ".join(a))
def test_bad_arguments_fail_cleanly_and_write_nothing(args, tmp_path) -> None:
    assert_clean_failure(run(*args, cwd=tmp_path))
    assert not (tmp_path / "x.json").exists()


@pytest.fixture
def checkpoint_file(tmp_path) -> Path:
    out = run("train", "--fee", "200", "--days", "300", "--seed", "5", "--out", "c.json",
              cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    return tmp_path / "c.json"


@pytest.mark.parametrize("extra", [
    ["--fee", "100", "--seed", "5"],
    ["--fee", "200", "--seed", "6"],
    ["--fee", "200", "--seed", "5", "--alpha", "0.4"],
    ["--fee", "200", "--seed", "5", "--half-life", "inf"],
    ["--fee", "200", "--seed", "5", "--epsilon", "0.1"],
])
def test_resume_with_mismatched_settings_is_refused(checkpoint_file, extra) -> None:
    out = run("train", *extra, "--days", "10", "--resume", "c.json", "--out", "new.json",
              cwd=checkpoint_file.parent)
    assert_clean_failure(out)
    assert "match" in out.stderr
    assert not (checkpoint_file.parent / "new.json").exists()


def test_resume_with_matching_optional_settings_is_accepted(checkpoint_file) -> None:
    out = run("train", "--fee", "200", "--seed", "5", "--alpha", "0.5", "--half-life", "50",
              "--epsilon", "0.2", "--days", "10", "--resume", "c.json", "--out", "c.json",
              cwd=checkpoint_file.parent)
    assert out.returncode == 0, out.stderr
    assert evaluate(checkpoint_file)["days_trained"] == 310


def test_failed_resume_leaves_out_untouched(checkpoint_file) -> None:
    before = checkpoint_file.read_bytes()
    out = run("train", "--fee", "999", "--seed", "5", "--days", "10", "--resume", "c.json",
              "--out", "c.json", cwd=checkpoint_file.parent)
    assert_clean_failure(out)
    assert checkpoint_file.read_bytes() == before


@pytest.mark.parametrize("damage", ["missing", "truncated", "empty", "version", "garbage"])
def test_bad_checkpoint_fails_cleanly(checkpoint_file, damage) -> None:
    target = checkpoint_file
    if damage == "missing":
        target = checkpoint_file.with_name("missing.json")
    elif damage == "truncated":
        target.write_bytes(target.read_bytes()[: len(target.read_bytes()) // 2])
    elif damage == "empty":
        target.write_bytes(b"")
    elif damage == "version":
        doc = json.loads(target.read_text())
        doc["version"] = 2
        target.write_text(json.dumps(doc))
    elif damage == "garbage":
        target.write_bytes(b"\x00\xff\x13 not json")
    assert_clean_failure(run("evaluate", target.name, cwd=target.parent))
    resume = run("train", "--fee", "200", "--seed", "5", "--days", "10", "--resume", target.name,
                 "--out", "out.json", cwd=target.parent)
    assert_clean_failure(resume)
    assert not (target.parent / "out.json").exists()


def test_unwritable_out_fails_cleanly(tmp_path) -> None:
    out = run("train", "--fee", "0", "--days", "10", "--seed", "0", "--out", "no/such/dir/c.json",
              cwd=tmp_path)
    assert_clean_failure(out)
    assert "cannot write" in out.stderr


def test_resume_with_constant_step_size_matches_one_run(tmp_path) -> None:
    """With --half-life inf the saved setting ("inf" in the file) must apply on resume."""
    common = ["--fee", "50", "--seed", "4"]

    one = run("train", *common, "--half-life", "inf", "--days", "1000", "--out", "once.json",
              cwd=tmp_path)
    assert one.returncode == 0, one.stderr

    first = run("train", *common, "--half-life", "inf", "--days", "400", "--out", "s.json",
                cwd=tmp_path)
    assert first.returncode == 0, first.stderr

    second = run("train", *common, "--days", "600", "--resume", "s.json", "--out", "s.json",
                 cwd=tmp_path)
    assert second.returncode == 0, second.stderr

    once, split = evaluate(tmp_path / "once.json"), evaluate(tmp_path / "s.json")
    assert split["days_trained"] == 1000
    assert split["half_life"] == "inf"
    assert split["q_sha256"] == once["q_sha256"]


def test_compare_twice_gives_identical_output(tmp_path) -> None:
    """Same command, same output: compare must print exactly the same JSON both times."""
    args = ["compare", "--fee", "100", "--days", "500", "--n-seeds", "2"]
    first = run(*args, cwd=tmp_path)
    second = run(*args, cwd=tmp_path)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first.stdout == second.stdout