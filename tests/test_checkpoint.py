"""Checkpoint files: exact round trip, and a clear error for every kind of bad file."""

import json

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings, new_state, train


@pytest.fixture
def saved(tmp_path):
    state = train(new_state(Settings(fee=200, seed=4)), 777)
    path = tmp_path / "ckpt.json"
    checkpoint.save(state, path)
    return state, path


def test_round_trip_is_exact(saved) -> None:
    state, path = saved
    loaded = checkpoint.load(path)
    assert np.array_equal(loaded.q, state.q)  # includes -inf cells
    assert np.array_equal(loaded.visits, state.visits)
    assert loaded.days_trained == 777
    assert loaded.env_state == state.env_state
    assert loaded.agent_rng_state == state.agent_rng_state
    assert loaded.settings == state.settings


def test_infinite_half_life_round_trips(tmp_path) -> None:
    state = train(new_state(Settings(fee=0, seed=0, half_life=float("inf"))), 10)
    checkpoint.save(state, tmp_path / "c.json")
    assert checkpoint.load(tmp_path / "c.json").settings.half_life == float("inf")


def test_file_is_valid_json(saved) -> None:
    _, path = saved
    json.loads(path.read_text(), parse_constant=lambda c: pytest.fail(f"non-standard {c}"))


def test_missing_file(tmp_path) -> None:
    with pytest.raises(CheckpointError, match="not found"):
        checkpoint.load(tmp_path / "nope.json")


@pytest.mark.parametrize("keep", [0, 1, 10, 200])
def test_truncated_file(saved, keep) -> None:
    _, path = saved
    path.write_bytes(path.read_bytes()[:keep])
    with pytest.raises(CheckpointError, match="damaged|truncated|not a shoplearn"):
        checkpoint.load(path)


def test_unknown_version(saved) -> None:
    _, path = saved
    doc = json.loads(path.read_text())
    doc["version"] = 99
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="version 99"):
        checkpoint.load(path)


def test_not_a_checkpoint(tmp_path) -> None:
    path = tmp_path / "other.json"
    path.write_text('{"hello": 1}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(path)


def test_edited_value_is_caught_by_checksum(saved) -> None:
    _, path = saved
    doc = json.loads(path.read_text())
    doc["payload"]["q"][0][0] += 1.0
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_consistent_but_invalid_payload_is_rejected(saved) -> None:
    """Even with a recomputed checksum, a payload that does not fit the shop is refused."""
    _, path = saved
    doc = json.loads(path.read_text())
    doc["payload"]["q"][10][5] = 1.0  # stock 10 cannot order 5
    doc["sha256"] = checkpoint._digest(doc["payload"])
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="does not fit"):
        checkpoint.load(path)


def test_failed_save_leaves_old_file_untouched(saved, monkeypatch) -> None:
    state, path = saved
    before = path.read_bytes()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint.json, "dump", boom)
    with pytest.raises(OSError):
        checkpoint.save(state, path)
    assert path.read_bytes() == before
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # no temp file left behind
