"""The part that remembers: sessions must add up to one run, bit for bit, without replaying days."""

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, new_state, q_sha256, train


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table that the supplied ``run_q_learning`` builds (captured through the update hook)."""
    box: dict[str, np.ndarray] = {}

    def capture(q, *rest):
        box["q"] = q
        q_update(q, *rest)

    core.run_q_learning(settings.params(), GAMMA, days, settings.seed, epsilon_greedy, capture,
                        settings.alpha, settings.half_life, settings.epsilon)
    return box["q"]


def train_in_sessions(settings: Settings, sessions: list[int], tmp_path) -> np.ndarray:
    """Train session by session, saving and loading a checkpoint file in between."""
    path = tmp_path / "ckpt.json"
    state = new_state(settings)
    for days in sessions:
        state = train(state, days)
        checkpoint.save(state, path)
        state = checkpoint.load(path)
    return state.q


@pytest.mark.parametrize("settings", [
    Settings(fee=0, seed=0),
    Settings(fee=200, seed=7),
    Settings(fee=50, seed=3, alpha=0.3, half_life=float("inf"), epsilon=0.5),
])
def test_one_session_matches_run_q_learning(settings: Settings) -> None:
    q = train(new_state(settings), 2_345).q
    assert np.array_equal(q, reference_q(settings, 2_345))


@pytest.mark.parametrize("sessions", [
    [1, 999],            # stop after the very first day
    [100, 900],          # stop exactly at the end of a 100-day episode
    [99, 1, 900],        # stop on the last day of an episode, then one day that ends it
    [333, 333, 334],     # three sessions, boundaries inside episodes
])
def test_sessions_equal_one_run_bit_for_bit(sessions: list[int], tmp_path) -> None:
    settings = Settings(fee=200, seed=11)
    split = train_in_sessions(settings, sessions, tmp_path)
    once = train(new_state(settings), sum(sessions)).q
    assert q_sha256(split) == q_sha256(once)
    assert np.array_equal(split, reference_q(settings, sum(sessions)))


def test_resume_does_not_replay_earlier_days(monkeypatch) -> None:
    settings = Settings(fee=200, seed=1)
    state = train(new_state(settings), 500)
    calls = {"n": 0}
    original = core.InventoryEnv.step

    def counting_step(self, action):
        calls["n"] += 1
        return original(self, action)

    monkeypatch.setattr(core.InventoryEnv, "step", counting_step)
    resumed = train(state, 250)
    assert calls["n"] == 250
    assert resumed.days_trained == 750


def test_train_does_not_change_its_input() -> None:
    state = train(new_state(Settings(fee=0, seed=2)), 50)
    before = state.q.copy()
    train(state, 50)
    assert np.array_equal(state.q, before)


def test_same_input_same_table() -> None:
    a = train(new_state(Settings(fee=100, seed=5)), 1_000).q
    b = train(new_state(Settings(fee=100, seed=5)), 1_000).q
    assert q_sha256(a) == q_sha256(b)


def test_q_keeps_minus_inf_on_illegal_orders() -> None:
    state = train(new_state(Settings(fee=0, seed=0)), 300)
    mask = core.legal_mask(state.settings.params())
    assert state.q.shape == (11, 11)
    assert np.isneginf(state.q[~mask]).all()
    assert np.isfinite(state.q[mask]).all()
