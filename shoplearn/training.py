"""Q-learning that can stop after any day and continue later exactly where it was.

The loop is the loop of ``lab08_core.run_q_learning``, cut into sessions. Everything the next day
depends on is kept in ``TrainingState``:

* the table ``q`` and the visit counts (they set the step size of the next update),
* the shop: stock on the shelf, day of the current 100-day episode, demand generator state,
* the agent's own exploration generator state,
* the settings (fee, seed, alpha, half-life, epsilon) and the number of days trained so far.

Restoring all of these and running B more days gives the same table, bit for bit, as running the
A + B days in one go, without replaying the first A.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from shoplearn import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass
class Settings:
    """What a run was started with. A resumed run must use the same settings."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def validate(self) -> None:
        """Raise ``ValueError`` naming the first setting outside its allowed range."""
        if self.fee < 0:
            raise ValueError(f"fee must be an integer >= 0, got {self.fee}")
        if self.seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {self.seed}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")
        if not self.half_life > 0.0:  # also rejects nan; inf is allowed
            raise ValueError(f"half-life must be > 0 (or inf), got {self.half_life}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon}")

    def params(self) -> core.ShopParams:
        """The shop these settings describe."""
        return core.ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainingState:
    """Everything needed to continue training, or to answer ``evaluate``."""

    settings: Settings
    days_trained: int
    q: np.ndarray            # (11, 11) float, -inf on orders that do not fit
    visits: np.ndarray       # (11, 11) int, updates made to each (stock, order) pair
    env_state: dict[str, Any]    # InventoryEnv.get_state()
    agent_rng_state: dict[str, Any]  # bit_generator.state of the exploration generator


def new_state(settings: Settings) -> TrainingState:
    """Day 0 of a run, set up exactly as ``run_q_learning`` sets it up."""
    params = settings.params()
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = core.InventoryEnv(params)
    env.reset(seed=env_seed)
    mask = core.legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    return TrainingState(settings=settings, days_trained=0, q=q,
                         visits=np.zeros(mask.shape, dtype=np.int64),
                         env_state=env.get_state(),
                         agent_rng_state=agent_rng.bit_generator.state)


def train(state: TrainingState, days: int) -> TrainingState:
    """Run ``days`` more days of Q-learning from ``state`` and return the new state.

    ``state`` itself is not changed, so a failure half-way leaves the caller's copy intact.
    """
    if days < 1:
        raise ValueError("days must be at least 1")
    s = state.settings
    params = s.params()
    mask = core.legal_mask(params)
    env = core.InventoryEnv(params)
    env.set_state(state.env_state)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = state.agent_rng_state
    q = state.q.copy()
    visits = state.visits.copy()

    stock = env.get_state()["stock"]
    for _ in range(days):
        action = int(epsilon_greedy(q, stock, s.epsilon, mask, agent_rng))
        next_stock, reward, terminated, truncated, _ = env.step(action)
        # Same expression as run_q_learning, so the step sizes agree to the last bit.
        step = s.alpha / (1.0 + float(visits[stock, action]) / s.half_life)
        visits[stock, action] += 1
        q_update(q, stock, action, reward, next_stock, step, GAMMA, mask)
        stock = next_stock
        if terminated or truncated:
            stock, _ = env.reset()  # seed=None keeps the demand stream going

    return TrainingState(settings=s, days_trained=state.days_trained + days, q=q, visits=visits,
                         env_state=env.get_state(),
                         agent_rng_state=agent_rng.bit_generator.state)


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table that ``evaluate`` reports."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(state: TrainingState) -> dict[str, Any]:
    """Score the greedy policy of the table against value iteration's optimum."""
    s = state.settings
    params = s.params()
    mask = core.legal_mask(params)
    policy = core.greedy_policy(state.q, mask, "Q-learning")
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": state.days_trained,
        "fee": s.fee,
        "seed": s.seed,
        "alpha": s.alpha,
        "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
        "epsilon": s.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(state.q),
    }
