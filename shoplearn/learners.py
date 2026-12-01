"""The three functions brought from Lab 07: value iteration's backup and Q-learning's choice and update.

Signatures are fixed by the assignment; the drivers that call them live in ``lab08_core``.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """One-step lookahead ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Args:
        p_next: Transition table, shape ``(actions, states, states)``.
        reward: Expected one-day reward, shape ``(states, actions)``.
        mask: Legal orders, shape ``(states, actions)``. Not needed here: the driver ignores
            ``q`` on illegal orders.
        v: Current state values, shape ``(states,)``.
        gamma: Discount factor.

    Returns:
        ``q`` of shape ``(states, actions)``.
    """
    expected_next_value = np.einsum("ast,t->sa", p_next, v)
    return reward + gamma * expected_next_value


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the best legal one.

    Ties between equally good orders go to the smaller order (``argmax`` takes the first).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Move ``q[state, action]`` a step ``alpha`` toward ``reward + gamma * max_a' q[next_state, a']``.

    The maximum is over the orders that fit at ``next_state``. Changes ``q`` in place.
    """
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
