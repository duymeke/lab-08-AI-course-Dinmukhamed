"""The three Lab 07 functions, tested with the supplied checks and against the supplied driver."""

import numpy as np

from shoplearn import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_supplied_bellman_check() -> None:
    core.check_bellman_backup(bellman_backup)


def test_supplied_q_learning_check() -> None:
    core.check_q_learning(epsilon_greedy, q_update)


def test_value_iteration_reaches_lecture_optimum() -> None:
    vi = core.run_value_iteration(core.ShopParams(), 0.95, bellman_backup)
    # Lab 07: order up to 4 when stock <= 3 is optimal in the fee-free shop.
    assert vi.policy.probs.argmax(axis=1).tolist() == [4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0]


def test_epsilon_greedy_breaks_ties_toward_smaller_order() -> None:
    params = core.ShopParams()
    mask = core.legal_mask(params)
    q = np.where(mask, 0.0, -np.inf)
    assert epsilon_greedy(q, 0, 0.0, mask, np.random.default_rng(0)) == 0
