"""Command line: ``python -m shoplearn train | evaluate | compare``.

Every expected failure (bad argument, missing or damaged checkpoint, settings that do not match a
resumed checkpoint) ends with a one-line message on standard error and a non-zero exit code,
never a traceback, and never a written ``--out``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from typing import Any, NoReturn

from shoplearn import lab08_core as core
from shoplearn.checkpoint import CheckpointError, load, save
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, GAMMA,
                                Settings, evaluate, new_state, train)

EXIT_USAGE = 2      # wrong or missing argument (argparse uses 2 as well)
EXIT_FAILURE = 1    # checkpoint problem or settings mismatch


class UsageError(Exception):
    """An argument that is well-formed but not allowed in this combination."""


class _Parser(argparse.ArgumentParser):
    """argparse with a one-line error: no usage block, just what is wrong."""

    def error(self, message: str) -> NoReturn:
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


# ---- argument types: each rejects values outside the range the README allows -----------------

def _int_at_least(minimum: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}, got {value}")
        return value
    return parse


def _float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def _alpha(text: str) -> float:
    value = _float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _half_life(text: str) -> float:
    value = _float(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (inf allowed), got {text}")
    return value


def _epsilon(text: str) -> float:
    value = _float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="shoplearn",
                     description="Q-learning for the Lab 07 shop, with resumable checkpoints.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    t = sub.add_parser("train", help="learn for some days and save a checkpoint")
    t.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, integer >= 0")
    t.add_argument("--days", type=_int_at_least(1), required=True, help="days to train in this run")
    t.add_argument("--seed", type=_int_at_least(0), required=True, help="seed of the run")
    t.add_argument("--out", required=True, help="checkpoint file to write")
    t.add_argument("--resume", help="checkpoint to continue from")
    t.add_argument("--alpha", type=_alpha, help=f"first step size (default {DEFAULT_ALPHA})")
    t.add_argument("--half-life", type=_half_life, dest="half_life",
                   help=f"step-size half-life in visits, inf allowed (default {DEFAULT_HALF_LIFE:g})")
    t.add_argument("--epsilon", type=_epsilon, help=f"exploration (default {DEFAULT_EPSILON})")

    e = sub.add_parser("evaluate", help="score the policy saved in a checkpoint")
    e.add_argument("file", help="checkpoint file")

    c = sub.add_parser("compare", help="run the three routes of Lab 07")
    c.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, integer >= 0")
    c.add_argument("--days", type=_int_at_least(1), required=True, help="days for Q-learning")
    c.add_argument("--n-seeds", type=_int_at_least(2), required=True, dest="n_seeds",
                   help="number of seeds (0 .. K-1), at least 2")
    return parser


# ---- commands ----------------------------------------------------------------------------------

def _settings_for_resume(args: argparse.Namespace, saved: Settings) -> None:
    """Every setting given on the command line must equal the one in the checkpoint."""
    given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
             "half-life": args.half_life, "epsilon": args.epsilon}
    stored = {"fee": saved.fee, "seed": saved.seed, "alpha": saved.alpha,
              "half-life": saved.half_life, "epsilon": saved.epsilon}
    for name, value in given.items():
        if value is not None and value != stored[name]:
            raise UsageError(f"--{name} {value:g} does not match the checkpoint ({stored[name]:g})")


def cmd_train(args: argparse.Namespace) -> None:
    if args.resume is not None:
        state = load(args.resume)
        _settings_for_resume(args, state.settings)
    else:
        settings = Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon)
        settings.validate()
        state = new_state(settings)
    state = train(state, args.days)
    try:
        save(state, args.out)
    except OSError as exc:
        raise UsageError(f"cannot write {args.out}: {exc.strerror or exc}") from None
    print(f"trained {args.days} days (total {state.days_trained}), saved {args.out}",
          file=sys.stderr)


def cmd_evaluate(args: argparse.Namespace) -> None:
    print(json.dumps(evaluate(load(args.file))))


def cmd_compare(args: argparse.Namespace) -> None:
    params = core.ShopParams(order_fixed_cost=args.fee)
    result = core.compare_strategies(params, GAMMA, backup=bellman_backup,
                                     choose_action=epsilon_greedy, update=q_update,
                                     q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    routes: list[dict[str, Any]] = []
    for row in result.rows():
        row = dict(row)
        row.pop("seconds_per_run")  # wall-clock time: drop it so equal input gives equal output
        routes.append(row)
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": result.optimum, "routes": routes}))


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        COMMANDS[args.command](args)
    except CheckpointError as exc:
        print(f"shoplearn {args.command}: error: {exc}", file=sys.stderr)
        return EXIT_FAILURE
    except (UsageError, ValueError) as exc:
        print(f"shoplearn {args.command}: error: {exc}", file=sys.stderr)
        return EXIT_FAILURE
    except KeyboardInterrupt:
        print(f"shoplearn {args.command}: interrupted, nothing written", file=sys.stderr)
        return 130
    return 0
