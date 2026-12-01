"""Saving and loading a ``TrainingState`` as a JSON checkpoint.

Format (version 1)::

    {"format": "shoplearn-checkpoint", "version": 1,
     "sha256": "<hash of the payload>",
     "payload": {"settings": {...}, "days_trained": N,
                 "q": [[float | null, ...], ...],      # null where the order does not fit
                 "visits": [[int, ...], ...],
                 "env": {...}, "agent_rng": {...}}}

JSON is enough to be exact: Python writes every float with the shortest text that reads back to
the same 64-bit value, and the generator states are plain ints. ``-inf`` is not valid JSON, so it
is written as ``null`` and restored from the legality mask. The hash catches a damaged or edited
file; a truncated file fails to parse. Files are written to a temporary name and renamed, so an
interrupted save never leaves half a checkpoint under the real name.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from shoplearn import lab08_core as core
from shoplearn.training import Settings, TrainingState

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be read: missing, damaged, or of an unknown format version."""


def _digest(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _encode_float(x: float) -> float | str:
    return "inf" if math.isinf(x) else x


def _decode_float(x: Any) -> float:
    if x == "inf":
        return math.inf
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"not a number: {x!r}")
    return float(x)


def to_payload(state: TrainingState) -> dict[str, Any]:
    """The state as plain JSON values."""
    s = state.settings
    q = [[None if math.isinf(v) else float(v) for v in row] for row in state.q.tolist()]
    return {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": _encode_float(s.half_life), "epsilon": s.epsilon},
        "days_trained": state.days_trained,
        "q": q,
        "visits": state.visits.tolist(),
        "env": state.env_state,
        "agent_rng": state.agent_rng_state,
    }


def from_payload(payload: dict[str, Any]) -> TrainingState:
    """Rebuild and validate a state; raises ``ValueError`` (or ``KeyError``/``TypeError``)."""
    raw = payload["settings"]
    settings = Settings(fee=int(raw["fee"]), seed=int(raw["seed"]),
                        alpha=_decode_float(raw["alpha"]),
                        half_life=_decode_float(raw["half_life"]),
                        epsilon=_decode_float(raw["epsilon"]))
    settings.validate()
    params = settings.params()
    mask = core.legal_mask(params)

    q_rows = payload["q"]
    if len(q_rows) != mask.shape[0] or any(len(r) != mask.shape[1] for r in q_rows):
        raise ValueError(f"q must have shape {mask.shape}")
    q = np.full(mask.shape, -np.inf)
    for i, row in enumerate(q_rows):
        for j, value in enumerate(row):
            if mask[i, j]:
                if value is None:
                    raise ValueError(f"q[{i}][{j}] is missing for an order that fits")
                q[i, j] = _decode_float(value)
            elif value is not None:
                raise ValueError(f"q[{i}][{j}] has a value for an order that does not fit")
    if not np.isfinite(q[mask]).all():
        raise ValueError("q holds a non-finite value on an order that fits")

    visits = np.array(payload["visits"], dtype=np.int64)
    if visits.shape != mask.shape or (visits < 0).any() or visits[~mask].any():
        raise ValueError("visits do not match the shop")

    days = int(payload["days_trained"])
    if days < 0 or days != int(visits.sum()):
        raise ValueError("days_trained does not match the visit counts")

    env = core.InventoryEnv(params)
    env.set_state(payload["env"])  # validates the shop's part
    if env.get_state()["stock"] is None:
        raise ValueError("the saved shop was never started")
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = payload["agent_rng"]

    return TrainingState(settings=settings, days_trained=days, q=q, visits=visits,
                         env_state=env.get_state(),
                         agent_rng_state=agent_rng.bit_generator.state)


def save(state: TrainingState, path: str | os.PathLike[str]) -> None:
    """Write ``state`` to ``path`` atomically (temporary file, then rename)."""
    payload = to_payload(state)
    document = {"format": FORMAT, "version": VERSION, "sha256": _digest(payload),
                "payload": payload}
    target = Path(path)
    directory = target.parent if str(target.parent) else Path(".")
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(document, fh, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(path: str | os.PathLike[str]) -> TrainingState:
    """Read a checkpoint; any problem becomes a ``CheckpointError`` with a short reason."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except IsADirectoryError:
        raise CheckpointError(f"checkpoint is a directory, not a file: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from None
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(f"checkpoint {path} is damaged or truncated (not valid JSON)") from None
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    version = document.get("version")
    if version != VERSION:
        raise CheckpointError(
            f"checkpoint {path} has format version {version!r}; this program reads version {VERSION}")
    payload = document.get("payload")
    if not isinstance(payload, dict) or document.get("sha256") != _digest(payload):
        raise CheckpointError(f"checkpoint {path} is damaged (checksum does not match)")
    try:
        return from_payload(payload)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint {path} is damaged: {exc}") from None
