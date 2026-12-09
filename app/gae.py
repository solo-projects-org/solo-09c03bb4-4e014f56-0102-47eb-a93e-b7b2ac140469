"""GAE (Generalized Advantage Estimation) core.

Fixed hyper-parameters (task spec):
    gamma = 0.9   (discount)
    lam   = 0.8   (GAE lambda)

Index convention
----------------
An episode has global step indices ``t = 0 .. T-1``.  The fragment that owns a
step reports, for that step:

* ``reward[t]`` = r_t — reward produced by the transition starting at the
  observation of step ``t``;
* ``value[t]``  = v_t — critic value estimate ``V(s_t)`` of that observation.

The value of the observation *after* the last transition, ``v_T`` (the
bootstrap), is determined by how the episode ended:

* natural environment termination (``end.kind == "natural"``):
  ``v_T = 0.0`` — the terminal state has no future return;
* simulation time-limit truncation (``end.kind == "truncated"``):
  ``v_T = end.tail_value`` — the value estimate reported by the last fragment
  for the final (non-terminal) observation.

Equations (binary64 / Python ``float`` throughout, matching the CPU PyTorch
float64 reference in ``scripts/verify_gae_torch.py``):

    delta_t = r_t + gamma * v_{t+1} - v_t,   with v_T as above
    A_T     = 0
    A_t     = delta_t + (gamma * lam) * A_{t+1}

The recurrence is backward and suffix-local: the advantages of steps
``[a, b)`` only depend on the contiguous raw steps ``[a, T)`` plus the
bootstrap.  The service therefore assembles the suffix window
``[fragment.start, T)`` from whatever fragments have arrived and computes GAE
on that window, then slices the fragment's own steps out.  If any step in
``[a, T)`` is missing (or the episode end / bootstrap is unknown), the
fragment is reported as ``pending`` and no advantage numbers are produced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

GAMMA: float = 0.9
LAMBDA: float = 0.8
GAE_DECAY: float = GAMMA * LAMBDA  # 0.72, computed once in float64


@dataclass(frozen=True)
class StepGAE:
    """GAE result for one global step."""

    index: int
    reward: float
    value: float
    td_error: float
    advantage: float
    return_estimate: float  # A_t + V(s_t), the GAE-implied return


def _finite_float(x: float, name: str) -> float:
    fx = float(x)
    if not math.isfinite(fx):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    return fx


def compute_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    bootstrap_value: float,
    gamma: float = GAMMA,
    lam: float = LAMBDA,
) -> list[StepGAE]:
    """Run the backward GAE recurrence over one contiguous suffix window.

    ``rewards``/``values`` are indexed by *window-local* position; the caller
    is responsible for mapping ``StepGAE.index`` back to global step indices
    (the service passes global indices via ``offset`` where needed).

    All arithmetic is IEEE-754 binary64.  ``gamma``/``lam`` default to the
    spec-fixed 0.9 / 0.8.
    """
    if len(rewards) != len(values):
        raise ValueError(
            f"rewards/values length mismatch: {len(rewards)} vs {len(values)}"
        )
    t_len = len(rewards)
    if t_len == 0:
        return []

    r = [_finite_float(x, "reward") for x in rewards]
    v = [_finite_float(x, "value") for x in values]
    boot = _finite_float(bootstrap_value, "bootstrap_value")
    decay = float(gamma) * float(lam)

    deltas = [0.0] * t_len
    advantages = [0.0] * t_len

    # Backward recurrence.  ``next_value`` starts as v_T (bootstrap) and then
    # walks through v_{T-1}, v_{T-2}, ...
    next_value = boot
    adv_next = 0.0  # A_T = 0
    for t in range(t_len - 1, -1, -1):
        delta = r[t] + float(gamma) * next_value - v[t]
        adv = delta + decay * adv_next
        deltas[t] = delta
        advantages[t] = adv
        next_value = v[t]
        adv_next = adv

    return [
        StepGAE(
            index=t,
            reward=r[t],
            value=v[t],
            td_error=deltas[t],
            advantage=advantages[t],
            return_estimate=advantages[t] + v[t],
        )
        for t in range(t_len)
    ]
