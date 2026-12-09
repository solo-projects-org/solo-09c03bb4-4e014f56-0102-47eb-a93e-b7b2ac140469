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
    R_t     = A_t + v_t                        (GAE return estimate)

The recurrence is backward and suffix-local: the advantages of steps
``[a, b)`` only depend on the contiguous raw steps ``[a, T)`` plus the
bootstrap.  The service therefore assembles the suffix window
``[fragment.start, T)`` from whatever fragments have arrived and computes GAE
on that window, then slices the fragment's own steps out.  If any step in
``[a, T)`` is missing (or the episode end / bootstrap is unknown), the
fragment is reported as ``pending`` and no advantage numbers are produced.

Extreme-magnitude safety
------------------------
Simulators may report *finite* values near the binary64 ceiling (e.g.
``1e308``).  Evaluating the delta left-to-right as
``(r_t + gamma * v_{t+1}) - v_t`` can overflow the **intermediate** sum
``r_t + gamma*v_{t+1}`` to ``inf`` even when the final delta is a perfectly
representable number — for the canonical two-step natural episode
``(r, V) = (1e308, 1e308), (0, 1e308)`` the first delta is mathematically
``9e307``, but ``1e308 + 0.9e308 = 1.9e308`` overflows ``float64`` and the
naive order yields ``inf`` (which the HTTP layer then renders as ``null``).

The recurrence below groups the same real expression as
``(r_t - v_t) + gamma * v_{t+1}``: the reward/value cancellation for the same
step happens first (and is exact or near-exact for close same-sign floats,
per Sterbenz's lemma), while ``gamma * v_{t+1}`` can never overflow because
``|v_{t+1}| <= MAX_FLOAT`` and ``gamma = 0.9``.  Every *final* result
(``td_error`` / ``advantage`` / ``return_estimate``) is checked for
finiteness against the interface's binary64 finite range.  If the float kernel
still produces a non-finite field (a ceiling-edge pattern where an
intermediate rounds to ``inf``), an exact ``fractions.Fraction`` replay over
the binary64 operands decides the true final range: a spurious intermediate
overflow is recovered as a finite float, while a final quantity that really
exceeds the range becomes an out-of-range violation so the store can reject
the whole submission and name the offending global step(s).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

GAMMA: float = 0.9
LAMBDA: float = 0.8
GAE_DECAY: float = GAMMA * LAMBDA  # 0.72, computed once in float64

#: Largest finite IEEE-754 binary64 value — the numeric range of the API's
#: ``float`` fields / strict JSON response.  Inputs are already validated
#: finite by Pydantic; computed outputs must stay inside this range.
INTERFACE_FLOAT_MAX: float = sys.float_info.max


@dataclass(frozen=True)
class StepGAE:
    """GAE result for one global step (indices are window-local here)."""

    index: int
    reward: float
    value: float
    td_error: float
    advantage: float
    return_estimate: float  # A_t + V(s_t), the GAE-implied return


@dataclass(frozen=True)
class OutOfRangeViolation:
    """One computed field that cannot be represented as a finite API float."""

    index: int  # window-local step index; the store maps it to a global step
    field: str  # "td_error" | "advantage" | "return_estimate"
    value: float  # the raw computed value (inf / -inf / nan)


class GAEOutOfRangeError(ValueError):
    """Raised by :func:`compute_gae` when a final result leaves the finite
    binary64 interface range."""

    def __init__(self, violations: Sequence[OutOfRangeViolation]) -> None:
        self.violations: list[OutOfRangeViolation] = list(violations)
        details = "; ".join(
            f"window step {v.index} {v.field}={v.value!r}" for v in self.violations
        )
        super().__init__(
            "GAE result exceeds the interface finite float range "
            f"[{ -INTERFACE_FLOAT_MAX!r}, {INTERFACE_FLOAT_MAX!r}]: {details}"
        )


def _finite_float(x: float, name: str) -> float:
    fx = float(x)
    if not math.isfinite(fx):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    return fx


def _check_output(index: int, field: str, value: float) -> OutOfRangeViolation | None:
    """Return a violation when a final GAE field is not a finite binary64."""
    if not math.isfinite(value) or abs(value) > INTERFACE_FLOAT_MAX:
        return OutOfRangeViolation(index=index, field=field, value=value)
    return None


def _float_evaluate(
    r: Sequence[float],
    v: Sequence[float],
    boot: float,
    g: float,
    decay: float,
) -> tuple[list[StepGAE], list[OutOfRangeViolation]]:
    """Binary64 backward recurrence with the overflow-safe grouping."""
    t_len = len(r)
    deltas = [0.0] * t_len
    advantages = [0.0] * t_len
    returns = [0.0] * t_len
    violations: list[OutOfRangeViolation] = []

    # Backward recurrence.  ``next_value`` starts as v_T (bootstrap) and then
    # walks through v_{T-1}, v_{T-2}, ...  It only ever holds raw reported
    # values (or the bootstrap), so gamma*next_value stays in range.
    next_value = boot
    adv_next = 0.0  # A_T = 0
    for t in range(t_len - 1, -1, -1):
        # Overflow-safe grouping: cancel r_t with V(s_t) before adding the
        # discounted next value (see module docstring).
        delta = (r[t] - v[t]) + g * next_value
        adv = delta + decay * adv_next
        ret = adv + v[t]
        deltas[t] = delta
        advantages[t] = adv
        returns[t] = ret
        next_value = v[t]
        adv_next = adv

    results: list[StepGAE] = []
    for t in range(t_len):
        for field, value in (
            ("td_error", deltas[t]),
            ("advantage", advantages[t]),
            ("return_estimate", returns[t]),
        ):
            violation = _check_output(t, field, value)
            if violation is not None:
                violations.append(violation)
        results.append(
            StepGAE(
                index=t,
                reward=r[t],
                value=v[t],
                td_error=deltas[t],
                advantage=advantages[t],
                return_estimate=returns[t],
            )
        )
    return results, violations


def _exact_recover(
    r: Sequence[float],
    v: Sequence[float],
    boot: float,
    gamma: float,
    lam: float,
) -> tuple[list[StepGAE], list[OutOfRangeViolation]]:
    """Exact rational replay used when the float kernel saw non-finite finals.

    Every reported value and constant is an IEEE-754 binary64 number, hence a
    dyadic rational; ``Fraction`` arithmetic is exact.  This separates a
    *genuine* final result outside the finite binary64 range from a spurious
    overflow caused by intermediate rounding/grouping at the ceiling
    (e.g. ``r_t - v_t`` overflowing before a bounded discount term cancels
    part of it).  Final in-range values are converted back to the nearest
    binary64 float; genuinely out-of-range fields become violations.
    """
    g_float = float(gamma)
    decay_float = g_float * float(lam)  # same rounded constant the float kernel uses
    g = Fraction(g_float)
    decay = Fraction(decay_float)
    rf = [Fraction(x) for x in r]
    vf = [Fraction(x) for x in v]
    bf = Fraction(boot)
    t_len = len(r)
    max_f = Fraction(INTERFACE_FLOAT_MAX)

    deltas: list[Fraction | None] = [None] * t_len
    advs: list[Fraction | None] = [None] * t_len
    rets: list[Fraction | None] = [None] * t_len

    next_value = bf
    adv_next = Fraction(0)
    for t in range(t_len - 1, -1, -1):
        delta = (rf[t] - vf[t]) + g * next_value
        adv = delta + decay * adv_next
        deltas[t] = delta
        advs[t] = adv
        rets[t] = adv + vf[t]
        next_value = vf[t]
        adv_next = adv

    results: list[StepGAE] = []
    violations: list[OutOfRangeViolation] = []
    for t in range(t_len):
        row: dict[str, float] = {}
        for field, exact in (
            ("td_error", deltas[t]),
            ("advantage", advs[t]),
            ("return_estimate", rets[t]),
        ):
            assert exact is not None
            if abs(exact) > max_f:
                fv = math.copysign(math.inf, 1.0 if exact > 0 else -1.0)
                violations.append(OutOfRangeViolation(index=t, field=field, value=fv))
                row[field] = fv
            else:
                row[field] = float(exact)
        results.append(
            StepGAE(
                index=t,
                reward=r[t],
                value=v[t],
                td_error=row["td_error"],
                advantage=row["advantage"],
                return_estimate=row["return_estimate"],
            )
        )
    return results, violations


def evaluate_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    bootstrap_value: float,
    gamma: float = GAMMA,
    lam: float = LAMBDA,
) -> tuple[list[StepGAE], list[OutOfRangeViolation]]:
    """Run the backward GAE recurrence over one contiguous suffix window.

    Returns ``(results, violations)``.  The primary path is the binary64
    recurrence with an overflow-safe grouping (bit-identical behaviour for
    normal-scale data).  If it produces non-finite final fields, an exact
    rational replay recovers the true final values: spurious intermediate
    overflows yield finite recovered floats and no violations, while final
    quantities that really exceed the binary64 finite range are returned as
    :class:`OutOfRangeViolation` (with ``inf``/``-inf`` placeholder values).
    Callers that serve an API reject the submission when violations is
    non-empty; :func:`compute_gae` turns that into :class:`GAEOutOfRangeError`.

    ``rewards``/``values`` are indexed by *window-local* position; the caller
    maps ``StepGAE.index`` back to global step indices (the service passes
    global indices via the window start offset).
    """
    if len(rewards) != len(values):
        raise ValueError(
            f"rewards/values length mismatch: {len(rewards)} vs {len(values)}"
        )
    t_len = len(rewards)
    if t_len == 0:
        return [], []

    r = [_finite_float(x, "reward") for x in rewards]
    v = [_finite_float(x, "value") for x in values]
    boot = _finite_float(bootstrap_value, "bootstrap_value")
    g = float(gamma)
    decay = g * float(lam)

    results, violations = _float_evaluate(r, v, boot, g, decay)
    if violations:
        recovered, true_violations = _exact_recover(r, v, boot, gamma, lam)
        if not true_violations:
            return recovered, []
        return recovered, true_violations
    return results, []


def compute_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    bootstrap_value: float,
    gamma: float = GAMMA,
    lam: float = LAMBDA,
) -> list[StepGAE]:
    """Run the backward GAE recurrence and return the per-step results.

    The fast path is IEEE-754 binary64 with the overflow-safe grouping
    described in the module docstring; ceiling-edge cases are replayed exactly
    with :class:`fractions.Fraction` (see :func:`evaluate_gae`).  Raises
    :class:`GAEOutOfRangeError` if any authoritative final result (TD error /
    advantage / return estimate) is outside the finite binary64 interface
    range.
    """
    results, violations = evaluate_gae(
        rewards, values, bootstrap_value, gamma=gamma, lam=lam
    )
    if violations:
        raise GAEOutOfRangeError(violations)
    return results
