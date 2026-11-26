"""The check registry: one registration per chain entry, plus the universal checks."""

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

from ..results import CheckResult, Status
from ..snapshots import CheckContext, StepSnapshot
from . import universal

CheckFn = Callable[[StepSnapshot, CheckContext], List[CheckResult]]
BoundsFn = Callable[[Dict, CheckContext], List[Tuple[str, float, float, float]]]


@dataclass(frozen=True)
class Registration:
    """An entry's check, its sampled-value bounds and the universal-check allowances."""

    name: str
    check: CheckFn
    bounds: BoundsFn
    untouched: Tuple[str, ...] = ()
    may_invalidate: Tuple[str, ...] = ()


CHECKS: Dict[str, Registration] = {}


def register(
    name: str,
    check: CheckFn,
    bounds: BoundsFn,
    untouched: Tuple[str, ...] = (),
    may_invalidate: Tuple[str, ...] = (),
) -> Registration:
    """
    Register `check` for chain entry `name`.

    `bounds(draw, ctx)` returns `(label, value, lo, hi)` for every sampled number; `untouched`
    names parts from `PARTS` plus "blendshapes"; `may_invalidate` names masks ("hand_valid",
    "face_valid", "body_ok") the entry may turn false.
    """
    registration = Registration(name, check, bounds, tuple(untouched), tuple(may_invalidate))
    CHECKS[name] = registration
    return registration


def run_step(snapshot: StepSnapshot, ctx: CheckContext) -> List[CheckResult]:
    """
    Every check for one step.

    A gated step or a fallback skip (`draw is None`) gets only `no_mutation`; otherwise the
    universal checks then the entry's own. A name with no registration is one FAIL.
    """
    registration = CHECKS.get(snapshot.name)
    if registration is None:
        return [
            CheckResult(f"{snapshot.name}.registered", Status.FAIL, reason="no check registered")
        ]
    results = universal.no_mutation(snapshot, ctx)
    if snapshot.gated or snapshot.draw is None:
        return results
    results += universal.draw_in_range(snapshot, registration.bounds(snapshot.draw, ctx))
    results += universal.missingness(snapshot, registration.may_invalidate)
    results += universal.coverage(snapshot, ctx)
    results += universal.untouched_parts(snapshot, registration.untouched)
    results += registration.check(snapshot, ctx)
    return results


__all__ = ["CHECKS", "Registration", "register", "run_step", "universal"]


from . import body, hands_face, scene, timing  # noqa: E402,F401
