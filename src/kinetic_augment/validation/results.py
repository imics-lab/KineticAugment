"""Check results, statuses and the JSON / draw-comparison helpers the validation package shares."""

import dataclasses
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


class Status(str, Enum):
    """A check's verdict. `value` is what the JSON carries."""

    PASS = "PASS"
    NOT_EVALUATED = "NOT EVALUATED"
    REVIEW = "REVIEW"
    FAIL = "FAIL"


_SEVERITY = {Status.PASS: 0, Status.NOT_EVALUATED: 1, Status.REVIEW: 2, Status.FAIL: 3}


def worst(statuses: Iterable[Status]) -> Status:
    """The most severe status (FAIL > REVIEW > NOT EVALUATED > PASS); PASS for none."""
    result = Status.PASS
    for status in statuses:
        if _SEVERITY[status] > _SEVERITY[result]:
            result = status
    return result


def to_jsonable(obj: Any) -> Any:
    """
    `obj` as plain JSON-safe Python: NumPy to Python, tuples to lists, dict keys to str,
    non-finite floats to None, Enums to their value.
    """
    if isinstance(obj, Enum):
        return to_jsonable(obj.value)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, (bool, str)) or obj is None:
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


@dataclass
class CheckResult:
    """One check's outcome. `frames` are the worst frame indices."""

    name: str
    status: Status
    value: Optional[float] = None
    units: Optional[str] = None
    tolerance: Optional[float] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    reason: Optional[str] = None
    frames: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.value is not None and not math.isfinite(float(self.value)):
            self.value = None
        assert (
            self.value is not None
            or self.status in (Status.PASS, Status.FAIL)
            or self.reason is not None
        ), f"check {self.name!r}: a missing value with status {self.status.value} needs a reason"

    def to_dict(self) -> Dict[str, Any]:
        """The result as a JSON-safe dict (status as its string value, non-finite as None)."""
        return {f.name: to_jsonable(getattr(self, f.name)) for f in dataclasses.fields(self)}


def compare_draws(recorded: Any, fresh: Any, path: str = "") -> List[str]:
    """
    Mismatches between two draws after JSON normalisation; empty when they agree.

    Strings, bools, ints and None compare exactly, floats with rtol 1e-9 / atol 1e-12, lists
    by length then items, dicts by key set then values.
    """
    a, b = to_jsonable(recorded), to_jsonable(fresh)
    where = path or "<root>"
    if isinstance(a, dict) and isinstance(b, dict):
        out: List[str] = []
        if set(a) != set(b):
            return [f"{where}: keys {sorted(a)} != {sorted(b)}"]
        for key in a:
            out += compare_draws(a[key], b[key], f"{path}.{key}" if path else key)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{where}: length {len(a)} != {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += compare_draws(x, y, f"{path}[{i}]")
        return out
    both_numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
    if both_numbers and (isinstance(a, float) or isinstance(b, float)):
        return [] if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) else [f"{where}: {a} != {b}"]
    if type(a) is type(b) and a == b:
        return []
    return [f"{where}: {a} != {b}"]
