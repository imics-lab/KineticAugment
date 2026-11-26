"""Validation of the week-4 augmentations: result types, manifest, replay snapshots,
per-entry checks and the validator."""

from .replay import ReplayResult, replay
from .results import CheckResult, Status, compare_draws, to_jsonable, worst
from .snapshots import PARTS, CheckContext, StepSnapshot, fingerprint, part_points
from .validate import validate_run, validate_sample

__all__ = [
    "CheckResult",
    "Status",
    "compare_draws",
    "to_jsonable",
    "worst",
    "PARTS",
    "CheckContext",
    "StepSnapshot",
    "fingerprint",
    "part_points",
    "ReplayResult",
    "replay",
    "validate_run",
    "validate_sample",
]
