"""
Validate a run directory: replay every sample, run the checks and write the reports.

`validate_sample` returns one sample's report (replay checks plus every step's checks, status =
worst of all). `validate_run` writes `validation/<sample_id>.json`, `validation/summary.json` and
`validation/summary.md`. Validation reads only the run directory (`profile.resolved`, the stored
source and sample), never the profile YAML. A PASS means each augmentation did what it claims;
it says nothing about whether a sample is good for training.
"""

import dataclasses
import json
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import checks as _checks  # noqa: F401  (registers the per-entry checks)
from .checks import run_step
from .manifest import SCHEMA_VERSION, ManifestRecord, read_manifest
from .replay import replay
from .results import CheckResult, Status, to_jsonable, worst

_ORDER = (Status.FAIL, Status.REVIEW, Status.NOT_EVALUATED, Status.PASS)


def _failed_report(record: ManifestRecord, exc: BaseException) -> Dict[str, Any]:
    reason = f"{type(exc).__name__}: {exc}"
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": record.sample_id,
        "status": Status.FAIL.value,
        "reason": reason,
        "replay": [],
        "steps": [],
        "traceback": traceback.format_exc(),
    }


def validate_sample(record: ManifestRecord, run_dir: Path, skeleton) -> Dict[str, Any]:
    """One sample's report: `replay` checks, per-entry `steps`, and `status` (the worst)."""
    result = replay(record, Path(run_dir), skeleton)
    steps: List[Dict[str, Any]] = []
    statuses = [c.status for c in result.checks]
    for snapshot in result.snapshots:
        ctx = dataclasses.replace(result.context, ranges=result.ranges[snapshot.name])
        step_checks: List[CheckResult] = run_step(snapshot, ctx)
        status = worst(c.status for c in step_checks)
        statuses.append(status)
        steps.append(
            {
                "name": snapshot.name,
                "gated": bool(snapshot.gated),
                "fallback": snapshot.fallback,
                "status": status.value,
                "checks": [c.to_dict() for c in step_checks],
            }
        )
    return to_jsonable(
        {
            "schema_version": SCHEMA_VERSION,
            "sample_id": record.sample_id,
            "status": worst(statuses).value,
            "replay": [c.to_dict() for c in result.checks],
            "steps": steps,
        }
    )


def _summarise(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_status: Counter = Counter()
    by_entry: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, str] = {}
    by_check: Dict[str, Counter] = {}
    for report in reports:
        by_status[report["status"]] += 1
        if report.get("reason"):
            errors[report["sample_id"]] = str(report["reason"]).splitlines()[0]
        for check in report["replay"]:
            by_check.setdefault(check["name"], Counter())[check["status"]] += 1
        for step in report["steps"]:
            entry = by_entry.setdefault(step["name"], {"status": Counter(), "applied": 0})
            entry["status"][step["status"]] += 1
            entry["applied"] += 0 if step["gated"] else 1
            for check in step["checks"]:
                by_check.setdefault(check["name"], Counter())[check["status"]] += 1
    return {
        "schema_version": SCHEMA_VERSION,
        "samples": len(reports),
        "by_status": dict(by_status),
        "by_entry": {
            k: {"status": dict(v["status"]), "applied": v["applied"]} for k, v in by_entry.items()
        },
        "by_check": {k: dict(v) for k, v in by_check.items()},
        "errors": errors,
        "failed": [r["sample_id"] for r in reports if r["status"] == Status.FAIL.value],
    }


def _cell(counts: Dict[str, int]) -> str:
    return ", ".join(f"{counts[s.value]} {s.value}" for s in _ORDER if counts.get(s.value))


def _markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# Validation summary",
        "",
        "PASS means each augmentation did what it claims (its draw was in range and its edit "
        "matches the recorded draw). It does not mean a sample is good for training: these "
        "checks do not judge realism, label preservation or classifier accuracy.",
        "",
        f"Samples: {summary['samples']} ({_cell(summary['by_status']) or 'none'})",
        "",
    ]
    if summary["failed"]:
        lines += ["Failed samples: " + ", ".join(summary["failed"]), ""]
    if summary["errors"]:
        lines += ["Samples that could not be validated:", ""]
        lines += [f"- {sid}: {reason}" for sid, reason in summary["errors"].items()]
        lines += [""]
    lines += ["| Entry | Samples | Applied (not gated) |", "|---|---|---|"]
    lines += [
        f"| {n} | {_cell(c['status'])} | {c['applied']} |" for n, c in summary["by_entry"].items()
    ]
    lines += ["", "| Check | Samples |", "|---|---|"]
    lines += [f"| {n} | {_cell(c)} |" for n, c in summary["by_check"].items()]
    return "\n".join(lines) + "\n"


def _dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(to_jsonable(obj), indent=2, allow_nan=False), encoding="utf-8")


def validate_run(
    run_dir: Path, skeleton, sample_ids: Optional[Sequence[str]] = None
) -> Dict[str, Any]:
    """
    Validate every sample of `run_dir` (or just `sample_ids`) and write the reports.

    A sample whose replay raises is a FAIL with the exception text as `reason`; the run goes on.
    Returns the summary (also written to `validation/summary.json`).
    """
    run_dir = Path(run_dir)
    records = read_manifest(run_dir)
    if sample_ids is not None:
        missing = [s for s in sample_ids if s not in records]
        if missing:
            raise KeyError(f"not in the manifest: {', '.join(missing)}")
        records = {s: records[s] for s in sample_ids}
    out_dir = run_dir / "validation"
    out_dir.mkdir(exist_ok=True)
    if sample_ids is None:  # a full run: reports of samples no longer in the manifest are stale
        for old in out_dir.glob("*.json"):
            if old.name != "summary.json" and old.stem not in records:
                old.unlink()
    reports = []
    for sid, record in records.items():
        try:
            report = validate_sample(record, run_dir, skeleton)
        except Exception as exc:  # one broken sample must not stop the run
            report = _failed_report(record, exc)
        _dump(out_dir / f"{sid}.json", report)
        reports.append(report)
    summary = _summarise(reports)
    _dump(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(_markdown(summary), encoding="utf-8")
    return summary
