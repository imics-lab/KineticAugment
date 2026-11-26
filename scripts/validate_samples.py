#!/usr/bin/env python3
"""
Validate the samples of a run directory written by `generate_samples.py`.

Writes <run>/validation/<sample_id>.json, summary.json and summary.md. PASS means each
augmentation did what it claims; it does not mean a sample is good for training. Exit code 1 if
any sample is FAIL, else 0.

Usage (from the repo root):
    .venv/bin/python scripts/validate_samples.py runs/demo [--samples ID ...]
"""

import argparse
import sys
from pathlib import Path

from kinetic_augment.body_model.skeleton import SMPLXSkeleton
from kinetic_augment.validation.validate import validate_run


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--samples", nargs="+", default=None, metavar="ID")
    args = parser.parse_args()

    summary = validate_run(args.run_dir, SMPLXSkeleton(args.model_dir), args.samples)
    counts = ", ".join(f"{n} {s}" for s, n in sorted(summary["by_status"].items())) or "none"
    print(f"{summary['samples']} sample(s): {counts}")
    print(f"reports in {args.run_dir / 'validation'}")
    for sid in summary["failed"]:
        print(f"FAIL {sid}")
    sys.exit(1 if summary["failed"] else 0)


if __name__ == "__main__":
    main()
