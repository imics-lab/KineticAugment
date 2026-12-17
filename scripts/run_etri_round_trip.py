#!/usr/bin/env python3
"""
Full-body round trip on the ETRI sample clips: fit each clip in full mode and in arms mode,
cache the full-mode result and write the per-group error report.

Per clip it writes `<cache>/<n>_full.npz` and, for all clips, `<report>/round_trip_report.md`
and `.json` (read-back error per body group in both modes, the arm-quality-bar check, observed
frame counts, contact windows and their comparison with `<labels>/<n>_contact_labels.json` when
that file exists). Run from the repo root.

Usage:
    python scripts/run_etri_round_trip.py
    python scripts/run_etri_round_trip.py --clips 1 10
"""

import argparse
import dataclasses
from pathlib import Path

import numpy as np

from kinetic_augment.augmentations import etri
from kinetic_augment.augmentations.contact import compare_windows, labels_filename, load_labels
from kinetic_augment.augmentations.outputs import build_outputs
from kinetic_augment.body_model.face_pipeline import load_face_models


def _groups(errors):
    return {name: dataclasses.asdict(g) for name, g in errors.items()}


def process_clip(clip_id, args, models):
    inputs = etri.load_etri_inputs(clip_id, args.landmarks, args.hands23)
    clip, result = etri.build_etri_clip(inputs, models, body="full")
    arms_clip, arms_result = etri.build_etri_clip(inputs, models, body="arms")
    full_out = build_outputs(clip, models.skeleton)
    arms_out = build_outputs(arms_clip, models.skeleton)
    frames = result.frames
    etri.save_cache(Path(args.cache) / ("%s_full.npz" % clip_id), clip, full_out, result)

    # Compare arm error on the rows and frames both modes place.
    rows = etri.ARM_BAR_ROWS
    both = etri.row_mask(full_out, inputs, rows, frames) & etri.row_mask(
        arms_out, inputs, rows, arms_result.frames
    )
    full_err = etri.arm_world_errors(full_out, inputs, frames, extra_mask=both)
    arms_err = etri.arm_world_errors(arms_out, inputs, arms_result.frames, extra_mask=both)
    joints = {"full": {}, "arms": {}}
    for joint, jrows in etri.ARM_JOINTS.items():
        sel = np.isin(rows, jrows)
        for mode, out, fr in (("full", full_out, frames), ("arms", arms_out, arms_result.frames)):
            joints[mode][joint] = etri.median(
                etri.arm_world_errors(out, inputs, fr, jrows, extra_mask=both[:, sel])
            )
    labels = load_labels(Path(args.labels) / labels_filename(clip_id))
    comparison = compare_windows(clip.contact.windows, labels, clip.fps)
    row = {
        "clip_id": clip_id,
        "frames": int(len(frames)),
        "full": _groups(etri.round_trip_errors(full_out, inputs, frames, "full")),
        "arms": _groups(etri.round_trip_errors(arms_out, inputs, arms_result.frames, "arms")),
        "arm_bar_delta_m": etri.median(full_err) - etri.median(arms_err),
        "arm_joint_world_median_m": joints,
        "observed_frames": etri.observed_frames(full_out),
        "observed_frames_arms": etri.observed_frames(arms_out),
        "contact_windows": len(clip.contact.windows),
        "contact": dataclasses.asdict(comparison),
        "camera_hand_rows": etri.camera_hand_row_effect(
            clip, inputs.hands, models.skeleton, frames
        ),
    }
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--clips", nargs="*", help="clip ids (default: every clip found)")
    parser.add_argument("--landmarks", default=etri.DEFAULT_LANDMARKS)
    parser.add_argument("--hands23", default=etri.DEFAULT_HANDS23)
    parser.add_argument("--cache", default=etri.DEFAULT_CACHE)
    parser.add_argument("--labels", default=etri.DEFAULT_LABELS)
    parser.add_argument("--report", default=etri.DEFAULT_REPORT)
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()

    clips = args.clips or etri.etri_clip_ids(args.landmarks)
    models = load_face_models(args.model_dir)
    rows = []
    for clip_id in clips:
        row = process_clip(str(clip_id), args, models)
        rows.append(row)
        print(
            "clip %s: %d frames, arm bar %+.1f mm (limit %.0f), %d contact windows"
            % (
                clip_id,
                row["frames"],
                row["arm_bar_delta_m"] * 1000,
                etri.ARM_BAR_M * 1000,
                row["contact_windows"],
            )
        )
    md, js = etri.write_report(rows, args.report)
    print("wrote %s and %s" % (md, js))


if __name__ == "__main__":
    main()
