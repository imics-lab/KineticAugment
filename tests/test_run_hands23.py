"""Tests for scripts/run_hands23.py's output helpers (no Detectron2 or weights needed)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
_SPEC = importlib.util.spec_from_file_location(
    "run_hands23", Path(__file__).resolve().parents[1] / "scripts" / "run_hands23.py"
)
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

W, H = 1920, 1080


def _hand(**kw):
    base = dict(
        hand_bbox=[10, 20, 30, 60],
        hand_side="right_hand",
        pred_score=0.98,
        contactState="object_contact",
        grasp="Pow-Circ",
        has_first=False,
        has_second=False,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_hand_record_maps_crop_boxes_to_frame():
    rec = mod.hand_record(_hand(), (100, 200, 400), W, H)
    assert rec["side"] == "right" and rec["contact"] == "object_contact"
    assert rec["box"] == [
        round(110 / W, 4),
        round(220 / H, 4),
        round(130 / W, 4),
        round(260 / H, 4),
    ]
    assert rec["obj_box"] is None and rec["second_box"] is None


def test_hand_record_keeps_held_and_second_objects():
    h = _hand(
        hand_side="left_hand",
        has_first=True,
        obj_bbox=[0, 0, W, H],
        obj_pred_score=0.61,
        obj_touch="container_,_held",
        has_second=True,
        second_obj_bbox=[0, 0, 96, 54],
        sec_obj_pred_score=0.3,
    )
    rec = mod.hand_record(h, None, W, H)
    assert rec["side"] == "left" and rec["touch"] == "container held"
    assert rec["obj_box"] == [0, 0, 1, 1] and rec["obj_score"] == 0.61
    assert rec["second_box"] == [0, 0, 0.05, 0.05]


def test_summarize_counts_processed_frames_only():
    held = {"obj_box": [0, 0, 1, 1], "contact": "object_contact"}
    free = {"obj_box": None, "contact": "no_contact"}
    clip = {"frames": [{"hands": [held, free]}, None, {"hands": []}, {"hands": [free]}]}
    assert mod.summarize(clip) == {
        "processed": 3,
        "frames_with_hand": 2,
        "frames_with_held_object": 1,
        "hand_contact_states": {"object_contact": 1, "no_contact": 2},
    }


def _pose(xy, vis=1.0):
    pose = np.tile(np.asarray(xy, dtype=float), (33, 1))
    return pose, np.full(33, vis)


def test_person_crop_pads_and_respects_minimum():
    pose, vis = _pose([0.5, 0.5])
    pose[0] = [0.45, 0.3]
    pose[1] = [0.55, 0.7]  # body box 192 x 432 px
    left, top, side = mod.person_crop(pose, vis, W, H)
    assert side == round(432 * 1.5)
    assert left == round(960 - side / 2) and top == round(540 - side / 2)

    tiny, vis = _pose([0.5, 0.5])
    assert mod.person_crop(tiny, vis, W, H)[2] == mod.CROP_MIN


def test_person_crop_clamps_to_frame_and_handles_missing_pose():
    pose, vis = _pose([0.99, 0.02])
    left, top, side = mod.person_crop(pose, vis, W, H)
    assert left + side == W and top == 0
    assert mod.person_crop(pose, np.zeros(33), W, H) is None
    assert mod.person_crop(np.full((33, 2), np.nan), np.ones(33), W, H) is None


def test_box_to_frame_offsets_crop_boxes():
    assert mod.box_to_frame((10, 20, 100, 50), (300, 200, 600), W, H) == pytest.approx(
        [310 / W, 220 / H, 410 / W, 270 / H]
    )
    assert mod.box_to_frame((0, 0, W, H), None, W, H) == [0, 0, 1, 1]
