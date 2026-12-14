"""Tests for scripts/export_adl_viewer.py on synthetic arrays (no model files needed)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "core4d"))

pytest.importorskip("cv2")
import export_adl_viewer as ex  # noqa: E402


def test_crop_norm_uses_each_frames_box():
    boxes = np.array([[100, 50, 1072, 1022], [200, 0, 1172, 972]], float)
    pts = np.array([[[100.0, 50.0], [586.0, 536.0]], [[200.0, 0.0], [1172.0, 972.0]]])
    out = ex.crop_norm(pts, boxes, 972)
    np.testing.assert_allclose(out[0], [[0, 0], [0.5, 0.5]])
    np.testing.assert_allclose(out[1], [[0, 0], [1, 1]])


def test_crop_norm_handles_extra_dims():
    boxes = np.array([[10, 20, 110, 120]] * 3, float)
    pts = np.full((3, 2, 4, 2), [60.0, 70.0])
    out = ex.crop_norm(pts, boxes, 100)
    assert out.shape == (3, 2, 4, 2)
    np.testing.assert_allclose(out, 0.5)


def test_crop_norm_box_maps_corners():
    boxes = np.array([[100, 50, 1072, 1022]], float)
    out = ex.crop_norm_box(np.array([[100, 50, 586, 536]], float), boxes, 972)
    np.testing.assert_allclose(out, [[0, 0, 0.5, 0.5]])


def test_root_relative_subtracts_own_mid_hip():
    j = np.zeros((2, 5, 3))
    j[:, 1] = [1, 0, 0]
    j[:, 2] = [3, 0, 0]
    j[:, 3] = [2, 5, 0]
    out = ex.root_relative(j)
    np.testing.assert_allclose(out[:, 1], [[-1, 0, 0]] * 2)
    np.testing.assert_allclose(out[:, 3], [[0, 5, 0]] * 2)
    shifted = ex.root_relative(j + [7, 7, 7])
    np.testing.assert_allclose(shifted, out)


def test_root_relative_with_given_root():
    j = np.ones((1, 4, 3))
    out = ex.root_relative(j, root=np.array([[1.0, 0.0, 0.0]]))
    np.testing.assert_allclose(out[0, 0], [0, 1, 1])


def test_to_list_mm_rounds_and_nan_is_null():
    a = np.array([[0.0014, np.nan, -0.0016], [np.inf, 1.0, 0.0]])
    out = ex.to_list(a, mm=True)
    assert out == [[1, None, -2], [None, 1000, 0]]
    assert all(isinstance(x, int) for x in out[1][1:])


def test_to_list_decimals_and_bool():
    assert ex.to_list(np.array([0.123456, np.nan]), 4) == [0.1235, None]
    assert ex.to_list(np.array([True, False])) == [True, False]
    json.dumps(ex.to_list(np.array([[np.nan, 1.0]]), 4))  # valid JSON, no NaN token


def test_rows_or_null_nulls_incomplete_rows():
    a = np.array([[0.1, 0.2, 0.3, 0.4], [np.nan, 0.2, 0.3, 0.4]])
    assert ex.rows_or_null(a) == [[0.1, 0.2, 0.3, 0.4], None]


def test_json_size_and_dump(tmp_path):
    obj = {"a": [1, 2, 3]}
    assert ex.json_size_bytes(obj) == len('{"a":[1,2,3]}')
    size = ex.dump_json(tmp_path / "sub" / "x.json", obj)
    assert size == ex.json_size_bytes(obj)
    assert json.loads((tmp_path / "sub" / "x.json").read_text()) == obj


def test_index_entry_keys():
    v = {
        "id": "a",
        "dataset": "core4d",
        "title": "t",
        "action": "x",
        "object": "Box001",
        "T": 5,
        "excluded": True,
        "extra": 1,
    }
    assert ex.index_entry(v) == {
        "id": "a",
        "dataset": "core4d",
        "title": "t",
        "action": "x",
        "object": "Box001",
        "T": 5,
        "excluded": True,
    }


def test_build_index_follows_order(tmp_path):
    for vid, T in (("b", 2), ("a", 3)):
        ex.dump_json(
            tmp_path / "views" / f"{vid}.json",
            {"id": vid, "dataset": "core4d", "title": vid, "action": "", "object": "o", "T": T,
             "excluded": False},
        )  # fmt: skip
    rows = ex.build_index(tmp_path, ["a", "b", "missing"])
    assert [r["id"] for r in rows] == ["a", "b"]
    assert json.loads((tmp_path / "index.json").read_text()) == rows


def test_view_title():
    v = {"sequence": "20231108/108", "camera": 3, "person": 1}
    assert ex.view_title(v, "Box001") == "20231108 seq 108, camera 3, person 1, Box001"


def test_box_mesh_layout_and_mesh_json_mm():
    corners, faces = ex.box_mesh([0.2, 0.4, 0.6])
    assert corners.shape == (8, 3) and faces.shape == (12, 3)
    m = ex.mesh_json(corners, faces)
    assert set(m) == {"vertices", "faces"}
    assert max(abs(c) for v in m["vertices"] for c in v) == 300.0
    assert len(m["faces"]) == 12 and all(len(f) == 3 for f in m["faces"])
    json.dumps(m)


def test_mesh_json_centres_on_model_centre():
    v = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0]])
    m = ex.mesh_json(v, [[0, 1, 2]], centre_model=[1.0, 1.0, 1.0])
    assert m["vertices"][0] == [0.0, 0.0, 0.0]
    assert m["vertices"][1] == [1000.0, 0.0, 0.0]


def test_mesh_json_decimates_to_limit():
    pytest.importorskip("fast_simplification")
    u, v = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 40))
    pts = np.stack([u.ravel(), v.ravel(), 0.1 * np.sin(6 * u.ravel())], axis=1)
    idx = np.arange(1600).reshape(40, 40)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    faces = np.concatenate(
        [
            np.stack([a.ravel(), b.ravel(), c.ravel()], 1),
            np.stack([b.ravel(), d.ravel(), c.ravel()], 1),
        ]
    )
    assert len(faces) == 3042
    m = ex.mesh_json(pts, faces, max_faces=500)
    assert len(m["faces"]) <= 500


def test_pose_check_picks_the_right_convention():
    K = np.array([[900.0, 0, 960], [0, 900.0, 540], [0, 0, 1]])
    corners, _ = ex.box_mesh([0.8, 0.2, 0.2])
    ang = np.radians(50)
    R = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    centre = np.array([[0.8, -0.1, 2.0]])
    cm = np.zeros(3)
    truth = ex.project_box_norm(corners @ R.T + centre[0], K)
    errs = ex.check_mesh_pose(corners, cm, R[None], centre, np.array([0]), truth[None], K)
    assert errs["R(v-c_model)+t"] < 1e-9
    assert errs["R^T(v-c_model)+t"] > 0.005


def test_project_box_norm_is_frame_normalised():
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    box = ex.project_box_norm(np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]), K)
    np.testing.assert_allclose(box, [0.5, 0.5, 0.5, 0.5])


def test_hand_joint_ids_match_smplx_layout():
    assert ex.HAND_JOINTS["left_hand"][0] == 25 and ex.HAND_JOINTS["right_hand"][-1] == 54
    assert len(ex.MP_HAND_EDGES) == 21 and len(ex.MP_POSE_EDGES) == 35


def test_hands_or_null_is_one_null_per_absent_hand():
    hands = np.full((2, 2, 21, 2), 0.5)
    present = np.array([[True, False], [False, True]])
    hands[~present] = np.nan
    out = ex.hands_or_null(hands, present)
    assert out[0][1] is None and out[1][0] is None
    assert len(out[0][0]) == 21 and out[0][0][0] == [0.5, 0.5]
    assert len(out[1][1]) == 21
    json.dumps(out)


def test_frame_norm_divides_by_the_full_frame():
    out = ex.frame_norm(np.array([[960.0, 540.0], [1920.0, 1080.0]]), 1920, 1080)
    np.testing.assert_allclose(out, [[0.5, 0.5], [1.0, 1.0]])
    box = ex.frame_norm_box(np.array([[192.0, 108.0, 960.0, 540.0]]), 1920, 1080)
    np.testing.assert_allclose(box, [[0.1, 0.1, 0.5, 0.5]])


def test_etri_title_and_clip_table():
    assert ex.etri_title("24", "Wiping the floor, kneeling") == (
        "ETRI clip 24: Wiping the floor, kneeling"
    )
    assert set(ex.ETRI_CLIPS) == {"1", "10", "24", "29"}


def test_r4_world_carries_the_track_median_through_the_wrist():
    T = 8
    rot = {0: np.tile(np.eye(3), (T, 1, 1)), 1: np.tile(np.eye(3), (T, 1, 1))}
    # right wrist (side 1) rotated 90 degrees about z and translated per frame
    rz = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rot[1] = np.tile(rz, (T, 1, 1))
    pos = {0: np.zeros((T, 3)), 1: np.arange(T * 3, dtype=float).reshape(T, 3)}
    r4 = np.tile([1.0, 0.0, 0.0], (T, 1))
    track = np.array([-1, 0, 0, 0, 0, 0, 0, -1])
    side = np.array([-1, 1, 1, 1, 1, 1, 1, -1], dtype=np.int8)
    valid = track >= 0
    out = ex.r4_world(r4, track, side, valid, valid.copy(), rot, pos)
    assert np.isnan(out[0]).all() and np.isnan(out[7]).all()
    # offset (1, 0, 0) through rz is (0, 1, 0), plus the wrist position
    np.testing.assert_allclose(out[3], pos[1][3] + [0.0, 1.0, 0.0])


def test_r4_world_skips_a_track_with_no_wrist_or_no_valid_frame():
    T = 4
    eye = np.tile(np.eye(3), (T, 1, 1))
    args = (np.zeros((T, 3)), np.zeros(T, int), np.full(T, -1, np.int8))
    out = ex.r4_world(
        *args,
        np.ones(T, bool),
        np.ones(T, bool),
        {0: eye, 1: eye},
        {0: np.zeros((T, 3)), 1: np.zeros((T, 3))},
    )
    assert np.isnan(out).all()
