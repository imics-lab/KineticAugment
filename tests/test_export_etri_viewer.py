"""Tests for scripts/export_etri_viewer.py (synthetic archives; no dataset needed)."""

import importlib.util
import json
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "export_etri_viewer",
    Path(__file__).resolve().parents[1] / "scripts" / "export_etri_viewer.py",
)
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def _write_clip(folder, cid, n=3):
    image = np.full((n, 2, 21, 3), np.nan, dtype=np.float32)
    present = np.zeros((n, 2), dtype=bool)
    image[1, 0] = 0.5
    present[1, 0] = True
    pose = np.full((n, 33, 3), 0.25, dtype=np.float32)
    pose[2] = np.nan
    np.savez(
        folder / f"{cid}_RGB_hands.npz",
        image=image,
        present=present,
        pose_image=pose,
        pose_visibility=np.ones((n, 33), dtype=np.float32),
        width=np.int64(1920),
        height=np.int64(1080),
        fps=np.float64(29.97),
    )
    valid = np.array([True] + [False] * (n - 1))
    np.savez(
        folder / f"{cid}_RGB_face.npz",
        landmarks=np.full((n, 478, 3), 0.1, dtype=np.float32),
        valid=valid,
    )


def test_build_clip_marks_missing_detections_as_null(tmp_path):
    _write_clip(tmp_path, "7")
    clip = mod.build_clip(tmp_path / "7_RGB_hands.npz", tmp_path / "7_RGB_face.npz")
    f = clip["frames"]
    assert clip["n_frames"] == 3 and clip["width"] == 1920
    assert f[0]["left"] is None and f[1]["left"][0] == [0.5, 0.5, 0.5]
    assert all(fr["right"] is None for fr in f)
    assert f[2]["pose"] is None and len(f[0]["pose"]) == 33
    assert f[0]["face"] is not None and f[1]["face"] is None
    assert clip["coverage"] == {
        "pose": 2 / 3,
        "left": 1 / 3,
        "right": 0.0,
        "face": 1 / 3,
    }


def test_export_writes_index_and_copies_videos(tmp_path):
    lm, vids, out = tmp_path / "lm", tmp_path / "vids", tmp_path / "out"
    lm.mkdir()
    vids.mkdir()
    _write_clip(lm, "10")
    _write_clip(lm, "2")
    (vids / "2_RGB.mp4").write_bytes(b"rgb")
    (vids / "2_DS.mp4").write_bytes(b"ds")

    ids = mod.export(lm, vids, out)

    assert ids == ["2", "10"]
    index = json.loads((out / "clips" / "index.json").read_text())
    assert [e["id"] for e in index] == ["2", "10"]
    assert index[0]["rgb"] == "clips/2_RGB.mp4" and index[0]["ds"] == "clips/2_DS.mp4"
    assert "rgb" not in index[1]
    assert (out / "clips" / "2_RGB.mp4").read_bytes() == b"rgb"
    assert json.loads((out / "clips" / "10.json").read_text())["n_frames"] == 3


def test_export_attaches_hands23_with_skipped_frames_as_null(tmp_path):
    lm, vids, h23, out = (tmp_path / d for d in ("lm", "vids", "h23", "out"))
    for d in (lm, vids, h23):
        d.mkdir()
    _write_clip(lm, "5")
    hand = {"box": [0.1, 0.1, 0.2, 0.2], "side": "left", "contact": "object_contact"}
    payload = {"stride": 2, "sec_per_frame": 0.7, "frames": [{"hands": [hand]}, None]}
    (h23 / "5_RGB_hands23.json").write_text(json.dumps(payload))

    mod.export(lm, vids, out, h23)

    clip = json.loads((out / "clips" / "5.json").read_text())
    assert clip["hands23"]["frames"] == [[hand], None, None]
    assert clip["hands23"]["meta"]["stride"] == 2
    assert json.loads((out / "clips" / "index.json").read_text())[0]["hands23"] is True


def _write_cache(folder, cid, absent=()):
    """A minimal `<id>_full.npz`: readback rows for source frames 0 and 2 of a 3-frame clip."""
    rows = 2
    observed = np.ones((rows, 33), dtype=bool)
    observed[1, 25] = False
    coarse = np.zeros((rows, 33), dtype=bool)
    coarse[:, :11] = True
    hand_valid = np.array([[True, False], [False, False]])
    arrays = dict(
        frames=np.array([0, 2]),
        pose_image=np.full((rows, 33, 2), 0.3),
        pose_observed=observed,
        pose_coarse=coarse,
        hands_image=np.full((rows, 2, 21, 2), 0.6),
        hand_valid=hand_valid,
        contact_windows_json=np.array(
            json.dumps(
                [{"hand": "left", "kind": "object", "start": 0, "end": 1, "confidence": 0.9}]
            )
        ),
    )
    for key in absent:
        arrays[key] = np.zeros(0)
    np.savez(folder / f"{cid}_full.npz", **arrays)
    return folder / f"{cid}_full.npz"


def test_load_readback_places_frames_and_codes_masks(tmp_path):
    rb = mod.load_readback(_write_cache(tmp_path, "2"), n_frames=3)
    assert rb["frames"][1] is None
    assert rb["frames"][2]["obs"][25] == 0 and rb["frames"][0]["obs"][0] == 2
    assert rb["frames"][0]["obs"][25] == 1 and len(rb["frames"][0]["pose"]) == 33
    assert rb["frames"][0]["left"] is not None and rb["frames"][0]["right"] is None
    assert rb["frames"][2]["left"] is None
    assert rb["windows"][0]["hand"] == "left"


def test_load_readback_treats_empty_arrays_as_absent(tmp_path):
    path = _write_cache(tmp_path, "2", absent=("pose_observed", "pose_coarse", "hands_image"))
    rb = mod.load_readback(path, n_frames=3)
    assert rb["frames"][0]["obs"] == [1] * 33
    assert rb["frames"][0]["left"] is None
    assert mod.load_readback(tmp_path / "missing_full.npz", n_frames=3) is None


def test_export_attaches_readback_when_cache_exists(tmp_path):
    lm, vids, cache, out = (tmp_path / d for d in ("lm", "vids", "cache", "out"))
    for d in (lm, vids, cache):
        d.mkdir()
    _write_clip(lm, "2")
    _write_clip(lm, "10")
    _write_cache(cache, "2")

    mod.export(lm, vids, out, cache_dir=cache)

    index = json.loads((out / "clips" / "index.json").read_text())
    assert [e["readback"] for e in index] == [True, False]
    assert "readback" in json.loads((out / "clips" / "2.json").read_text())
    assert "readback" not in json.loads((out / "clips" / "10.json").read_text())


def test_export_without_cache_leaves_clip_json_unchanged(tmp_path):
    lm, vids, out = tmp_path / "lm", tmp_path / "vids", tmp_path / "out"
    lm.mkdir()
    vids.mkdir()
    _write_clip(lm, "2")

    mod.export(lm, vids, out)

    assert "readback" not in json.loads((out / "clips" / "2.json").read_text())
    assert json.loads((out / "clips" / "index.json").read_text())[0]["readback"] is False


def test_load_readback_handles_nan_pose_rows_and_all_nan_frames(tmp_path):
    path = _write_cache(tmp_path, "2")
    with np.load(path) as d:
        arrays = {k: d[k] for k in d.files}
    arrays["pose_image"][0, 5] = np.nan
    arrays["pose_image"][1] = np.nan
    np.savez(path, **arrays)

    rb = mod.load_readback(path, n_frames=3)

    assert rb["frames"][2] is None
    pose = rb["frames"][0]["pose"]
    assert len(pose) == 33 and pose[5] is None and pose[4] == [0.3, 0.3]
    assert rb["frames"][0]["obs"][5] == 0
    json.dumps(rb, allow_nan=False)


def test_load_readback_maps_window_rows_to_source_frames(tmp_path):
    path = _write_cache(tmp_path, "2")  # rows 0, 1 are source frames 0, 2; window is rows 0-1
    rb = mod.load_readback(path, n_frames=3)
    assert (rb["windows"][0]["start"], rb["windows"][0]["end"]) == (0, 2)
