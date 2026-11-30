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
