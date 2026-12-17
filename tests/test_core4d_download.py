"""Tests the pure helpers of scripts/core4d/download_core4d.py on a small local zip (no network)."""

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "core4d" / "download_core4d.py"


@pytest.fixture(scope="module")
def dl():
    spec = importlib.util.spec_from_file_location("download_core4d", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def small_zip(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("human_object_motions/20231108/108/a.txt", "hello" * 100, zipfile.ZIP_DEFLATED)
        z.writestr("human_object_motions/20231108/108/b.bin", b"\x00\x01\x02", zipfile.ZIP_STORED)
        z.writestr("other/x.txt", "x")
    return path


def _directory(dl, path):
    data = path.read_bytes()
    _, cd_size, cd_off = dl.parse_eocd(data[-70000:])
    return data, dl.parse_central_directory(data[cd_off : cd_off + cd_size])


def test_central_directory_matches_zipfile(dl, small_zip):
    data, entries = _directory(dl, small_zip)
    with zipfile.ZipFile(small_zip) as z:
        infos = {i.filename: i for i in z.infolist()}
    assert {e[0] for e in entries} == set(infos)
    for name, csize, usize, method, off in entries:
        assert (csize, usize, method, off) == (
            infos[name].compress_size,
            infos[name].file_size,
            infos[name].compress_type,
            infos[name].header_offset,
        )


def test_remote_zip_read_and_save(dl, small_zip, tmp_path, monkeypatch):
    data = small_zip.read_bytes()
    monkeypatch.setattr(dl, "range_read", lambda url, s, e, tries=5: data[s : e + 1])
    rz = dl.RemoteZip([("a.zip", len(data))]).load_directory()
    assert len(rz.entries) == 3
    name = "human_object_motions/20231108/108/a.txt"
    assert rz.read(name) == b"hello" * 100
    dest = tmp_path / "out" / "a.txt"
    assert rz.save(name, dest) is True
    assert rz.save(name, dest) is False  # exists with the right size: skipped
    assert dest.read_bytes() == b"hello" * 100


def test_split_parts_concatenate(dl, small_zip, monkeypatch):
    data = small_zip.read_bytes()
    cut = len(data) // 3
    parts = {"p0": data[:cut], "p1": data[cut:]}
    monkeypatch.setattr(
        dl, "range_read", lambda url, s, e, tries=5: parts[url[len(dl.BASE) :]][s : e + 1]
    )
    rz = dl.RemoteZip([("p0", cut), ("p1", len(data) - cut)]).load_directory()
    assert rz.read("other/x.txt") == b"x"
    assert rz.read("human_object_motions/20231108/108/b.bin") == b"\x00\x01\x02"


def test_plan_selects_sequence_entries(dl):
    class Z:
        def __init__(self, names):
            self.entries = {n: None for n in names}

    zips = {
        "obj": Z(["object_models/a.obj"]),
        "cam": Z(["camera_parameters/20231108/camera1_intrinsic.json"]),
        "mot": Z(
            ["human_object_motions/20231108/108/m.npz", "human_object_motions/20231108/109/m.npz"]
        ),
        "seg": Z(["human_object_segmentations/20231108/108/camera1_mask.npz"]),
        "rgb": Z(
            [
                "allocentric_RGBD_videos_mp4/20231108/108/camera1/color.mp4",
                "allocentric_RGBD_videos_mp4/20231108/109/camera1/color.mp4",
            ]
        ),
    }
    got = {rel for _, _, rel in dl.plan(zips, ["20231108/108"])}
    assert "20231108/108/camera1/color.mp4" in got
    assert "human_object_motions/20231108/108/m.npz" in got
    assert not any("109" in r for r in got)


def test_default_sequences_tracked(dl):
    seqs = dl.default_sequences()
    assert len(seqs) == 16 and len(set(seqs)) == 16
    assert all("/" in s for s in seqs)
    assert not set(seqs) & {"20231108/131", "20231003_2/076", "20231018/025"}
    json.dumps(seqs)
