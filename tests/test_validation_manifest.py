"""Manifest, source/sample snapshots and `generate_run`."""

import dataclasses
import json

import numpy as np
import pytest

from kinetic_augment.augmentations.chain import AugmentationChain
from kinetic_augment.augmentations.clip import SceneTransform
from kinetic_augment.augmentations.profile import load_profile, profile_from_dict
from kinetic_augment.augmentations.outputs import build_outputs
from kinetic_augment.validation.manifest import (
    ManifestRecord,
    derive_seed,
    generate_run,
    load_sample,
    load_source,
    read_manifest,
    sample_id,
    save_sample,
    save_source,
)
from kinetic_augment.validation.results import to_jsonable
from kinetic_augment.validation.snapshots import fingerprint
from tests.clip_fixtures import REPO, get_skeleton, synthetic_clip
from tests.hand_assets import requires_smplx

PROFILE = REPO / "configs" / "slr_week4_default.yaml"


def test_sample_id_and_seed():
    assert sample_id("01991", "p", 7, 2) == "01991__p__b7__v2"
    assert derive_seed(7, 0) == derive_seed(7, 0)
    assert derive_seed(7, 0) != derive_seed(7, 1)


@requires_smplx
@pytest.mark.parametrize("with_camera", [True, False])
def test_source_round_trip(tmp_path, with_camera):
    clip = synthetic_clip(8).replace(
        scene=SceneTransform(
            mirror=True,
            rotation=np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            scale=1.25,
            shift=np.array([0.1, -0.2, 0.3]),
            pivot=np.array([0.0, 0.4, -0.1]),
        )
    )
    if with_camera:
        cam = clip.camera
        clip = clip.replace(
            camera=type(cam)(cam.scale, cam.offset, 0.01, (640, 480), {"pose": 1.5}, ("hands",)),
            gloss="book",
        )
    else:
        clip = clip.replace(camera=None)
    path = tmp_path / "s.npz"
    digest = save_source(clip, path)
    loaded = load_source(path)
    assert digest == fingerprint(clip) == fingerprint(loaded)
    assert loaded.scene.mirror and loaded.scene.scale == 1.25
    assert (loaded.camera is None) == (not with_camera)
    assert loaded.blendshape_names == clip.blendshape_names


@requires_smplx
def test_sample_round_trip(tmp_path):
    clip = synthetic_clip(8)
    out = build_outputs(clip, get_skeleton())
    path = tmp_path / "o.npz"
    save_sample(out, path)
    back = load_sample(path)
    assert back.vertices is None
    assert fingerprint(back) == fingerprint(out.__class__(**{**out.__dict__, "vertices": None}))
    out2 = build_outputs(clip.replace(camera=None), get_skeleton())
    save_sample(out2, path)
    back2 = load_sample(path)
    assert back2.pose_image is None and back2.hands_image is None and back2.face_image is None


@requires_smplx
def test_generate_run_writes_manifest(tmp_path):
    profile = load_profile(PROFILE)
    before = profile.seed
    clip = synthetic_clip(12)
    recs = generate_run([clip], profile, get_skeleton(), tmp_path, 3, 2, profile_path=PROFILE)
    assert profile.seed == before
    lines = (tmp_path / "manifest.jsonl").read_text().splitlines()
    assert len(lines) == 2 == len(recs)
    manifest = read_manifest(tmp_path)
    enabled = [e.name for e in profile.entries if e.enabled]
    for line, rec in zip(lines, recs):
        json.loads(line)
        assert ManifestRecord.from_json(line).sample_id == rec.sample_id
        assert (tmp_path / "samples" / f"{rec.sample_id}.npz").exists()
        assert manifest[rec.sample_id].seed == derive_seed(3, rec.variant)
        resolved = profile_from_dict(rec.profile["resolved"])
        assert resolved.seed == rec.seed
        assert rec.profile["sha256"] and rec.source["clip_sha256"] == fingerprint(clip)
        assert set(enabled) <= set(rec.sampled)
        assert len(rec.pivot) == 3
        # sampled is the pre-apply draw: no apply diagnostics, and only entries that drew
        assert set(rec.sampled) <= set(rec.draws)
        diag = [n for n, d in rec.draws.items() if "wrist_moved_mm_max" in d]
        assert diag
        for name in diag:
            assert "wrist_moved_mm_max" not in rec.sampled[name]
        with np.load(tmp_path / "samples" / f"{rec.sample_id}.npz") as npz:
            assert "vertices" not in npz.files
        # hooks change nothing: same draws and outputs as a plain chain with this seed
        plain = AugmentationChain(dataclasses.replace(profile, seed=rec.seed), get_skeleton())
        ref = plain.run(clip)
        assert rec.draws == to_jsonable(ref.draws)
        ref_out = dataclasses.replace(ref.outputs, vertices=None)
        loaded = load_sample(tmp_path / "samples" / f"{rec.sample_id}.npz")
        assert fingerprint(loaded) == fingerprint(ref_out)
    assert (tmp_path / "sources" / "synthetic.npz").exists()


@requires_smplx
def test_generate_refuses_overwrite(tmp_path):
    profile = load_profile(PROFILE)
    clip = synthetic_clip(8)
    generate_run([clip], profile, get_skeleton(), tmp_path, 1, 1)
    with pytest.raises(FileExistsError):
        generate_run([clip], profile, get_skeleton(), tmp_path, 1, 1)


@requires_smplx
def test_generate_records_skip_and_gate(tmp_path):
    data = {
        "profile_name": "t",
        "seed": 1,
        "schema_version": 1,
        "regions": {
            "scene": {
                "uncentre": {"enabled": True, "probability": 1.0, "ranges": {}},
                "scale": {"enabled": True, "probability": 0.0, "ranges": {}},
            }
        },
    }
    clip = synthetic_clip(8).replace(camera=None)
    rec = generate_run([clip], profile_from_dict(data), get_skeleton(), tmp_path, 1, 1)[0]
    assert rec.sampled["scene.uncentre"] == {"skipped": "no_camera"}
    assert rec.sampled["scene.scale"] == {"gated": True}
    assert rec.profile["sha256"] is None and rec.fallbacks == {"scene.uncentre": "no_camera"}


@requires_smplx
def test_generate_run_rejects_duplicate_clip_ids(tmp_path):
    profile = load_profile(PROFILE)
    clip = synthetic_clip(6)
    with pytest.raises(ValueError, match="duplicate clip_id"):
        generate_run([clip, clip], profile, get_skeleton(), tmp_path, 1, 1)
    assert not (tmp_path / "manifest.jsonl").exists()


@requires_smplx
def test_generate_run_source_reuse_and_conflict(tmp_path):
    profile = load_profile(PROFILE)
    clip = synthetic_clip(6)
    generate_run([clip], profile, get_skeleton(), tmp_path, 1, 1)
    source = tmp_path / "sources" / f"{clip.clip_id}.npz"
    stamp = source.stat().st_mtime_ns
    generate_run([clip], profile, get_skeleton(), tmp_path, 2, 1)  # same clip: source untouched
    assert source.stat().st_mtime_ns == stamp
    other = clip.replace(fps=float(clip.fps) + 5.0)
    with pytest.raises(FileExistsError, match="different clip"):
        generate_run([other], profile, get_skeleton(), tmp_path, 3, 1)
    assert len(list((tmp_path / "samples").glob("*.npz"))) == 2
