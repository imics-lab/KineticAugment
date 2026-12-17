"""Frames, clip conversion and the signer split for the generate-check-fix loop."""

import numpy as np

from kinetic_augment.body_model.hand_observations import HandClip
from kinetic_augment.generation import frames_from_hand_clip, hand_clip_with_frames, split_by_signer


def _clip(T=3):
    rng = np.random.default_rng(0)
    world = rng.normal(size=(T, 2, 21, 3)).astype(np.float32)
    present = np.ones((T, 2), dtype=bool)
    pose = rng.normal(size=(T, 33, 3)).astype(np.float32)
    vis = np.ones((T, 33), dtype=np.float32)
    present[1, 0] = False
    world[1, 0] = np.nan
    vis[1, 11] = 0.2
    pose[2, 5] = np.nan
    vis[2, 5] = 0.0
    return HandClip(
        world=world,
        image=np.zeros((T, 2, 21, 3), dtype=np.float32),
        present=present,
        handedness_score=np.ones((T, 2), dtype=np.float32),
        label_agrees=np.ones((T, 2), dtype=bool),
        unassigned=np.zeros(T, dtype=np.int8),
        pose_world=pose,
        pose_image=np.zeros((T, 33, 3), dtype=np.float32),
        pose_visibility=vis,
        timestamp_ms=np.arange(T) * 33.0,
        width=640,
        height=480,
        fps=30.0,
        meta={"k": "v"},
    )


def test_frames_from_hand_clip_masks():
    frames = frames_from_hand_clip(_clip())
    assert len(frames) == 3
    assert frames[1].hand_valid.tolist() == [False, True]
    assert frames[1].body_valid[11] == False  # noqa: E712
    assert frames[2].body_valid[5] == False  # noqa: E712
    assert frames[0].body_valid.all()
    assert frames[0].body.shape == (33, 3) and frames[0].hands.shape == (2, 21, 3)


def test_hand_clip_round_trip():
    clip = _clip()
    out = hand_clip_with_frames(clip, frames_from_hand_clip(clip))
    np.testing.assert_array_equal(out.pose_world, clip.pose_world)
    np.testing.assert_array_equal(out.world, clip.world)
    assert out.present.tolist() == clip.present.tolist()
    assert out is not clip and out.meta == clip.meta and out.meta is not clip.meta
    out.world[0, 0, 0, 0] = 99.0
    assert clip.world[0, 0, 0, 0] != 99.0


def test_split_by_signer_disjoint(tmp_path):
    csv = tmp_path / "g.csv"
    rows = ["clip_id,gloss,wlasl_rank,signer_id,split,variation_id,mirror_safe,mirror_rule"]
    ids = []
    for s in range(10):
        for j in range(2):
            cid = "%05d" % (s * 2 + j)
            ids.append(cid)
            rows.append("%s,g,1,%d,train,0,1,r" % (cid, s))
    csv.write_text("\n".join(rows) + "\n")
    ids.append("99999")  # missing from the CSV -> calibration side
    calib, held, signers = split_by_signer(ids, csv, held_out_frac=0.2, seed=0)
    assert len(signers) == 2
    assert "99999" in calib
    assert sorted(calib + held) == sorted(ids)
    held_s = {int(c) // 2 for c in held}
    calib_s = {int(c) // 2 for c in calib if c != "99999"}
    assert held_s.isdisjoint(calib_s) and len(held) == 4
    assert split_by_signer(ids, csv, 0.2, 0) == (calib, held, signers)
