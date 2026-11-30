"""
Full-body readback: the full-mode fields on `ClipData`, the 33-row readback in `build_outputs`
with its observed and coarse masks, the contact track through mirror and re-timing, and the
per-frame camera `fit_clip_camera` fits in full mode.
"""

from types import SimpleNamespace

import numpy as np

from kinetic_augment.augmentations.clip import SceneTransform, resample_clip, select_frames
from kinetic_augment.augmentations.contact import OBJECT, ContactTrack, ContactWindow
from kinetic_augment.augmentations.tier1 import POSE_MIRROR, WeakCamera
from tests.face_assets import requires_face_assets
from tests.hand_assets import MODEL_DIR, requires_smplx

FRAMES = 8
FALLBACK_FRAME = 3  # legs and hips not observed (the arms-mode fallback)
NO_LEFT_HAND_FRAME = 4  # hand 0 (left) not valid
WIDTH, HEIGHT = 640, 480


def _contact(frames: int) -> ContactTrack:
    """A track with the left hand in object contact on frames 2-5."""
    found = np.zeros((frames, 2), dtype=bool)
    found[2:6, 0] = True
    kind = np.zeros((frames, 2), dtype=int)
    kind[2:6, 0] = OBJECT
    box = np.full((frames, 2, 4), np.nan)
    box[2:6, 0] = [0.1, 0.2, 0.3, 0.4]
    window = ContactWindow("left", "object", 2, 5, 0.8, np.tile([0.5, 0.5, 0.6, 0.6], (4, 1)))
    return ContactTrack(
        raw=tuple({"frame": t} for t in range(frames)),
        found=found,
        kind=kind,
        label=tuple(("object_contact" if found[t, 0] else None, None) for t in range(frames)),
        score=found * 0.9,
        box=box,
        obj_box=box.copy(),
        obj_score=found * 0.7,
        wrist_gap=np.where(found, 0.1, np.nan),
        windows=(window,),
    )


def full_clip(frames: int = FRAMES):
    """
    `synthetic_clip` in full mode: legs bent too, masks as a full-mode `run_clip` sets them, a
    weak camera with a per-frame scale, and a contact track.

    `pose_observed`: arms 11-16 and legs/feet 23-32 on every frame except `FALLBACK_FRAME`
    (arms only there); `pose_coarse`: the head rows 0-10. Hand 0 is invalid on
    `NO_LEFT_HAND_FRAME`.
    """
    from tests.clip_fixtures import synthetic_clip

    clip = synthetic_clip(frames=frames)
    t = np.arange(frames)
    rotations = clip.rotations.copy()
    rotations[:, 4, 0] = np.radians(10.0 + 3.0 * t)  # left knee
    rotations[:, 5, 0] = np.radians(25.0 - 2.0 * t)  # right knee
    rotations[:, 1, 0] = -np.radians(15.0)  # left hip
    observed = np.zeros((frames, 33), dtype=bool)
    observed[:, 11:17] = True
    observed[:, 23:33] = True
    observed[FALLBACK_FRAME, 23:33] = False
    coarse = np.zeros((frames, 33), dtype=bool)
    coarse[:, :11] = True
    hand_valid = clip.hand_valid.copy()
    hand_valid[NO_LEFT_HAND_FRAME, 0] = False
    scale = np.exp(0.03 * (t - t.mean()))
    camera = WeakCamera((0.6, 0.8), clip.camera.offset, 0.0, scale / np.median(scale))
    return clip.replace(
        rotations=rotations,
        hand_valid=hand_valid,
        camera=camera,
        body_mode="full",
        pose_observed=observed,
        pose_coarse=coarse,
        contact=_contact(frames),
    )


def _skeleton():
    from tests.clip_fixtures import get_skeleton

    return get_skeleton()


@requires_smplx
def test_full_readback_fills_all_rows_on_posed_frames():
    from kinetic_augment.augmentations.outputs import build_outputs

    clip = full_clip()
    clip = clip.replace(body_ok=np.r_[True, False, np.ones(FRAMES - 2, dtype=bool)])
    out = build_outputs(clip, _skeleton())
    assert np.isfinite(out.pose_world[clip.body_ok]).all()
    assert np.isnan(out.pose_world[1]).all()
    assert np.isfinite(out.pose_image[clip.body_ok]).all()
    assert not out.pose_observed[1].any() and not out.pose_coarse[1].any()


@requires_smplx
def test_full_readback_joint_rows_match_skinned_joints():
    from kinetic_augment.augmentations.outputs import build_outputs, pose_mesh_rest
    from kinetic_augment.body_model.pose_readback import POSE_JOINT_ROWS, POSE_VERTEX_ROWS

    clip, skeleton = full_clip(), _skeleton()
    out = build_outputs(clip, skeleton)
    rows, joints = list(POSE_JOINT_ROWS), list(POSE_JOINT_ROWS.values())
    vrows, vids = list(POSE_VERTEX_ROWS), list(POSE_VERTEX_ROWS.values())
    assert sorted(rows + vrows) == list(range(33))
    for t in range(clip.frames):
        mesh = pose_mesh_rest(
            skeleton, clip.rotations[t], clip.betas, clip.transl[t], clip.rest_joints
        )
        np.testing.assert_allclose(out.pose_world[t, rows], mesh.joints[joints], atol=1e-12)
        np.testing.assert_allclose(out.pose_world[t, vrows], mesh.vertices[vids], atol=1e-9)


@requires_smplx
def test_full_readback_image_rows_use_the_per_frame_scale():
    from kinetic_augment.augmentations.outputs import build_outputs

    clip = full_clip()
    out = build_outputs(clip, _skeleton())
    cam = clip.camera
    expected = (
        np.asarray(cam.scale) * cam.frame_scale[:, None, None] * out.pose_world[..., :2]
        + cam.offset[:, None, :]
    )
    np.testing.assert_allclose(out.pose_image, expected, atol=1e-12)


@requires_smplx
def test_vertex_ids_match_the_model():
    import smplx.vertex_ids

    from kinetic_augment.body_model.pose_readback import (
        FACE_CORNER_VERTICES,
        POSE_VERTEX_IDS,
        POSE_VERTEX_ROWS,
    )

    named = smplx.vertex_ids.vertex_ids["smplx"]
    for row, name in {0: "nose", 2: "leye", 5: "reye", 7: "lear", 8: "rear"}.items():
        assert POSE_VERTEX_ROWS[row] == named[name]
    for row, name in {29: "LHeel", 30: "RHeel", 31: "LBigToe", 32: "RBigToe"}.items():
        assert POSE_VERTEX_ROWS[row] == named[name]
    for row, vertex in FACE_CORNER_VERTICES.items():
        assert POSE_VERTEX_ROWS[row] == vertex
    assert list(POSE_VERTEX_IDS) == list(POSE_VERTEX_ROWS.values())
    # Person's left is +x in SMPL-X: the left rows sit at x > 0, the right ones at x < 0.
    rest = _skeleton().model.v_template.detach().cpu().numpy()
    for left, right in ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (29, 30), (31, 32)):
        assert rest[POSE_VERTEX_ROWS[left], 0] > 0 > rest[POSE_VERTEX_ROWS[right], 0]


@requires_face_assets
def test_vertex_rows_sit_near_face_correspondence():
    from kinetic_augment.body_model.face_correspondence import load_face_correspondence
    from kinetic_augment.body_model.pose_readback import FACE_CORNER_MESH, FACE_CORNER_VERTICES

    rest = _skeleton().model.v_template.detach().cpu().numpy().astype(np.float64)
    rows = list(FACE_CORNER_VERTICES)
    points = load_face_correspondence(MODEL_DIR).points(
        rest, tuple(FACE_CORNER_MESH[r] for r in rows)
    )
    ids = [FACE_CORNER_VERTICES[r] for r in rows]
    gap = np.linalg.norm(rest[ids] - points, axis=1)
    assert gap.max() < 0.005
    # Each is the nearest rest vertex, as the comment in pose_readback says.
    nearest = np.linalg.norm(rest[None] - points[:, None], axis=-1).argmin(axis=1)
    assert list(nearest) == ids


@requires_smplx
def test_full_readback_observed_mask_follows_placed():
    from kinetic_augment.augmentations.outputs import build_outputs

    out = build_outputs(full_clip(), _skeleton())
    assert not out.pose_observed[FALLBACK_FRAME, 23:33].any()
    assert out.pose_observed[FALLBACK_FRAME, 11:17].all()
    assert not out.pose_observed[NO_LEFT_HAND_FRAME, [17, 19, 21]].any()
    assert out.pose_observed[NO_LEFT_HAND_FRAME, [18, 20, 22]].all()
    others = np.delete(np.arange(FRAMES), NO_LEFT_HAND_FRAME)
    assert out.pose_observed[np.ix_(others, [17, 18, 19, 20, 21, 22])].all()
    assert out.pose_coarse[:, :11].all() and not (out.pose_coarse & out.pose_observed).any()
    assert out.pose_observed.dtype == bool and out.pose_observed.shape == (FRAMES, 33)


@requires_smplx
def test_mirror_swaps_masks_and_contact_sides():
    from kinetic_augment.augmentations.outputs import build_outputs

    clip, skeleton = full_clip(), _skeleton()
    base = build_outputs(clip, skeleton)
    out = build_outputs(clip.replace(scene=SceneTransform(mirror=True)), skeleton)
    assert np.array_equal(out.pose_observed, base.pose_observed[:, POSE_MIRROR])
    assert np.array_equal(out.pose_coarse, base.pose_coarse[:, POSE_MIRROR])
    # The left hand's invalid frame is now the right hand's, rows and hand_valid alike.
    assert not out.pose_observed[NO_LEFT_HAND_FRAME, [18, 20, 22]].any()
    assert not out.hand_valid[NO_LEFT_HAND_FRAME, 1]
    assert out.contact.mirrored and out.contact.windows[0].hand == "right"
    assert np.array_equal(out.contact.found, base.contact.found[:, ::-1])
    assert not base.contact.mirrored and base.contact.windows[0].hand == "left"
    assert clip.contact.windows[0].hand == "left"


@requires_smplx
def test_resample_and_select_carry_full_mode_fields():
    clip = full_clip()
    times = np.linspace(0, clip.frames - 1, 7)
    r = resample_clip(clip, times)
    nearest = np.rint(times).astype(int)
    assert r.body_mode == "full"
    assert r.pose_observed.shape == (7, 33) and len(r.camera.frame_scale) == 7
    assert np.array_equal(r.pose_observed, clip.pose_observed[nearest])
    assert np.array_equal(r.pose_coarse, clip.pose_coarse[nearest])
    assert np.array_equal(r.contact.found, clip.contact.found[nearest])
    s = select_frames(clip, np.array([0, 2, 4]))
    assert s.contact.found.shape == (3, 2)
    assert np.array_equal(s.pose_observed, clip.pose_observed[[0, 2, 4]])
    assert np.array_equal(s.pose_coarse, clip.pose_coarse[[0, 2, 4]])
    assert (s.contact.windows[0].start, s.contact.windows[0].end) == (1, 2)
    mask = select_frames(clip, np.arange(FRAMES) != FALLBACK_FRAME)
    assert mask.pose_observed[:, 23:33].all()


@requires_smplx
def test_arms_clip_outputs_have_no_masks():
    from kinetic_augment.augmentations.outputs import build_outputs
    from tests.clip_fixtures import synthetic_clip

    clip = synthetic_clip(frames=4)
    assert clip.body_mode == "arms" and clip.pose_observed is None and clip.contact is None
    out = build_outputs(clip, _skeleton())
    assert out.pose_observed is None and out.pose_coarse is None and out.contact is None
    assert np.isnan(np.delete(out.pose_world, np.arange(11, 17), axis=1)).all()
    r = resample_clip(clip, np.array([0.0, 1.5, 3.0]))
    s = select_frames(clip, np.array([0, 3]))
    for c in (r, s):
        assert c.pose_observed is None and c.pose_coarse is None and c.contact is None


def _hands_stub(clip, out):
    """A HandClip-like stub whose image points are the clip's camera projection of `out`."""
    pose_image = np.zeros((clip.frames, 33, 3))
    pose_image[..., :2] = clip.camera.project(out.pose_world)
    image = np.zeros((clip.frames, 2, 21, 3))
    image[..., :2] = clip.camera.project(out.hands_world)
    return SimpleNamespace(
        pose_image=pose_image,
        pose_visibility=np.ones((clip.frames, 33)),
        image=image,
        width=WIDTH,
        height=HEIGHT,
    )


@requires_smplx
def test_full_camera_is_per_frame():
    from kinetic_augment.augmentations.outputs import build_outputs
    from kinetic_augment.augmentations.scene import fit_clip_camera

    skeleton = _skeleton()
    clip = full_clip()
    s = 400.0
    camera = WeakCamera((s / WIDTH, s / HEIGHT), clip.camera.offset, 0.0, clip.camera.frame_scale)
    clip = clip.replace(camera=camera)
    out = build_outputs(clip.replace(camera=None), skeleton)
    hands = _hands_stub(clip, out)
    # Rows the fit must ignore: unobserved legs on the fallback frame, a low-visibility row,
    # and the invalid left hand.
    hands.pose_image[FALLBACK_FRAME, 23:33, :2] = 5.0
    hands.pose_image[2, 27, :2] = 5.0
    hands.pose_visibility[2, 27] = 0.1
    hands.image[NO_LEFT_HAND_FRAME, 0, :, :2] = 5.0
    cam = fit_clip_camera(clip, hands, skeleton)
    assert cam.frame_scale is not None
    assert cam.residual < 1e-9
    np.testing.assert_allclose(cam.frame_scale, camera.frame_scale, atol=1e-9)
    np.testing.assert_allclose(cam.scale, camera.scale, atol=1e-9)
    np.testing.assert_allclose(cam.offset, camera.offset, atol=1e-9)


@requires_smplx
def test_arms_camera_stays_single_scale():
    from kinetic_augment.augmentations.outputs import build_outputs
    from kinetic_augment.augmentations.scene import fit_clip_camera

    skeleton = _skeleton()
    clip = full_clip().replace(body_mode="arms", pose_observed=None, pose_coarse=None, contact=None)
    clip = clip.replace(camera=WeakCamera((0.6, 0.8), clip.camera.offset, 0.0))
    hands = _hands_stub(clip, build_outputs(clip.replace(camera=None), skeleton))
    assert fit_clip_camera(clip, hands, skeleton).frame_scale is None


def test_clip_from_result_copies_full_mode_fields():
    from kinetic_augment.augmentations.clip import clip_from_result

    frames = 3
    placed = np.zeros((frames, 33), dtype=bool)
    placed[:, 23:33] = True
    coarse = np.zeros((frames, 33), dtype=bool)
    coarse[:, :11] = True
    result = SimpleNamespace(
        frames=np.arange(frames),
        rotations=np.zeros((frames, 55, 3)),
        transl=np.zeros((frames, 3)),
        betas=np.zeros(10),
        face_stream_local=np.zeros((frames, 478, 3)),
        face_attachment_valid=np.zeros(frames, dtype=bool),
        body_ok=np.ones(frames, dtype=bool),
        hand_present=np.ones((frames, 2), dtype=bool),
        geometry_valid=np.ones((frames, 2), dtype=bool),
        body_mode="full",
        pose_placed=placed,
        pose_coarse=coarse,
    )
    hands = SimpleNamespace(fps=30.0)
    face = SimpleNamespace(blendshapes=np.zeros((frames, 52)), blendshape_names=("a",) * 52)
    skeleton = SimpleNamespace(shaped=lambda betas: SimpleNamespace(rest_joints=np.zeros((55, 3))))
    track = _contact(frames + 5).take(np.arange(frames))
    clip = clip_from_result("c", result, hands, face, skeleton, contact=track)
    assert clip.body_mode == "full" and clip.contact is track
    assert np.array_equal(clip.pose_observed, placed) and clip.pose_observed is not placed
    assert np.array_equal(clip.pose_coarse, coarse)
    arms = clip_from_result(
        "c", SimpleNamespace(**{**vars(result), "body_mode": "arms"}), hands, face, skeleton
    )
    assert arms.body_mode == "arms" and arms.pose_observed is None and arms.pose_coarse is None
