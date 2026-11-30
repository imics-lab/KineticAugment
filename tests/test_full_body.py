"""
Tests for the opt-in full-body fit (`fit_body(..., body="full")`).

Landmarks are posed from SMPL-X itself, as `tests/test_converter.py` does, extended to the hips,
knees, ankles and feet, so an exact fit is known to exist.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.hand_assets import MODEL_DIR, requires_smplx

pytestmark = requires_smplx

NOSE_MP = 0
HEAD_JOINT = 15
# (SMPL-X joint, MediaPipe landmark) beyond the arm correspondence; the feet map to 31/32.
LEG_POINTS = [(1, 23), (2, 24), (4, 25), (5, 26), (7, 27), (8, 28), (10, 31), (11, 32)]


@pytest.fixture(scope="module")
def skeleton():
    from kinetic_augment.body_model.skeleton import SMPLXSkeleton

    return SMPLXSkeleton(model_path=MODEL_DIR)


def rotvec(degrees_xyz):
    return np.radians(np.asarray(degrees_xyz, dtype=float))


def landmarks_from(skeleton, rotations, offset=(0.0, 0.0, 0.0)):
    """
    Pose SMPL-X and lay arms, nose, hips, legs and feet out as MediaPipe landmarks.

    The nose is a point rigidly attached to the head joint, which matches the skinned vertex
    while neck and head rotations are zero, as they are here.
    """
    from kinetic_augment.body_model.converter import ARM_CORRESPONDENCE
    from kinetic_augment.body_model.kinematics import forward_kinematics

    extended = SimpleNamespace(
        rest_joints=np.vstack([skeleton.rest_joints, skeleton.rest_nose]),
        parents=np.append(skeleton.parents, HEAD_JOINT),
        num_joints=skeleton.num_joints + 1,
    )
    posed = forward_kinematics(np.vstack([rotations, np.zeros((1, 3))]), extended)
    posed = posed + np.asarray(offset)

    landmarks = np.full((33, 3), np.nan)
    for smplx_idx, mp_idx in ARM_CORRESPONDENCE + LEG_POINTS:
        landmarks[mp_idx] = posed[smplx_idx]
    landmarks[NOSE_MP] = posed[-1]
    return landmarks, np.isfinite(landmarks).all(axis=1)


def bent_pose(skeleton):
    """Root yaw 30 deg, a 20 deg forward bend split over spine 3/6/9, knees flexed 60 deg."""
    rotations = np.zeros((skeleton.num_joints, 3))
    rotations[0] = rotvec([0, 30, 0])
    for joint in (3, 6, 9):
        rotations[joint] = rotvec([20 / 3, 0, 0])
    rotations[[4, 5]] = rotvec([60, 0, 0])
    rotations[1] = rotvec([-30, 0, 5])
    rotations[2] = rotvec([-20, 0, -5])
    rotations[16] = rotvec([0, 0, -50])
    rotations[17] = rotvec([10, 0, 45])
    rotations[18] = rotvec([0, -70, 0])
    rotations[19] = rotvec([0, 60, 0])
    return rotations


def test_spine_rotations_compose_to_relative_torso():
    from kinetic_augment.body_model.full_body import spine_rotations

    pelvis = Rotation.from_rotvec([0.1, 0.2, 0.0]).as_matrix()
    upper = Rotation.from_rotvec([0.4, -0.1, 0.3]).as_matrix()
    r = Rotation.from_rotvec(spine_rotations(pelvis, upper))
    assert np.allclose((r[0] * r[1] * r[2]).as_matrix(), pelvis.T @ upper, atol=1e-9)


def test_full_fit_recovers_bent_torso_and_legs(skeleton):
    from kinetic_augment.body_model.converter import fit_body, reconstruct_body

    landmarks, validity = landmarks_from(skeleton, bent_pose(skeleton), offset=(0.2, -0.1, 1.5))
    fit = fit_body(landmarks, validity, skeleton, body="full")
    recon = reconstruct_body(fit, skeleton)
    rows = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    assert np.nanmax(np.linalg.norm(recon[rows] - landmarks[rows], axis=1)) < 1e-3
    assert fit.body == "full" and not fit.fallback
    assert fit.placed[rows].all()
    assert not fit.placed[[29, 30]].any()  # heels are not fitted, so not observed


@pytest.mark.parametrize(
    "bend_axis, bend_deg",
    [([1, 0, 0], 60.0), ([0, 0, 1], 30.0)],
    ids=["forward_bend_60", "side_bend_30"],
)
def test_full_fit_places_arms_under_large_spine_bends(skeleton, bend_axis, bend_deg):
    """The pelvis tilt is matched after the spine split; the plain chord rule misses by cm here."""
    from kinetic_augment.body_model.converter import fit_body, reconstruct_body

    rotations = bent_pose(skeleton)
    for joint in (3, 6, 9):
        rotations[joint] = rotvec(np.asarray(bend_axis, dtype=float) * bend_deg / 3)
    landmarks, validity = landmarks_from(skeleton, rotations, offset=(0.1, 0.3, 2.0))
    fit = fit_body(landmarks, validity, skeleton, body="full")
    recon = reconstruct_body(fit, skeleton)
    arms = [11, 12, 13, 14, 15, 16]
    assert np.max(np.linalg.norm(recon[arms] - landmarks[arms], axis=1)) < 1e-3


def test_full_fit_falls_back_when_a_hip_is_unreliable(skeleton):
    from kinetic_augment.body_model.converter import fit_body

    landmarks, validity = landmarks_from(skeleton, bent_pose(skeleton))
    validity[24] = False
    full = fit_body(landmarks, validity, skeleton, body="full")
    arms = fit_body(landmarks, validity, skeleton)
    assert full.fallback and full.body == "full"
    arm_rows = slice(15 * 3, 21 * 3)  # joints 16-21 (neck/head become coarse in Task 3)
    assert np.array_equal(full.body_pose[arm_rows], arms.body_pose[arm_rows])
    assert np.array_equal(full.global_orient, arms.global_orient)
    assert np.array_equal(full.transl, arms.transl)
    assert not full.placed[23:33].any()


def test_pelvis_rotation_refuses_chord_along_hip_axis(skeleton):
    """Shoulders 4 deg off the hip axis leave no tilt to measure: fall back to arms mode."""
    from kinetic_augment.body_model.converter import fit_body
    from kinetic_augment.body_model.full_body import pelvis_rotation

    landmarks, validity = landmarks_from(skeleton, bent_pose(skeleton))
    hips = 0.5 * (landmarks[23] + landmarks[24])
    axis = (landmarks[24] - landmarks[23]) / np.linalg.norm(landmarks[24] - landmarks[23])
    across = np.cross(axis, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across)
    chord = 0.5 * (np.cos(np.radians(4)) * axis + np.sin(np.radians(4)) * across)
    shift = hips + chord - 0.5 * (landmarks[11] + landmarks[12])
    landmarks[[11, 12, 13, 14, 15, 16]] += shift
    assert pelvis_rotation(landmarks, validity, skeleton) is None
    assert fit_body(landmarks, validity, skeleton, body="full").fallback


def test_pelvis_rotation_reports_non_convergence(skeleton, monkeypatch):
    from kinetic_augment.body_model import full_body

    landmarks, validity = landmarks_from(skeleton, bent_pose(skeleton))
    assert full_body.pelvis_rotation(landmarks, validity, skeleton) is not None
    monkeypatch.setattr(full_body, "PELVIS_TILT_MAX_ITER", 1)
    assert full_body.pelvis_rotation(landmarks, validity, skeleton) is None


def test_translation_balances_shoulders_and_hip_centre(skeleton):
    """With a torso of the wrong length, translation is the least-squares fit over the two
    shoulders and the hip centre: their residuals cancel, and none of them is exact."""
    from kinetic_augment.body_model.converter import fit_body, reconstruct_body

    landmarks, validity = landmarks_from(skeleton, bent_pose(skeleton), offset=(0.2, -0.1, 1.5))
    betas = np.zeros(10)
    betas[:3] = [1.5, -1.0, 0.8]
    other = skeleton.shaped(betas)  # the same pose read with another torso length
    fit = fit_body(landmarks, validity, other, body="full")
    recon = reconstruct_body(fit, skeleton)
    residuals = np.array(
        [
            landmarks[11] - recon[11],
            landmarks[12] - recon[12],
            0.5 * (landmarks[23] + landmarks[24]) - 0.5 * (recon[23] + recon[24]),
        ]
    )
    assert np.linalg.norm(residuals.sum(axis=0)) < 1e-9
    assert np.linalg.norm(residuals, axis=1).min() > 1e-3


def test_unobserved_leg_stays_at_rest_and_unplaced(skeleton):
    from kinetic_augment.body_model.converter import fit_body

    landmarks, validity = landmarks_from(skeleton, bent_pose(skeleton))
    validity[[25, 27, 29, 31]] = False  # left knee and below
    fit = fit_body(landmarks, validity, skeleton, body="full")
    assert np.allclose(fit.body_pose.reshape(21, 3)[[0, 3, 6]], 0.0)  # joints 1, 4, 7
    assert not fit.placed[[25, 27, 29, 31]].any() and fit.placed[23]
    assert fit.placed[[26, 28, 32]].all()


def test_unknown_body_mode_raises(skeleton):
    from kinetic_augment.body_model.converter import fit_body

    landmarks, validity = landmarks_from(skeleton, bent_pose(skeleton))
    with pytest.raises(ValueError):
        fit_body(landmarks, validity, skeleton, body="legs")


def test_arms_mode_fit_is_unchanged_by_default(skeleton):
    from kinetic_augment.body_model.converter import fit_body

    landmarks, validity = landmarks_from(skeleton, bent_pose(skeleton))
    fit = fit_body(landmarks, validity, skeleton)
    assert fit.body == "arms" and not fit.fallback and fit.coarse is None


def test_swing_ik_initial_rotations_are_kept_for_undriven_joints(skeleton):
    from kinetic_augment.body_model.swing_ik import SMPLX_ARM_BONES, solve_swing_ik

    landmarks, _ = landmarks_from(skeleton, bent_pose(skeleton))
    initial = np.zeros((skeleton.num_joints, 3))
    initial[[3, 6, 9]] = rotvec([7, 0, 0])
    out = solve_swing_ik(landmarks, skeleton, SMPLX_ARM_BONES, initial=initial)
    assert np.allclose(out[[3, 6, 9]], initial[[3, 6, 9]])
    assert np.array_equal(
        solve_swing_ik(landmarks, skeleton, SMPLX_ARM_BONES),
        solve_swing_ik(landmarks, skeleton, SMPLX_ARM_BONES, initial=None),
    )


def head_landmarks(skeleton, rotations):
    """
    `landmarks_from` plus the eyes (2, 5) and ears (7, 8), rigid on the head joint; the neck and
    head rotations of `rotations` may be non-zero because the points follow joint 15.
    """
    from kinetic_augment.body_model.converter import ARM_CORRESPONDENCE
    from kinetic_augment.body_model.kinematics import forward_kinematics

    face = {
        0: skeleton.rest_nose,
        2: skeleton.rest_eyes[0],
        5: skeleton.rest_eyes[1],
        7: skeleton.rest_ears[0],
        8: skeleton.rest_ears[1],
    }
    extended = SimpleNamespace(
        rest_joints=np.vstack([skeleton.rest_joints, np.array(list(face.values()))]),
        parents=np.append(skeleton.parents, [HEAD_JOINT] * len(face)),
        num_joints=skeleton.num_joints + len(face),
    )
    posed = forward_kinematics(np.vstack([rotations, np.zeros((len(face), 3))]), extended)
    landmarks = np.full((33, 3), np.nan)
    for smplx_idx, mp_idx in ARM_CORRESPONDENCE + LEG_POINTS:
        landmarks[mp_idx] = posed[smplx_idx]
    for k, mp_idx in enumerate(face):
        landmarks[mp_idx] = posed[skeleton.num_joints + k]
    return landmarks, np.isfinite(landmarks).all(axis=1)


def head_yawed_pose(skeleton):
    rotations = bent_pose(skeleton)
    rotations[HEAD_JOINT] = rotvec([0, 25, 0])
    return rotations


def global_head(rotations, skeleton):
    from kinetic_augment.body_model.assembly import global_rotations

    return global_rotations(rotations, skeleton.parents)[HEAD_JOINT]


def angle_between(a, b):
    return np.linalg.norm(Rotation.from_matrix(a.T @ b).as_rotvec())


def body_rotations_of(fit, skeleton):
    rotations = np.zeros((skeleton.num_joints, 3))
    rotations[0] = fit.global_orient
    rotations[1:22] = fit.body_pose.reshape(21, 3)
    return rotations


@pytest.mark.parametrize("hide", [(), (7, 8)], ids=["ears", "eyes_only"])
def test_coarse_head_recovers_head_yaw(skeleton, hide):
    from kinetic_augment.body_model.full_body import coarse_head

    truth = head_yawed_pose(skeleton)
    landmarks, usable = head_landmarks(skeleton, truth)
    usable[list(hide)] = False
    rotations = truth.copy()
    rotations[[12, HEAD_JOINT]] = 0.0
    neck, head = coarse_head(landmarks, usable, rotations, np.zeros(3), skeleton)
    rotations[12], rotations[HEAD_JOINT] = neck, head
    assert angle_between(
        global_head(rotations, skeleton), global_head(truth, skeleton)
    ) < np.radians(3)


def test_coarse_head_needs_the_nose(skeleton):
    from kinetic_augment.body_model.full_body import coarse_head

    landmarks, usable = head_landmarks(skeleton, head_yawed_pose(skeleton))
    usable[0] = False
    assert coarse_head(landmarks, usable, bent_pose(skeleton), np.zeros(3), skeleton) is None


def test_coarse_head_needs_a_pair(skeleton):
    from kinetic_augment.body_model.full_body import coarse_head

    landmarks, usable = head_landmarks(skeleton, head_yawed_pose(skeleton))
    usable[[7, 2]] = False  # one ear and one eye: neither pair is complete
    assert coarse_head(landmarks, usable, bent_pose(skeleton), np.zeros(3), skeleton) is None


def test_full_fit_flags_head_rows_coarse_not_placed(skeleton):
    from kinetic_augment.body_model.converter import fit_body

    truth = head_yawed_pose(skeleton)
    landmarks, validity = head_landmarks(skeleton, truth)
    for fit in (
        fit_body(landmarks, validity, skeleton, body="full"),
        fit_body(landmarks, np.where(np.arange(33) == 24, False, validity), skeleton, body="full"),
    ):  # pelvis-rooted, then the arms-mode fallback
        assert fit.coarse[:11].all() and not fit.coarse[11:].any()
        assert not fit.placed[:11].any()
        assert angle_between(
            global_head(body_rotations_of(fit, skeleton), skeleton), global_head(truth, skeleton)
        ) < np.radians(3)


def test_full_fit_without_face_landmarks_leaves_head_at_rest(skeleton):
    from kinetic_augment.body_model.converter import fit_body

    landmarks, validity = landmarks_from(skeleton, bent_pose(skeleton))
    validity[0] = False
    fit = fit_body(landmarks, validity, skeleton, body="full")
    assert fit.coarse is None or not fit.coarse.any()
    assert not fit.body_pose[33:36].any() and not fit.body_pose[42:45].any()  # joints 12, 15


def test_shaped_skeleton_recomputes_head_rest_points(skeleton):
    betas = np.zeros(10)
    betas[:3] = [2.0, -1.5, 1.0]
    shaped = skeleton.shaped(betas)
    for name in ("rest_ears", "rest_eyes", "rest_nose"):
        base, other = getattr(skeleton, name), getattr(shaped, name)
        assert np.isfinite(other).all() and other.shape == base.shape
        assert not np.allclose(other, base, atol=1e-4), name
    assert np.array_equal(skeleton.rest_ears, skeleton.shaped(np.zeros(10)).rest_ears)
