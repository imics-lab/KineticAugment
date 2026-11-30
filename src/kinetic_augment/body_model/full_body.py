"""
Opt-in whole-body fit: pelvis root, spine split, legs and feet (`fit_body(..., body="full")`).

Arms mode roots the body at the shoulders, which suits upper-body-framed signing video. Activities
of daily living show the whole person standing, kneeling or bending, so full mode roots it at the
pelvis instead:

  1. Root rotation from the hips: the hip axis fixes two degrees of freedom, and the
     hip-to-shoulder direction, matched after the spine split, fixes rotation about that axis.
  2. Upper-torso rotation from the shoulders and the nose (or the hip centre without it), as arms
     mode computes its root. The rotation between the pelvis and the upper torso is split in
     equal shares over spine joints 3, 6 and 9, so the three compose to it exactly.
  3. Arm and leg bones by swing IK below that torso. Unobserved leg bones stay at rest and are not
     placed; unobserved arm bones hang as in arms mode.
  4. Translation that puts the posed hip centre on the observed one.

Without both hips the pelvis frame is undefined, so the fit falls back to arms mode unchanged and
says so (`BodyFit.fallback`). Heels are not fitted -- no bone runs to them -- so they are never
marked placed.
"""

from typing import List, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from kinetic_augment.body_model.converter import (
    ARM_CORRESPONDENCE,
    LEFT_HIP_MP,
    LEFT_HIP_SMPLX,
    LEFT_SHOULDER_MP,
    LEFT_SHOULDER_SMPLX,
    NUM_BETAS,
    RIGHT_HIP_MP,
    RIGHT_HIP_SMPLX,
    RIGHT_SHOULDER_MP,
    RIGHT_SHOULDER_SMPLX,
    BodyFit,
    _hang_unplaced_bones,
    _placed_landmarks,
    _torso_apex,
    fit_body,
    torso_rotation,
)
from kinetic_augment.body_model.kinematics import forward_kinematics
from kinetic_augment.body_model.swing_ik import SMPLX_ARM_BONES, BoneSpec, solve_swing_ik

BODY_MODES = ("arms", "full")

# hip -> knee, knee -> ankle, ankle -> foot (observed from the ankle to the foot index).
SMPLX_LEG_BONES: List[BoneSpec] = [
    (1, 4, 23, 25),
    (4, 7, 25, 27),
    (7, 10, 27, 31),
    (2, 5, 24, 26),
    (5, 8, 26, 28),
    (8, 11, 28, 32),
]

SPINE_JOINTS = (3, 6, 9)
SPINE_SHARES = (1 / 3, 1 / 3, 1 / 3)

# Bounds on the pelvis-tilt refinement in `pelvis_rotation`.
PELVIS_TILT_MAX_ITER = 50
PELVIS_TILT_TOL = 1e-10  # radians

FULL_CORRESPONDENCE = ARM_CORRESPONDENCE + [
    (1, 23),  # left hip
    (2, 24),  # right hip
    (4, 25),  # left knee
    (5, 26),  # right knee
    (7, 27),  # left ankle
    (8, 28),  # right ankle
]


def _upper_torso_rotation(landmarks: np.ndarray, usable: np.ndarray, skeleton) -> np.ndarray:
    """Upper-torso (spine joint 9) world rotation from the shoulders and `_torso_apex`."""
    rest = skeleton.rest_joints
    rest_apex, obs_apex = _torso_apex(landmarks, usable, skeleton)
    return torso_rotation(
        rest[LEFT_SHOULDER_SMPLX],
        rest[RIGHT_SHOULDER_SMPLX],
        landmarks[LEFT_SHOULDER_MP],
        landmarks[RIGHT_SHOULDER_MP],
        rest_apex=rest_apex,
        obs_apex=obs_apex,
    )


def _chord(points: np.ndarray, left_hip: int, right_hip: int, left_sh: int, right_sh: int):
    """Hip centre -> shoulder midpoint."""
    return 0.5 * (points[left_sh] + points[right_sh]) - 0.5 * (points[left_hip] + points[right_hip])


def pelvis_rotation(landmarks: np.ndarray, usable: np.ndarray, skeleton) -> Optional[np.ndarray]:
    """
    Root rotation from the pelvis: (3, 3), or None when either hip (or shoulder) is unusable.

    The hip axis fixes two degrees of freedom. The third, the pelvis tilt about that axis, comes
    from the hip-centre -> shoulder-midpoint chord, matched *after* the spine split.

    Why not the plain chord rule (rest chord onto observed chord, as `torso_rotation` with the
    shoulder midpoint as apex): a forward bend at the spine tilts that chord, so the pelvis takes
    up part of the bend and the spine split (`spine_rotations`) gets the rest. The upper torso
    then has the right orientation but sits elsewhere on an arc, moving every arm landmark by
    about 22 mm per 10 deg of forward bend (45 mm at 20 deg, 131 mm at 60 deg on SMPL-X).

    So the plain rule is only the starting point. Each step poses the spine with the current
    pelvis and the upper-torso rotation, then turns the pelvis about the observed hip axis by
    the signed angle between the posed chord and the observed one (both projected off that axis).
    Turning about the observed hip axis leaves the hips' fit untouched. The loop stops when the
    step is below `PELVIS_TILT_TOL` radians or after `PELVIS_TILT_MAX_ITER` steps; it is
    deterministic. For a bend split as `SPINE_SHARES` assumes, it recovers the true root exactly.
    """
    needed = [LEFT_HIP_MP, RIGHT_HIP_MP, LEFT_SHOULDER_MP, RIGHT_SHOULDER_MP]
    if not np.asarray(usable, dtype=bool)[needed].all():
        return None
    rest = skeleton.rest_joints
    try:
        pelvis = torso_rotation(
            rest[LEFT_HIP_SMPLX],
            rest[RIGHT_HIP_SMPLX],
            landmarks[LEFT_HIP_MP],
            landmarks[RIGHT_HIP_MP],
            rest_apex=0.5 * (rest[LEFT_SHOULDER_SMPLX] + rest[RIGHT_SHOULDER_SMPLX]),
            obs_apex=0.5 * (landmarks[LEFT_SHOULDER_MP] + landmarks[RIGHT_SHOULDER_MP]),
        )
        upper = _upper_torso_rotation(landmarks, usable, skeleton)
    except ValueError:  # coincident hips or shoulders: no axis
        return None

    axis = landmarks[RIGHT_HIP_MP] - landmarks[LEFT_HIP_MP]
    axis = axis / np.linalg.norm(axis)
    observed = _chord(landmarks, LEFT_HIP_MP, RIGHT_HIP_MP, LEFT_SHOULDER_MP, RIGHT_SHOULDER_MP)
    observed = observed - axis * axis.dot(observed)

    rotations = np.zeros((skeleton.num_joints, 3))
    for _ in range(PELVIS_TILT_MAX_ITER):
        rotations[0] = Rotation.from_matrix(pelvis).as_rotvec()
        rotations[list(SPINE_JOINTS)] = spine_rotations(pelvis, upper)
        posed = forward_kinematics(rotations, skeleton)
        chord = _chord(
            posed, LEFT_HIP_SMPLX, RIGHT_HIP_SMPLX, LEFT_SHOULDER_SMPLX, RIGHT_SHOULDER_SMPLX
        )
        chord = chord - axis * axis.dot(chord)
        step = np.arctan2(axis.dot(np.cross(chord, observed)), chord.dot(observed))
        pelvis = Rotation.from_rotvec(axis * step).as_matrix() @ pelvis
        if abs(step) < PELVIS_TILT_TOL:
            break
    return pelvis


def spine_rotations(pelvis: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """
    Local axis-angle rotations (3, 3) for spine joints 3, 6 and 9.

    `Q = pelvis.T @ upper` is the upper torso relative to the pelvis. Each joint takes
    `share * rotvec(Q)`; the shares sum to one about a common axis, so the three compose to `Q`.
    """
    q = Rotation.from_matrix(np.asarray(pelvis).T @ np.asarray(upper)).as_rotvec()
    return np.array([share * q for share in SPINE_SHARES])


def placed_full(usable: np.ndarray, pelvis_ok: bool) -> np.ndarray:
    """
    (33,) bool: landmarks the full-mode parameters determine.

    Shoulders and arms as in arms mode. With the pelvis, the hips, then knees, ankles and foot
    index by chain from the hip (a valid ankle below an invalid knee is not placed). Heels are not
    fitted, so never placed.
    """
    usable = np.asarray(usable, dtype=bool)
    placed = _placed_landmarks(usable)
    if pelvis_ok:
        placed[[LEFT_HIP_MP, RIGHT_HIP_MP]] = True
        for _, _, mp_parent, mp_child in SMPLX_LEG_BONES:  # parents precede children
            placed[mp_child] = placed[mp_parent] and usable[mp_parent] and usable[mp_child]
    return placed


def fit_full_body(landmarks: np.ndarray, validity: np.ndarray, skeleton) -> BodyFit:
    """
    Fit SMPL-X to one frame of world-coordinate landmarks with a pelvis root, spine and legs.

    Same arguments and shoulder requirement as `converter.fit_body`. Falls back to the arms-mode
    fit (`fallback=True`, legs and hips not placed) when either hip is unusable.
    """
    landmarks = np.asarray(landmarks, dtype=np.float64)
    usable = np.asarray(validity, dtype=bool) & np.isfinite(landmarks).all(axis=1)

    if not (usable[LEFT_SHOULDER_MP] and usable[RIGHT_SHOULDER_MP]):
        raise ValueError("both shoulders must be valid: they anchor the torso frame")

    pelvis = pelvis_rotation(landmarks, usable, skeleton)
    if pelvis is None:
        fit = fit_body(landmarks, validity, skeleton)
        fit.body, fit.fallback = "full", True
        return fit

    upper = _upper_torso_rotation(landmarks, usable, skeleton)
    initial = np.zeros((skeleton.num_joints, 3))
    initial[list(SPINE_JOINTS)] = spine_rotations(pelvis, upper)

    masked = np.where(usable[:, None], landmarks, np.nan)
    rotations = solve_swing_ik(
        masked,
        skeleton,
        SMPLX_ARM_BONES + SMPLX_LEG_BONES,
        global_orient=Rotation.from_matrix(pelvis).as_rotvec(),
        initial=initial,
    )
    placed = placed_full(usable, True)
    rotations = _hang_unplaced_bones(rotations, skeleton, placed)
    posed = forward_kinematics(rotations, skeleton)

    hips_obs = 0.5 * (landmarks[LEFT_HIP_MP] + landmarks[RIGHT_HIP_MP])
    hips_posed = 0.5 * (posed[LEFT_HIP_SMPLX] + posed[RIGHT_HIP_SMPLX])

    return BodyFit(
        body_pose=rotations[1:22].reshape(63).copy(),
        global_orient=rotations[0].copy(),
        transl=hips_obs - hips_posed,
        betas=np.array(getattr(skeleton, "betas", np.zeros(NUM_BETAS)), dtype=np.float64),
        placed=placed,
        body="full",
    )
