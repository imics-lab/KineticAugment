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
  4. Translation by least squares over the two shoulders and the hip centre.
  5. Neck and head from the nose and the ears (else the eyes), coarsely (`coarse_head`): the face
     rows are flagged `BodyFit.coarse`, never `placed`.

Without both hips the pelvis frame is undefined, so the fit falls back to arms mode (still with the
coarse head) and says so (`BodyFit.fallback`). Heels are not fitted -- no bone runs to them -- so they are never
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

NECK_JOINT, HEAD_JOINT = 12, 15
SPINE_JOINTS = (3, 6, 9)
SPINE_SHARES = (1 / 3, 1 / 3, 1 / 3)

# Bounds on the pelvis-tilt refinement in `pelvis_rotation`.
PELVIS_TILT_MAX_ITER = 50
PELVIS_TILT_TOL = 1e-10  # radians
# The tilt about the hip axis is read from the chord's part across that axis. Below this sine of the
# chord-to-axis angle (about 11.5 deg) the tilt is not measurable and the pelvis frame is refused.
# The ETRI sample clips stay above 0.8.
PELVIS_CHORD_MIN_SIN = 0.2

# Landmark pairs that fix the head's rotation about the nose: ears first, then eyes. Each entry is
# (left MediaPipe index, right MediaPipe index, skeleton attribute holding the rest points).
COARSE_HEAD_PAIRS = ((7, 8, "rest_ears"), (2, 5, "rest_eyes"))
NOSE_MP = 0
COARSE_ROWS = slice(0, 11)  # nose, eyes, ears, mouth: the face landmarks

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
    Root rotation from the pelvis: (3, 3), or None when either hip (or shoulder) is unusable,
    when the hip-centre -> shoulder-midpoint chord runs within `PELVIS_CHORD_MIN_SIN` of the hip
    axis (no tilt to measure), or when the tilt refinement does not converge. None makes
    `fit_full_body` fall back to arms mode, which `BodyFit.fallback` records.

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
    length = np.linalg.norm(observed)
    observed = observed - axis * axis.dot(observed)
    if np.linalg.norm(observed) <= PELVIS_CHORD_MIN_SIN * length:
        return None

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
            return pelvis
    return None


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


def coarse_head(landmarks, usable, rotations, transl, skeleton):
    """
    Neck and head local axis-angle (each (3,)) from the pose landmarks alone, or None.

    The head's world rotation is the one carrying the rest ear (else eye) pair and nose onto the
    observed ones (`torso_rotation` with the nose as apex). It is split into neck and head by
    `head_converter.split_neck_head`, using the ear midpoint when both ears are usable. The nose
    and one complete pair are required, otherwise None. `rotations` ((55, 3)) and `transl` are
    the body fit's; their neck and head entries are ignored.
    """
    from kinetic_augment.body_model.head_converter import split_neck_head

    usable = np.asarray(usable, dtype=bool)
    if not usable[NOSE_MP]:
        return None
    for left, right, attribute in COARSE_HEAD_PAIRS:
        if usable[left] and usable[right]:
            break
    else:
        return None
    rest_pair = getattr(skeleton, attribute)
    try:
        head_world = torso_rotation(
            rest_pair[0],
            rest_pair[1],
            landmarks[left],
            landmarks[right],
            rest_apex=skeleton.rest_nose,
            obs_apex=landmarks[NOSE_MP],
        )
    except ValueError:  # coincident points: no axis
        return None
    ears = COARSE_HEAD_PAIRS[0]
    ears_ok = usable[ears[0]] and usable[ears[1]]
    split = split_neck_head(
        rotations,
        transl,
        skeleton,
        skeleton.rest_ears.mean(axis=0),
        head_world,
        0.5 * (landmarks[ears[0]] + landmarks[ears[1]]) if ears_ok else None,
    )
    return split.neck, split.head


def _with_coarse_head(fit: BodyFit, landmarks, usable, skeleton) -> BodyFit:
    """`fit` with neck and head written in and flagged coarse, when `coarse_head` can fit them."""
    rotations = np.zeros((skeleton.num_joints, 3))
    rotations[0] = fit.global_orient
    rotations[1:22] = np.asarray(fit.body_pose).reshape(21, 3)
    result = coarse_head(landmarks, usable, rotations, fit.transl, skeleton)
    if result is None:
        return fit
    neck, head = result
    body_pose = np.array(fit.body_pose, dtype=np.float64)
    body_pose[(NECK_JOINT - 1) * 3 : NECK_JOINT * 3] = neck
    body_pose[(HEAD_JOINT - 1) * 3 : HEAD_JOINT * 3] = head
    fit.body_pose = body_pose
    if fit.coarse is None:
        fit.coarse = np.zeros(33, dtype=bool)
    fit.coarse[COARSE_ROWS] = True
    return fit


def fit_full_body(landmarks: np.ndarray, validity: np.ndarray, skeleton) -> BodyFit:
    """
    Fit SMPL-X to one frame of world-coordinate landmarks with a pelvis root, spine and legs.

    Same arguments and shoulder requirement as `converter.fit_body`. Falls back to the arms-mode
    fit (`fallback=True`, legs and hips not placed) when either hip is unusable or the pelvis
    tilt cannot be measured (`pelvis_rotation`).
    """
    landmarks = np.asarray(landmarks, dtype=np.float64)
    usable = np.asarray(validity, dtype=bool) & np.isfinite(landmarks).all(axis=1)

    if not (usable[LEFT_SHOULDER_MP] and usable[RIGHT_SHOULDER_MP]):
        raise ValueError("both shoulders must be valid: they anchor the torso frame")

    pelvis = pelvis_rotation(landmarks, usable, skeleton)
    if pelvis is None:
        fit = fit_body(landmarks, validity, skeleton)
        fit.body, fit.fallback = "full", True
        return _with_coarse_head(fit, landmarks, usable, skeleton)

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

    # Least squares over the two shoulders and the hip centre (equal weights): when MediaPipe's
    # torso is not the body's length, the gap is shared rather than all put on the arms.
    hips_obs = 0.5 * (landmarks[LEFT_HIP_MP] + landmarks[RIGHT_HIP_MP])
    hips_posed = 0.5 * (posed[LEFT_HIP_SMPLX] + posed[RIGHT_HIP_SMPLX])
    transl = np.mean(
        [
            landmarks[LEFT_SHOULDER_MP] - posed[LEFT_SHOULDER_SMPLX],
            landmarks[RIGHT_SHOULDER_MP] - posed[RIGHT_SHOULDER_SMPLX],
            hips_obs - hips_posed,
        ],
        axis=0,
    )

    fit = BodyFit(
        body_pose=rotations[1:22].reshape(63).copy(),
        global_orient=rotations[0].copy(),
        transl=transl,
        betas=np.array(getattr(skeleton, "betas", np.zeros(NUM_BETAS)), dtype=np.float64),
        placed=placed,
        body="full",
    )
    return _with_coarse_head(fit, landmarks, usable, skeleton)
