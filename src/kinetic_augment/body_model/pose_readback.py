"""
All 33 MediaPipe pose rows from a posed SMPL-X body (the full-mode readback).

Rows that have an SMPL-X joint read the posed joint (`POSE_JOINT_ROWS`): shoulders, elbows,
wrists, hips, knees and ankles, and for the pose model's three hand points per side (17-22:
pinky, index, thumb) the first pinky and index joints and the second thumb joint. The face rows
and the feet read posed surface vertices (`POSE_VERTEX_ROWS`): nose, eye centres, ears, heels
and big toes from `smplx.vertex_ids["smplx"]`, and the eye and mouth corners from the vertices
nearest the MediaPipe face-mesh corners on the rest mesh (`FACE_CORNER_VERTICES`).

Pure numpy: the caller skins only `POSE_VERTEX_IDS` (see `outputs.build_outputs`).
"""

from typing import Dict

import numpy as np

# MediaPipe pose row -> SMPL-X joint.
POSE_JOINT_ROWS: Dict[int, int] = {
    11: 16,  # left shoulder
    12: 17,  # right shoulder
    13: 18,  # left elbow
    14: 19,  # right elbow
    15: 20,  # left wrist
    16: 21,  # right wrist
    23: 1,  # left hip
    24: 2,  # right hip
    25: 4,  # left knee
    26: 5,  # right knee
    27: 7,  # left ankle
    28: 8,  # right ankle
    17: 31,  # left pinky: left_pinky1
    18: 46,  # right pinky: right_pinky1
    19: 25,  # left index: left_index1
    20: 40,  # right index: right_index1
    21: 38,  # left thumb: left_thumb2
    22: 53,  # right thumb: right_thumb2
}

# MediaPipe pose row (eye and mouth corners) -> MediaPipe face-mesh landmark at that corner.
FACE_CORNER_MESH: Dict[int, int] = {1: 362, 3: 263, 4: 133, 6: 33, 9: 291, 10: 61}

# MediaPipe pose row -> SMPL-X vertex nearest `FACE_CORNER_MESH[row]` on the neutral rest mesh.
# Computed once with the licensed neutral model (gaps 0.27-0.39 mm), checked by
# tests/test_full_readback.py::test_vertex_rows_sit_near_face_correspondence:
#
#     rest = SMPLXSkeleton("models").model.v_template.numpy().astype(np.float64)
#     corners = load_face_correspondence("models").points(rest, (362, 263, 133, 33, 291, 61))
#     ids = [int(np.linalg.norm(rest - p, axis=1).argmin()) for p in corners]
#     # -> [1369, 1195, 2518, 2447, 1702, 2819]
FACE_CORNER_VERTICES: Dict[int, int] = {
    1: 1369,  # left eye inner
    3: 1195,  # left eye outer
    4: 2518,  # right eye inner
    6: 2447,  # right eye outer
    9: 1702,  # mouth left
    10: 2819,  # mouth right
}

# MediaPipe pose row -> SMPL-X vertex. Rows 0, 2, 5, 7, 8, 29-32 are smplx.vertex_ids["smplx"]
# (nose, leye, reye, lear, rear, LHeel, RHeel, LBigToe, RBigToe).
POSE_VERTEX_ROWS: Dict[int, int] = {
    0: 9120,  # nose
    1: FACE_CORNER_VERTICES[1],
    2: 9448,  # left eye
    3: FACE_CORNER_VERTICES[3],
    4: FACE_CORNER_VERTICES[4],
    5: 9929,  # right eye
    6: FACE_CORNER_VERTICES[6],
    7: 6,  # left ear
    8: 616,  # right ear
    9: FACE_CORNER_VERTICES[9],
    10: FACE_CORNER_VERTICES[10],
    29: 8846,  # left heel
    30: 8635,  # right heel
    31: 5770,  # left foot index: big toe
    32: 8463,  # right foot index: big toe
}

# The vertices `read_pose` expects, in `POSE_VERTEX_ROWS` order.
POSE_VERTEX_IDS = np.array(list(POSE_VERTEX_ROWS.values()), dtype=int)

_JOINT_ROWS = np.array(list(POSE_JOINT_ROWS), dtype=int)
_JOINTS = np.array(list(POSE_JOINT_ROWS.values()), dtype=int)
_VERTEX_ROWS = np.array(list(POSE_VERTEX_ROWS), dtype=int)


def read_pose(joints: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """
    (33, 3) MediaPipe pose rows from posed SMPL-X `joints` (55, 3) and `vertices`
    (len(POSE_VERTEX_IDS), 3), the posed vertices `POSE_VERTEX_IDS` in that order.
    """
    joints = np.asarray(joints, dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.shape != (len(POSE_VERTEX_IDS), 3):
        raise ValueError(f"vertices must be ({len(POSE_VERTEX_IDS)}, 3), got {vertices.shape}")
    pose = np.empty((33, 3))
    pose[_JOINT_ROWS] = joints[_JOINTS]
    pose[_VERTEX_ROWS] = vertices
    return pose
