"""
Golden arms-mode outputs, captured before the full-body work.

`compute_arms_outputs()` runs today's arms-only path (body fit, synthetic and pilot-clip
outputs, camera fits, geometry mask) and returns named arrays. `tests/test_arms_mode_golden.py`
compares them with `tests/fixtures/arms_mode_golden.npz`. Regenerate the file only for an
intended change to the arms path: `python -m tests.arms_golden --write` from the repo root.
"""

import sys
from pathlib import Path
from typing import Dict

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "tests" / "fixtures" / "arms_mode_golden.npz"

# Keys that need no licensed model and no pilot clip: pure numpy, compared exactly.
NUMPY_KEYS = ("weak_camera_offset", "geometry_mask")


def compute_numpy_outputs() -> Dict[str, np.ndarray]:
    """The golden arrays that need neither SMPL-X nor the pilot clip."""
    from kinetic_augment.augmentations.tier1 import fit_weak_camera
    from kinetic_augment.body_model.face_pipeline import geometry_valid_mask

    rng = np.random.default_rng(0)
    camera = fit_weak_camera(rng.standard_normal((10, 8, 3)), rng.standard_normal((10, 8, 2)))
    mask = [
        geometry_valid_mask(bool(h), bool(b), [p0, p1], [c0, c1], [r0, r1])
        for h, b, p0, p1, c0, c1, r0, r1 in _geometry_inputs()
    ]
    return {"weak_camera_offset": camera.offset, "geometry_mask": np.array(mask)}


def _geometry_inputs():
    """Every boolean combination of the five inputs (the per-hand ones paired), 2^5 rows."""
    import itertools

    for head, body, posed, corrected, reached in itertools.product([False, True], repeat=5):
        yield head, body, posed, posed, corrected, corrected, reached, reached


def compute_arms_outputs() -> Dict[str, np.ndarray]:
    """All golden arrays. Needs SMPL-X, MANO and the pilot clip 01991."""
    from kinetic_augment.augmentations.outputs import build_outputs
    from kinetic_augment.augmentations.scene import fit_clip_camera
    from kinetic_augment.body_model.converter import fit_body
    from kinetic_augment.body_model.hand_observations import load_hand_clip
    from tests.clip_fixtures import (
        REAL_CLIP,
        get_skeleton,
        real_clip,
        signing_span,
        synthetic_clip,
    )

    skeleton = get_skeleton()
    out = compute_numpy_outputs()

    hands = load_hand_clip(Path(f"{REAL_CLIP}_hands.npz"))
    pose = np.asarray(hands.pose_world)[:30]
    visible = np.asarray(hands.pose_visibility)[:30] >= 0.5
    fits = [fit_body(pose[i], visible[i], skeleton) for i in range(len(pose))]
    out["fit_body_pose"] = np.stack([f.body_pose for f in fits])
    out["fit_global_orient"] = np.stack([f.global_orient for f in fits])
    out["fit_transl"] = np.stack([f.transl for f in fits])
    out["fit_placed"] = np.stack([f.placed for f in fits])

    synthetic = build_outputs(synthetic_clip(), skeleton)
    out["synthetic_pose_world"] = synthetic.pose_world
    out["synthetic_hands_world"] = synthetic.hands_world
    out["synthetic_pose_image"] = synthetic.pose_image

    clip, hands, _ = real_clip()
    real = build_outputs(clip, skeleton)
    camera = fit_clip_camera(clip, hands, skeleton, frames=signing_span(hands))
    out["real_rotations"] = clip.rotations
    out["real_transl"] = clip.transl
    out["real_hand_valid"] = clip.hand_valid
    out["real_pose_world"] = real.pose_world
    out["real_camera_scale"] = np.asarray(camera.scale)
    out["real_camera_offset"] = camera.offset
    return out


if __name__ == "__main__":
    if "--write" not in sys.argv:
        sys.exit("pass --write to regenerate tests/fixtures/arms_mode_golden.npz")
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GOLDEN, **compute_arms_outputs())
    print(f"wrote {GOLDEN}")
