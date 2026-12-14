#!/usr/bin/env python3
"""
CORE4D body fit scored against ground truth, with the ETRI body corrections B1 to B3.

Run from the repo root (main venv, after `run_landmarks.py`):
    PYTHONPATH=src .venv/bin/python scripts/core4d/body_fit.py [--views ID ...] [--refit]
        [--no-media] [--root data/core4d]

Per view: `etri.build_etri_clip(inputs, models, body="full")` and `body="arms"` on the crop landmarks
(Hands23 is not used, so the contact track is empty); the caches go to
``experiments/body/<view>_full.npz`` and ``<view>_arms.npz`` (`etri.save_cache`). Corrections are
applied to the full-mode fit with the apply functions and settings of
``scripts/adl_objects/body_corrections.py`` (imported, so the ETRI script is untouched): B1 one-euro
and Savitzky-Golay, B2 head clamp, B3 floor pin. ``b3_foot_pin_gtup`` is the same pin with the
floor's up vector taken from the camera calibration instead of the default (0, -1, 0): the
calibrated cameras pitch 30 to 40 degrees, past the 30 degree tilt limit of the floor search.

Frames and frame: GT joints are in the camera frame (OpenCV axes), the frame MediaPipe world
landmarks and the fit already use (levelling GT to gravity raised the MediaPipe error, see the
report). Scoring frames are those where the full and arms fits both exist, all 12 mapped MediaPipe
pose world landmarks are finite, the frame is not flagged wrong-person, and GT is finite. Errors are
in mm, root-relative (each skeleton's mid-hip subtracted) and PA (per-frame similarity Procrustes,
aligned on the joint set named in the table).

Joint sets: P8 = shoulders, elbows, wrists and hips (MediaPipe, arms mode and full mode all give
these); P12 = P8 plus knees and ankles (MediaPipe and full); P22 = the 22 body joints (fits only).

Verdicts (full mode, P22 root-relative MPJPE pooled over every comparison frame): ``works`` when
MPJPE rises by at most 1 mm and the correction's own target improves; ``fails`` when it rises by
more than 3 mm or the target does not improve; otherwise ``needs owner review``. Targets: B1
acceleration error vs GT (root-relative joints, mean ||a_fit - a_GT||, m/s^2), B2 head-group error
(joints 12 and 15), B3 foot-skate error vs GT (|fit skate - GT skate| in mm per frame on GT stance
frames, GT foot joints under 2 cm/s, in the plane perpendicular to the calibrated up vector).

Outputs: ``experiments/body/metrics.json``, ``<view>_scores.pkl`` (error arrays, for reruns), review
videos ``experiments/body/review_<b1|b2|b3>.mp4`` (the two views with the largest effect, one after
the other: GT mesh | fit without | fit with, projected into the camera image).
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adl_objects"))

import body_corrections as bc  # noqa: E402

from kinetic_augment.augmentations import body_fix as bf  # noqa: E402
from kinetic_augment.augmentations import core4d, etri  # noqa: E402
from kinetic_augment.augmentations.outputs import build_outputs  # noqa: E402
from kinetic_augment.body_model.face_pipeline import load_face_models  # noqa: E402

GT_STANCE_SPEED = 0.02  # m/s: GT foot joints moving less than 2 cm/s are in stance
ARM_BAR_MM = 10.0
WORKS_MM, FAILS_MM = 1.0, 3.0
FEET = (10, 11)
SETS = {
    "P8": [1, 2, 16, 17, 18, 19, 20, 21],
    "P12": [1, 2, 4, 5, 7, 8, 16, 17, 18, 19, 20, 21],
    "P22": list(range(22)),
}
GROUPS = {
    "arms": [16, 17, 18, 19, 20, 21],
    "legs": [1, 2, 4, 5, 7, 8],
    "spine": [0, 3, 6, 9],
    "head": [12, 15],
    "feet": [10, 11],
}
METHODS = [
    "mediapipe",
    "arms",
    "full",
    "b1_one_euro",
    "b1_savgol",
    "b2_head_clamp",
    "b3_foot_pin",
    "b3_foot_pin_gtup",
]
VARIANTS = METHODS[3:]
CORRECTION = {
    "b1_one_euro": "B1",
    "b1_savgol": "B1",
    "b2_head_clamp": "B2",
    "b3_foot_pin": "B3",
    "b3_foot_pin_gtup": "B3",
}
FRAME_W, FRAME_H = 1920, 1080


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class FitCtx(bc.Ctx):
    """The attributes `body_corrections.apply_b*` read, for a fit that is not an ETRI clip."""

    def __init__(self, models, clip):
        self.models = models
        self.skeleton = models.skeleton
        self.parents = np.asarray(models.skeleton.parents)[:55].astype(int)
        self.clip = clip
        self.fps = float(clip.fps)


def apply_b3_up(ctx, rot, transl, up):
    """`body_corrections.apply_b3` with the floor's up vector given instead of (0, -1, 0)."""
    pos, _ = ctx.joints(rot, transl)
    n, d = bf.fit_floor(bf.lowest_points(pos, up=up), up=up)
    feet = pos[:, list(bf.FOOT_BALLS)]
    stance = np.stack(
        [bf.stance_mask(feet[:, s], bf.heights(feet[:, s], n, d), ctx.fps) for s in range(2)], 1
    )
    return rot, bf.pin_feet(transl, feet, stance, n, d), stance


def level_up(w2c):
    """World up (+y in CORE4D's world) in the camera frame."""
    return w2c[:3, :3] @ np.array([0.0, 1.0, 0.0])


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------
def to_joints(pos):
    """(T, 55, 3) FK joints, body joints only, as (T, 22, 3)."""
    return np.asarray(pos)[:, :22]


def mp_joints(pose_world):
    """MediaPipe world landmarks as (T, 22, 3) SMPL-X joint slots (NaN where there is none)."""
    out = np.full((len(pose_world), 22, 3), np.nan)
    for mp_id, j in core4d.MP_TO_SMPLX.items():
        out[:, j] = np.asarray(pose_world, dtype=np.float64)[:, mp_id]
    return out


def errors(pred, gt):
    """
    Root-relative, per-set PA and per-set rotation-only errors, each (T, 22) with NaN outside the
    set (mm), plus the per-set rotation angle (T,) degrees. Rotation-only = rigid rotation about
    the mid-hip per frame, no scale: it separates global orientation error from pose error.
    """
    root = core4d.mpjpe_root_relative(pred, gt)
    pa, rot, ang = {}, {}, {}
    for name, ids in SETS.items():
        e = np.full(root.shape, np.nan)
        e[:, ids] = core4d.pa_mpjpe(pred[:, ids], gt[:, ids])  # NaN frames give NaN
        pa[name] = e
        e = np.full(root.shape, np.nan)
        e[:, ids], ang[name] = core4d.rotation_aligned_mpjpe(pred[:, ids], gt[:, ids])
        rot[name] = e
    return root, pa, rot, ang


def acceleration_error(pred, gt, fps, ok):
    """Mean ||a_fit - a_GT|| (m/s^2) of root-relative joints over frames with t-1, t, t+1 in ``ok``."""

    def rel(x):
        return x - x[:, list(core4d.MID_HIP)].mean(axis=1, keepdims=True)

    p, g = rel(pred), rel(gt)
    a_p = (p[2:] - 2 * p[1:-1] + p[:-2]) * fps**2
    a_g = (g[2:] - 2 * g[1:-1] + g[:-2]) * fps**2
    use = ok[2:] & ok[1:-1] & ok[:-2]
    d = np.linalg.norm(a_p - a_g, axis=-1)[use]
    return d.reshape(-1)


def skate_steps(pos, stance, n):
    """In-plane foot displacement (mm) between consecutive stance frames, both feet pooled."""
    steps = []
    for s in range(pos.shape[1]):
        both = stance[1:, s] & stance[:-1, s]
        move = pos[1:, s] - pos[:-1, s]
        move = move - (move @ n)[:, None] * n
        steps.append(np.linalg.norm(move[both], axis=-1))
    steps = np.concatenate(steps) * 1000.0
    return steps[np.isfinite(steps)]


def gt_stance(gt_feet, fps, ok):
    """GT stance (T, 2): foot joint speed under 2 cm/s in a run of 5 frames, on scored frames."""
    st = np.stack(
        [
            bf.stance_mask(
                gt_feet[:, s],
                np.zeros(len(gt_feet)),
                fps,
                speed_max=GT_STANCE_SPEED,
                height_max=np.inf,
            )
            for s in range(2)
        ],
        axis=1,
    )
    return st & ok[:, None]


# --------------------------------------------------------------------------------------------
# One view
def method_positions(ctx, ctx_a, up_cam, mp_world):
    """
    Per-method joint positions, as `score_view` scores them: ``(var, pos, touched)``. ``var`` maps
    each full-mode variant to its (rotations, transl); ``pos`` maps every method in ``METHODS`` to
    (T, 22, 3) camera-frame joints (MediaPipe from ``mp_world``, arms from ``ctx_a``); ``touched``
    is the B2 head-clamp mask. ``ctx`` / ``ctx_a`` are the full / arms-mode `FitCtx`.
    """
    r0, t0 = ctx.clip.rotations, ctx.clip.transl
    var = {"full": (r0, t0)}
    var["b1_one_euro"] = bc.apply_b1(ctx, r0, t0, "one_euro")
    var["b1_savgol"] = bc.apply_b1(ctx, r0, t0, "savgol")
    r2, tr2, touched = bc.apply_b2(ctx, r0, t0)
    var["b2_head_clamp"] = (r2, tr2)
    var["b3_foot_pin"] = bc.apply_b3(ctx, r0, t0)[:2]
    var["b3_foot_pin_gtup"] = apply_b3_up(ctx, r0, t0, up_cam)[:2]
    pos = {m: to_joints(ctx.joints(*rt)[0]) for m, rt in var.items()}
    pos["arms"] = to_joints(ctx_a.joints(ctx_a.clip.rotations, ctx_a.clip.transl)[0])
    pos["mediapipe"] = mp_joints(np.asarray(mp_world, dtype=np.float64))
    return var, pos, touched


# --------------------------------------------------------------------------------------------
def fit_view(view, root, models, out_dir):
    """Fit both modes, write the caches and return the objects scoring and rendering need."""
    vid = view["id"]
    exp = Path(root) / "experiments"
    t0 = time.time()
    inputs = etri.load_etri_inputs(vid, exp / "landmarks", exp / "no_hands23")
    fits = {}
    for body in ("full", "arms"):
        clip, result = etri.build_etri_clip(inputs, models, body)
        outputs = build_outputs(clip, models.skeleton)
        etri.save_cache(Path(out_dir) / f"{vid}_{body}.npz", clip, outputs, result)
        fits[body] = (clip, result, outputs)
    return inputs, fits, time.time() - t0


def score_view(view, root, models, out_dir, refit):
    vid = view["id"]
    exp = Path(root) / "experiments"
    pkl = Path(out_dir) / f"{vid}_scores.pkl"
    if pkl.exists() and not refit:
        return pickle.loads(pkl.read_bytes())
    p, c = view["person"] - 1, view["camera"]
    date = view["sequence"].split("/")[0]
    gt_all = np.load(exp / "gt" / f"{view['sequence'].replace('/', '_')}.npz")
    gt = gt_all[f"c{c}_joints_cam"][:, p]  # (T, 55, 3) camera frame
    cams = core4d.load_cameras(root, date)
    up_cam = level_up(cams[c][1])
    flagged = json.loads((exp / "landmarks" / f"{vid}_wrong_person.json").read_text())

    inputs, fits, fit_s = fit_view(view, root, models, out_dir)
    (clip, result, out_f), (clip_a, _, out_a) = fits["full"], fits["arms"]
    T = len(gt)
    assert len(clip.body_ok) == T == len(result.frames), (len(clip.body_ok), T)
    ctx = FitCtx(models, clip)
    ctx_a = FitCtx(models, clip_a)
    fps = float(clip.fps)
    r0, t0 = clip.rotations, clip.transl
    mp_world = np.asarray(inputs.hands.pose_world, dtype=np.float64)
    var, pos, touched = method_positions(ctx, ctx_a, up_cam, mp_world)
    gt22 = gt[:, :22]

    flag = np.zeros(T, bool)
    flag[flagged["flagged_frames"]] = True
    ok = (
        ~flag
        & clip.body_ok
        & clip_a.body_ok
        & np.isfinite(pos["mediapipe"][:, SETS["P12"]]).all(axis=(1, 2))
        & np.isfinite(gt22).all(axis=(1, 2))
        & np.isfinite(pos["full"]).all(axis=(1, 2))
        & np.isfinite(pos["arms"]).all(axis=(1, 2))
    )
    res = {
        "view": vid,
        "T": T,
        "fps": fps,
        "flagged": int(flag.sum()),
        "scored": int(ok.sum()),
        "fit_wall_s": fit_s,
        "head_clamp_touched": int(touched.sum()),
        "up_cam": up_cam.tolist(),
        "pitch_deg": float(np.degrees(np.arccos(-up_cam[1]))),
    }
    root_e, pa_e, rot_e, rot_a = {}, {}, {}, {}
    for m in METHODS:
        r, pa, rot, ang = errors(pos[m], gt22)
        root_e[m] = np.where(ok[:, None], r, np.nan)
        pa_e[m] = {k: np.where(ok[:, None], v, np.nan) for k, v in pa.items()}
        rot_e[m] = {k: np.where(ok[:, None], v, np.nan) for k, v in rot.items()}
        rot_a[m] = {k: np.where(ok, v, np.nan) for k, v in ang.items()}
    res["root_err"], res["pa_err"], res["rot_err"], res["rot_angle"] = root_e, pa_e, rot_e, rot_a
    # targets
    res["acc_err"] = {m: acceleration_error(pos[m], gt22, fps, ok) for m in ["full"] + VARIANTS}
    feet = {m: pos[m][:, list(FEET)] for m in ["full"] + VARIANTS}
    gt_feet = gt22[:, list(FEET)]
    st = gt_stance(gt_feet, fps, ok)
    res["gt_stance_frames"] = int(st.sum())
    res["skate_steps_gt"] = skate_steps(gt_feet, st, up_cam)
    res["skate_steps"] = {m: skate_steps(feet[m], st, up_cam) for m in feet}
    # the ETRI arm bar's own definition: world error of rows 11-16 against the MediaPipe input
    frames = np.asarray(result.frames)
    common = (
        etri.row_mask(out_f, inputs, etri.ARM_BAR_ROWS, frames)
        & etri.row_mask(out_a, inputs, etri.ARM_BAR_ROWS, frames)
        & ok[:, None]
    )
    res["arm_vs_input"] = {
        "full": etri.arm_world_errors(out_f, inputs, frames, extra_mask=common) * 1000.0,
        "arms": etri.arm_world_errors(out_a, inputs, frames, extra_mask=common) * 1000.0,
    }
    # effect of each correction: mean joint displacement against the raw full fit, mm
    res["effect_mm"] = {
        m: (
            float(np.nanmean(np.linalg.norm(pos[m] - pos["full"], axis=-1)[ok]) * 1000.0)
            if ok.any()
            else 0.0
        )
        for m in VARIANTS
    }
    # why B3 does or does not act: the fit's own stance frames (what `apply_b3` pins) against GT's
    raw_pos = ctx.joints(r0, t0)[0]
    fit_st = ctx.stance(raw_pos, *bf.fit_floor(bf.lowest_points(raw_pos)))
    res["fit_stance_frames"] = int(fit_st.sum())
    res["fit_stance_on_gt_stance"] = int((fit_st & st).sum())
    res["b3_frames_moved"] = {
        m: int((np.linalg.norm(var[m][1] - t0, axis=-1) > 1e-4).sum())
        for m in ("b3_foot_pin", "b3_foot_pin_gtup")
    }
    res["fit_foot_root_motion_m"] = float(
        np.nanmedian(np.linalg.norm(t0 - np.nanmedian(t0, 0), axis=-1))
    )
    res["floor_n_default"] = [float(x) for x in bf.fit_floor(bf.lowest_points(pos["full"]))[0]]
    pkl.write_bytes(pickle.dumps(res))
    return res


# --------------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------------
def pooled(results, key, method, joints, kind="root", pa_set=None):
    """All (frame, joint) samples of ``joints`` over every view, as a flat array."""
    out = []
    for r in results:
        if kind == "root":
            e = r["root_err"][method]
        else:
            e = r["pa_err" if kind == "pa" else "rot_err"][method][pa_set]
        out.append(e[:, joints].reshape(-1))
    v = np.concatenate(out)
    return v[np.isfinite(v)]


def stat(v):
    return (
        {"mean": float(np.mean(v)), "median": float(np.median(v)), "n": int(len(v))}
        if len(v)
        else {"mean": None, "median": None, "n": 0}
    )


def group_table(results):
    """method -> group/set -> {root: stat, pa: stat} for the groups that method supplies."""
    table = {}
    supplies = {"mediapipe": ["arms", "legs"], "arms": ["arms"]}
    for m in METHODS:
        groups = supplies.get(m, list(GROUPS))
        table[m] = {}
        for g in groups:
            ids = GROUPS[g]
            # PA alignment set: the smallest named set that holds the group for every method shown
            pa_set = "P8" if g == "arms" else ("P12" if g == "legs" else "P22")
            table[m][g] = {
                "root": stat(pooled(results, None, m, ids)),
                "pa": stat(pooled(results, None, m, ids, "pa", pa_set)),
                "rot_only": stat(pooled(results, None, m, ids, "rot", pa_set)),
                "pa_aligned_on": pa_set,
            }
        sets = {"mediapipe": ["P8", "P12"], "arms": ["P8"]}.get(m, ["P8", "P12", "P22"])
        for s in sets:
            table[m][s] = {
                "root": stat(pooled(results, None, m, SETS[s])),
                "pa": stat(pooled(results, None, m, SETS[s], "pa", s)),
                "rot_only": stat(pooled(results, None, m, SETS[s], "rot", s)),
                "pa_aligned_on": s,
            }
    return table


def arm_bar(results):
    """Full minus arms median arm error (mm), against GT and against the MediaPipe input."""
    gt_full = np.median(pooled(results, None, "full", GROUPS["arms"]))
    gt_arms = np.median(pooled(results, None, "arms", GROUPS["arms"]))
    vi_f = np.concatenate([r["arm_vs_input"]["full"] for r in results])
    vi_a = np.concatenate([r["arm_vs_input"]["arms"] for r in results])
    out = {
        "vs_input_full_median_mm": float(np.median(vi_f)),
        "vs_input_arms_median_mm": float(np.median(vi_a)),
        "vs_input_delta_mm": float(np.median(vi_f) - np.median(vi_a)),
        "holds_vs_input": bool(np.median(vi_f) - np.median(vi_a) <= ARM_BAR_MM),
        "vs_gt_full_median_mm": float(gt_full),
        "vs_gt_arms_median_mm": float(gt_arms),
        "vs_gt_delta_mm": float(gt_full - gt_arms),
        "limit_mm": ARM_BAR_MM,
        "holds_vs_gt": bool(gt_full - gt_arms <= ARM_BAR_MM),
    }
    return out


def verdicts(results):
    base_root = pooled(results, None, "full", SETS["P22"]).mean()
    base_rot = pooled(results, None, "full", SETS["P22"], "rot", "P22").mean()
    out = {}
    for m in VARIANTS:
        d_root = float(pooled(results, None, m, SETS["P22"]).mean() - base_root)
        if m.startswith("b1"):
            acc0 = np.concatenate([r["acc_err"]["full"] for r in results])
            acc1 = np.concatenate([r["acc_err"][m] for r in results])
            if not len(acc0):
                target = {
                    "name": "acceleration error vs GT (m/s^2)",
                    "improves": None,
                    "note": "no three consecutive scored frames",
                }
            else:
                a0, a1 = acc0.mean(), acc1.mean()
                target = {
                    "name": "acceleration error vs GT (m/s^2)",
                    "raw": float(a0),
                    "fixed": float(a1),
                    "improves": bool(a1 < a0),
                }
        elif m.startswith("b2"):
            h0 = pooled(results, None, "full", GROUPS["head"]).mean()
            h1 = pooled(results, None, m, GROUPS["head"]).mean()
            target = {
                "name": "head-group root-relative MPJPE (mm)",
                "raw": float(h0),
                "fixed": float(h1),
                "improves": bool(h1 < h0),
            }
        else:
            gt_s = np.concatenate([r["skate_steps_gt"] for r in results])
            s0 = np.concatenate([r["skate_steps"]["full"] for r in results])
            s1 = np.concatenate([r["skate_steps"][m] for r in results])
            if not len(gt_s):
                target = {
                    "name": "foot skate error vs GT (mm/frame)",
                    "improves": None,
                    "note": "no GT stance frames",
                }
            else:
                e0, e1 = abs(s0.mean() - gt_s.mean()), abs(s1.mean() - gt_s.mean())
                target = {
                    "name": "foot skate error vs GT (mm/frame)",
                    "gt_skate": float(gt_s.mean()),
                    "raw_skate": float(s0.mean()),
                    "fixed_skate": float(s1.mean()),
                    "raw_error": float(e0),
                    "fixed_error": float(e1),
                    "steps": int(len(gt_s)),
                    "improves": bool(e1 < e0),
                }
        improves = target.get("improves")
        if improves is None:
            verdict = "n/a (no data)"
        elif d_root > FAILS_MM or not improves:
            verdict = "fails"
        elif d_root <= WORKS_MM:
            verdict = "works"
        else:
            verdict = "needs owner review"
        d_rot = float(pooled(results, None, m, SETS["P22"], "rot", "P22").mean() - base_rot)
        reason = "P22 root-relative MPJPE %+.2f mm (rotation-only %+.2f mm); target: %s" % (
            d_root,
            d_rot,
            target["name"],
        )
        if improves is not None and "raw" in target:
            reason += " %.2f -> %.2f" % (target["raw"], target["fixed"])
        if m.startswith("b3"):
            reason += (
                "; the MPJPE-does-not-rise half is vacuous for B3 (root-relative MPJPE ignores "
                "translation and B3 edits only translation); the skate gain %s is nominal"
                % (
                    "%.1f -> %.1f mm/frame" % (target["raw_error"], target["fixed_error"])
                    if "raw_error" in target
                    else "n/a"
                )
            )
        out[m] = {
            "correction": CORRECTION[m],
            "p22_root_mpjpe_delta_mm": d_root,
            "p22_rotation_only_mpjpe_delta_mm": d_rot,
            "target": target,
            "verdict": verdict,
            "reason": reason,
        }
    return out


def angle_summary(results, method="mediapipe", aset="P12"):
    """Per-view median rotation (degrees) of the rotation-only alignment, and its spread."""
    per = {}
    for r in results:
        v = r["rot_angle"][method][aset]
        if np.isfinite(v).any():
            per[r["view"]] = float(np.nanmedian(v))
    vals = np.array(list(per.values()))
    return {
        "per_view_median_deg": per,
        "median_of_views_deg": float(np.median(vals)) if len(vals) else None,
        "min_deg": float(vals.min()) if len(vals) else None,
        "max_deg": float(vals.max()) if len(vals) else None,
    }


def per_view_rows(results):
    """Per view: counts, the full group table (every method, root / PA / rotation-only), the
    corrections' deltas and targets, and the rotation angles."""
    rows = []
    for r in results:
        row = {
            "view": r["view"],
            "frames": r["T"],
            "flagged": r["flagged"],
            "scored": r["scored"],
            "camera_pitch_deg": round(r["pitch_deg"], 1),
            "head_clamp_frames_touched": r["head_clamp_touched"],
            "gt_stance_frames": r["gt_stance_frames"],
        }
        if r["scored"] > 0:
            row["groups"] = group_table([r])
            row["corrections"] = verdicts([r])
            row["median_rotation_deg"] = {
                m: {k: _num(np.nanmedian(v)) for k, v in r["rot_angle"][m].items()}
                for m in ("mediapipe", "arms", "full")
            }
        rows.append(row)
    return rows


def _num(x):
    return float(x) if np.isfinite(x) else None


def excluded_views(results):
    out = []
    for r in results:
        if r["scored"] == 0:
            out.append(
                {
                    "view": r["view"],
                    "reason": "no scored frame: %d of %d frames flagged wrong-person"
                    % (r["flagged"], r["T"]),
                }
            )
    return out


# --------------------------------------------------------------------------------------------
# Review videos
# --------------------------------------------------------------------------------------------
def render_review(view, root, models, out_dir, method, tag, writer, gt_seq):
    """Append one view's frames (GT | fit without | fit with) to an open ffmpeg writer."""
    exp = Path(root) / "experiments"
    vid = view["id"]
    p, c = view["person"] - 1, view["camera"]
    inputs = etri.load_etri_inputs(vid, exp / "landmarks", exp / "no_hands23")
    clip, result = etri.build_etri_clip(inputs, models, "full")
    ctx = FitCtx(models, clip)
    r0, t0 = clip.rotations, clip.transl
    if method.startswith("b1"):
        rt = bc.apply_b1(ctx, r0, t0, "one_euro" if method == "b1_one_euro" else "savgol")
    elif method == "b2_head_clamp":
        rt = bc.apply_b2(ctx, r0, t0)[:2]
    else:
        rt = bc.apply_b3(ctx, r0, t0)[:2]
    date = view["sequence"].split("/")[0]
    K, w2c = core4d.load_cameras(root, date)[c]
    verts = core4d.to_camera(gt_seq["persons"][p]["vertices"], w2c)
    uv = np.stack(
        [
            K[0, 0] * verts[..., 0] / verts[..., 2] + K[0, 2],
            K[1, 1] * verts[..., 1] / verts[..., 2] + K[1, 2],
        ],
        axis=-1,
    )
    faces = models.skeleton.model.faces.astype(np.int64)
    crop = json.loads((exp / "crops" / f"{vid}_crop.json").read_text())
    boxes = crop["boxes_xyxy"]
    vf = crop["video_frames"]
    flagged = set(
        json.loads((exp / "landmarks" / f"{vid}_wrong_person.json").read_text())["flagged_frames"]
    )
    cap = cv2.VideoCapture(str(Path(root) / view["sequence"] / f"camera{c}" / "color.mp4"))
    pos, frame = -1, None
    bc.PANEL = 640
    for t, f in enumerate(vf):
        while pos < f:
            ok, img = cap.read()
            pos, frame = pos + 1, img
        x0, y0, x1, _ = boxes[t]
        side = float(x1 - x0)
        box = (float(x0), float(y0), side)
        k = bc.PANEL / side
        left = cv2.resize(
            frame[int(y0) : int(y0 + side), int(x0) : int(x0 + side)], (bc.PANEL, bc.PANEL)
        )
        left = bc.shade(left, (uv[t] - [x0, y0]) * k, verts[t], faces, 0.55, (230, 200, 120))
        bc.label(left, "GT mesh  %s  frame %d" % (vid, t))
        a = bc.panel(ctx, frame, r0, t0, t, box, "without %s" % tag, (150, 170, 200), None, faces)
        b = bc.panel(
            ctx, frame, rt[0], rt[1], t, box, "with %s" % tag, (170, 205, 130), None, faces
        )
        if t in flagged:
            for img_ in (a, b):
                bc.label(img_, "wrong person: excluded", y=bc.PANEL - 12, scale=0.55)
        writer.stdin.write(np.concatenate([left, a, b], axis=1).tobytes())
    cap.release()


def open_writer(path, fps):
    return bc.open_ffmpeg(path, fps, (3 * 640, 640))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="data/core4d")
    ap.add_argument("--views", nargs="*")
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--no-media", action="store_true")
    ap.add_argument("--model-dir", default="models")
    args = ap.parse_args()
    root = Path(args.root)
    out_dir = root / "experiments" / "body"
    out_dir.mkdir(parents=True, exist_ok=True)
    views = json.loads((root / "experiments" / "gt" / "views.json").read_text())
    if args.views:
        views = [v for v in views if v["id"] in args.views]
    models = load_face_models(args.model_dir)
    t_all = time.time()
    results = []
    for v in views:
        t0 = time.time()
        r = score_view(v, root, models, out_dir, args.refit)
        results.append(r)
        log(
            "%s: scored %d/%d frames (flagged %d), fit %.1f s, total %.1f s"
            % (r["view"], r["scored"], r["T"], r["flagged"], r["fit_wall_s"], time.time() - t0)
        )
    live = [r for r in results if r["scored"] > 0]
    metrics = {
        "views": per_view_rows(results),
        "views_excluded": excluded_views(results),
        "views_scored": len(live),
        "mediapipe_rotation_vs_gt_P12": angle_summary(live),
        "full_rotation_vs_gt_P12": angle_summary(live, "full"),
        "notes": [
            "The ~180 mm root-relative error of the MediaPipe input is mostly global orientation "
            "and depth error, not pose: PA (similarity) and rotation-only (rigid rotation about the "
            "mid-hip, no scale) errors are the pose-only numbers; the per-view median rotation "
            "angle of MediaPipe vs GT is in mediapipe_rotation_vs_gt_P12.",
            "B3 edits only translation, so root-relative MPJPE cannot rise: the 'MPJPE does not "
            "rise' half of its verdict is vacuous; its skate gain is nominal.",
        ],
        "frames_scored": int(sum(r["scored"] for r in results)),
        "frames_flagged": int(sum(r["flagged"] for r in results)),
        "frames_total": int(sum(r["T"] for r in results)),
        "groups": group_table(live),
        "arm_bar": arm_bar(live),
        "gt_stance_frames": int(sum(r["gt_stance_frames"] for r in live)),
        "gt_skate_mm_per_frame": (
            float(np.concatenate([r["skate_steps_gt"] for r in live]).mean())
            if sum(len(r["skate_steps_gt"]) for r in live)
            else None
        ),
        "b3_diagnostics": {
            "fit_stance_frames": int(sum(r["fit_stance_frames"] for r in live)),
            "fit_stance_frames_also_gt_stance": int(
                sum(r["fit_stance_on_gt_stance"] for r in live)
            ),
            "gt_stance_frames": int(sum(r["gt_stance_frames"] for r in live)),
            "frames_moved": {
                m: int(sum(r["b3_frames_moved"][m] for r in live))
                for m in ("b3_foot_pin", "b3_foot_pin_gtup")
            },
            "median_fit_translation_spread_m": float(
                np.median([r["fit_foot_root_motion_m"] for r in live])
            ),
        },
        "head_clamp_frames_touched": int(sum(r["head_clamp_touched"] for r in live)),
        "verdicts": verdicts(live),
        "settings": {
            "one_euro": {"min_cutoff_hz": bf.MIN_CUTOFF_HZ, "beta": bf.BETA},
            "savgol": {"window": bf.SG_WINDOW, "order": bf.SG_ORDER},
            "head_clamp_deg": {"neck": bf.NECK_MAX_DEG, "head_vs_spine3": bf.HEAD_MAX_DEG},
            "stance": {"speed_m_s": bf.STANCE_SPEED_MS, "height_m": bf.STANCE_HEIGHT_M},
            "gt_stance_speed_m_s": GT_STANCE_SPEED,
            "verdict_mm": {"works_max_rise": WORKS_MM, "fails_min_rise": FAILS_MM},
        },
        "wall_s": round(time.time() - t_all, 1),
    }
    old = out_dir / "metrics.json"
    if args.no_media and old.exists():
        kept = json.loads(old.read_text()).get("review_videos")
        if kept:
            metrics["review_videos"] = kept
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log("wrote %s" % (out_dir / "metrics.json"))

    if not args.no_media:
        by_id = {v["id"]: v for v in views}
        for tag, method in (("B1", "b1_one_euro"), ("B2", "b2_head_clamp"), ("B3", "b3_foot_pin")):
            eff = sorted(live, key=lambda r: -r["effect_mm"][method])[:2]
            path = out_dir / f"review_{tag.lower()}.mp4"
            writer = open_writer(path, 15.0)
            for r in eff:
                v = by_id[r["view"]]
                seq = core4d.load_sequence(root, v["sequence"])
                render_review(v, root, models, out_dir, method, tag, writer, seq)
                log("%s: rendered %s (effect %.1f mm)" % (tag, v["id"], r["effect_mm"][method]))
            writer.stdin.close()
            writer.wait()
            metrics.setdefault("review_videos", {})[tag] = {
                "path": str(path),
                "views": [r["view"] for r in eff],
                "method": method,
                "effect_mm": [r["effect_mm"][method] for r in eff],
            }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
