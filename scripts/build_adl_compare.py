"""Build ``demo/adl_viewer/data/compare.json`` for the methods comparison page.

Reads the CORE4D ground-truth metrics (``data/core4d/experiments/{body,objects,objects3d,contact,
depth}/metrics.json``) and, when present, the ETRI metrics, and writes every number the page
shows. Each number is ``{"v": value, "source": "<file>#<json.path>"}`` so the page can show where
it came from. Where a write-up doc and a metrics file disagree, the metrics file wins.

Run from the repo root::

    PYTHONPATH=src .venv/bin/python scripts/build_adl_compare.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

CORE_FILES = ("body", "objects", "objects3d", "contact", "depth")
OBJ_SETS = ("all", "contact", "no_contact")
OBJ_METHODS = ("O1", "O2", "O3", "O4")
REPS = ("r1", "r2", "r3", "r4")
CONTACT_METHODS = ("C1", "C1-any", "C2", "C3", "C3-3D", "C4", "C4-alt")
H23_CLASSES = ("object_contact", "no_detection", "no_contact", "other_person_contact")
GROUPS = ("mediapipe", "arms", "full")
CORRECTIONS = (
    ("full", "SMPL-X full fit (no correction)"),
    ("b1_one_euro", "B1 one-euro smoothing"),
    ("b1_savgol", "B1 Savitzky-Golay smoothing"),
    ("b2_head_clamp", "B2 head clamp"),
    ("b3_foot_pin", "B3 foot pin"),
)
DOC_CORE4D = "docs/CORE4D_Ground_Truth_Validation.md"
DOC_ETRI = "docs/ETRI_Object_Contact_Experiments.md"


class MissingMetrics(Exception):
    """A required metrics file is absent (message names the file)."""


class MissingKey(KeyError):
    """A metrics file does not hold the expected key path."""

    def __str__(self):
        return str(self.args[0])


class Metrics:
    """One metrics.json plus its label, with sourced lookups."""

    def __init__(self, label, data):
        self.label = label
        self.data = data

    def raw(self, path):
        node = self.data
        for part in path.split("."):
            try:
                node = node[part]
            except (KeyError, TypeError, IndexError):
                raise MissingKey("%s has no key path %r (failed at %r)" % (self.label, path, part))
        return node

    def num(self, path, digits=None):
        value = self.raw(path)
        if value is not None and digits is not None:
            # keep 3 spare digits so the page's own rounding is the only rounding (no 0.405 -> 0.41)
            value = round(value, digits + 3)
        return {"v": value, "source": "%s#%s" % (self.label, path)}

    def text(self, path):
        return {"v": self.raw(path), "source": "%s#%s" % (self.label, path)}


def load_metrics(root, rel, required=True):
    """Load ``root/rel`` as Metrics; a missing optional file gives None."""
    path = Path(root) / rel
    if not path.is_file():
        if required:
            raise MissingMetrics("required metrics file not found: %s" % path)
        return None
    with open(str(path)) as handle:
        return Metrics(rel, json.load(handle))


def derived(value, formula, sources, digits=None):
    if value is not None and digits is not None:
        value = round(value, digits)
    return {"v": value, "source": "derived: %s" % formula, "from": list(sources)}


# --------------------------------------------------------------------------- sections


def build_body(m):
    body = m["body"]
    methods = []
    for key in GROUPS:
        for group in ("arms", "P8", "legs", "P12", "spine", "head", "feet", "P22"):
            if group not in body.raw("groups." + key):
                continue
            base = "groups.%s.%s" % (key, group)
            row = {"method": key, "group": group}
            for err in ("root", "pa", "rot_only"):
                row[err] = body.num("%s.%s.mean" % (base, err), 1)
            methods.append(row)
    corrections = []
    for key, label in CORRECTIONS:
        entry = {"id": key, "label": label}
        for err in ("root", "pa", "rot_only"):
            entry[err] = body.num("groups.%s.P22.%s.mean" % (key, err), 1)
        if key != "full":
            entry["delta_root_mm"] = body.num("verdicts.%s.p22_root_mpjpe_delta_mm" % key, 2)
            entry["verdict"] = body.text("verdicts.%s.verdict" % key)
            entry["target_name"] = body.text("verdicts.%s.target.name" % key)
            # B3's target reports raw_error / fixed_error; the others report raw / fixed.
            sfx = "_error" if key.startswith("b3") else ""
            entry["target_raw"] = body.num("verdicts.%s.target.raw%s" % (key, sfx), 2)
            entry["target_fixed"] = body.num("verdicts.%s.target.fixed%s" % (key, sfx), 2)
        corrections.append(entry)
    mp_root = body.raw("groups.mediapipe.P8.root.mean")
    mp_rot = body.raw("groups.mediapipe.P8.rot_only.mean")
    flagged = body.raw("frames_flagged")
    total = body.raw("frames_total")
    return {
        "groups": methods,
        "corrections": corrections,
        "arm_bar": {
            "limit_mm": body.num("arm_bar.limit_mm"),
            "vs_input_full_mm": body.num("arm_bar.vs_input_full_median_mm", 1),
            "vs_input_arms_mm": body.num("arm_bar.vs_input_arms_median_mm", 1),
            "vs_input_delta_mm": body.num("arm_bar.vs_input_delta_mm", 1),
            "vs_input_holds": body.text("arm_bar.holds_vs_input"),
            "vs_gt_full_mm": body.num("arm_bar.vs_gt_full_median_mm", 1),
            "vs_gt_arms_mm": body.num("arm_bar.vs_gt_arms_median_mm", 1),
            "vs_gt_delta_mm": body.num("arm_bar.vs_gt_delta_mm", 1),
            "vs_gt_holds": body.text("arm_bar.holds_vs_gt"),
        },
        "verdict_mm": {
            "works_max_rise": body.num("settings.verdict_mm.works_max_rise"),
            "fails_min_rise": body.num("settings.verdict_mm.fails_min_rise"),
        },
        "orientation": {
            "mediapipe_median_deg": body.num("mediapipe_rotation_vs_gt_P12.median_of_views_deg", 1),
            "full_median_deg": body.num("full_rotation_vs_gt_P12.median_of_views_deg", 1),
            "mediapipe_p8_root_mm": body.num("groups.mediapipe.P8.root.mean", 1),
            "mediapipe_p8_rot_only_mm": body.num("groups.mediapipe.P8.rot_only.mean", 1),
            "rotation_share_mm": derived(
                mp_root - mp_rot,
                "MediaPipe P8 root-relative minus rotation-only",
                [
                    body.label + "#groups.mediapipe.P8.root.mean",
                    body.label + "#groups.mediapipe.P8.rot_only.mean",
                ],
                0,
            ),
        },
        "wrong_person": {
            "frames_flagged": body.num("frames_flagged"),
            "frames_total": body.num("frames_total"),
            "rate": derived(
                flagged / float(total),
                "frames_flagged / frames_total",
                [body.label + "#frames_flagged", body.label + "#frames_total"],
                4,
            ),
            "frames_scored": body.num("frames_scored"),
            "views_scored": body.num("views_scored"),
        },
    }


def build_objects(m):
    obj = m["objects"]
    sets = {}
    for s in OBJ_SETS:
        rows = {}
        for meth in OBJ_METHODS:
            base = "pooled_by_set.%s.%s" % (s, meth)
            row = {
                "median_iou": obj.num(base + ".median_iou", 3),
                "recall": obj.num(base + ".recall", 3),
                "frac_iou_ge_05": obj.num(base + ".frac_iou_ge_05", 3),
                "false_output_rate": obj.num(base + ".false_output_rate", 3),
                "frames": obj.num(base + ".frames"),
                "visible_frames": obj.num(base + ".visible_frames"),
                "verdict": obj.text(base + ".verdict"),
            }
            if meth in ("O3", "O4"):
                row["gt_body_leak"] = obj.num(base + ".gt_body_leak", 3)
            rows[meth] = row
        sets[s] = rows
    return {
        "sets": sets,
        "rule": obj.text("verdict_rule"),
        "iou_bar": {"v": 0.5, "source": obj.label + "#verdict_rule"},
        "recall_bar": {"v": 0.6, "source": obj.label + "#verdict_rule"},
        "views_scored": obj.num("views_scored"),
        "mask_frames": obj.num("mask_frames"),
    }


def build_objects3d(m):
    o3d = m["objects3d"]
    var = "variants.o4fb."
    centre = {}
    for rep in REPS:
        rows = {}
        for s in OBJ_SETS:
            base = "%scentre_error.%s.%s.rel" % (var, rep, s)
            rows[s] = {
                "median_mm": o3d.num(base + ".median", 0),
                "p90_mm": o3d.num(base + ".p90", 0),
                "n": o3d.num(base + ".n"),
                # the file judges only the "all" and "contact" sets
                "verdict": (
                    o3d.text("%sverdicts.%s.%s.verdict" % (var, s, rep))
                    if s in o3d.raw(var + "verdicts")
                    else {"v": None, "source": o3d.label + "#" + var + "verdicts"}
                ),
            }
        centre[rep] = rows
    size = {}
    for s in OBJ_SETS:
        size[s] = o3d.num("%sr3_size_error.%s.median" % (var, s), 3)
    lateral = {}
    for s in OBJ_SETS:
        lateral[s] = {
            "lateral_mm": o3d.num(
                "%scentre_error_decomposition.r3.%s.lateral_rel.median" % (var, s), 0
            ),
            "z_mm": o3d.num("%scentre_error_decomposition.r3.%s.z_rel.median" % (var, s), 0),
        }
    drift = {}
    for key, label in (("gt_contact", "GT contact frames"), ("hands23", "Hands23 in-grasp frames")):
        r4 = "r4_on_gt_contact_frames" if key == "gt_contact" else "r4_on_hands23_grasp_frames"
        gt = "gt_on_gt_contact_frames" if key == "gt_contact" else "gt_on_the_same_frames"
        b = var + "r4_drift."
        drift[key] = {
            "label": label,
            "r4_trans_mm": o3d.num(b + r4 + ".trans_std_mm_median", 0),
            "r4_rot_deg": o3d.num(b + r4 + ".rot_std_deg_median", 1),
            "gt_trans_mm": o3d.num(b + gt + ".trans_std_mm_median", 0),
            "gt_rot_deg": o3d.num(b + gt + ".rot_std_deg_median", 1),
            "tracks": o3d.num(b + r4 + ".n_tracks"),
        }
    drift["ratio_trans_contact"] = o3d.num(
        var + "r4_drift.paired_tracks.gt_contact.median_per_track_trans_ratio_r4_over_gt", 2
    )
    drift["ratio_is_upper_bound"] = o3d.text(var + "r4_drift.ratio_is_upper_bound")
    depth = {}
    for key, label in (
        ("a_fit_body", "Fitted body, affine (as in ETRI)"),
        ("b_gt_body_affine", "GT body, affine"),
        ("c_gt_body_metric", "GT body, metric"),
    ):
        b = "depth_alignment.%s." % key
        depth[key] = {
            "label": label,
            "gain": o3d.num(b + "common_frames.gain_over_constant", 3),
            "kept": o3d.num(b + "kept_fraction_of_unflagged_frames", 2),
            "resid_mm": o3d.num(b + "common_frames.median_abs_resid_mm", 1),
        }
    return {
        "centre": centre,
        "centre_works_mm": {"v": 150, "source": o3d.label + "#rules"},
        "centre_fails_mm": {"v": 300, "source": o3d.label + "#rules"},
        "size_works": {"v": 0.30, "source": o3d.label + "#rules"},
        "r3_size_error": size,
        "r3_lateral_z": lateral,
        "r4_drift": drift,
        "depth_alignment": depth,
        "depth_control_r2_gt_intrinsics_mm": {
            s: o3d.num("%scentre_error.r2_gtk_camera_frame.%s.median" % (var, s), 0)
            for s in ("all", "contact")
        },
    }


def build_contact(m):
    con = m["contact"]
    methods = []
    for key in CONTACT_METHODS:
        base = "variants.o4fb.methods.%s." % key
        win = base + "windows.like_for_like."
        methods.append(
            {
                "id": key,
                "definition": con.text("definitions." + key),
                "precision": con.num(base + "raw.precision", 3),
                "recall": con.num(base + "raw.recall", 3),
                "f1": con.num(base + "raw.f1", 3),
                "kappa": con.num(base + "raw.kappa", 3),
                "verdict_o4fb": con.text(base + "raw.verdict"),
                "verdict_o3": con.text("variants.o3.methods.%s.raw.verdict" % key),
                "low_kappa_warning": con.text(base + "raw.low_kappa_warning"),
                "windows": con.num(win + "method_windows"),
                "windows_matched": con.num(win + "matched"),
                "gt_windows": con.num(win + "gt_windows"),
                "window_recall": con.num(win + "window_recall", 2),
            }
        )
    classes = []
    for name in H23_CLASSES:
        base = "hands23_classes.classes.%s." % name
        classes.append(
            {
                "id": name,
                "frames": con.num(base + "frames"),
                "gt_contact": con.num(base + "gt_contact"),
                "p_gt_contact": con.num(base + "p_gt_contact_given_class", 2),
                "share_of_gt_contact": con.num(base + "share_of_gt_contact_frames", 3),
                "share_of_gt_no_contact": con.num(base + "share_of_gt_no_contact_frames", 3),
            }
        )
    return {
        "methods": methods,
        "hands23_classes": classes,
        "rule": con.text("verdict_rule"),
        "f1_bar": {"v": 0.7, "source": con.label + "#verdict_rule"},
        "kappa_bar": {"v": 0.5, "source": con.label + "#verdict_rule"},
        "f1_fail": {"v": 0.4, "source": con.label + "#verdict_rule"},
        "gt_threshold_m": con.num("gt_threshold_m"),
        "gt_positive_rate": con.num("gt_positive_rate", 3),
        "unflagged_frames": con.num("unflagged_frames"),
        "gt_contact_without_h23_detection": con.num(
            "hands23_classes.classes.no_detection.share_of_gt_contact_frames", 3
        ),
        "object_contact_recall_of_gt_contact": con.num(
            "hands23_classes.object_contact_recall_of_gt_contact", 3
        ),
        "gt_windows": con.num("variants.o4fb.methods.C1.windows.like_for_like.gt_windows"),
    }


def build_etri(etri):
    """ETRI-side numbers that the page charts next to CORE4D; empty when the files are absent."""
    out = {"depth_alignment": None, "body_verdicts": None, "depth_gain_bars": None}
    d3 = etri.get("objects3d")
    if d3 is not None:
        out["depth_gain_bars"] = {
            "works": d3.num("thresholds.align_gain_over_constant.works"),
            "fails": d3.num("thresholds.align_gain_over_constant.fails"),
        }
        clips = {}
        for clip in ("1", "10", "24", "29"):
            base = "clips.%s.depth_alignment." % clip
            try:
                clips[clip] = {
                    "gain": d3.num(base + "per_frame.gain_over_constant", 3),
                    "kept": d3.num(base + "kept_fraction", 2),
                }
            except MissingKey:
                continue
        out["depth_alignment"] = clips
    body = etri.get("body")
    if body is not None:
        out["body_verdicts"] = {
            key: body.text("verdicts.%s.verdict" % key)
            for key in ("b1_one_euro", "b1_savgol", "b2_head_clamp", "b3_foot_pin", "stacked")
        }
    return out


# Static text: tools and verdicts. The doc sections are the source of every sentence here.
TOOLS = [
    {
        "id": "mediapipe",
        "name": "MediaPipe (Pose and Hands)",
        "lane": "body",
        "gives": "33 body landmarks and 21 per hand, in metres around the hips and in the image.",
        "verdict": "Usable, but about {mp_p8:.0f} mm off per joint; about {rot_share:.0f} mm of that is the whole body turned the wrong way.",
        "source": DOC_CORE4D + "#Body: MediaPipe and the SMPL-X fit against GT",
    },
    {
        "id": "smplx_full",
        "name": "SMPL-X fit, full body",
        "lane": "body",
        "gives": "A full 3D body (55 joints) fitted to the landmarks.",
        "verdict": "Not better than its input (legs-and-arms group {full_p12:.0f} vs {mp_p12:.0f} mm); orientation is {full_deg:.1f} degrees off.",
        "source": DOC_CORE4D + "#Body: MediaPipe and the SMPL-X fit against GT",
    },
    {
        "id": "smplx_arms",
        "name": "SMPL-X fit, arms only",
        "lane": "body",
        "gives": "Only the arms and shoulders are fitted; the rest stays as MediaPipe has it.",
        "verdict": "Close to its input but no more accurate; the 10 mm arm bar measures closeness, not accuracy.",
        "source": DOC_CORE4D + "#Arm bar",
    },
    {
        "id": "b1",
        "name": "B1 smoothing (one-euro)",
        "lane": "body",
        "gives": "Removes frame-to-frame jitter in the fitted joints.",
        "verdict": "Works: acceleration error {b1_raw:.2f} to {b1_fix:.2f} m/s^2, accuracy unchanged ({b1_d:+.2f} mm).",
        "source": DOC_CORE4D + "#Corrections B1 to B3",
    },
    {
        "id": "b2",
        "name": "B2 head clamp",
        "lane": "body",
        "gives": "Stops the head from bending further than a person can.",
        "verdict": "Fails the rule because it does nothing measurable (it does no harm) (head error {b2_raw:.2f} to {b2_fix:.2f} mm).",
        "source": DOC_CORE4D + "#Corrections B1 to B3",
    },
    {
        "id": "b3",
        "name": "B3 foot pin",
        "lane": "body",
        "gives": "Holds the feet still while they stand on the floor.",
        "verdict": "Passes the bar, but the gain is nominal (skate error {b3_raw:.2f} to {b3_fix:.2f} mm per frame); the fit has no global translation to fix.",
        "source": DOC_CORE4D + "#Corrections B1 to B3",
    },
    {
        "id": "hands23",
        "name": "Hands23",
        "lane": "object",
        "gives": "Finds each hand, the object it holds, and a contact class (object, body, none).",
        "verdict": "Its object box is good only when the hand really is on the object; its contact class is the best single flag but weak.",
        "source": DOC_CORE4D + "#Objects: O1 to O4 against GT masks",
    },
    {
        "id": "sam2",
        "name": "SAM 2 (O3, O4)",
        "lane": "object",
        "gives": "Turns a box into a pixel mask and follows it through the clip. O3 uses Hands23 boxes; O4 also removes boxes that look like the person.",
        "verdict": "O3 fails the rule over all frames but works when the hand is on the object (IoU {o3c:.2f}); O4 loses the object (IoU {o4c:.2f}).",
        "source": DOC_CORE4D + "#Objects: O1 to O4 against GT masks",
    },
    {
        "id": "depth",
        "name": "Depth Anything V2 (small)",
        "lane": "object",
        "gives": "A depth map from one colour image (relative, not in metres).",
        "verdict": "Cannot be lined up with true depth on a person (gain {gain:.2f} over a constant); z is not trusted.",
        "source": DOC_CORE4D + "#Depth alignment",
    },
    {
        "id": "r",
        "name": "3D object (R1 to R4)",
        "lane": "object",
        "gives": "R1 point on the hand; R2 centre of the depth-lifted mask; R3 oriented box; R4 object pose fixed in the wrist frame.",
        "verdict": "All four fail the 150 mm centre bar (R3 best at {r3_all:.0f} mm over all frames).",
        "source": DOC_CORE4D + "#Centre error",
    },
    {
        "id": "c",
        "name": "Contact (C1 to C4)",
        "lane": "object",
        "gives": "C1 Hands23 class with hysteresis; C2 mask overlap; C3 2D distance to mask; C3-3D 3D distance; C4 majority vote.",
        "verdict": "None works as a detector; C1 alone is the best (F1 {c1f:.2f}, kappa {c1k:.2f}), fusing makes it worse.",
        "source": DOC_CORE4D + "#Contact: C1 to C4-alt against GT",
    },
]


VERDICT_CLASS = {"works": "pass", "fails": "fail"}


def rollup(verdicts):
    """Combine verdict words: all works -> pass, all fails -> fail, anything else -> review."""
    classes = {VERDICT_CLASS.get(v, "review") for v in verdicts}
    return classes.pop() if len(classes) == 1 else "review"


def tool_class(tool_id, m):
    """Colour class of a tool from the verdicts in the metrics files (one source of truth).

    Tools without a verdict in any metrics file get "neutral" (no pass rule).
    Returns (class, text naming where it came from).
    """
    body, obj, o3d, con = m["body"], m["objects"], m["objects3d"], m["contact"]
    b_key = {"b1": "b1_one_euro", "b2": "b2_head_clamp", "b3": "b3_foot_pin"}
    if tool_id in b_key:
        path = "verdicts.%s.verdict" % b_key[tool_id]
        return rollup([body.raw(path)]), "%s#%s" % (body.label, path)
    if tool_id == "sam2":
        path = "pooled_by_set.all.O3.verdict"
        return rollup([obj.raw(path)]), "%s#%s" % (obj.label, path)
    if tool_id == "r":
        base = "variants.o4fb.verdicts.all."
        verdicts = [o3d.raw("%s%s.verdict" % (base, r)) for r in REPS]
        return rollup(verdicts), "%s#%s{r1..r4}.verdict" % (o3d.label, base)
    if tool_id == "c":
        verdicts = [con.raw("variants.o4fb.methods.%s.raw.verdict" % k) for k in CONTACT_METHODS]
        return rollup(verdicts), con.label + "#variants.o4fb.methods.*.raw.verdict"
    return "neutral", "no pass rule in the metrics files"


def build_tools(m):
    """Tool cards; every number in a verdict line is filled in from the metrics files."""
    body, con, o3d, obj = m["body"], m["contact"], m["objects3d"], m["objects"]
    vals = {
        "mp_p8": body.raw("groups.mediapipe.P8.root.mean"),
        "rot_share": body.raw("groups.mediapipe.P8.root.mean")
        - body.raw("groups.mediapipe.P8.rot_only.mean"),
        "full_p12": body.raw("groups.full.P12.root.mean"),
        "mp_p12": body.raw("groups.mediapipe.P12.root.mean"),
        "full_deg": body.raw("full_rotation_vs_gt_P12.median_of_views_deg"),
        "b1_raw": body.raw("verdicts.b1_one_euro.target.raw"),
        "b1_fix": body.raw("verdicts.b1_one_euro.target.fixed"),
        "b1_d": body.raw("verdicts.b1_one_euro.p22_root_mpjpe_delta_mm"),
        "b2_raw": body.raw("verdicts.b2_head_clamp.target.raw"),
        "b2_fix": body.raw("verdicts.b2_head_clamp.target.fixed"),
        "b3_raw": body.raw("verdicts.b3_foot_pin.target.raw_error"),
        "b3_fix": body.raw("verdicts.b3_foot_pin.target.fixed_error"),
        "o3c": obj.raw("pooled_by_set.contact.O3.median_iou"),
        "o4c": obj.raw("pooled_by_set.contact.O4.median_iou"),
        "gain": o3d.raw("depth_alignment.a_fit_body.common_frames.gain_over_constant"),
        "r3_all": o3d.raw("variants.o4fb.centre_error.r3.all.rel.median"),
        "c1f": con.raw("variants.o4fb.methods.C1.raw.f1"),
        "c1k": con.raw("variants.o4fb.methods.C1.raw.kappa"),
    }
    cards = []
    for tool in TOOLS:
        card = dict(tool)
        card["verdict"] = tool["verdict"].format(**vals)
        card["cls"], card["cls_source"] = tool_class(tool["id"], m)
        card["source"] = tool["source"] + "; colour from " + card["cls_source"]
        cards.append(card)
    return {"cards": cards}


OUTCOME_KINDS = [
    {"id": "confirmed", "label": "Confirmed"},
    {"id": "partly_overturned", "label": "Partly overturned"},
    {"id": "overturned", "label": "Overturned"},
    {"id": "split", "label": "Split (part holds, part does not)"},
    {"id": "open", "label": "Left open"},
]


def etri_rows(m):
    """The six-row ETRI versus CORE4D table. CORE4D numbers come from the metrics files."""
    body, obj, o3d, con = m["body"], m["objects"], m["objects3d"], m["contact"]
    f = "{:.2f}".format

    def signed(v):
        return "{:+.2f}".format(v).replace("-", "\u2212")

    def signed_int(v):
        return "{:d}".format(round(v)).replace("-", "\u2212")

    o3c = obj.raw("pooled_by_set.contact.O3.median_iou")
    o3n = obj.raw("pooled_by_set.no_contact.O3.median_iou")
    o4c = obj.raw("pooled_by_set.contact.O4.median_iou")
    o4leak = obj.raw("pooled_by_set.contact.O4.gt_body_leak")
    o3leak = obj.raw("pooled_by_set.contact.O3.gt_body_leak")
    zc = o3d.raw("variants.o4fb.centre_error_decomposition.r3.contact.z_rel.median")
    latc = o3d.raw("variants.o4fb.centre_error_decomposition.r3.contact.lateral_rel.median")
    gain = o3d.raw("depth_alignment.a_fit_body.common_frames.gain_over_constant")
    c1f = con.raw("variants.o4fb.methods.C1.raw.f1")
    c1k = con.raw("variants.o4fb.methods.C1.raw.kappa")
    c4f = con.raw("variants.o4fb.methods.C4.raw.f1")
    c4k = con.raw("variants.o4fb.methods.C4.raw.kappa")
    c2k = con.raw("variants.o4fb.methods.C2.raw.kappa")
    d_in = body.raw("arm_bar.vs_input_delta_mm")
    d_gt = body.raw("arm_bar.vs_gt_delta_mm")
    sg_d = body.raw("verdicts.b1_savgol.p22_root_mpjpe_delta_mm")
    oe_d = body.raw("verdicts.b1_one_euro.p22_root_mpjpe_delta_mm")
    acc_raw = body.raw("verdicts.b1_savgol.target.raw")
    acc_fix = body.raw("verdicts.b1_savgol.target.fixed")
    head_raw = body.raw("verdicts.b2_head_clamp.target.raw")
    head_fix = body.raw("verdicts.b2_head_clamp.target.fixed")
    src = lambda *paths: [p for p in paths]  # noqa: E731
    return [
        {
            "id": "O-1",
            "question": "What is the object (cloth, wiped area, laundry)?",
            "etri": "Open: owner question on clips 24 and 29.",
            "core4d": "O3 mask IoU is %s with the hand on the object and %s without."
            % (f(o3c), f(o3n)),
            "outcome": "Leaves open",
            "kind": "open",
            "changed": "CORE4D has one rigid object, so it cannot name the ETRI object. It shows a hand-on-object gate is needed when someone else can hold the object.",
            "sources": src(
                obj.label + "#pooled_by_set.contact.O3.median_iou",
                obj.label + "#pooled_by_set.no_contact.O3.median_iou",
                DOC_ETRI + "#Object localisation (O1 to O4)",
            ),
        },
        {
            "id": "O-2",
            "question": "O3 or O4 masks?",
            "etri": "Prefer O4 (leaks less).",
            "core4d": "O4 IoU %s on contact frames against O3 %s; leak %s vs %s."
            % (f(o4c), f(o3c), f(o4leak), f(o3leak)),
            "outcome": "Overturns (large rigid objects)",
            "kind": "overturned",
            "changed": "O4 leaks less because it throws the object away with the body. Use O3 for large rigid objects; ETRI garments still need a check.",
            "sources": src(
                obj.label + "#pooled_by_set.contact.O4.median_iou",
                obj.label + "#pooled_by_set.contact.O3.median_iou",
                obj.label + "#pooled_by_set.contact.O4.gt_body_leak",
                obj.label + "#pooled_by_set.contact.O3.gt_body_leak",
            ),
        },
        {
            "id": "B-1",
            "question": "Are the head clamp and smoothing safe?",
            "etri": "Needs owner review: smoothing cost +5 to +27 mm against a noisy input; clamp helps one clip.",
            "core4d": "Smoothing: jitter error %s to %s m/s^2; 22-joint root-relative error %s mm with Savitzky-Golay, %s mm with one-euro. Head clamp: %s to %s mm."
            % (f(acc_raw), f(acc_fix), signed(sg_d), signed(oe_d), f(head_raw), f(head_fix)),
            "outcome": "Splits",
            "kind": "split",
            "changed": "Smoothing is safe for body joints; the head clamp is safe but inert. ETRI's hand and floor costs are untested on CORE4D.",
            "sources": src(
                body.label + "#verdicts.b1_savgol.target",
                body.label + "#verdicts.b2_head_clamp.target",
            ),
        },
        {
            "id": "R-1",
            "question": "Is the 3D box good enough for x and y, z not trusted?",
            "etri": "Depth fit fails (gain -1% to 17% over constant depth); recommend x,y only.",
            "core4d": "Depth gain %s; on contact frames signed z error %s mm (negative is too close to the camera) and lateral error %d mm (bar 150 mm)."
            % (f(gain), signed_int(zc), round(latc)),
            "outcome": "Confirms z; x,y not tested",
            "kind": "confirmed",
            "changed": "z is wrong as ETRI said. The lateral figure is an upper bound that still includes the z error; image-plane error was not measured.",
            "sources": src(
                o3d.label + "#depth_alignment.a_fit_body.common_frames.gain_over_constant",
                o3d.label + "#variants.o4fb.centre_error_decomposition.r3.contact",
            ),
        },
        {
            "id": "C-1",
            "question": "Is C1 plus C2 usable, and is the flicker acceptable?",
            "etri": "Needs owner review: show C1 and C2 side by side, do not fuse.",
            "core4d": "C1 F1 %s, kappa %s; C2 kappa %s; C4 vote F1 %s, kappa %s."
            % (f(c1f), f(c1k), f(c2k), f(c4f), f(c4k)),
            "outcome": "Partly overturns",
            "kind": "partly_overturned",
            "changed": "Keep C1 alone as a soft cue; drop C2 (below chance); fusing hurts. Windows flicker (165 for 63 GT windows).",
            "sources": src(
                con.label + "#variants.o4fb.methods.C1.raw",
                con.label + "#variants.o4fb.methods.C2.raw",
                con.label + "#variants.o4fb.methods.C4.raw",
            ),
        },
        {
            "id": "Arm bar",
            "question": "Full fit must be within 10 mm of arms mode",
            "etri": "Used as a quality gate on the ETRI clips (exceeded on clips 1, 24, 29).",
            "core4d": "Against the input: %+.1f mm (exceeded). Against GT: %+.1f mm (full is better)."
            % (d_in, d_gt),
            "outcome": "Number confirmed, use overturned",
            "kind": "split",
            "changed": "The bar measures distance from the input, not accuracy. The real problem is global orientation, not arm drift.",
            "sources": src(body.label + "#arm_bar"),
        },
    ]


def build(root):
    """Return the compare.json dict, reading metrics under ``root``."""
    base = "data/core4d/experiments/%s/metrics.json"
    m = {name: load_metrics(root, base % name) for name in CORE_FILES}
    etri = {
        name: load_metrics(root, "data/etri_activity3d/experiments/%s/metrics.json" % name, False)
        for name in ("body", "objects3d")
    }
    return {
        "meta": {
            "title": "ADL extraction methods: measured against ground truth",
            "core4d_files": [m[name].label for name in CORE_FILES],
            "etri_files": [e.label for e in etri.values() if e is not None],
            "docs": [DOC_CORE4D, DOC_ETRI],
            "note": "Every number is {v, source}. The metrics files win over the docs.",
        },
        "tools": build_tools(m),
        "body": build_body(m),
        "objects": build_objects(m),
        "objects3d": build_objects3d(m),
        "contact": build_contact(m),
        "etri": build_etri(etri),
        "etri_vs_core4d": etri_rows(m),
        "outcome_kinds": OUTCOME_KINDS,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=".", help="repo root holding data/ (default: cwd)")
    parser.add_argument("--out", default="demo/adl_viewer/data/compare.json")
    args = parser.parse_args(argv)
    try:
        result = build(args.root)
    except (MissingMetrics, MissingKey) as err:
        sys.stderr.write("build_adl_compare: %s\n" % err)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out), "w") as handle:
        json.dump(result, handle, indent=1)
    print("wrote %s (%d bytes)" % (out, os.path.getsize(str(out))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
