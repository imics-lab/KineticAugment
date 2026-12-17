"""Tests for scripts/build_adl_compare.py on small synthetic metrics (no dataset needed)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_adl_compare as bc  # noqa: E402


def _err(root, pa, rot):
    return {
        "root": {"mean": root, "median": root, "n": 10},
        "pa": {"mean": pa, "median": pa, "n": 10},
        "rot_only": {"mean": rot, "median": rot, "n": 10},
    }


def _group_set():
    return {g: _err(200.0, 100.0, 120.0) for g in ("arms", "P8", "legs", "P12")}


def _verdict(delta, target):
    return {"p22_root_mpjpe_delta_mm": delta, "verdict": "works", "target": target}


def body_metrics():
    full = {g: _err(190.0, 100.0, 130.0) for g in ("arms", "legs", "spine", "head", "feet")}
    full.update({g: _err(190.0, 100.0, 130.0) for g in ("P8", "P12", "P22")})
    tgt = {"name": "accel", "raw": 8.0, "fixed": 4.0}
    return {
        "groups": {
            "mediapipe": _group_set(),
            "arms": {"arms": _err(210.0, 100.0, 120.0), "P8": _err(176.0, 98.0, 112.0)},
            "full": full,
            "b1_one_euro": full,
            "b1_savgol": full,
            "b2_head_clamp": full,
            "b3_foot_pin": full,
        },
        "verdicts": {
            "b1_one_euro": _verdict(0.2, tgt),
            "b1_savgol": _verdict(-1.0, tgt),
            "b2_head_clamp": _verdict(0.0, tgt),
            "b3_foot_pin": _verdict(0.0, {"name": "skate", "raw_error": 17.0, "fixed_error": 16.0}),
        },
        "arm_bar": {
            "limit_mm": 10.0,
            "vs_input_full_median_mm": 28.0,
            "vs_input_arms_median_mm": 15.0,
            "vs_input_delta_mm": 13.0,
            "holds_vs_input": False,
            "vs_gt_full_median_mm": 180.0,
            "vs_gt_arms_median_mm": 195.0,
            "vs_gt_delta_mm": -15.0,
            "holds_vs_gt": True,
        },
        "mediapipe_rotation_vs_gt_P12": {"median_of_views_deg": 22.9},
        "full_rotation_vs_gt_P12": {"median_of_views_deg": 26.5},
        "settings": {"verdict_mm": {"works_max_rise": 1.0, "fails_min_rise": 3.0}},
        "frames_flagged": 50,
        "frames_total": 400,
        "frames_scored": 300,
        "views_scored": 3,
    }


def test_metrics_num_carries_source_and_rounds():
    m = bc.Metrics("a/metrics.json", {"x": {"y": 1.23456}})
    assert m.num("x.y", 2) == {"v": 1.23456, "source": "a/metrics.json#x.y"}
    assert m.num("x.y", 0)["v"] == 1.235
    assert m.text("x.y")["source"] == "a/metrics.json#x.y"


def test_metrics_missing_key_names_file_and_path():
    m = bc.Metrics("a/metrics.json", {"x": {}})
    with pytest.raises(bc.MissingKey) as info:
        m.num("x.y.z")
    assert "a/metrics.json" in str(info.value) and "x.y.z" in str(info.value)


def test_load_metrics_missing_file(tmp_path):
    with pytest.raises(bc.MissingMetrics) as info:
        bc.load_metrics(tmp_path, "data/core4d/experiments/body/metrics.json")
    assert "body/metrics.json" in str(info.value)
    assert bc.load_metrics(tmp_path, "nope.json", required=False) is None


def test_load_metrics_reads_json(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "m.json").write_text(json.dumps({"a": 1}))
    m = bc.load_metrics(tmp_path, "d/m.json")
    assert m.label == "d/m.json" and m.raw("a") == 1


def test_build_body_sources_and_derived_values():
    out = bc.build_body({"body": bc.Metrics("body.json", body_metrics())})
    row = next(r for r in out["groups"] if r["method"] == "mediapipe" and r["group"] == "P8")
    assert row["root"] == {"v": 200.0, "source": "body.json#groups.mediapipe.P8.root.mean"}
    assert out["wrong_person"]["rate"]["v"] == 0.125
    assert out["wrong_person"]["rate"]["source"].startswith("derived:")
    assert out["wrong_person"]["rate"]["from"] == [
        "body.json#frames_flagged",
        "body.json#frames_total",
    ]
    assert out["orientation"]["rotation_share_mm"]["v"] == 80.0
    assert out["arm_bar"]["vs_gt_holds"]["v"] is True
    assert out["verdict_mm"]["fails_min_rise"]["v"] == 3.0
    b3 = next(c for c in out["corrections"] if c["id"] == "b3_foot_pin")
    assert (b3["target_raw"]["v"], b3["target_fixed"]["v"]) == (17.0, 16.0)
    assert b3["target_raw"]["source"].endswith("verdicts.b3_foot_pin.target.raw_error")
    full = next(c for c in out["corrections"] if c["id"] == "full")
    assert "verdict" not in full


def test_build_body_missing_key_fails_loudly():
    data = body_metrics()
    del data["arm_bar"]
    with pytest.raises(bc.MissingKey):
        bc.build_body({"body": bc.Metrics("body.json", data)})


def _obj_row(iou, verdict):
    return {
        "median_iou": iou,
        "recall": 0.9,
        "frac_iou_ge_05": 0.5,
        "false_output_rate": 0.8,
        "frames": 10,
        "visible_frames": 5,
        "gt_body_leak": 0.3,
        "verdict": verdict,
    }


def test_build_objects_per_set_and_leak_only_on_masks():
    sets = {s: {m: _obj_row(0.7, "works") for m in bc.OBJ_METHODS} for s in bc.OBJ_SETS}
    data = {
        "pooled_by_set": sets,
        "verdict_rule": "works: median IoU >= 0.5 and recall >= 0.6",
        "views_scored": 31,
        "mask_frames": 1715,
    }
    out = bc.build_objects({"objects": bc.Metrics("obj.json", data)})
    assert out["sets"]["contact"]["O3"]["median_iou"]["v"] == 0.7
    assert out["sets"]["contact"]["O3"]["gt_body_leak"]["v"] == 0.3
    assert "gt_body_leak" not in out["sets"]["contact"]["O1"]
    assert out["iou_bar"]["v"] == 0.5 and out["recall_bar"]["v"] == 0.6


def test_build_etri_absent_files_give_empty_sections():
    assert bc.build_etri({"body": None, "objects3d": None}) == {
        "depth_alignment": None,
        "body_verdicts": None,
        "depth_gain_bars": None,
    }


def test_build_etri_skips_clips_without_depth_alignment():
    d3 = {
        "thresholds": {"align_gain_over_constant": {"works": 0.4, "fails": 0.2}},
        "clips": {
            "1": {
                "depth_alignment": {"per_frame": {"gain_over_constant": 0.01}, "kept_fraction": 0.5}
            }
        },
    }
    out = bc.build_etri({"objects3d": bc.Metrics("e.json", d3), "body": None})
    assert list(out["depth_alignment"]) == ["1"]
    assert out["depth_gain_bars"]["works"]["v"] == 0.4
    assert (
        out["depth_alignment"]["1"]["gain"]["source"]
        == "e.json#clips.1.depth_alignment.per_frame.gain_over_constant"
    )


def test_build_requires_core_files(tmp_path):
    with pytest.raises(bc.MissingMetrics):
        bc.build(tmp_path)


def test_main_reports_missing_file_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "out" / "compare.json"
    code = bc.main(["--root", str(tmp_path), "--out", str(out)])
    assert code == 1 and not out.exists()
    assert "required metrics file not found" in capsys.readouterr().err


def test_rollup_combines_verdicts():
    assert bc.rollup(["works"]) == "pass"
    assert bc.rollup(["fails", "fails"]) == "fail"
    assert bc.rollup(["fails", "needs owner review"]) == "review"
    assert bc.rollup(["works", "fails"]) == "review"


def test_tool_class_comes_from_file_verdicts():
    body = {
        "verdicts": {
            k: {"verdict": v}
            for k, v in (
                ("b1_one_euro", "works"),
                ("b2_head_clamp", "works"),
                ("b3_foot_pin", "fails"),
            )
        }
    }
    obj = {"pooled_by_set": {"all": {"O3": {"verdict": "fails"}}}}
    o3d = {"variants": {"o4fb": {"verdicts": {"all": {r: {"verdict": "fails"} for r in bc.REPS}}}}}
    methods = {k: {"raw": {"verdict": "fails"}} for k in bc.CONTACT_METHODS}
    methods["C1"]["raw"]["verdict"] = "needs owner review"
    con = {"variants": {"o4fb": {"methods": methods}}}
    m = {
        "body": bc.Metrics("b.json", body),
        "objects": bc.Metrics("o.json", obj),
        "objects3d": bc.Metrics("d.json", o3d),
        "contact": bc.Metrics("c.json", con),
    }
    # the colour is whatever the file's verdict says, with no editorial override
    assert bc.tool_class("b1", m)[0] == "pass"
    assert bc.tool_class("b2", m)[0] == "pass"
    assert bc.tool_class("b3", m)[0] == "fail"
    assert bc.tool_class("sam2", m)[0] == "fail"
    assert bc.tool_class("r", m)[0] == "fail"
    cls, src = bc.tool_class("c", m)
    assert cls == "review" and src.startswith("c.json#")
    assert bc.tool_class("b2", m)[1] == "b.json#verdicts.b2_head_clamp.verdict"
    # tools with no verdict in any file are neutral
    for tid in ("mediapipe", "smplx_full", "smplx_arms", "hands23", "depth"):
        assert bc.tool_class(tid, m)[0] == "neutral"


def test_outcome_kinds_cover_table_rows_and_are_not_pass_fail():
    kinds = {k["id"] for k in bc.OUTCOME_KINDS}
    assert not kinds & {"pass", "fail", "review", "mixed"}
    assert all("cls" not in t for t in bc.TOOLS)
