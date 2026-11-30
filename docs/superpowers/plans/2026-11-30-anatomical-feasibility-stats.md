# Anatomical Feasibility Statistics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure, at every pose-changing chain step of every validated sample, how much the step
pushes the body past joint limits, speed limits and hand contact, and sum it into a run-level
Feasibility table in `validation/summary.json` and `summary.md`.

**Architecture:** A new `validation/feasibility/` package measures a `ClipData` with validator-own
forward kinematics (no call into augmentation code), producing per-kind excess arrays. `compare`
turns before/after measures into "did this step make it worse". `validate_sample` adds a
`feasibility` block per sample; `_summarise` / `_markdown` aggregate it. Feasibility never
changes any status or exit code.

**Tech Stack:** Python >= 3.9, numpy, scipy (`scipy.spatial.transform.Rotation`, already a
dependency), pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-anatomical-feasibility-stats-design.md`

**Deviation from spec:** the spec names one file `validation/feasibility.py`; this plan uses a
package `validation/feasibility/` (four modules) because the work splits cleanly into limits,
kinematics, contact and comparison. Public entry points are re-exported from its `__init__.py`.

## Global Constraints

- Worktree `/Users/bemnetbeshah/Workspace/cv-research/KineticAugment-validation`, branch
  `feat/augmentation-validation`. Test command:
  `PYTHONPATH=src ../KineticAugment/.venv/bin/python -m pytest <tests> -q -p no:cacheprovider`.
- Python 3.9 compatible (no `X | Y` types, no `match`). Black, 100-character lines, run on new or
  touched files only, explicit paths.
- No new dependencies. No PyBullet. Do not import from `legacy/`.
- Anti-goal: measurement code must not call augmentation code (`augmentations/*` functions,
  `build_outputs`, `_skin`). Reading constants (`FINGER_SLOTS`, `HAND_START`, `WRIST`) and the
  limit tables is allowed; reusing validator code (`checks/hands_face.py::_joint_bases`) is allowed.
- Anti-goal: anything not measurable is NaN / "not evaluated", never 0 or "feasible".
- Limits are the January tables unchanged: `SMPLX_JOINT_LIMITS`, `FINGER_JOINT_LIMITS`,
  `THUMB_JOINT_LIMITS` (`body_model/joint_mapping.py`), `SIGN_LANGUAGE_VELOCITY_LIMITS`
  (`constraints/velocity_limits.py`). Body limits are read against axis-angle components directly.
- Kinds, in this order: `joint_limit`, `speed`, `hand_head`, `hand_body`, `hand_hand`.
- Margins: `joint_limit` 1° (radians internally), `speed` 5°/s, contacts 2 mm.
- Measured entries: `fingers.joint_coupled_noise`, `fingers.handshape_jitter`,
  `body.tier1_arm_joints`, `body.joint_coupled_noise`, `body.limb_length_scaling`,
  `body.movement_size`, `body.location_jitter`, `temporal.time_warp`, `temporal.frame_drop`.
  All other entries are "not measured".
- Feasibility never changes `status`, `own_status`, `universal_status`, the attention table or
  `scripts/validate_samples.py`'s exit code.
- Every folder touched keeps its `index.md` current. Commits end with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Do not push.

## Review Focus

1. A hand absent (`hand_valid` false) for the whole clip: its finger, hand-head, hand-body and
   hand-hand columns are all NaN, `not_evaluated` counts every frame, the step is not counted. (T1, T2, T3)
2. A timing step that changes the frame count: `compare(..., aligned=False)` uses clip-level worst
   per label and never indexes frames across clips. (T3)
3. NaN rotations or `body_ok`-false frames: those frames are NaN in body kinds, not zero, and a
   NaN in `before` never makes `after` count. (T1, T3)
4. An exception inside feasibility for one sample: the sample report gets
   `"feasibility": {"error": "<text>"}`, its status is unchanged, the run continues and the summary
   lists the error. (T4)
5. Gated or skipped steps (`gated` or `draw is None`) are left out of the row denominator `n`. (T4)

---

### Task 1: Limits and kinematics

**Files:**
- Create: `src/kinetic_augment/validation/feasibility/__init__.py`
- Create: `src/kinetic_augment/validation/feasibility/limits.py`
- Create: `src/kinetic_augment/validation/feasibility/kinematics.py`
- Create: `src/kinetic_augment/validation/feasibility/index.md`
- Modify: `src/kinetic_augment/validation/index.md` (add the subfolder row)
- Test: `tests/test_validation_feasibility.py`

**Interfaces:**
- Produces (`limits.py`):
  - `LIMIT_SOURCE: str = "joint_mapping.py / velocity_limits.py (January 2026, uncited)"`
  - `body_limits() -> List[Tuple[str, int, int, float, float]]` — `(label, joint_index, axis, lo, hi)`,
    label `f"{joint}.{axis_letter}"`, one row per joint and axis in `SMPLX_JOINT_LIMITS`, joint
    index from `SMPLX_BODY_JOINTS`.
  - `finger_limits() -> List[Tuple[str, int, str, float, float]]` — `(label, smplx_joint_index,
    motion, lo, hi)`, `motion` in `("flexion", "abduction")`. Per side and finger: joint 1 gets
    flexion and abduction (`mcp_*`, thumb `cmc_*`), joint 2 flexion (`pip`, thumb `mcp`), joint 3
    flexion (`dip`, thumb `ip`). Label `f"{side}_{finger}{k}.{motion}"`, e.g. `left_index1.flexion`.
    Index = `HAND_START[side] + FINGER_SLOTS[finger][k-1]`.
  - `speed_limits() -> List[Tuple[str, int, float]]` — `(joint, joint_index, rad_per_s)` for
    every `SIGN_LANGUAGE_VELOCITY_LIMITS` joint present in `SMPLX_BODY_JOINTS`.
  - These three functions are the only place limits are read (the later learned-ranges swap
    replaces only them).
- Produces (`kinematics.py`):
  - `forward_joints(rotations: np.ndarray, rest_joints: np.ndarray, parents: np.ndarray, transl: np.ndarray) -> np.ndarray`
    — `(T, 55, 3)` world joint positions; standard chain: global R = parent global R · local R,
    position = parent position + parent global R · (rest[j] - rest[parent]); root at
    `rest[0] + transl`. NaN rotations propagate NaN.
  - `body_limit_excess(rotations, body_ok) -> Tuple[np.ndarray, Tuple[str, ...]]` — `(T, C)`
    radians `max(0, lo - v, v - hi)`, NaN on frames with `body_ok` false or non-finite rotation.
  - `finger_limit_excess(rotations, rest_joints, hand_valid) -> Tuple[np.ndarray, Tuple[str, ...]]`
    — angle = rotation vector · axis from `_joint_bases(rest_joints, side)` (row 0 flexion, row 2
    abduction; right hand negates abduction); NaN on frames where that side's `hand_valid` is false.
  - `speed_excess(rotations, times_s, body_ok) -> Tuple[np.ndarray, Tuple[str, ...]]` — `(T-1, C)`
    rad/s excess of `|rotvec(R_t^T R_{t+1})| / (times_s[t+1] - times_s[t])` over the limit; NaN
    unless both frames `body_ok`. A clip with T < 2 gives shape `(0, C)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_limit_tables_load():
    body = body_limits()
    assert ("left_elbow.x", SMPLX_BODY_JOINTS["left_elbow"], 0, 0.0, 2.62) in body
    fingers = {row[0]: row for row in finger_limits()}
    assert fingers["left_index1.flexion"][3:] == (0.0, 1.57)
    assert fingers["right_thumb1.abduction"][3:] == (-0.70, 0.70)
    assert fingers["left_index3.flexion"][1] == 25 + 2
    assert ("left_wrist", 20, 15.0) in speed_limits()

def test_forward_joints_rest_pose_matches_rest_joints():
    clip = synthetic_clip(frames=3)
    zero = np.zeros_like(clip.rotations)
    joints = forward_joints(zero, clip.rest_joints, get_skeleton().parents, np.zeros((3, 3)))
    np.testing.assert_allclose(joints[0], clip.rest_joints, atol=1e-9)

def test_body_excess_counts_only_past_limit_and_nan_on_bad_frames():
    rot = np.zeros((4, 55, 3)); rot[1, 18, 0] = 3.0          # left elbow x past 2.62
    ok = np.array([True, True, True, False])
    values, labels = body_limit_excess(rot, ok)
    col = labels.index("left_elbow.x")
    assert values[0, col] == 0.0
    assert values[1, col] == pytest.approx(3.0 - 2.62)
    assert np.isnan(values[3]).all()

def test_finger_excess_absent_hand_is_nan():
    clip = synthetic_clip(frames=5)
    valid = clip.hand_valid.copy(); valid[:, 1] = False
    values, labels = finger_limit_excess(clip.rotations, clip.rest_joints, valid)
    right = [i for i, l in enumerate(labels) if l.startswith("right_")]
    assert np.isnan(values[:, right]).all()
    assert np.isfinite(values[:, [i for i, l in enumerate(labels) if l.startswith("left_")]]).all()

def test_finger_flexion_past_limit_counts():
    clip = synthetic_clip(frames=2)
    basis = _joint_bases(clip.rest_joints, "left")
    rot = clip.rotations.copy(); rot[:, 25 + 1] = basis[1, 0] * 2.0   # left_index2 flexion 2.0 rad
    values, labels = finger_limit_excess(rot, clip.rest_joints, clip.hand_valid)
    assert values[0, labels.index("left_index2.flexion")] == pytest.approx(2.0 - 1.75, abs=1e-6)

def test_speed_excess_from_times_and_body_ok():
    rot = np.zeros((3, 55, 3)); rot[1, 20, 0] = 1.0           # left wrist turns 1 rad in 1/30 s
    times = np.array([0.0, 1 / 30, 2 / 30]); ok = np.array([True, True, False])
    values, labels = speed_excess(rot, times, ok)
    assert values.shape[0] == 2
    assert values[0, labels.index("left_wrist")] == pytest.approx(30.0 - 15.0)
    assert np.isnan(values[1]).all()
```

- [ ] **Step 2: Run them, expect ImportError** — `... -m pytest tests/test_validation_feasibility.py -q -p no:cacheprovider`
- [ ] **Step 3: Implement `limits.py` and `kinematics.py` with the signatures above.** Use
  `scipy.spatial.transform.Rotation` for rotvec/matrix conversions; vectorise over frames.
  `__init__.py` re-exports the public names of all four modules as they are added.
- [ ] **Step 4: Run the tests, expect PASS.**
- [ ] **Step 5: Write `feasibility/index.md` (one line per file), add the folder to `validation/index.md`, Black the new files, commit** `feat: feasibility limits and validator kinematics`.

---

### Task 2: Hand contact

**Files:**
- Create: `src/kinetic_augment/validation/feasibility/contact.py`
- Modify: `src/kinetic_augment/validation/feasibility/__init__.py`, `feasibility/index.md`
- Test: `tests/test_validation_feasibility.py`

**Interfaces:**
- Consumes: `forward_joints` (Task 1).
- Produces:
  - `TIP_EXTENSION = 0.8`
  - `RADIUS_FRACTIONS: Dict[str, float]` — head, torso, upper_arm, forearm, palm, finger; each a
    fraction of a `rest_joints` length named in the docstring (head: neck-to-head; torso:
    shoulder-to-shoulder width; upper_arm: shoulder-to-elbow; forearm: elbow-to-wrist; palm and
    finger: wrist-to-middle-MCP). Starting values: head 1.1, torso 0.35, upper_arm 0.15,
    forearm 0.15, palm 0.3, finger 0.1. The builder may adjust them after the mesh sanity test.
  - `hand_points(joints: np.ndarray, side: str) -> np.ndarray` — `(T, 21, 3)`: wrist, the 15
    finger joints, five tips `p3 + TIP_EXTENSION * (p3 - p2)`.
  - `capsules(joints: np.ndarray, rest_joints: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]`
    — region -> `(a (T,3), b (T,3), radius)`. Regions: `head`, `torso`, `left_upper_arm`,
    `left_forearm`, `right_upper_arm`, `right_forearm`, and per side `{side}_palm`,
    `{side}_{finger}` (finger capsule from joint 1 to tip). Endpoints are the builder's call.
  - `penetration(points: np.ndarray, a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray`
    — `(T,)` worst `max(0, radius - distance(point, segment ab))` over points; NaN if a frame's
    points or segment are not finite.
  - `contact_excess(clip, parents) -> Dict[str, Tuple[np.ndarray, Tuple[str, ...]]]` — keys
    `hand_head` (labels `left`, `right`), `hand_body` (labels `f"{side}:{region}"` over torso and the
    other side's upper arm and forearm; never its own forearm), `hand_hand` (labels
    `f"{side}:{region}"` over the other hand's palm and fingers). Frame valid when `body_ok` and
    that side's `hand_valid` (hand_hand: both hands valid); otherwise NaN.

- [ ] **Step 1: Write the failing tests**

```python
def test_penetration_depth_and_nan():
    a = np.zeros((2, 3)); b = np.array([[0, 1.0, 0]] * 2)
    pts = np.array([[[0.01, 0.5, 0]], [[np.nan, 0, 0]]])
    d = penetration(pts, a, b, 0.05)
    assert d[0] == pytest.approx(0.04); assert np.isnan(d[1])

def test_tips_extend_distal_bone():
    clip = synthetic_clip(frames=1)
    j = forward_joints(clip.rotations, clip.rest_joints, get_skeleton().parents, clip.transl)
    pts = hand_points(j, "left")
    p2, p3 = j[0, 25 + 1], j[0, 25 + 2]                       # index2, index3
    assert any(np.allclose(t, p3 + 0.8 * (p3 - p2)) for t in pts[0, 16:])

def test_hand_moved_into_torso_counts():
    clip = synthetic_clip(frames=2)
    base = contact_excess(clip, get_skeleton().parents)["hand_body"]
    moved = clip.replace(rotations=_arm_into_torso(clip.rotations))   # helper bends left shoulder/elbow inward
    after = contact_excess(moved, get_skeleton().parents)["hand_body"]
    col = after[1].index("left:torso")
    assert np.nanmax(after[0][:, col]) > np.nanmax(base[0][:, col]) + 0.002

def test_absent_hand_contacts_are_nan():
    clip = synthetic_clip(frames=3)
    valid = clip.hand_valid.copy(); valid[:, 0] = False
    out = contact_excess(clip.replace(hand_valid=valid), get_skeleton().parents)
    assert np.isnan(out["hand_head"][0][:, 0]).all()
    assert np.isnan(out["hand_hand"][0]).all()

def test_own_forearm_not_a_region():
    labels = contact_excess(synthetic_clip(frames=1), get_skeleton().parents)["hand_body"][1]
    assert "left:left_forearm" not in labels and "left:right_forearm" in labels

@pytest.mark.skipif(not models_available(), reason="needs SMPL-X model files")
def test_radii_are_plausible_against_rest_mesh():
    # Skin the rest template once (test-only use of outputs.pose_mesh_rest is fine: tests are not
    # the measurement). For torso, forearm and head: median vertex distance to the capsule axis
    # within a factor of 2 of the capsule radius.
```

`_arm_into_torso` is a test helper: copy of rotations with the left shoulder adducted and the
left elbow flexed so the left wrist lands in front of the chest. `models_available()` follows the
existing skip pattern in `tests/clip_fixtures.py`.

- [ ] **Step 2: Run, expect ImportError.**
- [ ] **Step 3: Implement `contact.py`.**
- [ ] **Step 4: Run, expect PASS** (the mesh test may skip without models; run it here, where models are symlinked, and adjust `RADIUS_FRACTIONS` until it passes).
- [ ] **Step 5: Update `__init__.py` and `feasibility/index.md`, Black, commit** `feat: feasibility hand contact capsules`.

---

### Task 3: Measure and compare

**Files:**
- Create: `src/kinetic_augment/validation/feasibility/measure.py`
- Modify: `feasibility/__init__.py`, `feasibility/index.md`
- Test: `tests/test_validation_feasibility.py`

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces:
  - `KINDS = ("joint_limit", "speed", "hand_head", "hand_body", "hand_hand")`
  - `MARGINS = {"joint_limit": np.radians(1.0), "speed": np.radians(5.0), "hand_head": 0.002, "hand_body": 0.002, "hand_hand": 0.002}`
  - `UNITS = {"joint_limit": "rad", "speed": "rad/s", "hand_head": "m", "hand_body": "m", "hand_hand": "m"}`
  - `MEASURED_ENTRIES: Tuple[str, ...]` — the nine entries in Global Constraints.
  - `@dataclass class KindMeasure: values: np.ndarray; labels: Tuple[str, ...]; unit: str`
    (`joint_limit` = body columns then finger columns concatenated).
  - `ClipMeasures = Dict[str, KindMeasure]`
  - `measure_clip(clip: ClipData, parents: np.ndarray) -> ClipMeasures`
  - `@dataclass class KindComparison: counted: bool; added: float; worst_frame: Optional[int]; worst_label: Optional[str]; frames_counted: int; not_evaluated: int` with `to_dict()`.
    `added` is NaN when nothing was comparable.
  - `compare(before: ClipMeasures, after: ClipMeasures, aligned: bool) -> Dict[str, KindComparison]`
  - `baseline(measures: ClipMeasures) -> Dict[str, Dict[str, Any]]` — per kind
    `{"past": bool, "worst": float, "worst_label": str or None, "not_evaluated": int}`.

Rules for `compare` (from the spec):
- `not_evaluated` = number of frames where `after.values` is all-NaN across labels.
- Aligned (same row count): `diff = after - before` where both finite, else NaN. A frame counts
  when any label's diff > margin. `frames_counted` = such frames; `counted` = `frames_counted > 0`;
  `added` = `nanmax(diff)`; `worst_frame` / `worst_label` = its argmax.
- Unaligned: per label `nanmax(after) - nanmax(before)` (NaN if either column all-NaN);
  `counted` = any > margin; `added` = max of those; `worst_label` its label; `worst_frame` =
  argmax of that label in `after`; `frames_counted` = 0.
- If row counts differ but `aligned=True` is passed, raise `ValueError`.

- [ ] **Step 1: Write the failing tests**

```python
def test_already_past_and_unchanged_does_not_count():
    clip = synthetic_clip()                                  # elbows bend 0-40° about y: past ±10°
    m = measure_clip(clip, get_skeleton().parents)
    assert np.nanmax(m["joint_limit"].values) > 0
    assert not compare(m, m, aligned=True)["joint_limit"].counted

def test_pushing_further_past_counts():
    clip = synthetic_clip()
    rot = clip.rotations.copy(); rot[:, 18, 1] += np.sign(rot[:, 18, 1]) * np.radians(5)  # further out
    after = measure_clip(clip.replace(rotations=rot), get_skeleton().parents)
    c = compare(measure_clip(clip, get_skeleton().parents), after, aligned=True)["joint_limit"]
    assert c.counted and c.worst_label == "left_elbow.y"
    assert c.added == pytest.approx(np.radians(5), abs=1e-6)   # on frames already past ±0.17

def test_below_margin_does_not_count():
    # same as above with +0.5°: counted is False, added ≈ 0.5° in radians

def test_nan_before_never_counts():
    # before body_ok false on frame 3, after true and past limit at frame 3: frame 3 not counted

def test_faster_time_warp_counts_as_too_fast_unaligned():
    clip = synthetic_clip(frames=30)
    fast = clip.replace(rotations=clip.rotations[::2], times_s=clip.times_s[:15],
                        body_ok=clip.body_ok[::2], hand_valid=clip.hand_valid[::2],
                        face_valid=clip.face_valid[::2], face_local=clip.face_local[::2],
                        blendshapes=clip.blendshapes[::2], transl=clip.transl[::2])
    p = get_skeleton().parents
    c = compare(measure_clip(clip, p), measure_clip(fast, p), aligned=False)["speed"]
    assert c.counted and c.frames_counted == 0 and c.worst_label is not None

def test_aligned_with_different_lengths_raises():
    # ValueError

def test_whole_clip_absent_hand():
    # hand_valid[:, 0] False throughout, same clip both sides: hand_head not counted,
    # not_evaluated == T for hand_hand, added is NaN

def test_baseline_reports_past_source():
    b = baseline(measure_clip(synthetic_clip(), get_skeleton().parents))
    assert b["joint_limit"]["past"] and b["joint_limit"]["worst_label"].startswith(("left_elbow", "right_elbow"))
```

- [ ] **Step 2: Run, expect ImportError.**
- [ ] **Step 3: Implement `measure.py`.**
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Update `__init__.py` and `feasibility/index.md`, Black, commit** `feat: feasibility measure and compare`.

---

### Task 4: Sample block, run summary and docs

**Files:**
- Modify: `src/kinetic_augment/validation/validate.py` (`validate_sample`, `_summarise`, `_markdown`)
- Modify: `README.md` (validation section: one paragraph on the Feasibility table, the January
  limits, the elbow/wrist axis mismatch, learned ranges as next work)
- Modify: `src/kinetic_augment/validation/index.md` if any file description changes
- Test: `tests/test_validation_feasibility_report.py` (create; add the row to `tests/index.md`)

**Interfaces:**
- Consumes: `measure_clip`, `compare`, `baseline`, `MEASURED_ENTRIES`, `KINDS`, `UNITS`,
  `LIMIT_SOURCE`.
- Produces:
  - `feasibility_block(snapshots: List[StepSnapshot], parents: np.ndarray) -> Dict[str, Any]` in
    `validation/feasibility/report.py` (create; add to the package index) returning
    `{"steps": [{"name": str, "kinds": {kind: KindComparison.to_dict()}}], "whole_sample": {kind: ...},
    "source_baseline": baseline(...), "not_measured": [names]}`.
    - A step is in `steps` only if its name is in `MEASURED_ENTRIES`, `stage == "clip"`, not
      `gated` and `draw is not None`; `aligned = len(before.times_s) == len(after.times_s)`.
    - Applied entries not in `MEASURED_ENTRIES` go to `not_measured`.
    - Source = first clip-stage snapshot's `before`; final = last clip-stage snapshot's `after`
      (if no clip-stage snapshot, `whole_sample` is `{}` and baseline is from nothing: `{}`).
    - Each source/final/step clip is measured once (cache by `id()` within the call).
  - `validate.py` imports it as `from .feasibility.report import feasibility_block` (module-level
    name, so tests can monkeypatch `validate.feasibility_block`).
  - `validate_sample` adds `report["feasibility"]`: `feasibility_block(result.snapshots, result.context.parents)`,
    or `{"error": f"{type(exc).__name__}: {exc}"}` on any exception. Status computation unchanged.
  - `_summarise` adds `summary["feasibility"]`:
    `{"limit_source": LIMIT_SOURCE, "rows": {entry_or_"whole sample": {kind: {"counted": k, "applied": n, "median_added": x, "worst_added": y, "unit": u, "top": [label, ...]}}}, "baseline": {kind: {"past": share_of_sources, "worst": w}}, "errors": {sample_id: text}}`.
    - `n` = samples where the entry appears in `steps`; `k` = of those, `counted`.
    - median / worst over counted samples' `added`; `top` = the three most frequent `worst_label`s
      among counted samples.
    - Units converted for the summary: rad -> deg, rad/s -> deg/s, m -> mm.
    - Baseline counts each source clip once (dedupe by `source.clip_id` from the record).
  - `_markdown` adds a `## Feasibility` section: one table, rows = measured entries in
    `MEASURED_ENTRIES` order that appear, then `whole sample`; columns = the five kinds; cell
    `k/n · med X · worst Y unit · top: a, b, c` (`—` when n = 0, `0/n` when none counted).
    Below it: a baseline line per kind, a list of feasibility errors if any, and footnotes:
    (1) the limit source; (2) "Body joint limits are read against axis-angle components; on clip
    01991 the January table puts the elbows (y) and right wrist (z) past their limits on almost
    every frame because its axes do not match SMPL-X's T-pose frames. Read the joint_limit column
    as relative change only. Learned ranges from real clips are planned."; (3) "Timing steps are
    compared by clip-level worst, which one noisy source frame can sway."

- [ ] **Step 1: Write the failing tests**

```python
def test_block_lists_measured_steps_and_not_measured():
    snaps = [make_snapshot("body.movement_size")[0], make_snapshot("scene.view")[0]]
    block = feasibility_block(snaps, get_skeleton().parents)
    assert [s["name"] for s in block["steps"]] == ["body.movement_size"]
    assert block["not_measured"] == ["scene.view"]
    assert set(block["whole_sample"]) == set(KINDS)

def test_gated_step_left_out():
    snap, _ = make_snapshot("body.movement_size"); snap.gated = True
    assert feasibility_block([snap], get_skeleton().parents)["steps"] == []

def test_feasibility_error_does_not_change_status(monkeypatch, tmp_path):
    # generate a one-sample run (as in test_validation_end_to_end), monkeypatch
    # validate.feasibility_block to raise RuntimeError("boom"); report["feasibility"] ==
    # {"error": "RuntimeError: boom"}, report["status"] equals the status without the patch,
    # summary["feasibility"]["errors"] has the sample.

def test_summary_aggregates_counts():
    # two hand-built reports: entry X counted in one (added 0.01 rad), applied in both;
    # rows["X"]["joint_limit"] == counted 1, applied 2, worst_added ≈ 0.573 deg, top == [label]

def test_markdown_has_feasibility_table_and_footnotes():
    # _markdown(summary) contains "## Feasibility", "whole sample", "1/2", and "axis-angle"
```

- [ ] **Step 2: Run, expect failures.**
- [ ] **Step 3: Implement `report.py` and the `validate.py` changes.**
- [ ] **Step 4: Run the new tests and the whole validation suite:** `... -m pytest tests/test_validation_*.py tests/test_face_integration_validation.py -q -p no:cacheprovider` — expect all PASS (existing status tests unchanged).
- [ ] **Step 5: README paragraph, index.md rows (`feasibility/index.md`, `tests/index.md`), Black on touched files, commit** `feat: feasibility block and run-level Feasibility table`.

---

### Task 5: Smoke run on a real clip

**Files:**
- Modify: `docs/superpowers/specs/2026-11-30-anatomical-feasibility-stats-design.md` only if the
  smoke run shows a spec statement is wrong (append a dated "Smoke run" note; do not rewrite).

- [ ] **Step 1: Generate a fresh run** in the session scratchpad on clip 01991 with the default profile and 4 variants via `scripts/generate_samples.py` (see its `--help`; the earlier run used `smoke_blacklist`). Run in the background if it exceeds two minutes.
- [ ] **Step 2: Validate it** with `scripts/validate_samples.py <run_dir>`; expected exit code unchanged from before this feature (0 if no FAIL).
- [ ] **Step 3: Read `validation/summary.md`.** Check: the Feasibility table is present; every measured entry that applied has `n` equal to its applied count elsewhere in the summary; baseline joint_limit shows the source past its limits; no feasibility errors; runtime per sample noted.
- [ ] **Step 4: Record** the table and runtime in the scratchpad and a short note in the progress ledger; commit only if Step 3 required a spec note.

---

## Execution notes

- Tasks 1 → 2 → 3 → 4 → 5 are sequential (each consumes the previous interfaces).
- Final whole-branch review after Task 5.
