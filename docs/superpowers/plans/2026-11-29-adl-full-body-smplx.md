# ADL Full-Body SMPL-X Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Load every ETRI sample clip as a whole-body SMPL-X `ClipData` (pelvis-rooted body, legs, MANO hands without a face), with Hands23 contact windows carried alongside, read back as all 33 MediaPipe pose rows plus an observed mask, measured per joint group, and visible in the ETRI viewer.

**Architecture:** An opt-in `body="full"` switch threads from `converter.fit_body` through `face_pipeline.run_clip`, `ClipData`, `build_outputs` and `fit_clip_camera`; the default `"arms"` path stays byte-identical, pinned by a golden fixture captured before any change. Full-body fitting (pelvis root, spine split, leg swing IK, coarse head) lives in a new `body_model/full_body.py`. Contact (Hands23 parsing, side matching, windows, label comparison) lives in a new `augmentations/contact.py` and rides on `ClipData.contact`. An ETRI module and script run the round trip, cache it and write the report; the viewer exporter reads the cache.

**Tech Stack:** Python 3.9+, numpy, scipy, torch + smplx (existing), pytest; vanilla JS with `node --test`.

**Spec:** `docs/superpowers/specs/2026-11-29-adl-full-body-smplx-design.md`

## Global Constraints

- Python >= 3.9; Black at 100 characters on **new or touched code only**, passing explicit file paths (never reformat whole directories).
- No new dependencies. Hands23 is only read from its JSON (`data/etri_activity3d/hands23/<n>_RGB_hands23.json`).
- No GPU. Everything runs on CPU.
- Default behaviour is untouched: with `body="arms"` (the default everywhere) every existing function returns output identical to before (`np.array_equal`), and every existing test passes.
- A joint the landmarks do not support is flagged not observed, never presented as fitted. Coarse head rows 0-10 are flagged coarse, not observed.
- Model-dependent tests skip without the licensed assets (`tests.hand_assets.requires_smplx` / `requires_mano`); pure-numpy logic gets tests that run without models.
- Implementation code under `src/kinetic_augment`, tests under `tests/`, scripts under `scripts/` run from the repo root.
- Every folder touched has its `index.md` updated when a file is added, removed or renamed.
- Generated ETRI data (cache, report, labels) lives under `data/etri_activity3d/`, which `.gitignore:239` already ignores (only its `index.md` is tracked).
- Commit messages carry no AI attribution or co-author lines (owner's global rule).
- Thresholds are named module-level constants with the values given in this plan.

## Review Focus

1. **Upper-body (sign) clip in full mode**: hips unreliable on every frame -> every frame falls back to the shoulder root; no crash; arm rows equal arms mode. Test: Task 3 `test_full_mode_on_sign_clip_falls_back_and_keeps_arms`.
2. **One hip drops out mid-clip**: that frame falls back, its leg/hip rows are flagged not observed, neighbours stay pelvis-rooted. Tests: Task 2 `test_full_fit_falls_back_when_a_hip_is_unreliable`, Task 6 `test_full_readback_observed_mask_follows_placed`.
3. **Re-timing / frame dropping a full-mode clip**: masks, camera `frame_scale` and contact windows must stay aligned with frames. Test: Task 6 `test_resample_and_select_carry_full_mode_fields`.
4. **Mirroring a full-mode clip**: observed/coarse masks permute with `POSE_MIRROR`, contact sides swap. Test: Task 6 `test_mirror_swaps_masks_and_contact_sides`.
5. **Missing or sparse Hands23 data** (no JSON file, null frames from stride, more than two hands, pose wrist invisible): an empty or partial track, no crash. Tests: Task 5 `test_null_frames_are_unknown`, `test_third_hand_is_dropped`, `test_invisible_wrist_falls_back_to_hands23_side`; Task 7 `test_build_track_without_hands23_json`.

## Task Order and Parallelism

| Task | Depends on | Can run in parallel with |
|---|---|---|
| 1 Arms-mode golden fixture | none | none (must land first) |
| 2 Full-body fit (root, spine, legs) | 1 | 4, 5 |
| 3 Coarse head + `run_clip(body=)` | 2 | 4, 5 |
| 4 Per-frame-scale camera | 1 | 2, 3, 5 |
| 5 Contact module | none (pure numpy) | 2, 3, 4 |
| 6 `ClipData` / readback / camera integration | 3, 4, 5 | none |
| 7 ETRI loader, cache, report script | 6 | none |
| 8 Viewer: read-back + contact windows | 7 (cache format) | 10 |
| 9 Viewer labelling mode | 8 (same files) | 10 |
| 10 Arm quality bar (conditional shoulder anchoring) | 7 | 8, 9 |

---

### Task 1: Arms-mode golden regression fixture

Capture today's arms-mode outputs **before any other change**, so later tasks prove byte-identity.

**Files:**
- Create: `tests/arms_golden.py` (computes the arrays; `python -m tests.arms_golden --write` regenerates)
- Create: `tests/fixtures/arms_mode_golden.npz` (generated), `tests/fixtures/index.md`
- Test: `tests/test_arms_mode_golden.py`
- Modify: `tests/index.md`, `AGENTS.md` folder-index list (add `tests/fixtures/index.md`)

**Interfaces:**
- Consumes: `tests.clip_fixtures.synthetic_clip`, `tests.clip_fixtures.real_clip` (pilot clip `data/test_output/01991`), `converter.fit_body` (`converter.py:210`), `face_pipeline.geometry_valid_mask` (`face_pipeline.py:499`), `outputs.build_outputs` (`outputs.py:228`), `scene.fit_clip_camera` (`scene.py:189`), `tier1.fit_weak_camera` (`tier1.py:228`).
- Produces: `compute_arms_outputs() -> Dict[str, np.ndarray]` with keys `fit_body_pose`, `fit_global_orient`, `fit_transl`, `fit_placed` (first 30 frames of 01991 pose, `visibility >= 0.5`), `synthetic_pose_world`, `synthetic_hands_world`, `synthetic_pose_image`, `real_rotations`, `real_transl`, `real_hand_valid`, `real_pose_world`, `real_camera_scale`, `real_camera_offset`, `weak_camera_offset` (fit_weak_camera on a seeded random (10, 8, 3)/(10, 8, 2) pair), `geometry_mask` (all 2^5 boolean inputs of `geometry_valid_mask`).

- [ ] **Step 1: Write `tests/arms_golden.py`** with `compute_arms_outputs()` and a `__main__` that saves to `tests/fixtures/arms_mode_golden.npz` under `--write`.
- [ ] **Step 2: Generate the golden** — Run: `python -m tests.arms_golden --write` (needs SMPL-X, MANO, the pilot clip). Expected: file written, ~a few hundred KB.
- [ ] **Step 3: Write the test** (also skip when the golden file, the pilot clip or the face assets are absent)

```python
@requires_smplx
@requires_mano
def test_arms_mode_outputs_match_golden():
    golden = np.load(GOLDEN)
    current = compute_arms_outputs()
    assert set(current) == set(golden.files)
    for key in golden.files:
        assert np.array_equal(current[key], golden[key], equal_nan=True), key
```

- [ ] **Step 4: Run** `pytest tests/test_arms_mode_golden.py -v` — Expected: PASS (it compares against itself now; it guards every later task).
- [ ] **Step 5: Commit** `git add tests/arms_golden.py tests/fixtures tests/test_arms_mode_golden.py tests/index.md AGENTS.md && git commit -m "test: arms-mode golden outputs for the full-body work"`

---

### Task 2: Full-body fit (pelvis root, spine split, legs and feet)

**Files:**
- Create: `src/kinetic_augment/body_model/full_body.py`
- Modify: `src/kinetic_augment/body_model/converter.py:64-84` (`BodyFit` gains `coarse`, `fallback`), `converter.py:210` (`fit_body` gains `body`), `converter.py:267` (`reconstruct_body` reads full correspondence when `fit.body == "full"`)
- Modify: `src/kinetic_augment/body_model/index.md`
- Test: `tests/test_full_body.py`

**Interfaces:**
- Consumes: `torso_rotation` (`converter.py:105`), `_torso_apex` (`converter.py:147`), `_hang_unplaced_bones` (`converter.py:179`), `solve_swing_ik(landmarks, skeleton, bones, global_orient)` (`swing_ik.py:80`, one bone per driven joint), `SMPLX_ARM_BONES` (`swing_ik.py:32`), `forward_kinematics`.
- Produces (in `full_body.py`):
  - `BODY_MODES = ("arms", "full")`
  - `SMPLX_LEG_BONES: List[BoneSpec] = [(1, 4, 23, 25), (4, 7, 25, 27), (7, 10, 27, 31), (2, 5, 24, 26), (5, 8, 26, 28), (8, 11, 28, 32)]` (hip->knee, knee->ankle, ankle->foot from ankle to foot index)
  - `SPINE_JOINTS = (3, 6, 9)`, `SPINE_SHARES = (1 / 3, 1 / 3, 1 / 3)`
  - `FULL_CORRESPONDENCE = ARM_CORRESPONDENCE + [(1, 23), (2, 24), (4, 25), (5, 26), (7, 27), (8, 28)]`
  - `pelvis_rotation(landmarks, usable, skeleton) -> Optional[np.ndarray]` (3x3; None when either hip unusable): `torso_rotation` on rest hips 1/2 vs observed 23/24 with apex = shoulder midpoint.
  - `spine_rotations(pelvis: np.ndarray, upper: np.ndarray) -> np.ndarray` (3, 3) axis-angle for joints 3, 6, 9: `Q = pelvis.T @ upper`, each joint gets `share * rotvec(Q)`; composing them reproduces `Q` exactly.
  - `fit_full_body(landmarks, validity, skeleton) -> BodyFit`
  - `placed_full(usable: np.ndarray, pelvis_ok: bool) -> np.ndarray` (33,) bool
- `BodyFit` new fields (defaults keep arms mode unchanged): `body: str = "arms"`, `coarse: Optional[np.ndarray] = None` ((33,) bool), `fallback: bool = False`.
- `fit_body(landmarks, validity, skeleton, body: str = "arms") -> BodyFit`; `"full"` delegates to `full_body.fit_full_body` (local import, avoids a cycle); any other value -> `ValueError`.

`fit_full_body` order:
1. Both shoulders required (same `ValueError` as arms mode).
2. `pelvis = pelvis_rotation(...)`. If None: run the arms-mode fit unchanged, return it with `body="full"`, `fallback=True` (legs, hips not placed).
3. `upper = torso_rotation(rest shoulders, observed shoulders, rest_apex=rest hip centre, obs_apex=observed hip centre)`; root = `pelvis`; joints 3/6/9 = `spine_rotations(pelvis, upper)`.
4. `solve_swing_ik(masked, skeleton, SMPLX_ARM_BONES + SMPLX_LEG_BONES, global_orient=root)`, preserving the spine rotations (pass them in by solving with the spine already in `local`: add an optional `initial: Optional[np.ndarray] = None` (num_joints, 3) parameter to `solve_swing_ik`, default None = today's behaviour).
5. `_hang_unplaced_bones` for arms only (unplaced legs stay at rest).
6. `transl = mean(observed hips 23/24) - mean(posed SMPL-X joints 1/2)`.
7. `placed = placed_full(usable, True)`: shoulders, hips; elbows/wrists by chain (as `_placed_landmarks`); knees/ankles/foot index (31/32) by chain from the hip; heels 29/30 placed iff that foot index is placed and the heel is usable.

Leg visibility uses the caller's validity (`face_pipeline.VISIBILITY_THRESHOLD = 0.5`); no extra threshold and no gap smoothing in this plan (the report's observed-frame counts will show whether that needs revisiting). `fit_shape` stays arm-only in full mode.

- [ ] **Step 1: Write the failing tests** (`tests/test_full_body.py`, `requires_smplx`, landmarks posed from SMPL-X as `tests/test_converter.py:landmarks_from` does, extended to the leg joints)

```python
def test_spine_rotations_compose_to_relative_torso():
    pelvis = Rotation.from_rotvec([0.1, 0.2, 0.0]).as_matrix()
    upper = Rotation.from_rotvec([0.4, -0.1, 0.3]).as_matrix()
    r = Rotation.from_rotvec(spine_rotations(pelvis, upper))
    assert np.allclose((r[0] * r[1] * r[2]).as_matrix(), pelvis.T @ upper, atol=1e-9)

def test_full_fit_recovers_bent_torso_and_legs(skeleton):
    # pose: root yaw 30 deg, spine bend 20 deg split over 3/6/9, knees flexed 60 deg
    fit = fit_body(landmarks, validity, skeleton, body="full")
    recon = reconstruct_body(fit, skeleton)
    rows = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    assert np.nanmax(np.linalg.norm(recon[rows] - landmarks[rows], axis=1)) < 1e-3
    assert fit.body == "full" and not fit.fallback

def test_full_fit_falls_back_when_a_hip_is_unreliable(skeleton):
    validity[24] = False
    full = fit_body(landmarks, validity, skeleton, body="full")
    arms = fit_body(landmarks, validity, skeleton)
    assert full.fallback
    arm_rows = slice(15 * 3, 21 * 3)                 # joints 16-21 (neck/head become coarse in Task 3)
    assert np.array_equal(full.body_pose[arm_rows], arms.body_pose[arm_rows])
    assert np.array_equal(full.global_orient, arms.global_orient)
    assert np.array_equal(full.transl, arms.transl)
    assert not full.placed[23:33].any()

def test_unobserved_leg_stays_at_rest_and_unplaced(skeleton):
    validity[[25, 27, 29, 31]] = False          # left knee and below
    fit = fit_body(landmarks, validity, skeleton, body="full")
    assert np.allclose(fit.body_pose.reshape(21, 3)[[0, 3, 6]], 0.0)   # joints 1, 4, 7
    assert not fit.placed[[25, 27, 29, 31]].any() and fit.placed[23]

def test_unknown_body_mode_raises(skeleton):
    with pytest.raises(ValueError):
        fit_body(landmarks, validity, skeleton, body="legs")
```

- [ ] **Step 2: Run** `pytest tests/test_full_body.py -v` — Expected: FAIL (`ImportError: full_body`).
- [ ] **Step 3: Implement** the interfaces above in `full_body.py`, `converter.py` and the `initial` parameter of `solve_swing_ik`.
- [ ] **Step 4: Run** `pytest tests/test_full_body.py tests/test_converter.py tests/test_swing_ik.py tests/test_arms_mode_golden.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `git add src/kinetic_augment/body_model/{full_body,converter,swing_ik}.py src/kinetic_augment/body_model/index.md tests/test_full_body.py && git commit -m "feat: opt-in full-body fit with pelvis root, spine split and leg swing IK"`

---

### Task 3: Coarse neck/head and `run_clip(body=...)`, hands without a face

**Files:**
- Modify: `src/kinetic_augment/body_model/skeleton.py:117-128` (`_set_shape` also sets `rest_ears`, `rest_eyes`)
- Modify: `src/kinetic_augment/body_model/full_body.py` (coarse head)
- Modify: `src/kinetic_augment/body_model/face_pipeline.py:121` (`ClipFaceResult`), `:177` (`run_clip`), `:281` and `:451` (pass `body`), `:377` and `:499` (`geometry_valid_mask`), `:407` (`_assemble`)
- Test: `tests/test_full_body.py` (coarse head), `tests/test_face_pipeline.py` (full mode)

**Interfaces:**
- Consumes: Task 2 `fit_body(..., body)`, `BodyFit.coarse`; `head_converter.split_neck_head(rotations, transl, skeleton, ear_rest, head_world, observed_ear_mid)` (`head_converter.py:197`), `torso_rotation`.
- Produces:
  - `SMPLXSkeleton.rest_ears: (2, 3)` (left, right; vertices `smplx.vertex_ids["smplx"]["lear"/"rear"]`), `SMPLXSkeleton.rest_eyes: (2, 3)` (`"leye"/"reye"`), shaped like `rest_nose`.
  - `full_body.COARSE_HEAD_PAIRS = ((7, 8, "rest_ears"), (2, 5, "rest_eyes"))` — first pair with both landmarks usable wins; the nose (0) is required.
  - `full_body.coarse_head(landmarks, usable, rotations, transl, skeleton) -> Optional[Tuple[np.ndarray, np.ndarray]]` -> (neck, head) local axis-angle: head world = `torso_rotation(rest pair, observed pair, rest_apex=rest_nose, obs_apex=observed nose)`, split by `split_neck_head` with the ear midpoint when ears are usable. Called last in `fit_full_body` (also on fallback frames); writes joints 12/15 and sets `BodyFit.coarse[0:11] = True` when it returns a value.
  - `run_clip(hands, face, models, frames=None, depth_corrected=False, fov_deg=..., attach_face_stream=True, body: str = "arms") -> ClipFaceResult`.
  - `ClipFaceResult` new fields (default None): `body_mode: str = "arms"`, `pose_placed: np.ndarray = None` ((T, 33) bool), `pose_coarse: np.ndarray = None` ((T, 33) bool), `pelvis_rooted: np.ndarray = None` ((T,) bool, not fallback). Filled only in full mode.
  - `geometry_valid_mask(head_reliable, body_valid, hands_posed, wrist_corrected, wrist_reached, require_head: bool = True)`; full mode passes `require_head=False`.
  - In full mode `_assemble` keeps the body fit's neck/head when `head.valid` is False (today `attach_head` would zero them, `face_pipeline.py:415`); jaw stays zero.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_full_body.py
def test_coarse_head_recovers_head_yaw(skeleton):
    # pose head joint 15 yawed 25 deg; landmarks 0, 2, 5, 7, 8 from the posed nose/eye/ear vertices
    neck, head = coarse_head(landmarks, usable, rotations, transl, skeleton)
    world = global head rotation from (neck, head)
    assert angle_between(world, true_head_world) < np.radians(3)

def test_coarse_head_needs_the_nose(skeleton):
    usable[0] = False
    assert coarse_head(landmarks, usable, rotations, transl, skeleton) is None

def test_full_fit_flags_head_rows_coarse_not_placed(skeleton):
    fit = fit_body(landmarks, validity, skeleton, body="full")
    assert fit.coarse[:11].all() and not fit.placed[:11].any()

# tests/test_face_pipeline.py
def test_geometry_mask_without_head_requirement():
    m = geometry_valid_mask(False, True, [True, True], [False, False], [False, False], require_head=False)
    assert m.tolist() == [True, True]
    assert geometry_valid_mask(False, True, [True, True], [False, False], [False, False]).tolist() == [False, False]

@requires_smplx
@requires_mano
def test_full_mode_on_sign_clip_falls_back_and_keeps_arms():
    arms = run_clip(hands, face, models, frames=span[:20])
    full = run_clip(hands, face, models, frames=span[:20], body="full")
    fb = ~full.pelvis_rooted
    assert fb.any()                                   # the pilot clip's hips are mostly unreliable
    arm_joints = list(range(16, 22))
    assert np.allclose(full.rotations[fb][:, arm_joints], arms.rotations[fb][:, arm_joints])
    assert np.allclose(full.transl[fb], arms.transl[fb])

@requires_smplx
@requires_mano
def test_full_mode_keeps_hands_without_a_face():
    # face clip with every frame invalid (as ETRI)
    full = run_clip(hands, faceless, models, frames=span[:20], body="full")
    arms = run_clip(hands, faceless, models, frames=span[:20])
    assert not arms.geometry_valid.any()
    assert full.geometry_valid[hands.present[span[:20]]].any()
```

- [ ] **Step 2: Run** `pytest tests/test_full_body.py tests/test_face_pipeline.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** `pytest tests/test_full_body.py tests/test_face_pipeline.py tests/test_head_converter.py tests/test_arms_mode_golden.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `git add src/kinetic_augment/body_model/{skeleton,full_body,face_pipeline}.py tests/test_full_body.py tests/test_face_pipeline.py && git commit -m "feat: coarse head from pose landmarks and full-body run_clip with faceless hands"`

---

### Task 4: Per-frame-scale weak camera

**Files:**
- Modify: `src/kinetic_augment/augmentations/tier1.py:199-265` (`WeakCamera`, `fit_weak_camera`)
- Modify: `src/kinetic_augment/augmentations/clip.py:222-239` (`select_frames` uses `WeakCamera.take`)
- Modify: `src/kinetic_augment/augmentations/scene.py:141-186` (`Uncentre` docstring: reference scale)
- Test: `tests/test_weak_camera.py` (create)

**Interfaces:**
- Produces:
  - `WeakCamera(scale, offset, residual, frame_scale: Optional[np.ndarray] = None)` — `frame_scale` (T,) multiplies `scale` per frame; None = today's single scale.
  - `WeakCamera.project(points)` uses `scale * frame_scale[t]` when set.
  - `WeakCamera.resampled(times)` interpolates `frame_scale` linearly as it does `offset`.
  - `WeakCamera.take(index: np.ndarray) -> WeakCamera` (offset and frame_scale rows).
  - `WeakCamera.world_shift(image_shift)` divides by the reference `scale` (the clip median, since `frame_scale` is normalised to median 1); exact on median-scale frames.
  - `fit_weak_camera(world, image, pixel_size=None, per_frame: bool = False, smooth_frames: int = SCALE_SMOOTH_FRAMES)`; `per_frame=True` requires `pixel_size` (else `ValueError`).
  - `SCALE_SMOOTH_FRAMES = 15` (~0.5 s at 29.97 fps), `MIN_SCALE_POINTS = 3`.

Per-frame fit: per usable frame (>= `MIN_SCALE_POINTS` points) the centred least-squares scale, one value for both axes; frames without one take the nearest frame's; smooth `log(scale)` with a centred moving average of `smooth_frames` (window shrinks at the ends); reference = median; `frame_scale = scale_t / reference`; offsets refitted per frame with the smoothed scale; residual as today.

- [ ] **Step 1: Write the failing tests**

```python
def test_project_without_frame_scale_is_unchanged():
    cam = WeakCamera((0.5, 0.5), offset, 0.0)
    assert np.array_equal(cam.project(points), 0.5 * points[..., :2] + offset[:, None])

def test_project_with_frame_scale_scales_each_frame():
    cam = WeakCamera((0.5, 0.5), np.zeros((2, 2)), 0.0, frame_scale=np.array([1.0, 2.0]))
    uv = cam.project(np.ones((2, 1, 3)))
    assert np.allclose(uv[0], 0.5) and np.allclose(uv[1], 1.0)

def test_per_frame_fit_recovers_a_scale_ramp():
    # 40 frames, true scale ramps 0.4 -> 0.8 per metre, 10 points per frame, no noise
    cam = fit_weak_camera(world, image, pixel_size=(1920, 1080), per_frame=True, smooth_frames=1)
    assert np.allclose(cam.project(world), image, atol=1e-6)
    assert np.isclose(np.median(cam.frame_scale), 1.0)

def test_smoothing_suppresses_a_one_frame_scale_spike():
    smooth = fit_weak_camera(world, spiked, pixel_size=(1920, 1080), per_frame=True)
    raw = fit_weak_camera(world, spiked, pixel_size=(1920, 1080), per_frame=True, smooth_frames=1)
    assert abs(smooth.frame_scale[20] - 1) < abs(raw.frame_scale[20] - 1)

def test_frames_with_too_few_points_take_the_nearest_scale():
    image[5, 1:] = np.nan                       # one point left on frame 5
    cam = fit_weak_camera(world, image, pixel_size=(1920, 1080), per_frame=True, smooth_frames=1)
    assert np.isfinite(cam.frame_scale).all() and np.isclose(cam.frame_scale[5], cam.frame_scale[4])

def test_per_frame_needs_pixel_size():
    with pytest.raises(ValueError):
        fit_weak_camera(world, image, per_frame=True)

def test_take_and_resampled_carry_frame_scale():
    cam = WeakCamera((1.0, 1.0), np.zeros((3, 2)), 0.0, frame_scale=np.array([1.0, 2.0, 3.0]))
    assert cam.take(np.array([2, 0])).frame_scale.tolist() == [3.0, 1.0]
    assert np.allclose(cam.resampled(np.array([0.5])).frame_scale, [1.5])
```

- [ ] **Step 2: Run** `pytest tests/test_weak_camera.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** `pytest tests/test_weak_camera.py tests/test_tier1*.py tests/test_scene*.py tests/test_arms_mode_golden.py -v` (whichever exist) — Expected: PASS.
- [ ] **Step 5: Commit** `git add src/kinetic_augment/augmentations/{tier1,clip,scene}.py tests/test_weak_camera.py tests/index.md && git commit -m "feat: optional per-frame smoothed scale on the weak camera"`

---

### Task 5: Contact module (Hands23 track, side matching, windows, label comparison)

Pure numpy; no models.

**Files:**
- Create: `src/kinetic_augment/augmentations/contact.py`
- Modify: `src/kinetic_augment/augmentations/index.md`
- Test: `tests/test_contact.py`

**Interfaces:**
- Produces:
  - Kinds: `NONE, OBJECT, BODY, UNKNOWN = 0, 1, 2, -1`; `CONTACT_KIND = {"no_contact": NONE, "object_contact": OBJECT, "obj_to_obj_contact": OBJECT, "self_contact": BODY, "other_person_contact": BODY}`; `KIND_NAMES = {OBJECT: "object", BODY: "body"}`.
  - Constants: `WRIST_BOX_MAX_GAP = 0.5` (pixel distance from pose wrist to the Hands23 box, in box diagonals; beyond it the frame is UNKNOWN), `OPEN_FRAMES = 3`, `CLOSE_FRAMES = 5`, `MAX_UNKNOWN_FRAMES = 15`, `STILL_SPEED_M_S = 0.15`, `NEAR_HEAD_M = 0.25`, `CROSS_CHECK_STEP = 0.15`, `MATCH_IOU = 0.3`, `WRIST_VISIBILITY = 0.5`.
  - `@dataclass(frozen=True) class ContactTrack`: `raw: Tuple[Optional[dict], ...]` (per frame, the Hands23 JSON frame unchanged), `found (T, 2) bool`, `kind (T, 2) int`, `label: Tuple[Tuple[Optional[str], Optional[str]], ...]` (raw contact string per side), `score (T, 2)`, `box (T, 2, 4)`, `obj_box (T, 2, 4)`, `obj_score (T, 2)`, `wrist_gap (T, 2)` (NaN-filled where absent), `windows: Tuple[ContactWindow, ...] = ()`, `mirrored: bool = False`. Index 0 = anatomical left. Methods `take(index: np.ndarray) -> ContactTrack` (rows picked; each window remapped to the first/last output frame whose source frame lies in it, dropped if none) and `mirror() -> ContactTrack` (swap axis 1, swap window hands, flip `mirrored`; boxes stay in source-image coordinates).
  - `@dataclass(frozen=True) class ContactWindow`: `hand: str`, `kind: str`, `start: int`, `end: int` (inclusive frames), `confidence: float`, `obj_boxes: np.ndarray` ((end-start+1, 4), NaN rows); `to_json() -> dict` (`obj_boxes` as lists with null rows), `from_json(d) -> ContactWindow`.
  - `match_sides(hands: List[dict], wrists_px: np.ndarray, wrist_ok: np.ndarray) -> List[Optional[int]]` — per Hands23 hand, its anatomical side or None. Greedy smallest box-centre-to-wrist pixel distance over visible wrists; a side whose wrist is not visible goes to an unmatched hand whose Hands23 `side` label names it.
  - `build_track(hands23: Optional[dict], pose_image: np.ndarray, pose_visibility: np.ndarray, width: int, height: int, n_frames: int) -> ContactTrack` — `hands23` is the parsed JSON (`{"frames": [...]}`) or None (empty track: all UNKNOWN).
  - `contact_windows(track, wrist_world: np.ndarray, nose_world: np.ndarray, fps: float) -> Tuple[ContactWindow, ...]`.
  - `ContactComparison` dataclass: `verified: bool`, `labels: int`, `rule: int`, `matched: int`, `missed: int`, `false_contacts: int`, `kind_mismatch: int`, `start_error_s: List[float]`, `end_error_s: List[float]` (signed, rule minus label).
  - `compare_windows(rule, labels: Optional[Sequence[ContactWindow]], fps) -> ContactComparison` — `labels=None` -> `verified=False`, counts zero. Per hand, greedy match by temporal IoU >= `MATCH_IOU`.
  - Labels file format (the viewer writes it in Task 9): `{"clip": "1", "n_frames": 143, "fps": 29.97, "windows": [{"hand": "left", "kind": "object", "start": 10, "end": 40}]}`; `load_labels(path) -> Optional[List[ContactWindow]]` (None if missing; `confidence=1.0`, NaN boxes).

Per-frame signal per side: `kind` from `CONTACT_KIND`, UNKNOWN where the frame is null, the hand is not found, or `wrist_gap > WRIST_BOX_MAX_GAP`. Window rule (hysteresis over "any contact"):

```
closed: OPEN_FRAMES consecutive contact frames open a window at the first of them
open:   CLOSE_FRAMES consecutive NONE frames, or more than MAX_UNKNOWN_FRAMES consecutive
        UNKNOWN frames, close it; end = the last contact frame
        (shorter NONE / UNKNOWN runs inside are filled; a run shorter than OPEN_FRAMES never opens)
kind = majority of OBJECT vs BODY frames in the window (tie -> object)
base = (frames of that kind / window length) * mean Hands23 score on them
object window: median wrist speed < STILL_SPEED_M_S -> +CROSS_CHECK_STEP, else -CROSS_CHECK_STEP
body window: wrist within NEAR_HEAD_M of the nose on >= half its frames -> +CROSS_CHECK_STEP
confidence = clip(base + adjustment, 0, 1)
```

- [ ] **Step 1: Write the failing tests** (helper `_track(kinds_left, kinds_right)` builds a track from per-frame kind lists)

```python
def test_short_gap_is_filled_into_one_window():   # 6 object, 2 none, 6 object
    assert [(w.start, w.end) for w in contact_windows(t, still, far_nose, 30)] == [(0, 13)]
def test_long_gap_splits_windows():                # 6 object, 6 none, 6 object -> two windows
def test_single_frame_and_two_frame_blips_never_open():
def test_self_and_other_person_merge_to_body():
    assert {w.kind for w in windows} == {"body"}
def test_far_box_counts_as_unknown():              # wrist_gap 0.8 on every frame -> no window
def test_still_wrist_raises_object_confidence():
    assert still_window.confidence > moving_window.confidence
def test_near_head_raises_body_confidence():
def test_null_frames_are_unknown():                # raw None frames -> kind UNKNOWN, no crash
def test_match_sides_swaps_mislabelled_hand():     # Hands23 "left" box at the right wrist -> side 1
def test_third_hand_is_dropped():                  # three boxes, the far one -> None
def test_invisible_wrist_falls_back_to_hands23_side():
def test_take_remaps_windows_and_drops_empty():
    t2 = track.take(np.array([0, 2, 4, 6]))        # window 2..5 -> output frames 1..2
def test_mirror_swaps_sides_and_window_hands():
    m = track.mirror()
    assert np.array_equal(m.kind[:, 0], track.kind[:, 1]) and m.windows[0].hand == "right"
def test_compare_counts_misses_false_contacts_and_timing():
    c = compare_windows([w("left", "object", 12, 38), w("right", "body", 50, 60)],
                        [w("left", "object", 10, 40), w("left", "object", 80, 90)], fps=30)
    assert (c.matched, c.missed, c.false_contacts) == (1, 1, 1)
    assert np.isclose(c.start_error_s[0], 2 / 30) and np.isclose(c.end_error_s[0], -2 / 30)
def test_compare_without_labels_is_unverified():
    assert compare_windows(rule, None, 30).verified is False
def test_window_json_round_trip():
```

- [ ] **Step 2: Run** `pytest tests/test_contact.py -v` — Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement** `contact.py` per the interfaces.
- [ ] **Step 4: Run** `pytest tests/test_contact.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `git add src/kinetic_augment/augmentations/contact.py src/kinetic_augment/augmentations/index.md tests/test_contact.py tests/index.md && git commit -m "feat: Hands23 contact track and contact windows"`

---

### Task 6: `ClipData`, full readback and full-mode camera

**Files:**
- Modify: `src/kinetic_augment/augmentations/clip.py:69-107` (`ClipData` fields), `:120` (`clip_from_result`), `:190` (`resample_clip`), `:222` (`select_frames`)
- Modify: `src/kinetic_augment/augmentations/outputs.py:47` (`ClipOutputs`), `:228` (`build_outputs`)
- Modify: `src/kinetic_augment/augmentations/scene.py:189` (`fit_clip_camera`)
- Create: `src/kinetic_augment/body_model/pose_readback.py`
- Modify: `src/kinetic_augment/body_model/index.md`, `src/kinetic_augment/augmentations/index.md`
- Test: `tests/test_full_readback.py`

**Interfaces:**
- Consumes: Task 3 `ClipFaceResult.body_mode/pose_placed/pose_coarse`; Task 4 `WeakCamera.take`, `fit_weak_camera(..., per_frame=True)`; Task 5 `ContactTrack.take/mirror`; `_skin(..., vertex_ids=)` (`outputs.py:137`); `POSE_MIRROR` (`tier1.py:123`).
- Produces:
  - `ClipData` new trailing fields: `body_mode: str = "arms"`, `pose_observed: Optional[np.ndarray] = None` ((T, 33) bool), `pose_coarse: Optional[np.ndarray] = None` ((T, 33) bool), `contact: Optional["ContactTrack"] = None`.
  - `clip_from_result(clip_id, result, hands, face, skeleton, contact=None)` copies the full-mode fields when `result.body_mode == "full"`.
  - `resample_clip` / `select_frames` pick mask rows (nearest frame) and call `contact.take(...)` (resample passes `nearest`).
  - `ClipOutputs` new trailing fields: `pose_observed: Optional[np.ndarray] = None`, `pose_coarse: Optional[np.ndarray] = None`, `contact: Optional[ContactTrack] = None`.
  - `pose_readback.POSE_JOINT_ROWS: Dict[int, int]` = `{11: 16, 12: 17, 13: 18, 14: 19, 15: 20, 16: 21, 23: 1, 24: 2, 25: 4, 26: 5, 27: 7, 28: 8, 17: 31, 18: 46, 19: 25, 20: 40, 21: 38, 22: 53}` (MediaPipe row -> SMPL-X joint; 17-22 are pinky1, index1, thumb2).
  - `pose_readback.POSE_VERTEX_ROWS: Dict[int, int]` — MediaPipe row -> SMPL-X vertex: rows 0, 2, 5, 7, 8, 29, 30, 31, 32 from `smplx.vertex_ids["smplx"]` (`nose`, `leye`, `reye`, `lear`, `rear`, `LHeel`, `RHeel`, `LBigToe`, `RBigToe`); rows 1, 3, 4, 6, 9, 10 hard-coded as the rest-mesh vertex nearest `load_face_correspondence().points(rest_vertices, (362, 263, 133, 33, 291, 61))` (computed once by the implementer with the neutral model; record the snippet in a comment).
  - `pose_readback.read_pose(joints: np.ndarray, vertices: np.ndarray) -> np.ndarray` (33, 3); `vertices` holds only `POSE_VERTEX_IDS` (the values of `POSE_VERTEX_ROWS`, in row order).
  - `build_outputs` in full mode: skin `tip_ids + POSE_VERTEX_IDS`, fill all 33 rows with `read_pose`; `pose_observed = clip.pose_observed & posed[:, None]`, rows 17/19/21 and 18/20/22 set from `hand_valid` per side; `pose_coarse = clip.pose_coarse & posed[:, None]`; on mirror permute both masks with `POSE_MIRROR` and use `clip.contact.mirror()`. In arms mode all new fields stay None and the code path is unchanged.
  - `fit_clip_camera(clip, hands, skeleton, frames=None)`: when `clip.body_mode == "full"`, world rows = every pose row with `pose_observed` (plus valid hands), image rows with visibility >= 0.5, `per_frame=True`; arms mode unchanged.

- [ ] **Step 1: Write the failing tests** (`requires_smplx`; build a full-mode `ClipData` by posing known rotations, as `tests/clip_fixtures.synthetic_clip` does, with `body_mode="full"` and masks)

```python
def test_full_readback_fills_all_rows_on_posed_frames():
    out = build_outputs(full_clip, skeleton)
    assert np.isfinite(out.pose_world[full_clip.body_ok]).all()

def test_full_readback_joint_rows_match_skinned_joints():
    # rows in POSE_JOINT_ROWS equal pose_mesh_rest joints exactly

def test_vertex_rows_sit_near_face_correspondence():   # needs FLAME assets
    assert max distance from rows 1, 3, 4, 6, 9, 10 to corr points < 0.005

def test_full_readback_observed_mask_follows_placed():
    # frame 3 has pose_observed rows 23-32 False (fallback); hand 0 invalid on frame 4
    out = build_outputs(full_clip, skeleton)
    assert not out.pose_observed[3, 23:33].any() and not out.pose_observed[4, [17, 19, 21]].any()
    assert out.pose_coarse[:, :11].all() and not (out.pose_coarse & out.pose_observed).any()

def test_mirror_swaps_masks_and_contact_sides():
    out = build_outputs(full_clip.replace(scene=SceneTransform(mirror=True)), skeleton)
    assert np.array_equal(out.pose_observed, base.pose_observed[:, POSE_MIRROR])
    assert out.contact.mirrored and out.contact.windows[0].hand == "right"

def test_resample_and_select_carry_full_mode_fields():
    r = resample_clip(full_clip, np.linspace(0, full_clip.frames - 1, 7))
    assert r.pose_observed.shape == (7, 33) and len(r.camera.frame_scale) == 7
    s = select_frames(full_clip, np.array([0, 2, 4]))
    assert s.contact.found.shape == (3, 2)

def test_arms_clip_outputs_have_no_masks():
    out = build_outputs(synthetic_clip(), skeleton)
    assert out.pose_observed is None and out.contact is None

def test_full_camera_is_per_frame():
    cam = fit_clip_camera(full_clip, hands_stub, skeleton)
    assert cam.frame_scale is not None
```

- [ ] **Step 2: Run** `pytest tests/test_full_readback.py -v` — Expected: FAIL.
- [ ] **Step 3: Compute the six face vertex ids** with the neutral model and hard-code them in `pose_readback.py`; implement the remaining interfaces.
- [ ] **Step 4: Run** `pytest tests/test_full_readback.py tests/test_arms_mode_golden.py tests/ -k "clip or outputs or scene or chain or timing" -v` — Expected: PASS.
- [ ] **Step 5: Commit** `git add src/kinetic_augment/augmentations/{clip,outputs,scene}.py src/kinetic_augment/body_model/pose_readback.py src/kinetic_augment/*/index.md tests/test_full_readback.py tests/index.md && git commit -m "feat: full 33-row readback with observed mask, contact on ClipData, per-frame camera in full mode"`

---

### Task 7: ETRI loader, cache and round-trip report

**Files:**
- Create: `src/kinetic_augment/augmentations/etri.py`
- Create: `scripts/run_etri_round_trip.py`
- Modify: `src/kinetic_augment/augmentations/index.md`, `scripts/index.md`, `data/etri_activity3d/index.md` (add `cache/`, `report/`, `contact_labels/`), `AGENTS.md` (one line under "Current stack": the ETRI full-body round trip and its script)
- Test: `tests/test_etri.py`

**Interfaces:**
- Consumes: `hand_observations.load_hand_clip`, `face_observations.load_face_clip`, `face_pipeline.load_face_models` (`face_pipeline.py:67`), Task 3 `run_clip(..., body=)`, Task 5 `build_track`, `contact_windows`, `compare_windows`, `load_labels`, Task 6 `clip_from_result(..., contact=)`, `build_outputs`, `fit_clip_camera`.
- Produces (`etri.py`):
  - `DEFAULT_LANDMARKS = Path("data/etri_activity3d/landmarks")`, `DEFAULT_HANDS23 = Path("data/etri_activity3d/hands23")`, `DEFAULT_CACHE = Path("data/etri_activity3d/cache")`, `DEFAULT_LABELS = Path("data/etri_activity3d/contact_labels")`, `DEFAULT_REPORT = Path("data/etri_activity3d/report")`.
  - `GROUPS = {"head": tuple(range(11)), "torso": (11, 12, 23, 24), "arms": (13, 14, 15, 16), "legs": tuple(range(25, 33))}`; `ARM_BAR_ROWS = (11, 12, 13, 14, 15, 16)`; `ARM_BAR_M = 0.01`; `LIMBS = {"left arm": (11, 13, 15), "right arm": (12, 14, 16), "left leg": (23, 25, 27), "right leg": (24, 26, 28)}`.
  - `@dataclass class EtriInputs: clip_id: str; hands: HandClip; face: FaceClip; hands23: Optional[dict]`.
  - `etri_clip_ids(landmarks_dir=DEFAULT_LANDMARKS) -> List[str]` (sorted by `(len, str)` like `export_etri_viewer.py`).
  - `load_etri_inputs(clip_id, landmarks_dir=DEFAULT_LANDMARKS, hands23_dir=DEFAULT_HANDS23) -> EtriInputs`.
  - `build_etri_clip(inputs, models, body="full", frames=None) -> Tuple[ClipData, ClipFaceResult]` — run_clip, `build_track` on the result's frames, then `dataclasses.replace(track, windows=contact_windows(...))` (wrists 15/16 and nose 0 from `pose_world`), clip with contact, camera from `fit_clip_camera(..., frames=result.frames)`.
  - `GroupError` dataclass: `world_median_m: float`, `image_median_px: float`, `points: int`.
  - `round_trip_errors(outputs, inputs, frames, body) -> Dict[str, GroupError]` — world error on rows that are `pose_observed` (arms mode: rows 11-16 placed) and input visibility >= 0.5; image error in pixels against `pose_image`; `"hands"` group: world error after subtracting each hand's wrist from both, image error against `hands.image`, on `hand_valid` frames.
  - `observed_frames(outputs) -> Dict[str, int]` — frames with every row of each `LIMBS` entry observed, plus `"left hand"`, `"right hand"` (`hand_valid`) and `"pelvis rooted"`.
  - `save_cache(path, clip, outputs, result) -> None` / `load_cache(path) -> Dict[str, Any]`: one `.npz` per clip, `<n>_full.npz`, keys `rotations, transl, betas, rest_joints, body_ok, hand_valid, times_s, fps, pose_observed, pose_coarse, camera_scale, camera_offset, camera_frame_scale, pose_world, pose_image, hands_world, hands_image, frames, contact_windows_json` (a JSON string of `[w.to_json()]`) and `contact_raw_json`.
  - `write_report(rows: List[dict], out_dir) -> Tuple[Path, Path]` -> `round_trip_report.md` and `round_trip_report.json`. Per clip: group errors for full mode and arms mode, arm-bar delta (full minus arms median on `ARM_BAR_ROWS`) with `PASS`/`EXCEEDS` against `ARM_BAR_M`, observed-frame counts, contact window count, and the `ContactComparison` or the literal text `contact: unverified (no labels)`.
- Script: `python scripts/run_etri_round_trip.py [--clips 1 10] [--landmarks ...] [--hands23 ...] [--cache ...] [--labels ...] [--report ...] [--model-dir models]` runs both modes per clip, caches full mode, writes the report, prints one line per clip.

- [ ] **Step 1: Write the failing tests**

```python
def test_round_trip_errors_on_synthetic_outputs():          # no models
    # outputs = inputs + 0.01 m on legs, exact elsewhere
    errs = round_trip_errors(outputs, inputs, frames, "full")
    assert np.isclose(errs["legs"].world_median_m, 0.01) and errs["arms"].world_median_m == 0

def test_errors_skip_unobserved_and_low_visibility_rows():
def test_observed_frames_counts_limbs():
def test_cache_round_trip(tmp_path):                         # hand-built ClipData, no models
    save_cache(tmp_path / "1_full.npz", clip, outputs, result_stub)
    data = load_cache(tmp_path / "1_full.npz")
    assert np.array_equal(data["pose_observed"], outputs.pose_observed)
    assert [ContactWindow.from_json(w) for w in json.loads(data["contact_windows_json"])] == list(windows)

def test_report_says_unverified_without_labels(tmp_path):
    md, _ = write_report([row_without_labels], tmp_path)
    assert "contact: unverified (no labels)" in md.read_text()

def test_report_flags_arm_bar_excess(tmp_path):              # delta 0.015 -> "EXCEEDS"

def test_build_track_without_hands23_json(tmp_path):         # missing JSON -> inputs.hands23 None, empty windows

@requires_smplx
@requires_mano
@pytest.mark.skipif(not (DEFAULT_LANDMARKS / "1_RGB_hands.npz").exists(), reason="ETRI clip absent")
def test_build_etri_clip_runs_full_mode_on_clip_1():
    clip, result = build_etri_clip(load_etri_inputs("1"), models, frames=np.arange(20))
    out = build_outputs(clip, models.skeleton)
    assert clip.body_mode == "full" and result.pelvis_rooted.all()
    assert np.isfinite(out.pose_world[clip.body_ok]).all() and out.pose_image is not None
```

- [ ] **Step 2: Run** `pytest tests/test_etri.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** `etri.py` and the script.
- [ ] **Step 4: Run** `pytest tests/test_etri.py -v` — Expected: PASS. Then `python scripts/run_etri_round_trip.py` — Expected: four clips processed without errors, `data/etri_activity3d/report/round_trip_report.md` written with a per-group table for clips 1, 10, 24, 29.
- [ ] **Step 5: Commit** `git add src/kinetic_augment/augmentations/etri.py scripts/run_etri_round_trip.py src/kinetic_augment/augmentations/index.md scripts/index.md data/etri_activity3d/index.md AGENTS.md tests/test_etri.py tests/index.md && git commit -m "feat: ETRI full-body round trip, cache and per-group report"`

---

### Task 8: Viewer shows read-back landmarks and contact windows

**Files:**
- Modify: `scripts/export_etri_viewer.py:37` (`build_clip`), `:94` (`export`), `main` (`--cache`)
- Modify: `demo/etri_viewer/index.html`, `demo/etri_viewer/viewer.js`, `demo/etri_viewer/style.css`, `demo/etri_viewer/index.md`
- Test: `tests/test_export_etri_viewer.py`

**Interfaces:**
- Consumes: Task 7 cache keys (read with `np.load`, no models or package imports beyond numpy/json).
- Produces:
  - `load_readback(cache_npz, n_frames) -> Optional[dict]` -> `{"frames": [null | {"pose": [[x, y]]*33, "obs": [0|1|2]*33, "left": [[x, y]]*21 | null, "right": ... }], "windows": [window json]}` where `obs` is 0 not observed, 1 observed, 2 coarse; frames are placed at their source index (`frames` key), others null.
  - `export(landmarks_dir, videos_dir, out_dir, hands23_dir=None, cache_dir=None)`; per clip `clip["readback"]` when `<cache_dir>/<id>_full.npz` exists; index entry gains `"readback": bool`.
  - Viewer: a "Read-back" toggle that draws read-back pose and hands over the extracted ones (dashed, `--readback` colour) or in the right pane (a `right-mode` option "Read-back"); rows with `obs == 0` drawn hollow and `obs == 2` dimmed; contact windows drawn as bars per hand on the timeline (object and body in different colours) and listed for the current frame next to the Hands23 list.

- [ ] **Step 1: Write the failing tests**

```python
def test_load_readback_places_frames_and_codes_masks(tmp_path):
    # cache with frames=[0, 2], pose_observed row 25 False on frame 2, pose_coarse rows 0-10
    rb = mod.load_readback(path, n_frames=3)
    assert rb["frames"][1] is None and rb["frames"][2]["obs"][25] == 0 and rb["frames"][0]["obs"][0] == 2
    assert rb["windows"][0]["hand"] == "left"

def test_export_attaches_readback_when_cache_exists(tmp_path):
    ids = mod.export(lm, vids, out, cache_dir=cache)
    index = json.loads((out / "clips" / "index.json").read_text())
    assert index[0]["readback"] is True and "readback" in json.loads((out / "clips" / "2.json").read_text())

def test_export_without_cache_is_unchanged(tmp_path):     # no "readback" key in clip JSON
```

- [ ] **Step 2: Run** `pytest tests/test_export_etri_viewer.py -v` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** the exporter changes and the viewer drawing.
- [ ] **Step 4: Run** `pytest tests/test_export_etri_viewer.py -v` — Expected: PASS. Then `python scripts/export_etri_viewer.py && python3 -m http.server 8790 --directory demo/etri_viewer`, open clip 1 — Expected: read-back skeleton overlays the extracted one; contact bars on the timeline; no console errors.
- [ ] **Step 5: Commit** `git add scripts/export_etri_viewer.py demo/etri_viewer tests/test_export_etri_viewer.py && git commit -m "feat: ETRI viewer shows read-back landmarks and contact windows"`

---

### Task 9: Viewer labelling mode

**Files:**
- Create: `demo/etri_viewer/labels.js` (classic script, `window.EtriLabels` + `module.exports`, same pattern as `src/kinetic_augment/lab/static/timeline.js`)
- Modify: `demo/etri_viewer/index.html`, `demo/etri_viewer/viewer.js`, `demo/etri_viewer/index.md`
- Test: `tests/js/etri_labels.test.js`; modify `tests/js/index.md`

**Interfaces:**
- Consumes: the labels file format from Task 5 (`{"clip", "n_frames", "fps", "windows": [{"hand", "kind", "start", "end"}]}`).
- Produces (`labels.js`): `EtriLabels.create(clipId, nFrames, fps) -> state`; `EtriLabels.mark(state, hand, kind, frame) -> state` (first call opens at `frame`, second closes; `start <= end` after swapping if needed; overlapping windows of the same hand rejected with an `error` string on the state); `EtriLabels.remove(state, index)`; `EtriLabels.toJSON(state) -> object` (windows sorted by hand then start); `EtriLabels.fromJSON(obj) -> state` (validates hand in `left|right`, kind in `object|body`, `0 <= start <= end < n_frames`).
- Viewer: a "Label" toggle; keys `L`/`R` select hand, `O`/`B` select kind, `M` marks the current frame; labelled windows drawn on the timeline under the rule windows; "Save labels" downloads `<id>_contact_labels.json` (to be saved into `data/etri_activity3d/contact_labels/`, the default `--labels` folder of Task 7); "Load labels" reads one back via a file input.

- [ ] **Step 1: Write the failing tests**

```js
test('mark opens then closes a window', () => { /* mark at 10 then 40 -> [{hand:'left',kind:'object',start:10,end:40}] */ });
test('reversed marks are ordered', () => { /* 40 then 10 -> start 10, end 40 */ });
test('overlapping window on the same hand is rejected', () => { /* state.error set, windows unchanged */ });
test('toJSON / fromJSON round trip and validation', () => { /* end >= n_frames throws */ });
```

- [ ] **Step 2: Run** `node --test tests/js/etri_labels.test.js` — Expected: FAIL.
- [ ] **Step 3: Implement** `labels.js` and the viewer wiring.
- [ ] **Step 4: Run** `node --test tests/js/*.test.js` — Expected: PASS. Manual: label one window on clip 1, save, then `python scripts/run_etri_round_trip.py --clips 1` with the file in `contact_labels/` — Expected: the report shows matched/missed/false counts for clip 1 instead of "unverified".
- [ ] **Step 5: Commit** `git add demo/etri_viewer tests/js/etri_labels.test.js tests/js/index.md && git commit -m "feat: contact labelling mode in the ETRI viewer"`

---

### Task 10: Arm quality bar and conditional shoulder anchoring

**Files:**
- Modify (only if the bar fails): `src/kinetic_augment/body_model/full_body.py`, `tests/test_full_body.py`
- Create: `docs/ETRI_Full_Body_Round_Trip.md` (per-clip group errors, observed-frame counts and arm-bar numbers copied from the report, whether anchoring was needed); modify `docs/index.md`

**Interfaces:**
- Consumes: Task 7 report (`arm_bar_delta_m` per clip in `round_trip_report.json`).
- Produces (only if any clip `EXCEEDS`): `ANCHOR_SHOULDERS = True` and `anchor_shoulders(rotations, landmarks, usable, skeleton) -> np.ndarray` in `full_body.py`, called in `fit_full_body` after the spine split and before the arm swing IK: rotate spine3 (joint 9) so the posed spine3-to-shoulder-midpoint direction meets the observed shoulder midpoint, then swing each collar (13, 14) so its collar-to-shoulder bone points at that observed shoulder (positions from forward kinematics plus the pelvis translation).

- [ ] **Step 1:** Run `python scripts/run_etri_round_trip.py` and read the arm-bar column. If every clip is `PASS`, write `docs/ETRI_Full_Body_Round_Trip.md`, update `docs/index.md`, commit (`docs: ETRI full-body round-trip results`) and stop.
- [ ] **Step 2 (if any EXCEEDS): Write the failing test**

```python
def test_anchoring_puts_shoulders_on_observations(skeleton):
    # torso with shoulders shrugged 4 cm relative to the rigid spine split
    fit = fit_body(landmarks, validity, skeleton, body="full")
    recon = reconstruct_body(fit, skeleton)
    assert np.linalg.norm(recon[[11, 12]] - landmarks[[11, 12]], axis=1).max() < 0.005
```

- [ ] **Step 3:** Run `pytest tests/test_full_body.py -v` — Expected: FAIL.
- [ ] **Step 4:** Implement `anchor_shoulders`; run `pytest tests/test_full_body.py tests/test_arms_mode_golden.py -v` (PASS), then rerun the script — Expected: every clip `PASS`. If a clip still exceeds, record it in the docs note and raise it with the owner rather than tuning further.
- [ ] **Step 5:** Write `docs/ETRI_Full_Body_Round_Trip.md` with the before/after numbers and update `docs/index.md`.
- [ ] **Step 6: Commit** `git add src/kinetic_augment/body_model/full_body.py tests/test_full_body.py docs/ETRI_Full_Body_Round_Trip.md docs/index.md && git commit -m "feat: anchor shoulders through the spine in full mode"`

---

## Done Check (after Task 10)

- [ ] `pytest tests/` passes; `node --test tests/js/*.test.js` passes; `tests/test_arms_mode_golden.py` passes unchanged.
- [ ] `python scripts/run_etri_round_trip.py` processes clips 1, 10, 24, 29 with no error; the report has per-group world and image error, observed-frame counts, the arm bar, and contact numbers (or "unverified").
- [ ] `python scripts/export_etri_viewer.py` then the viewer shows read-back next to extracted landmarks, contact windows, and the labelling mode.
