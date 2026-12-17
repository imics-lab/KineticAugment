# Generate–Check–Fix Loop (Phase 0 + Phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Calibrate SMPL-X plausibility checks on real sign clips, then run a stand-in generator
through a per-frame check → fix (approach A, project and clamp) loop and measure detection and
repair.

**Architecture:** A new package `src/kinetic_augment/generation/` wraps the existing V1–V1.3 fits:
`fit_body`, `fit_hands` (SMPL-X hand backend) and `attach_hands` give one set of 55 local SMPL-X
rotations per frame. Angles are read as swing/twist about each joint's rest bone, limits come from
the real-data percentiles in a YAML file, and the generator and fixer sit behind small interfaces
so a diffusion model and fixers B and C can be added later.

**Tech Stack:** Python ≥ 3.9, numpy, scipy (`Rotation`), torch + smplx (already used by the hand
fit), PyYAML, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-25-generate-check-fix-loop-design.md`

## Global Constraints

- Python 3.9+; Black, 100-character lines, **on new and touched files only** (pass explicit paths; never reformat directories).
- No new dependencies. Do not import from or extend `kinetic_augment.legacy`.
- Don't change the behaviour of `constraints/` or `body_model/`. Wrap them, don't edit them.
- Every new folder gets an `index.md`. Update the nearest `index.md` for every added file. Add new folder indexes to the list in `AGENTS.md`.
- Commit messages: conventional prefix (`feat:`, `test:`, `docs:`, `chore:`), **no co-author or tool attribution trailers**.
- Tests that need SMPL-X use `tests.hand_assets.requires_smplx` and skip without the assets. Pure-numpy modules get tests that run without model files.
- Visibility threshold for a usable body landmark: `0.5` (same as `face_pipeline.VISIBILITY_THRESHOLD`).
- Calibration defaults: two-sided percentile band `0.25`–`99.75` for angles, `99.5` for speed, acceleration and residuals, margin `0.1` (10% of the band width for angles, ×1.1 for one-sided limits). Hold out `0.2` of signers, `seed=0`.
- Stand-in defaults: damage probability `p=0.2`, seed frames `k=8`; magnitudes are in Task 7.
- Phase 1 targets to report against: false-positive rate ≤ 1% on held-out real frames, recall ≥ 90% at the largest magnitude, fixer A lowers MPJPE to the clean frame for every damage type, seconds per frame reported.

## Review Focus

1. **A clip where a hand is missing for some frames.** That hand's checks are skipped, its speed history restarts once it reappears, and nothing crashes. Pinned in Task 5 (`test_missing_hand_skips_and_restarts_history`).
2. **A frame with a missing shoulder** (`fit_body` raises). The frame passes through unchanged and is logged `unchecked`, and the loop keeps going. Pinned in Task 9 (`test_unchecked_frame_passes_through`).
3. **Swing/twist near 180° and at exactly zero rotation.** No NaN, and the round trip holds. Pinned in Task 3 (`test_near_pi_and_identity`).
4. **A clip shorter than `k` seed frames, or with fewer than 3 frames,** in calibration or the loop. It is skipped with a logged reason, not an index error. Pinned in Task 6 (`test_short_clips_skipped`) and Task 9 (`test_clip_shorter_than_seed_is_skipped`).
5. **Free-running mode after a speed cap.** The capped history must not make the source's clean frames count as false positives. Follow-on violations are counted separately. Pinned in Task 9 (`test_free_mode_counts_follow_on_separately`).

---

### Task 0: Branch and spec

- [ ] **Step 1:** `git checkout -b feat/generate-check-fix-loop` from the current `HEAD`.
- [ ] **Step 2:** Commit the spec, the specs index line and this plan, with an index for `docs/superpowers/plans/` (create `docs/superpowers/plans/index.md`, add it to `docs/superpowers/index.md` and the `AGENTS.md` folder list).

```bash
git add docs/superpowers/ AGENTS.md
git commit -m "docs: generate-check-fix loop design and plan"
```

### Task 1: Landmark cache for the 334 clips

**Files:**
- Create: `scripts/build_generation_cache.py`, `data/generation_cache/index.md`
- Modify: `.gitignore`, `scripts/index.md`, `data/index.md`, `AGENTS.md` (folder list)
- Test: `tests/test_build_generation_cache.py`

**Interfaces:**
- Produces: `data/generation_cache/<clip>_hands.npz` in the `HandClip` layout (`body_model.hand_observations.load_hand_clip`). The body comes from its `pose_world` / `pose_visibility` fields, so no separate `_world.npz` is needed.
- Produces: `missing_videos(video_dir: Path, cache_dir: Path) -> list[Path]`.

- [ ] **Step 1: Write the failing test** `test_missing_videos_skips_cached`. In `tmp_path`, create `v/a.mp4`, `v/b.mp4` and `c/a_hands.npz`. Assert `missing_videos(v, c) == [v / "b.mp4"]` (sorted). Import the script with `sys.path.insert(0, "scripts")`, the way scripts import each other.
- [ ] **Step 2:** Run `pytest tests/test_build_generation_cache.py -v` and confirm it fails (import error).
- [ ] **Step 3:** Implement the script. Defaults: `--videos data/metsis_new_unseen_sign_videos`, `--out data/generation_cache`. `main()` calls `extract_hand_landmarks.extract_all(missing_videos(...), out)` (imported as a sibling module) and prints the count written.
- [ ] **Step 4:** Add to `.gitignore`: `/data/generation_cache/*` and `!/data/generation_cache/index.md`. Write `data/generation_cache/index.md` describing the cache, the calibration and stand-in reports (Tasks 6 and 10) and the `standin/` output folder. Add index lines.
- [ ] **Step 5:** Run the test (passes). Then run the extraction **in the background** (`.venv/bin/python scripts/build_generation_cache.py`, about 334 clips). Check that `ls data/generation_cache/*_hands.npz | wc -l` reports 334, or record the clips that failed.
- [ ] **Step 6: Commit** the script, test, `.gitignore` and indexes (not the cache).

### Task 2: Frames and the signer split

**Files:**
- Create: `src/kinetic_augment/generation/__init__.py`, `src/kinetic_augment/generation/index.md`, `src/kinetic_augment/generation/frames.py`
- Modify: `src/kinetic_augment/index.md`, `AGENTS.md` (folder list)
- Test: `tests/test_generation_frames.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass
  class Frame:
      body: np.ndarray        # (33, 3) metres, MediaPipe pose world (hip-centred)
      body_valid: np.ndarray  # (33,) bool
      hands: np.ndarray       # (2, 21, 3) metres, MediaPipe hand world, order SIDES = ("left", "right")
      hand_valid: np.ndarray  # (2,) bool
  def frames_from_hand_clip(clip: HandClip, visibility: float = 0.5) -> list[Frame]
  def hand_clip_with_frames(clip: HandClip, frames: list[Frame]) -> HandClip   # copies clip, replaces pose_world / world / present
  def split_by_signer(clip_ids: list[str], csv_path: Path, held_out_frac: float = 0.2, seed: int = 0) -> tuple[list[str], list[str], list[str]]  # (calib_ids, held_ids, held_signers)
  ```
- `body_valid = isfinite(pose_world).all(-1) & (pose_visibility >= visibility)`. `hand_valid = present & isfinite(world).all((-1, -2))`.
- `split_by_signer` reads `clip_id` and `signer_id` from `data/wlasl/clip_glosses.csv`. Clips missing from the CSV go to the calibration side. The held-out signers are `ceil(frac * n_signers)` signers drawn with `np.random.default_rng(seed)` from the sorted signer list.

- [ ] **Step 1: Write the failing tests:**
  - `test_frames_from_hand_clip_masks`: a synthetic `HandClip` with T=3. Frame 1 has `present[1, 0] = False` and visibility 0.2 on landmark 11. Assert `frames[1].hand_valid.tolist() == [False, True]` and `frames[1].body_valid[11] == False`.
  - `test_hand_clip_round_trip`: `hand_clip_with_frames(clip, frames_from_hand_clip(clip))` has equal `pose_world` and `world` (NaN-aware).
  - `test_split_by_signer_disjoint`: on a CSV written to `tmp_path` with 10 signers and 2 clips each, the held-out clips' signers are disjoint from the calibration clips' signers, `len(held_signers) == 2`, and the same seed gives the same split.
- [ ] **Step 2:** Run `pytest tests/test_generation_frames.py -v` and confirm it fails.
- [ ] **Step 3:** Implement `frames.py`. Make `__init__.py` export the public names. Write `generation/index.md`.
- [ ] **Step 4:** Run the tests and confirm they pass.
- [ ] **Step 5: Commit.**

### Task 3: Swing/twist angles

**Files:**
- Create: `src/kinetic_augment/generation/angles.py`
- Test: `tests/test_generation_angles.py`

**Interfaces:**
- Produces:
  ```python
  ROOT = 0
  BODY_JOINTS = (16, 17, 18, 19)                 # shoulders, elbows
  WRISTS = {"left": 20, "right": 21}
  HAND_JOINTS = {"left": tuple(range(25, 40)), "right": tuple(range(40, 55))}
  CHECKED_JOINTS = BODY_JOINTS + (20, 21) + tuple(range(25, 55))   # angle limits
  SPEED_JOINTS = (ROOT,) + CHECKED_JOINTS                          # speed / accel limits
  def bone_axes(rest_joints: np.ndarray, parents: np.ndarray) -> np.ndarray   # (55, 3) unit
  def swing_twist(rotvecs: np.ndarray, axis: np.ndarray) -> np.ndarray       # (N, 3) -> (N, 3) [twist, swing_u, swing_v]
  def compose(params: np.ndarray, axis: np.ndarray) -> np.ndarray            # inverse of swing_twist
  def relative_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray             # (N,3),(N,3) rotvecs -> (N,) geodesic angle in radians
  ```
- Joint *j*'s axis is the unit vector `rest[c] - rest[j]`, where *c* is the first child of *j* in index order. For a wrist that is the middle-finger base: 20 → 28, 21 → 43. With no child (the finger tips 27, 30, …), use `rest[j] - rest[parent[j]]`. SMPL-X local frames match the world frame at rest, so these axes are in each joint's local frame.
- Perpendicular basis: `u = normalize(cross(axis, e))`, where `e` is the world unit axis least aligned with `axis`, and `v = cross(axis, u)`.
- Decomposition: quaternion `q = (w, x)`. Twist is the angle of the normalized `(w, (x·axis) axis)`, signed by `x·axis`. Swing `= q * twist^-1`. Its rotvec lies perpendicular to `axis`, so `swing_u = rotvec·u` and `swing_v = rotvec·v`. `compose` rebuilds `swing * twist`.

- [ ] **Step 1: Write the failing tests:**
  - `test_pure_twist`: a rotation of 0.7 rad about `axis` gives `[0.7, 0, 0]` (atol 1e-9).
  - `test_pure_swing`: a rotation of 0.5 rad about `u` gives `[0, 0.5, 0]`.
  - `test_round_trip_random`: 1000 random rotvecs with norm < 3.0 satisfy `relative_angle(compose(swing_twist(r, ax), ax), r) < 1e-8` for three random axes.
  - `test_near_pi_and_identity`: zero rotvec gives zeros, and a rotvec of norm π − 1e-6 has no NaN and still round-trips.
  - `test_bone_axes_synthetic`: on `SyntheticSkeleton`, every axis is `[1, 0, 0]`.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement `angles.py`.
- [ ] **Step 4:** Run the tests and confirm they pass.
- [ ] **Step 5: Commit.**

### Task 4: Per-frame fitter

**Files:**
- Create: `src/kinetic_augment/generation/fitting.py`
- Test: `tests/test_generation_fitting.py`

**Interfaces:**
- Consumes: `Frame` (Task 2). `converter.fit_body` / `reconstruct_body` / `ARM_CORRESPONDENCE`. `shape.fit_shape`. `hand_converter.fit_hands` / `reconstruct_hand`. `assembly.body_rotations` / `attach_hands`. `HandModel("smplx", side)`. `SMPLXSkeleton`.
- Produces:
  ```python
  BODY_FITTED_MP = (11, 12, 13, 14, 15, 16)   # MediaPipe indices the body fit places (shoulders, elbows, wrists)
  @dataclass
  class FrameFit:
      body_ok: bool
      body_fit: Optional[BodyFit]
      rotations: np.ndarray          # (55, 3) local axis-angle; zeros where not fitted
      hand_ok: np.ndarray            # (2,) bool, order SIDES
      hand_fits: dict                # side -> HandFit
      body_recon: np.ndarray         # (33, 3), NaN outside BODY_FITTED_MP
      hand_recon: np.ndarray         # (2, 21, 3)
      body_residual: np.ndarray      # (6,) metres, |landmark - recon| at BODY_FITTED_MP; NaN if unplaced
      hand_rms_mm: np.ndarray        # (2,) HandFit.rms_mm; NaN if not ok
  class FrameFitter:
      def __init__(self, skeleton: SMPLXSkeleton, hand_models: dict, betas: np.ndarray): ...
      @classmethod
      def for_frames(cls, frames: list[Frame], model_dir: str = "models") -> "FrameFitter"  # betas = fit_shape over these frames
      def fit(self, frame: Frame) -> FrameFit
      def fit_clip(self, frames: list[Frame]) -> list[FrameFit]   # hands fitted per side over the clip in one fit_hands call (batched)
      def body_from_rotations(self, fit: FrameFit, rotations: np.ndarray) -> np.ndarray   # (33,3) recon at BODY_FITTED_MP
      def hand_from_pose(self, fit: FrameFit, side: str, hand_pose: np.ndarray) -> np.ndarray  # (21,3)
  ```
- `fit`: when `fit_body` raises `ValueError`, `body_ok=False` and the hand fits are still attempted. When the body fit fails, wrists stay at zero rotation (`attach_hands` runs only when `body_ok`). A hand is `ok` only when `hand_valid` is set and `HandFit.status == "ok"`.
- Hand betas are neutral (zeros, 10). `hand_models` are loaded and cached once per process.

- [ ] **Step 1: Write the failing tests** (`requires_smplx`, using `data/test_output/01991_hands.npz`; skip if absent):
  - `test_fit_reproduces_clip`: for the first 10 frames, `nanmedian(body_residual) < 0.03` and `nanmedian(hand_rms_mm) < 10`.
  - `test_fit_clip_matches_fit`: `fit_clip(frames)[t].rotations` is within 1e-2 rad of `fit(frames[t]).rotations` for `t` in 0..4. Batching moves results slightly.
  - `test_missing_shoulder_marks_body_not_ok`: with `body_valid[11] = False`, `body_ok is False`, `rotations[16:22]` are zero and the hand fits still run.
  - `test_body_from_rotations_identity`: `body_from_rotations(fit, fit.rotations)` equals `body_recon` at `BODY_FITTED_MP` (atol 1e-9).
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement `fitting.py`.
- [ ] **Step 4:** Run the tests and confirm they pass.
- [ ] **Step 5: Commit.**

### Task 5: Limits and the checks

**Files:**
- Create: `src/kinetic_augment/generation/checks.py`
- Test: `tests/test_generation_checks.py`

**Interfaces:**
- Consumes: `FrameFit` (Task 4) and `angles` (Task 3). The checks only read `rotations`, `body_ok`, `hand_ok`, `body_residual` and `hand_rms_mm`, so tests can build `FrameFit` objects by hand without models.
- Produces:
  ```python
  @dataclass
  class Violation:
      kind: str             # "residual" | "angle" | "speed" | "accel"
      part: str             # "body" | "left" | "right"
      joint: int            # SMPL-X joint index; for residual: MediaPipe index (body) or -1 (hand rms)
      axis: Optional[str]   # "twist" | "swing_u" | "swing_v" for angle, else None
      value: float
      limit: float
  @dataclass
  class Limits:
      angle: dict           # joint -> {"twist": (lo, hi), "swing_u": (lo, hi), "swing_v": (lo, hi)}
      speed: dict           # joint -> rad/s
      accel: dict           # joint -> rad/s^2
      residual_body_m: float
      residual_hand_mm: float
      axes: np.ndarray      # (55, 3) bone axes used to compute angles
      meta: dict            # version, percentile, margin, seed, held_out_signers, clip counts, fp_rate
  def save_limits(limits: Limits, path: Path) -> None   # YAML via yaml.safe_dump; floats, lists
  def load_limits(path: Path) -> Limits
  def joint_part(joint: int) -> str                     # "body" | "left" | "right" (rules below)
  def check_frame(fit: FrameFit, history: list[FrameFit], dt: float, limits: Limits) -> list[Violation]
  ```
- Joint ownership (`joint_part`): 0 and 16–19 are `body`; 20 and 25–39 are `left`; 21 and 40–54 are `right`. A joint is checked only when its part is ok in the current frame: `body_ok` for body, `hand_ok[side]` for a side. Wrists need both `body_ok` and `hand_ok`.
- Speed for joint *j* is `relative_angle(prev.rotations[j], cur.rotations[j]) / dt`. It is checked only when the part is ok in `history[-1]` and the current frame. Root speed uses `rotations[0]`.
- Acceleration is `|ω_t − ω_{t−1}| / dt`, where `ω_t = rotvec(R_{t−1}^T R_t) / dt`. It needs the part to be ok in `history[-2]`, `history[-1]` and the current frame.
- Residual: one violation per body index where `body_residual > residual_body_m`, and one per hand where `hand_rms_mm > residual_hand_mm`.

- [ ] **Step 1: Write the failing tests** (no models; build limits with every range at ±1.0 rad, speed 10, accel 500, residuals 0.02 m / 8 mm, and axes from `bone_axes` on a fake 55-joint rest; `np.eye`-like offsets are enough):
  - `test_clean_frame_no_violations`: all-zero rotations and zero residuals give `[]`.
  - `test_angle_violation_reported`: an elbow (18) twist of 1.3 rad gives exactly one `Violation(kind="angle", part="body", joint=18, axis="twist")`, with `value ≈ 1.3` and `limit == 1.0`.
  - `test_speed_violation`: the previous frame is at zero and the current elbow is at 0.5 rad, with `dt=1/30`. That is 15 rad/s, above 10, so a `speed` violation is reported. The same frames with `dt=1/10` give none.
  - `test_accel_needs_two_history`: with one history frame, no `accel` violations are possible.
  - `test_missing_hand_skips_and_restarts_history`: a left hand not ok in `history[-1]` gives no left speed or accel violations even with huge left finger rotations, while angle violations in the current frame are still reported when the hand is ok now.
  - `test_limits_yaml_round_trip`: `load_limits(save_limits(l))` equals the original, including `axes`.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement `checks.py`.
- [ ] **Step 4:** Run the tests and confirm they pass.
- [ ] **Step 5: Commit.**

### Task 6: Calibration (Phase 0)

**Files:**
- Create: `src/kinetic_augment/generation/calibration.py`, `scripts/calibrate_checks.py`
- Modify: `scripts/index.md`, `configs/index.md`
- Output (committed): `configs/generation_limits.yaml`. Output (gitignored): `data/generation_cache/calibration_report.json`.
- Test: `tests/test_generation_calibration.py`

**Interfaces:**
- Consumes: `FrameFitter.fit_clip`, `check_frame`, `Limits`, `save_limits`, `split_by_signer`, `frames_from_hand_clip`, `load_hand_clip`.
- Produces:
  ```python
  def calibrate(clips: list[list[FrameFit]], fps: list[float], axes: np.ndarray,
                band=(0.25, 99.75), percentile: float = 99.5, margin: float = 0.1) -> Limits
  def false_positive_rate(clips: list[list[FrameFit]], fps: list[float], limits: Limits) -> dict   # {"frames", "flagged", "rate", "by_kind": {...}, "by_joint": {...}}
  def handwritten_exceedances(clips: list[list[FrameFit]]) -> dict   # joint name -> frames that JointLimitConstraint(SMPLX_JOINT_LIMITS).check flags, on body_pose of body_ok frames
  ```
- Angle limits: per joint and axis, take the `band` percentiles of the values over ok frames, then widen each side by `margin * (hi - lo)`. Speed, accel and residual limits: the `percentile` value × `(1 + margin)`. A joint with fewer than 50 samples gets no limit (it is left out of the dict, so it is not checked) and is listed in `meta["uncalibrated"]`.
- Clips with fewer than 3 frames or no `body_ok` frame are skipped and listed in `meta["skipped"]` with a reason.
- Script: `--cache data/generation_cache --csv data/wlasl/clip_glosses.csv --out configs/generation_limits.yaml --report data/generation_cache/calibration_report.json --held-out-frac 0.2 --seed 0`. It splits by signer, fits each clip once with `FrameFitter.for_frames(clip_frames)` (shape per clip), calibrates on the calibration side, and measures `false_positive_rate` on the held-out side. It writes `fp_rate` and `held_out_signers` into `meta` and saves the report, which also contains `handwritten_exceedances` and seconds per frame.

- [ ] **Step 1: Write the failing tests** (no models; synthetic `FrameFit`s with random small rotations):
  - `test_calibrate_band_and_margin`: elbow twist values uniform on [−0.5, 0.5] over 10 000 frames give twist limits within 1e-2 of (−0.6, 0.6).
  - `test_calibrated_limits_pass_their_own_data`: `false_positive_rate(clips, fps, calibrate(clips, fps, axes))["rate"] < 0.02`.
  - `test_short_clips_skipped`: a 2-frame clip appears in `meta["skipped"]` and its values don't move any limit.
  - `test_sparse_joint_uncalibrated`: a joint that is ok in only 10 frames is absent from `limits.angle` and present in `meta["uncalibrated"]`.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement `calibration.py` and the script.
- [ ] **Step 4:** Run the tests and confirm they pass.
- [ ] **Step 5:** Run `.venv/bin/python scripts/calibrate_checks.py` **in the background** (needs Task 1's cache). Expected: it writes `configs/generation_limits.yaml` and the report. Record `fp_rate` in the commit message. If `fp_rate > 0.01`, do not tune; report the per-kind breakdown for the owner.
- [ ] **Step 6: Commit** the code, tests, script, indexes and `configs/generation_limits.yaml`.

### Task 7: Stand-in generator

**Files:**
- Create: `src/kinetic_augment/generation/standin.py`
- Test: `tests/test_generation_standin.py`

**Interfaces:**
- Consumes: `Frame`, `FrameFit`, `FrameFitter.body_from_rotations` / `hand_from_pose`, `Limits`, `angles.swing_twist` / `compose`.
- Produces:
  ```python
  DAMAGE_TYPES = ("bone_stretch", "angle_violation", "joint_jump", "finger_violation")
  MAGNITUDES = {"bone_stretch": (0.1, 0.2, 0.4),        # fraction of bone length, sign random
                "angle_violation": (0.1, 0.3, 0.6),     # rad beyond the calibrated limit
                "joint_jump": (0.03, 0.06, 0.12),       # metres, random direction
                "finger_violation": (0.1, 0.3, 0.6)}    # rad beyond the calibrated limit
  @dataclass
  class Damage:
      kind: str
      part: str            # "body" | "left" | "right"
      joint: int           # SMPL-X joint (angle/finger) or MediaPipe index (stretch/jump)
      magnitude: float
  @dataclass
  class Proposal:
      frame: Frame
      damage: Optional[Damage]
  class Generator(Protocol):
      def propose(self, history: list[Frame], t: int) -> Proposal: ...
  class StandInGenerator:
      def __init__(self, frames: list[Frame], fits: list[FrameFit], fitter: FrameFitter,
                   limits: Limits, seed: int = 0, p: float = 0.2): ...
      def propose(self, history: list[Frame], t: int) -> Proposal   # ignores history
  def apply_damage(frame: Frame, fit: FrameFit, damage: Damage, fitter: FrameFitter, limits: Limits) -> Frame
  ```
- Damage rules:
  - `bone_stretch`: the elbow (MediaPipe 13/14) or wrist (15/16) moves along its bone from the parent landmark by `±magnitude × length`. Downstream body landmarks shift by the same offset (moving an elbow moves its wrist). Hands are untouched.
  - `joint_jump`: one of 13–16 is offset by `magnitude` m in a random unit direction; nothing downstream moves.
  - `angle_violation`: pick a calibrated body joint in 16–19 and an axis. Set that component to `hi + magnitude` (or `lo − magnitude`), recompose, and write `body_from_rotations` at `BODY_FITTED_MP`.
  - `finger_violation`: the same on a calibrated joint in 25–54 of an ok hand, through `hand_from_pose`.
- A draw that is impossible (no ok hand for a finger violation, body not ok) is redrawn from the other types. If none is possible, no damage is applied. The generator draws from `np.random.default_rng(seed)`, so the sequence is reproducible.

- [ ] **Step 1: Write the failing tests** (`requires_smplx`, clip 01991, limits built with `calibrate` on that clip's own fits):
  - `test_no_damage_returns_clean_frame`: with `p=0`, `propose(..., t).frame.body` equals `frames[t].body` (NaN-aware).
  - `test_damage_rate`: with `p=0.2` over 500 proposals (cycling `t`), the damaged fraction is in [0.15, 0.25].
  - `test_angle_violation_is_detected`: for each magnitude, a damaged frame refit with `fitter.fit` gives `check_frame` an `angle` violation on `damage.joint`.
  - `test_bone_stretch_changes_length`: the stretched bone's length changes by `magnitude` × the clean length (rtol 1e-6).
  - `test_seed_reproducible`: two generators with the same seed produce identical damage sequences.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement `standin.py`.
- [ ] **Step 4:** Run the tests and confirm they pass.
- [ ] **Step 5: Commit.**

### Task 8: Fixers

**Files:**
- Create: `src/kinetic_augment/generation/fixers.py`
- Test: `tests/test_generation_fixers.py`

**Interfaces:**
- Consumes: `Frame`, `FrameFit`, `FrameFitter`, `Limits`, `Violation`, `angles`, `assembly.global_rotations`.
- Produces:
  ```python
  class Fixer(Protocol):
      def fix(self, frame: Frame, fit: FrameFit, violations: list[Violation],
              history: list[FrameFit], dt: float) -> Frame: ...
  class ProjectClampFixer:
      def __init__(self, fitter: FrameFitter, limits: Limits): ...
      def fix(...) -> Frame
  class ResampleFixer:   # B: __init__(self, *a, **k) stores args; fix raises NotImplementedError("fixer B needs a trained generator (Phase 2)")
  class GuidedFixer:     # C: same, message "fixer C needs differentiable checks inside the sampler (Phase 2)"
  ```
- `ProjectClampFixer.fix` follows the spec's steps 2–4, applied to **every** checked joint whose part is ok (not only the joints that were flagged):
  1. Start from `fit.rotations`. For each calibrated joint, clamp twist, swing_u and swing_v into their limits, then recompose.
  2. Speed cap: when `history[-1]` has the part ok and `relative_angle(prev, cur) / dt > limit`, slerp from `prev` toward `cur` by the fraction `limit × dt / angle`. Acceleration is reported only, not fixed.
  3. Body: replace `frame.body` at `BODY_FITTED_MP` with `fitter.body_from_rotations(fit, new_rot)` wherever that is finite. Other landmarks are unchanged. Any body residual is removed by this step, because the projection puts back fixed bone lengths.
  4. Each ok hand: `fitter.hand_from_pose(fit, side, new_rot[HAND_JOINTS[side]])`. Then rotate the hand about its wrist point by `D = G_new[w] @ G_old[w].T`, where `G = global_rotations(rot, parents)` and `w` is the wrist joint, so a wrist or forearm clamp turns the hand.
  5. Return a new `Frame` (inputs are never mutated).
- When `body_ok` is False, only hands are fixed. When nothing is ok, the frame is returned unchanged.

- [ ] **Step 1: Write the failing tests** (`requires_smplx`, clip 01991 with self-calibrated limits, damage from `apply_damage`):
  - `test_fix_clears_angle_violation`: after an `angle_violation` (magnitude 0.6) and `fix`, refitting gives no `angle` violation on that joint.
  - `test_fix_reduces_error_to_clean`: for each damage type at the largest magnitude, the MPJPE to the clean frame over `BODY_FITTED_MP` plus the valid hand points is lower after the fix than before, on 20 seeded damages per type (mean).
  - `test_fix_leaves_clean_frame_nearly_unchanged`: on an undamaged frame, `fix` moves `BODY_FITTED_MP` by < 1 cm (median) and doesn't mutate the input.
  - `test_speed_cap`: with a history frame at `fit.rotations` and the current elbow rotated 1.0 rad further at `dt=1/30` with a limit of 10 rad/s, the fixed elbow's angle from the previous frame is within 1e-6 of `10/30`.
  - `test_stubs_raise`: `ResampleFixer().fix(...)` and `GuidedFixer().fix(...)` raise `NotImplementedError`.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement `fixers.py`.
- [ ] **Step 4:** Run the tests and confirm they pass.
- [ ] **Step 5: Commit.**

### Task 9: Loop and metrics

**Files:**
- Create: `src/kinetic_augment/generation/loop.py`, `src/kinetic_augment/generation/metrics.py`
- Test: `tests/test_generation_loop.py`, `tests/test_generation_metrics.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  ```python
  @dataclass
  class LoopResult:
      frames: list[Frame]          # seed + generated, in order
      log: list[dict]              # one per generated frame
      skipped: Optional[str]       # reason when the clip could not run
  def run_loop(generator: Generator, fitter: FrameFitter, limits: Limits, fixer: Fixer,
               source: list[Frame], fps: float, k: int = 8, mode: str = "teacher") -> LoopResult
  def summarize(logs: list[dict]) -> dict
  def motion_jitter(frames: list[Frame], fps: float) -> float   # mean |second difference| of body BODY_FITTED_MP positions x fps^2, m/s^2, NaN-aware
  ```
- `run_loop`: the history starts as `source[:k]` with their fits. For `t` in `k..len(source)-1`: propose, fit, check against the fitted history (`dt = 1/fps`), fix if there are violations, refit and recheck once, and log. In `"teacher"` mode, the next history entry is the clean `source[t]` and its fit. In `"free"` mode, it is the output frame and its refit. When `len(source) < k + 1`, return `skipped="shorter than seed"` without raising. When `fit.body_ok` is False and no hand is ok, the frame passes through with `unchecked=True`.
- Log keys: `t`, `damage` (dict or None), `violations` (list of dicts), `unchecked`, `fixed`, `passes_after_fix` (bool or None), `mpjpe_before`, `mpjpe_after` (metres, against `source[t]` over `BODY_FITTED_MP` + valid hand points; `mpjpe_after == mpjpe_before` when not fixed), `follow_on` (free mode: True when undamaged and flagged, and the previous accepted frame was fixed), `seconds`.
- `summarize` returns:
  - `recall[kind][magnitude]`: the share of damaged frames with ≥ 1 violation;
  - `precision`: damaged ∧ flagged over flagged, excluding `follow_on`;
  - `fp_rate`: undamaged, not follow-on, flagged, over undamaged, not follow-on;
  - `mpjpe[kind]`: before and after means;
  - `repass_rate`: the share of fixed frames with `passes_after_fix`;
  - `follow_on_count`;
  - `unchecked_count`;
  - `seconds_per_frame`.

- [ ] **Step 1: Write the failing tests.** `test_generation_metrics.py` uses no models. The rest of `test_generation_loop.py` needs `requires_smplx` and clip 01991.
  - `test_summarize_counts` (no models): hand-made logs with 2 damaged frames (1 flagged), 8 undamaged (1 flagged) and 1 undamaged follow-on (flagged) give `recall == 0.5` for that kind/magnitude, `fp_rate == 1/8` and `follow_on_count == 1`.
  - `test_motion_jitter` (no models): a body moving at constant velocity has jitter 0, and adding a single 1 cm spike at 30 fps gives jitter > 0.
  - `test_teacher_mode_clean_source_low_fp`: with `p=0` and self-calibrated limits, `summarize(run_loop(...).log)["fp_rate"] <= 0.05`.
  - `test_unchecked_frame_passes_through`: a source frame with the left shoulder invalid and no hands is logged `unchecked=True`, appears unchanged in `frames`, and the loop completes.
  - `test_clip_shorter_than_seed_is_skipped`: a 5-frame source with `k=8` gives `skipped == "shorter than seed"` and an empty log.
  - `test_free_mode_counts_follow_on_separately`: in free mode with `p=0.2`, `summarize(...)["fp_rate"]` excludes the frames marked `follow_on`. Assert that every `follow_on` entry has `damage is None`, and that `fp_rate` matches a recount by hand without them.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement `loop.py` and `metrics.py`.
- [ ] **Step 4:** Run the tests and confirm they pass.
- [ ] **Step 5: Commit.**

### Task 10: Stand-in run script and first results

**Files:**
- Create: `scripts/run_standin_loop.py`, `docs/Generation_Loop_Phase1.md`
- Modify: `scripts/index.md`, `docs/index.md`, `src/kinetic_augment/generation/index.md`, `agent.md` (one line pointing to the new package), `README.md` only if it lists packages
- Test: `tests/test_run_standin_loop.py`

**Interfaces:**
- Consumes: `run_loop`, `summarize`, `StandInGenerator`, `ProjectClampFixer`, `load_limits`, `split_by_signer`, `hand_clip_with_frames`, `save_hand_clip`.
- Script flags: `--cache data/generation_cache --limits configs/generation_limits.yaml --csv data/wlasl/clip_glosses.csv --clips` (default: the held-out signers' clips from `limits.meta["held_out_signers"]`) `--mode teacher|free|both` (default `both`), `--p 0.2 --k 8 --seed 0 --out data/generation_cache/standin/ --max-clips` (optional).
- Writes, per clip and mode: `<clip>_<mode>_hands.npz` (HandClip layout) and `<clip>_<mode>_log.json`. Overall: `standin_report.json` with `summarize` over all logs per mode, `motion_jitter` of output vs source per mode (the stiffness/jerk side effect of fixer A), plus Phase 1 target pass/fail flags.

- [ ] **Step 1: Write the failing test** `test_script_smoke` (`requires_smplx`). Run `main()` with `--max-clips 1 --mode teacher` on a `tmp_path` cache that holds a copy of `01991_hands.npz`, with limits calibrated on that clip and saved to `tmp_path`. Assert the report exists with keys `teacher.recall`, `teacher.fp_rate` and `teacher.mpjpe`.
- [ ] **Step 2:** Run it and confirm it fails.
- [ ] **Step 3:** Implement the script.
- [ ] **Step 4:** Run the test and confirm it passes.
- [ ] **Step 5:** Run the full script **in the background** on the held-out clips. Expected: `standin_report.json` exists.
- [ ] **Step 6:** Write `docs/Generation_Loop_Phase1.md`, one to two pages:
  - what was run (clips, signers, seeds, limits version);
  - the calibration false-positive rate and the hand-written-limit exceedances;
  - the recall table by kind and magnitude;
  - MPJPE before and after;
  - the re-pass rate, follow-on count and seconds per frame;
  - which Phase 1 targets were met.

  Report the numbers as measured, with no tuning to hit targets.
- [ ] **Step 7:** Run `pytest tests/test_generation_*.py tests/test_build_generation_cache.py tests/test_run_standin_loop.py -v`, then the full `pytest tests/`, to confirm nothing else broke.
- [ ] **Step 8: Commit** the script, test, doc and indexes.
