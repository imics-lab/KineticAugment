# Phase 2b: improved generator, checker and corrector — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A skeleton-constrained chunk diffusion generator, a checker with a 1% frame-level budget and positional checks, and fixers A+, B and C, compared on held-out signers.

**Architecture:** New modules in `src/kinetic_augment/generation/` (`skeleton_tree.py`, `chunk_diffusion.py`, `plausibility.py`); extensions to `fitting.py`, `checks.py`, `calibration.py`, `fixers.py`, `loop.py`; scripts to calibrate, train and compare. The first model (`diffusion.py`) and limits v1 stay untouched for comparison.

**Tech Stack:** Python ≥ 3.9, numpy, scipy, torch (already a dependency), pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-improved-generator-checker-corrector-design.md`

## Global Constraints

- No new dependencies. Python 3.9 compatible. Black (line length 100) on new or touched files only, explicit paths; never reformat directories.
- Do not import from or extend `legacy/`. Do not change `diffusion.py`, `configs/generation_limits.yaml`, or `constraints/`.
- Commit only your own files, with `git commit -m "<msg>" -- <paths>` (other people's uncommitted edits live in this tree; never `git add -A` / `git add .`). No AI or co-author attribution lines in commit messages. Do not push.
- Do NOT edit any `index.md` or `generation/__init__.py`; the coordinator adds those lines (concurrent tasks share them).
- Tests use synthetic data and skip when model files (`models/`) or caches (`data/generation_cache/`) are missing, as existing `tests/test_generation_*.py` do.
- Run tests with `PYTHONPATH=src pytest tests/test_generation_*.py -q`; prefix shell commands with `rtk`.
- Held-out signers (`configs/generation_limits.yaml` `meta.held_out_signers`) never enter training or calibration.

## Review Focus

- A hand absent in every seed frame: lengths fall back to the training median hand; decoding must not produce NaN for a present hand.
- Clips shorter than k + chunk: training window builder skips them; generator raises a clear `ValueError` when history < k.
- NaN / invalid body landmarks (low visibility legs): direction encoding must treat a bone with a NaN end as missing (masked in the loss, filled from the previous frame at decode), not propagate NaN.
- Presence hysteresis at clip start: initial state comes from the last seed frame, not "off".
- Calibration bisection must terminate and report the achieved rate even when 1% is unreachable (e.g. tiny test sets).

---

### Task 1: Skeleton tree representation

**Files:**
- Create: `src/kinetic_augment/generation/skeleton_tree.py`
- Test: `tests/test_generation_skeleton_tree.py`

**Interfaces:**
- Produces:
  - `BODY_PARENTS: Tuple[int, ...]` (len 33, root 23 has parent −1; tree per spec §1), `HAND_PARENTS: Tuple[int, ...]` (len 21, MediaPipe hand tree, wrist 0 root).
  - `bone_lengths(points: np.ndarray, parents) -> np.ndarray` — points `(T, N, 3)` (NaN allowed) → `(N,)` median length per child (NaN for root / never-observed).
  - `to_directions(points (T,N,3), parents) -> Tuple[root (T,3), dirs (T,N,3), valid (T,N) bool]` — unit vector parent→child; root row is zeros; invalid where either end is NaN.
  - `from_directions(root (T,3), dirs (T,N,3), lengths (N,), parents) -> points (T,N,3)` — normalises dirs, forward kinematics in topological order; numpy.
  - `from_directions_torch(root, dirs, lengths, parents) -> torch.Tensor` — same, differentiable, batched over leading dims.
  - `fill_invalid(dirs, valid) -> dirs` — forward-fill invalid directions from the previous frame (first frame: from the next valid, else a default downward unit vector).

- [ ] **Step 1: Write failing tests** — `test_round_trip_exact`: random valid body points → `from_directions(*to_directions(...)[:2], bone_lengths(points), BODY_PARENTS)` equals points when lengths are constant over T (atol 1e-9). `test_lengths_fixed_under_direction_noise`: add noise to dirs, decode, every bone length equals `lengths` (atol 1e-9). `test_torch_matches_numpy` (atol 1e-6) and gradient flows (`.grad` not None). `test_tree_is_valid`: every parent index < 33, exactly one root, parents reachable (no cycles), same for hands. `test_nan_end_marks_invalid` and `test_fill_invalid_no_nan`.
- [ ] **Step 2: Run, verify FAIL** — `rtk pytest tests/test_generation_skeleton_tree.py -q`
- [ ] **Step 3: Implement.** Body tree: 23 root; 24←23; 11←23; 12←11; 13←11; 15←13; 17,19,21←15; 14←12; 16←14; 18,20,22←16; 0←11; 1,2,3,4,5,6,7,8,9,10←0 (eyes/ears/mouth straight from nose is fine); 25←23, 27←25, 29,31←27; 26←24, 28←26, 30,32←28. Hand tree: MediaPipe standard (1←0,2←1,3←2,4←3, 5←0,6←5,..., 9←0..., 13←0..., 17←0...).
- [ ] **Step 4: Run, verify PASS.**
- [ ] **Step 5: Commit** — `feat: skeleton tree direction representation for pose generation`.

### Task 2: Checker — windowed fits, positional checks, frame-level budget

**Files:**
- Modify: `src/kinetic_augment/generation/fitting.py` (add `frame` field on `FrameFit`, `fit_window`)
- Modify: `src/kinetic_augment/generation/checks.py` (new kinds, `SeedContext`, `Limits` new fields)
- Modify: `src/kinetic_augment/generation/calibration.py` (`calibrate_budget`)
- Modify: `src/kinetic_augment/generation/loop.py` (windowed fits, seed context, `limits_version`-agnostic)
- Modify: `scripts/calibrate_checks.py` (`--budget`, `--window`, `--max-clips`, `--out`)
- Test: `tests/test_generation_checks.py`, `tests/test_generation_calibration.py`, `tests/test_generation_fitting.py`, `tests/test_generation_loop.py`

**Interfaces:**
- Produces:
  - `FrameFit.frame: Optional[Frame] = None` (last field, default None; set by `_assemble`).
  - `FrameFitter.fit_window(frames: List[Frame], window: int = 8) -> FrameFit` — `fit_clip(frames[-window:])[-1]`.
  - `ARM_BONES = ((11, 13), (13, 15), (12, 14), (14, 16))` in `checks.py`.
  - `@dataclass SeedContext: arm_lengths: np.ndarray  # (4,) metres` and `SeedContext.from_frames(frames: List[Frame]) -> SeedContext` (median over frames, ignoring NaN).
  - `Limits` gains optional fields (defaults keep v1 YAML loadable): `bone: Optional[Tuple[float, float]] = None` (ratio band L/L_seed), `jump_body_mps: Optional[float] = None`, `jump_hand_mps: Optional[float] = None`, `flicker_min_run: Optional[int] = None`. `save_limits`/`load_limits` round-trip them.
  - `check_frame(fit, history, dt, limits, seed: Optional[SeedContext] = None) -> List[Violation]` — new kinds, each only when its limit is set and data are available: `"bone"` (part "body", joint = child MP index, value = ratio), `"jump"` (body: per landmark 11–16 speed m/s from `fit.frame` vs `history[-1].frame`; hands: hand-centre speed, using the body wrist position 15/16 since hand landmarks are hand-local), `"flicker"` (part left/right; flagged when a hand's presence changes at this frame and its previous change was fewer than `flicker_min_run` frames ago).
  - `calibrate_budget(clips: List[List[FrameFit]], fps: List[float], axes, seeds: List[SeedContext], budget: float = 0.01, margin: float = 0.1, tol: float = 0.001, max_iter: int = 30) -> Limits` — bisection on a single tail mass `p` (one-sided limits at percentile 100·(1−p), angle and bone bands at (100·p/2, 100·(1−p/2)), all widened by margin as in `calibrate`) so the share of frames with any violation is ≤ budget; `flicker_min_run` = the smallest real run-between-changes length whose rate is under p. `meta` records `version: 2`, `budget`, `p`, `achieved_rate`, `window`.
  - `run_loop(..., window: int = 8, seed_context: Optional[SeedContext] = None)` — fits via `fit_window(history + [frame], window)`; seed context defaults to `SeedContext.from_frames(source[:k])`; passes it to `check_frame`.

- [ ] **Step 1: Failing tests** — `test_bone_violation_on_stretched_forearm` (forearm ×1.3, band (0.9, 1.1) → one `bone` violation on joint 15 with value ≈1.3); `test_jump_violation` (wrist moved 0.1 m in dt=1/30 with limit 1.0 m/s → `jump` on 15); `test_flicker` (presence pattern on,off,on with min run 3 → violation at the third frame); `test_v1_limits_still_load` (load `configs/generation_limits.yaml`, new fields are None, `check_frame` output unchanged on a fixture); `test_limits_v2_round_trip`; `test_calibrate_budget_hits_budget` (synthetic fits/clips where per-joint tails would give ~10% union rate → achieved ≤ budget + tol, reported in meta); `test_calibrate_budget_terminates_when_unreachable`; `test_fit_window_matches_fit_clip_last` (skip without models).
- [ ] **Step 2: Run, verify FAIL.**
- [ ] **Step 3: Implement** the interfaces above. Reuse `calibrate`'s collection code (refactor into a helper that returns raw samples) rather than duplicating it.
- [ ] **Step 4: Run all generation tests, verify PASS** (existing 799 tests must still pass: `rtk pytest tests -q -x`).
- [ ] **Step 5: Script.** `scripts/calibrate_checks.py --budget 0.01 --window 8 --out configs/generation_limits_v2.yaml --report data/generation_cache/calibration_v2_report.json`: per clip, fit every frame with `fit_window` over its preceding frames (so calibration matches the loop), seed context from the clip's first 16 frames, then `calibrate_budget` on calibration signers and report the held-out false-positive rate by kind. `--max-clips N` subsamples clips (seeded). Smoke-run with `--max-clips 3 --out <scratch>` and paste the time per frame into your report. Do NOT run the full calibration (the coordinator runs it in the background).
- [ ] **Step 6: Commit** — `feat: windowed fits, bone/jump/flicker checks, frame-level budget calibration`.

### Task 3: Chunk diffusion model, generator and training script

**Files:**
- Create: `src/kinetic_augment/generation/chunk_diffusion.py`
- Create: `scripts/train_chunk_model.py`
- Test: `tests/test_generation_chunk_diffusion.py`

**Interfaces:**
- Consumes: Task 1 (`BODY_PARENTS`, `HAND_PARENTS`, `bone_lengths`, `to_directions`, `from_directions`, `from_directions_torch`, `fill_invalid`); `diffusion.Schedule`, `diffusion.timestep_embedding` (import, do not modify); `frames.Frame`, `standin.Proposal`.
- Produces:
  - `ChunkConfig` dataclass: `k=16, horizon=4, d_model=128, layers=4, heads=4, dropout=0.2, steps=50`.
  - `encode_frames(frames: List[Frame]) -> dict` with `root (T,3)`, `body_dirs (T,33,3)`, `hand_dirs (T,2,21,3)`, `body_valid (T,33)`, `hand_valid (T,2,21)`, `present (T,2)`; `SeedLengths.from_frames(frames, fallback_hand: np.ndarray) -> SeedLengths(body (33,), hands (2,21))`.
  - `ChunkDenoiser(nn.Module)`: `forward(x_t (B,H,D), step (B,), ctx (B,k,Dc), gloss (B,), progress (B,)) -> x0_hat (B,H,D)`; `presence_logits(ctx, progress) -> (B,H,2)`.
  - `sample_chunk(bundle, ctx, gloss, progress, generator, guidance: float = 1.0, energy_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None, guide_scale: float = 0.0) -> (x0 (B,H,D), presence_logits (B,H,2))` — when `energy_fn` is given, at each step after predicting x0: `x0 = x0 - guide_scale * grad(energy_fn(x0).sum(), x0)` (energy_fn receives normalised x0 and must decode itself).
  - `ChunkBundle` with `save(path, extra=None)` / `load(path, device="cpu")`, holding model, schedule, normalisers, glosses, config, `fallback_hand (2,21)` median hand lengths.
  - `ChunkDiffusionGenerator(bundle, gloss: str, total_frames: int, seed: int = 0, guidance: float = 1.0)` implementing `propose(history: List[Frame], t: int) -> Proposal`; uses seed lengths from `history[:k]` on first call (cached); returns the first frame of the chunk; presence hysteresis on 0.7 / 0.3 with min run 3, initial state from `history[-1].hand_valid`. Also `propose_guided(history, t, energy_fn, guide_scale) -> Proposal` and `decode_torch(x0_norm (B,H,D), history) -> (body (B,H,33,3), hands (B,H,2,21,3))` (differentiable; hands placed hand-local as MediaPipe gives them) for Task 4.
- Target vector per frame D: root delta from the last context frame (3) + body dirs (33·3) + hand dirs (2·21·3), normalised per dimension with training mean/std; invalid dims masked in loss.

- [ ] **Step 1: Failing tests** (synthetic clips, tiny config, CPU): `test_window_shapes`; `test_train_step_reduces_loss` (20 steps on one batch); `test_generator_bone_lengths_constant` (propose 10 frames from an untrained model: every body bone length equals the seed length within 1e-6 wherever both ends are finite — this is the whole point); `test_presence_hysteresis` (feed logits sequence, check min run and thresholds); `test_history_too_short_raises`; `test_absent_seed_hand_uses_fallback` (no NaN in a present generated hand); `test_bundle_round_trip`; `test_guidance_hook_lowers_energy` (energy = squared norm of x0 → guided sample has lower energy than unguided, same seed).
- [ ] **Step 2: Run, verify FAIL.**
- [ ] **Step 3: Implement the module.** Transformer: tokens = k context frames (linear embed of context features) + H noisy frames (linear embed), learned positional embedding, conditioning (step embedding + gloss embedding with null index + progress MLP) added to every token, `nn.TransformerEncoder` (batch_first, norm_first), output head on the H chunk tokens. Context features per frame: root relative to the last context frame, body dirs, hand dirs, presence flags.
- [ ] **Step 4: Training script.** `scripts/train_chunk_model.py` mirrors `scripts/train_next_frame.py` (same split logic: import its split helpers rather than copy). Augmentation: yaw ±15°, scale 0.9–1.1 on root (directions are scale-free), mirror p=0.5 (flip x, swap left/right body landmarks and hands; reuse an existing mirror landmark map if `augmentations/tier1.py` has one, else define it in `skeleton_tree.py`). Context corruption: per window σ ~ U(0, `--ctx-noise`) (default 0.3, normalised units), noise = cumulative sum over context frames of Gaussian steps scaled so the last frame has std σ. Early stopping on val MSE; writes `data/generation_cache/model/chunk_model.pt` and `chunk_train_log.json`. Flags: `--steps`, `--ctx-noise`, `--out`, `--device`. Smoke-run: `--steps 50` on the real caches, paste output.
- [ ] **Step 5: Run tests, verify PASS; full suite still green.**
- [ ] **Step 6: Commit** — `feat: skeleton-constrained chunk diffusion generator and training script`.

### Task 4: Fixers A+, B, C and plausibility energy

**Files:**
- Create: `src/kinetic_augment/generation/plausibility.py`
- Modify: `src/kinetic_augment/generation/fixers.py`, `src/kinetic_augment/generation/loop.py`
- Test: `tests/test_generation_plausibility.py`, `tests/test_generation_fixers.py`, `tests/test_generation_loop.py`

**Interfaces:**
- Consumes: Task 2 (`check_frame(..., seed=)`, `SeedContext`, `ARM_BONES`, `FrameFit.frame`), Task 3 (`ChunkDiffusionGenerator.propose`, `.propose_guided`, `.decode_torch`).
- Produces:
  - `PlausibilityLimits` dataclass: `speed_mps (33,)`, `accel_mps2 (33,)`, `elbow_bend (2,) (lo, hi)`, `finger_bend_hi (21,)`; `calibrate_plausibility(clips: List[List[Frame]], fps: List[float], percentile=99.5) -> PlausibilityLimits`; `save`/`load` as YAML.
  - `energy(body (…,H,33,3), hands (…,H,2,21,3), hist_body (…,2,33,3), dt, lim: PlausibilityLimits) -> torch.Tensor (…,)` — sum of squared hinge excesses (speed, accel over the chunk using the last two history frames, elbow angle from 11-13-15 / 12-14-16, finger bend from consecutive hand bone directions), all normalised by the limit.
  - `Fixer.fix(frame, fit, violations, history, dt, *, frames: Optional[List[Frame]] = None, t: Optional[int] = None) -> Frame`; `ProjectClampFixer` accepts and ignores the new kwargs.
  - `SmoothProjectClampFixer(fitter, limits, seed: SeedContext)` — A, then accel cap (slerp toward constant-velocity prediction from `history[-2:]` until `joint_accel` ≤ limit, wrists/fingers by bend), then set arm landmarks so the four `ARM_BONES` have seed lengths (keep directions, chain from the shoulder).
  - `ResampleFixer(generator, fitter, limits, fallback: Fixer, n: int = 4, seed: Optional[SeedContext] = None, window: int = 8)` — as spec §3; records `self.last_tries`.
  - `GuidedFixer(generator, fitter, limits, plaus: PlausibilityLimits, fallback: Fixer, guide_scale: float = 1.0, seed=None, window=8)` — `generator.propose_guided(frames, t, energy_fn, guide_scale)`; falls back if still failing; records `self.last_used_fallback`.
  - `run_loop` passes `frames=history, t=t` to `fixer.fix`.

- [ ] **Step 1: Failing tests** — plausibility: zero energy on a real-like smooth synthetic clip under limits calibrated on it; positive and differentiable for a jump. Fixers (synthetic + a fake generator returning scripted frames, fitter skipped without models): A+ output has seed arm lengths and lower accel than A on a scripted step; B returns the first passing proposal and stops early (counts calls), falls back after n failures; C calls `propose_guided` and falls back when the result fails; A ignores new kwargs; loop passes `frames`/`t`.
- [ ] **Step 2–4: Run FAIL → implement → PASS; full suite green.**
- [ ] **Step 5: Commit** — `feat: fixers A+ (smoothed), B (resample) and C (guided sampling)`.

### Task 5: Comparison experiment and results

**Files:**
- Create: `scripts/run_fixer_comparison.py`, `docs/Generation_Loop_Phase2b.md`
- Test: `tests/test_run_fixer_comparison.py` (argument parsing, metric helpers on synthetic data)

**Interfaces:**
- Consumes: everything above; `rollout_next_frame.py` helpers (`bone_cv`, `arm_growth`), `metrics.motion_jitter`, `run_standin_loop.held_out_clip_ids/pick_clips/_clean`.
- Produces: `data/generation_cache/phase2b/<config>/<clip>_gen_hands.npz` and `comparison_report.json`.

- [ ] **Step 1:** Script runs configurations `old_none`, `new_none`, `new_A`, `new_Aplus`, `new_B`, `new_C` (`--configs` to choose), `--max-clips 24`, `--limits configs/generation_limits_v2.yaml`, free mode, per-clip seed. Metrics per spec §4, including nearest-training-clip DTW distance on arm landmarks 11–16 (same gloss; numpy DTW, no new dependency) and the real-clip reference through the same checks. Resumable: skip clips whose per-clip JSON exists.
- [ ] **Step 2:** Tests for metric helpers (DTW of identical sequences is 0; flicker count). Commit.
- [ ] **Step 3 (coordinator):** run it in the background, then write `docs/Generation_Loop_Phase2b.md` with measured numbers only, targets met / not met.

### Task 6: Angle bands that hold for new signers (added after the Phase 2b results)

The v2 checker flags 0.98% of calibration frames but 10.9% of held-out signers' frames; angle
violations are 320 of 424 held-out violations. Angle bands fitted on one set of signers are too
narrow for others. Fix: widen angle bands by a separate margin chosen by signer-grouped
cross-validation, and cache fits so recalibration does not refit.

**Files:**
- Modify: `src/kinetic_augment/generation/calibration.py`, `scripts/calibrate_checks.py`
- Test: `tests/test_generation_calibration.py` (extend), `tests/test_calibrate_checks.py` (create if absent)

**Interfaces:**
- Consumes: `calibrate_budget`, `false_positive_rate`, `_BudgetFit`, `split_by_signer`, `FrameFitter.fit_window`, `SeedContext.from_frames`.
- Produces:
  - `calibrate_budget(..., angle_margin: Optional[float] = None)` — angle bands (and bend upper limits) widened by `angle_margin` of their width instead of `margin`; `None` keeps today's behaviour exactly. Recorded in `meta['angle_margin']`.
  - `select_angle_margin(clips, fps, axes, seeds, signers: List[str], budget=0.01, target=0.015, folds=5, grid=(0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0), margin=0.1, window=None) -> Tuple[float, dict]` — splits clips into `folds` groups by signer (deterministic: sorted signers, round-robin); for each grid value in increasing order, for each fold calibrates with `calibrate_budget(..., angle_margin=g)` on the other folds and measures `false_positive_rate` on the held fold; pooled out-of-fold rate = flagged / frames over all folds. Returns the smallest grid value whose pooled rate ≤ `target` (or the largest grid value if none does) and a report `{grid value: {"oof_rate", "by_kind"}}`.
  - `scripts/calibrate_checks.py`: `--workers N` (default 1; >1 fits clips in a process pool, one torch thread per worker, output order and log lines unchanged); `--fits-cache DIR` (default `data/generation_cache/fits_w{window}`; per-clip pickle of `(fits, fps, seed_context)`; reused when present, written after fitting); `--cv-target` (default 0.015) and `--folds` (default 5). The script runs `select_angle_margin` on the calibration clips (signers from `--csv`), then `calibrate_budget(..., angle_margin=chosen)` on all calibration clips, then the held-out false-positive rate as today. The report gains `angle_margin`, `cv` (per grid value) and `false_positive_held_out.by_kind`.

- [ ] **Step 1: Failing tests** — `angle_margin=None` gives limits identical to today's call; a larger `angle_margin` gives wider angle bands and leaves speed/accel/residual limits unchanged at a fixed p; `select_angle_margin` on synthetic fits where one signer's angles are offset picks a larger margin than when all signers match, and returns the largest grid value when no value meets the target; folds are disjoint by signer. Script: fits cache round-trip (second run with the cache does no fitting — monkeypatch the fitter to raise), `--workers` parsing.
- [ ] **Step 2–4: Run FAIL → implement → PASS; generation tests green.**
- [ ] **Step 5: Commit** — `feat: signer cross-validated angle margin and cached fits for checker calibration`.
- [ ] **Step 6 (coordinator):** recalibrate (`--max-clips 60`), report held-out false-positive rate against the ≤ 2% target, rerun the comparison's checks if the limits change, update `docs/Generation_Loop_Phase2b.md`.
