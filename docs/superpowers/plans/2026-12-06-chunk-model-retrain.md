# Chunk Model Retrain Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Retrain the chunk diffusion model so it samples (responds to noise) and moves at a real pace, using v-prediction and motion relative to the last frame, with early stopping on a sampling score.

**Architecture:** Two opt-in `ChunkConfig` fields (`prediction`, `relative`) change the training target and decoding in `chunk_diffusion.py`; old bundles load with defaults and behave as before. A new `chunk_eval.py` holds the sampling metrics, used both for early stopping in `scripts/train_chunk_model.py` and by a new `scripts/eval_chunk_model.py` that compares models.

**Tech Stack:** Python 3.9+, numpy, torch (MPS for training), pytest.

**Spec:** `docs/superpowers/specs/2026-12-06-chunk-model-retrain-design.md`

## Global Constraints

- Python 3.9+; no PEP 604 unions or builtin generics in annotations; Black 100 cols on touched files only (explicit paths).
- No new dependencies; no imports from `legacy/`.
- Old bundles (`data/generation_cache/model/chunk_model.pt`) must load and sample exactly as before (defaults `prediction="x0"`, `relative=False`).
- New weights go to `data/generation_cache/model/chunk_model_v2.pt`; never overwrite `chunk_model.pt`.
- Training data is right-handed only (2026-12-06): clips of the signers in `configs/left_handed_signers.yaml` are mirrored back on load and random mirroring is off (`--mirror-p 0`). Evaluation scripts load clips the same way (`to_right_handed`).
- The `ChunkDiffusionGenerator` interface (`propose`, `propose_guided`, `decode_torch`) is unchanged.
- Pass criteria (spec): noise sensitivity ≥ 0.8 at step 0 along data directions; free-run wrist path 0.8-1.2x real; median first-frame jump ≤ real per-frame step.
- Ask the user before any training run or SMPL-X fitting (laptop overheats); tests must not train for more than a few steps.
- Commits: explicit paths only, never `git add -A`, never stage `index.md` files that hold other people's uncommitted edits (the controller stages index rows); no AI attribution lines.

## Review Focus

1. A hand absent in the last context frame (or never present in the window) with `relative=True`: target and decode must use the same reference, so round trip is exact. Task 1 test.
2. Old bundles saved without the new config keys load with defaults and give identical samples for a fixed seed. Task 1 test.
3. Classifier-free guidance and fixer C's energy guidance act on x0, so with `prediction="v"` the sampler converts to x0 before both. Task 1 test.
4. Mirror and yaw augmentation are applied to raw windows; relative directions must be computed so augmentation stays consistent (rotate then difference = difference then rotate). Task 1 test.
5. The energy score must rank a collapsed (zero-spread) sampler worse than a calibrated one at the same mean error. Task 2 test.

---

### Task 1: v-prediction and relative targets in the chunk model

**Files:**
- Modify: `src/kinetic_augment/generation/chunk_diffusion.py` (`ChunkConfig`, `frame_arrays`, `gather_windows`, `chunk_loss`, `_sample_loop`, `ChunkDiffusionGenerator.decode_torch`/`_decode_refs`, module docstring)
- Test: `tests/test_generation_chunk_diffusion.py`

**Interfaces:**
- Produces: `ChunkConfig.prediction: str = "x0"` (`"x0"` or `"v"`), `ChunkConfig.relative: bool = False`.
- Produces: `v_target(sched, x0, noise, step) -> Tensor` and `x0_from_v(sched, x_t, v, step) -> Tensor` (module-level, shapes (B,H,D), `step` (B,) long). v = sqrt(abar)·noise − sqrt(1−abar)·x0; x0 = sqrt(abar)·x_t − sqrt(1−abar)·v.
- Produces: `frame_arrays(...)` adds key `"ref_dirs"` (T, 225) float32: per-frame filled body+hand directions (from `_filled_dirs`, hands NOT zeroed when absent) — the same reference `_decode_refs` returns.
- Produces: `gather_windows(arr, start, k, horizon, relative=False)`: when `relative`, target direction part = `tgt_dirs[ti] − ref_dirs[last]` (masks unchanged); context unchanged.
- Produces: `chunk_loss(model, sched, batch, p_uncond)` uses `model.cfg.prediction`: target is x0 or v (masked MSE on that target). Return signature unchanged.
- Produces: `_sample_loop` converts the network output to x0 when `cfg.prediction == "v"` (for both conditional and null passes) before guidance, energy guidance and the posterior step. `sample_chunk` signature unchanged.
- Produces: `decode_torch` adds the reference directions (last frame's `_decode_refs` dirs) to the direction part before the degenerate-direction check when `cfg.relative`.

- [ ] **Step 1: Write the failing tests**

```python
def test_v_roundtrip():
    sched = Schedule(50); x0 = torch.randn(3, 4, TARGET_FRAME_DIM); eps = torch.randn_like(x0)
    step = torch.tensor([0, 25, 49])
    x_t = _q_sample(sched, x0, step, eps)
    assert torch.allclose(x0_from_v(sched, x_t, v_target(sched, x0, eps, step), step), x0, atol=1e-5)

def test_old_bundle_defaults_and_identical_samples(tmp_path):
    # save a tiny bundle, delete "prediction"/"relative" from the saved config dict, reload:
    # cfg.prediction == "x0", cfg.relative is False, and sample_chunk with a fixed generator
    # equals the pre-change result for the same bundle (compare to sampling before deleting keys).

def test_relative_encode_decode_roundtrip():
    # real-like frames (body + hands, right hand absent in the last context frame and present
    # in the target): build windows with relative=True, take the target, normalise with an
    # identity Normaliser, decode with a generator whose config has relative=True:
    # decoded body and present hands match the true target landmarks within 1e-5 (bone lengths
    # from the same frames).

def test_relative_commutes_with_yaw():
    # augment_windows on relative windows == relative windows of yaw-augmented raw arrays (atol 1e-5)

def test_v_prediction_sampler_returns_x0_scale():
    # tiny ChunkDenoiser with cfg.prediction="v": sample_chunk runs with guidance=2.0 and an
    # energy_fn; output finite, shape (B,H,D); energy_fn receives tensors of the x0 shape.

def test_chunk_loss_v_finite_and_differs_from_x0():
    # same batch/model weights, prediction "x0" vs "v": both losses finite, not equal.
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `rtk pytest tests/test_generation_chunk_diffusion.py -q`
Expected: new tests FAIL (names not defined / wrong values); existing tests pass.

- [ ] **Step 3: Implement the interfaces above in `chunk_diffusion.py`**

Defaults keep old behaviour bit-for-bit. `ChunkBundle.load` needs no change if `ChunkConfig(**d["config"])` tolerates missing keys (it does, via defaults). Update the module docstring to describe both options.

- [ ] **Step 4: Run tests**

Run: `rtk pytest tests/test_generation_chunk_diffusion.py tests/test_generation_fixers.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/kinetic_augment/generation/chunk_diffusion.py tests/test_generation_chunk_diffusion.py
git commit -m "feat: v-prediction and relative-motion targets for the chunk model"
```

### Task 2: sampling metrics (`chunk_eval.py`)

**Files:**
- Create: `src/kinetic_augment/generation/chunk_eval.py`
- Test: `tests/test_generation_chunk_eval.py`

**Interfaces:**
- Consumes: Task 1 (`sample_chunk`, `gather_windows(..., relative)`, `x0_from_v`, `ChunkDiffusionGenerator`).
- Produces:
  - `energy_score(samples: Tensor, truth: Tensor, mask: Tensor) -> float` — samples (S,B,H,D), truth/mask (B,H,D); mean over windows of E‖X−y‖ − ½E‖X−X'‖ over masked entries (proper scoring rule; lower is better).
  - `noise_sensitivity(bundle, windows: dict, steps=(0, 20, 40), n_dirs=8, eps=1e-2, seed=0) -> Dict[int, float]` — slope of the predicted x0 along data directions (difference of two real targets, normalised) at each step: ‖Δx0‖/‖Δx_t‖ for x_t = q_sample(x0) ± eps·dir.
  - `free_run(bundle, gloss: str, frames: List[Frame], k=16, seed=0) -> List[Frame]` — free-running generation of `len(frames)` frames seeded with `frames[:k]`.
  - `wrist_path(frames) -> float` — summed per-frame step of body landmarks 15 and 16 (max of the two per frame) from frame k−1 on; ignores non-finite.
  - `first_frame_jump(bundle, gloss, frames, k=16, seeds=(0,1,2,3)) -> float` — median over seeds of the max wrist displacement between `frames[k-1]` and the generated frame k.
  - `real_step(frames, k=16) -> float` — median per-frame max wrist step of the real frames from k on.
  - `is_rest_to_rest(frames, max_height=0.15) -> bool` — both wrists at most `max_height` m above the hips' mean height (MediaPipe y points down: height = hip_y − wrist_y) at the first and last frames with finite wrists.

- [ ] **Step 1: Write the failing tests**

```python
def test_energy_score_prefers_calibrated_over_collapsed():
    # truth ~ N(0,1); calibrated samples ~ N(0,1); collapsed samples = 0 (+1e-6 noise):
    # energy_score(calibrated) < energy_score(collapsed)

def test_energy_score_respects_mask():
    # changing masked-out entries of samples does not change the score

def test_wrist_path_and_real_step_on_synthetic_line():
    # wrists move 0.01 m per frame for 30 frames: wrist_path == 0.01*(30-16) (approx 1e-9); real_step == 0.01

def test_is_rest_to_rest():
    # wrists 0.05 m above hips at both ends -> True; 0.30 m at frame 0 -> False

def test_noise_sensitivity_identity_denoiser():
    # a stub bundle whose model returns x_t (prediction "x0") gives slope 1.0 (within 5%) at every step
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `rtk pytest tests/test_generation_chunk_eval.py -q` — Expected: FAIL (module missing).

- [ ] **Step 3: Implement the functions above**

`free_run` and `first_frame_jump` use `ChunkDiffusionGenerator(bundle, gloss, len(frames), seed=s).propose`. All torch work under `torch.no_grad()`.

- [ ] **Step 4: Run tests** — `rtk pytest tests/test_generation_chunk_eval.py -q` — Expected: PASS.

- [ ] **Step 5: Commit** (`src/kinetic_augment/generation/chunk_eval.py`, `tests/test_generation_chunk_eval.py`): `feat: sampling metrics for the chunk model`

### Task 3: training options and early stopping on the energy score; evaluation script

**Files:**
- Modify: `scripts/train_chunk_model.py`
- Create: `scripts/eval_chunk_model.py`
- Test: `tests/test_train_chunk_model.py` (create if absent), `tests/test_eval_chunk_model.py`

**Interfaces:**
- Consumes: Task 1 config fields and `gather_windows(..., relative)`; Task 2 `energy_score`, `noise_sensitivity`, `free_run`, `wrist_path`, `first_frame_jump`, `real_step`, `is_rest_to_rest`.
- Produces (train script): flags `--prediction {x0,v}` (default `x0`), `--relative` (store_true), `--stop-on {mse,energy}` (default `mse`), `--energy-windows 256`, `--energy-samples 4`. With `--stop-on energy`, each evaluation also computes the energy score on a fixed (seeded) subset of `--energy-windows` validation windows with `--energy-samples` samples each; the denoiser snapshot is kept at the best energy score (presence head still at best BCE). The log row gains `energy`. `extra` in the bundle records the flags.
- Produces (eval script): `python scripts/eval_chunk_model.py --models PATH [PATH ...] --out JSON [--max-clips 20] [--seeds 4]`. Clip sets: (a) WLASL `val` clips of non-held-out signers (roles as in the train script); (b) held-out-signer clips (limits file's held-out signers) that pass `is_rest_to_rest`. Per model and set: noise sensitivity at steps 0/20/40, mean free-run wrist path ratio generated/real (over clips and seeds), median first-frame jump / median real step, seed spread (mean pairwise right-wrist distance across seeds) and the pass/fail of each spec criterion. Prints a table; writes the JSON.
- Defaults reproduce the current training exactly (`--prediction x0`, no `--relative`, `--stop-on mse`).

- [ ] **Step 1: Write the failing tests**

```python
def test_train_smoke_v_relative_energy(tmp_path):
    # run main() with --steps 4 --eval-every 2 --prediction v --relative --stop-on energy
    # --energy-windows 8 --energy-samples 2 on 3 tiny synthetic cached clips (write HandClip npz +
    # a csv + limits yaml into tmp_path): bundle saved; ChunkBundle.load(...).config.prediction == "v",
    # .relative is True; log has an "energy" value.

def test_eval_script_smoke(tmp_path):
    # tiny bundle + 2 synthetic clips (one rest-to-rest): main() writes JSON with keys per model:
    # "val", "held_out_rest", each with "sensitivity", "path_ratio", "jump_ratio", "seed_spread", "pass".
```

Reuse the synthetic-clip helpers already in `tests/test_generation_chunk_diffusion.py` if present; otherwise add a small fixture in the new test file.

- [ ] **Step 2: Run tests to verify they fail** — `rtk pytest tests/test_train_chunk_model.py tests/test_eval_chunk_model.py -q` — Expected: FAIL.

- [ ] **Step 3: Implement the flags and the eval script.** The training script's script-level code may need to move into `main(argv)` for testability (it already has `main`); keep CLI behaviour.

- [ ] **Step 4: Run tests** — same command plus `tests/test_generation_chunk_diffusion.py` — Expected: PASS.

- [ ] **Step 5: Commit** (the two scripts and two tests): `feat: v/relative training flags, energy-score early stopping and chunk model evaluation`

### Task 4: train, evaluate and write up (controller, with the user's go-ahead)

Not a subagent task: it runs on the user's machine and needs their OK before each training run.

- [ ] **Step 1:** Ask the user, then train: `OMP_NUM_THREADS=2 .venv/bin/python scripts/train_chunk_model.py --prediction v --relative --stop-on energy --ctx-noise 0.1 --out data/generation_cache/model/chunk_model_v2.pt` (background; log to `data/generation_cache/model/chunk_v2_train.log`).
- [ ] **Step 2:** Evaluate old vs new: `.venv/bin/python scripts/eval_chunk_model.py --models data/generation_cache/model/chunk_model.pt data/generation_cache/model/chunk_model_v2.pt --out data/generation_cache/model/chunk_eval.json`.
- [ ] **Step 3:** If the criteria fail, ablate one change at a time (v only; relative only) before tuning anything else; record each run.
- [ ] **Step 4:** Re-render the demo glosses (bed, mother, go, computer, help, yes) with the new model and show the user.
- [ ] **Step 5:** Write `docs/Generation_Chunk_Retrain.md` (results table old vs new, per criterion), add rows to `docs/index.md`, `scripts/index.md`, `tests/index.md`, `src/kinetic_augment/generation/index.md` (controller stages only its rows), commit.
- [ ] **Step 6:** The checker flag-rate criterion needs the loop with SMPL-X fits: propose it to the user with a core/time estimate; run only on their OK.
