# Chunk diffusion model retrain: results

Measured 2026-12-06 to 2026-12-12. Design:
`docs/superpowers/specs/2026-12-06-chunk-model-retrain-design.md`; plan:
`docs/superpowers/plans/2026-12-06-chunk-model-retrain.md`. How the model and training work:
[`Generation_How_It_Works.md`](Generation_How_It_Works.md).
Code: `src/kinetic_augment/generation/{chunk_diffusion,chunk_eval}.py`,
`scripts/{train_chunk_model,eval_chunk_model}.py`. Raw results (gitignored):
`data/generation_cache/model/` (`chunk_eval.json`, `chunk_eval_ablation.json`, `*_train.log`),
demo videos `data/generation_cache/demo/bed_05636_*.mp4`, fixer runs
`data/generation_cache/phase2c_v_only_persist/`.

## Summary

- The retrain set out to fix three problems of the original model: it moved too slowly, it jumped
  at the first generated frame, and every seed gave the same result.
- **v-prediction** fixes the seed problem: samples now spread about as far as the model's error.
  On its own it also has the best energy score of the four models (accuracy and spread together).
  But its hands shake: the sampler's noise is left in the output.
- **Relative targets** fix the speed and most of the jump, but double the mean error.
- No model passes all four criteria, and none makes a recognisable "bed" on the test clip. The
  original `chunk_model.pt` stays the default. Nothing here replaces it yet.
- Training data is the deeper limit: 132 clips for 39 signs, a median of 3 per sign. Two of the 3
  "bed" training clips raise the left hand, which is why generated "bed" raises both.
- **Follow-up (§5): the shake is fixed at sampling time.** Turning the sampler noise down trades
  shake for variety. Reusing one noise pattern per seed every frame (`persistent_noise`) removes
  the shake and doubles seed-to-seed variety; with it `v2_mse` passes the spread and path criteria
  on both clip sets. Fingers then move too little (3 to 6 °/frame against 11 to 13 real), and the
  first-frame jump still fails.
- **Follow-up (§6): drifting noise, checker and fixers.** Letting the noise pattern drift by 0.2
  per frame keeps the variety, unfreezes the fingers (7.8 against 11.4 °/frame) and keeps
  validation paths at real length. With the checker on, the v-only model is flagged less often
  than real clips (9.9% against 13.6%), fixer B clears every flag at the cost of extra jitter, and
  fixer C diverges with v-prediction. The checks do not catch the wrong hand or wrong hand shapes.
  Generated hands sit 22 to 25 mm from the nearest MANO hand (real 14 mm) with any noise.

## 1. Runs

All runs: `--ctx-noise 0.1`, right-handed data (signers 31 and 116 mirrored back), no random
mirroring, 132 train / 37 val clips. Validation error is not comparable across rows (each change
alters what is predicted).

| Model file | Prediction | Relative | Stop on | Steps run | Kept step |
|---|---|---|---|---|---|
| `chunk_model.pt` (original) | x0 | no | mse | (earlier run) | |
| `chunk_model_v2.pt` | v | yes | energy | 4,000 | 1,000 |
| `chunk_model_v2_mse.pt` | v | yes | mse | 6,500 | 3,500 |
| `chunk_model_v_only.pt` | v | no | mse | 6,500 | 3,500 |
| `chunk_model_rel_only.pt` | x0 | yes | mse | 7,500 | 4,500 |

`chunk_model_v2.pt` stopped on the energy score, which is noisy from check to check (15.2 to 16.7);
it kept step 1,000 while validation error was still falling. Stopping on validation error
(`v2_mse`) is the better rule for now.

## 2. Evaluation

`scripts/eval_chunk_model.py`; 37 validation clips / 40 held-out-signer clips that start and end
at rest. Criteria: spread/error ratio 0.5 to 2 (v-models) or noise sensitivity ≥ 0.8 (x0 models);
path ratio 0.8 to 1.2; first-frame jump ≤ 1.

| Model | Noise sens. or spread/error | Path ratio | Jump | Mean error | Energy | Passes (val / held-out) |
|---|---|---|---|---|---|---|
| original | sens. 0.44 / 0.43 | **0.81** / 1.53 | 8.4 / 4.3 | **11.8 / 16.1** | 10.6 / 14.7 | 1 / 0 |
| v2 (energy stop) | 1.42 / 1.24 | 1.34 / 1.72 | 4.3 / 2.1 | 22.3 / 27.1 | 14.2 / 17.9 | 1 / 1 |
| v2_mse | 1.22 / 0.96 | **1.05** / 1.27 | 5.7 / **1.7** | 22.0 / 30.7 | 14.5 / 21.4 | 2 / 1 |
| v only | 1.29 / 1.06 | 3.90 / 5.08 | 10.8 / 6.0 | 15.1 / 19.2 | **9.6 / 12.8** | 1 / 1 |
| relative only | sens. 0.82 / 0.80 | **0.83** / **1.21** | 5.9 / **1.7** | 23.9 / 30.3 | 18.8 / 24.5 | 2 / 1 |

Network-only noise slope (low / mid / high noise level), the part of the response the network
itself provides: original 0.44 / 0.44 / 0.38; v only 0.36 / 0.39 / 0.18; v2_mse 0.20 / 0.44 /
0.59; relative only 0.82 / 0.82 / 0.90.

Reading:

- **v-prediction gives real spread** (ratio 1.0 to 1.3 against 0.2 for the original) and the best
  energy score. Its path ratio of 4 to 5 is the hand shake of §3.1, not fast signing.
- **Relative targets cost accuracy.** Both models with them have about twice the mean error, with or
  without v. They fix the speed (path ratio near 1) and cut the held-out jump from 4.3 to 1.7.
- **Combining them** keeps the spread and the speed fix and pays the accuracy cost.
- The first-frame jump fails everywhere. In part this is the hand-local offset noted in
  `chunk_diffusion.py` (decoded hands are centred on their mean, MediaPipe's are not, about 2.4 cm).

## 3. Investigation: why the signs look wrong

Test clip: "bed", 05636 (signer 10, held out), 16 real seed frames then 50 generated frames, 3 seeds.
Script kept in the session scratchpad (not in the repo); numbers below.

### 3.1 The fingers and wrists shake: leftover sampler noise

| Model | Right wrist, cm/frame | Finger bone turn, °/frame |
|---|---|---|
| real clip | 0.99 | 6.8 |
| original | 0.47 | 1.7 |
| v only | 5.87 | 46.0 |
| relative only | 0.81 | 6.5 |
| v2_mse | 1.59 | 15.0 |

Two tests locate the cause.

**Commit whole chunks.** Keeping all 4 frames of each sampled chunk instead of only the first does
not help (v only: 5.98 cm, 50.6°). So the shake is not the frame-by-frame re-drawing.

**Scale the sampler's per-step noise** (the fresh noise added at each of the 50 levels):

| Model | Noise x1.0 | x0.5 | x0.0 |
|---|---|---|---|
| v only, wrist cm / finger ° | 5.82 / 47.5 | 3.11 / 24.6 | **1.25 / 7.3** |
| relative only | 0.82 / 7.5 | 0.43 / 3.3 | 0.40 / 2.9 |
| original | 0.46 / 1.7 | 0.42 / 1.3 | 0.41 / 1.0 |

The v-only shake scales with the sampler noise and is gone without it: the motion is then close to
real. The model has learned how much each number varies, but not how numbers vary together (all of
a hand's bones change together in a real hand). Each bone gets its own random draw, so at full
noise the hand shakes. The original model ignores its noise, so turning it down changes nothing.

This explains the evaluation too: the spread/error test only checks that the spread is the right
size overall, so a model that spreads each number independently passes it while shaking.

### 3.2 Both hands raised: the training data

| Clip | Role | Left wrist above left elbow (share of frames) | Left hand detected |
|---|---|---|---|
| 05629 | train | 0.00 | 0.00 |
| 05630 | train | 0.40 | 0.48 |
| 05634 | train | 0.70 | 0.67 |
| 05636 (test) | held out | 0.00 | 0.64 |
| 05631, 05632, 05633 | held out (signer 4) | 0.00, 0.00, 0.74 | 0.00, 0.00, 0.15 |
| 05637, 05638 | held out | 1.00, 0.00 | 0.00, 0.00 |

Two of the three training clips of "bed" raise the left hand, so the model learned a partly
two-handed "bed". On the test clip the left hand is raised in this share of generated frames:
original 1.00, v only 0.77, v2_mse 0.75, relative only 0.00. Across all training clips, 36% raise
the left hand in more than a fifth of their frames, so "raise both hands" is common in the data.
The presence head does not see the gloss.

### 3.3 Does the model use the gloss?

Same seed, gloss "bed" against the no-sign token and against "go"; mean gap in right-wrist
position, against the gap between two seeds with the same gloss.

| Clip / model | bed vs no sign | bed vs "go" | seed vs seed |
|---|---|---|---|
| 05636 original | 13.9 cm | 14.9 | 0.4 |
| 05636 v only | 10.9 | 11.8 | 9.1 |
| 05636 relative only | 11.1 | 14.1 | 6.0 |
| 05638 original | 3.8 | 12.1 | 0.7 |
| 05638 v only | 15.1 | 21.1 | 9.0 |
| 05638 relative only | 3.2 | 2.8 | 1.3 |

The gloss does change the output, usually by more than the seed does. But with 3 clips per sign,
what it learned for "bed" is a blend of three signers' versions.

### 3.4 What the videos show

`data/generation_cache/demo/bed_05636_{v2_mse,v_only,rel_only}.mp4` (real clip left, two seeds
right, half speed). Mid-sign the real right hand is at the cheek. v2_mse: one seed's right hand is
near the shoulder but low, the other raises the left hand. v only: arms down, hands shaking or
switched off. Relative only: smooth, calm motion, right forearm across the body, no hand at the
face.

## 4. Would the checker and fixers help?

Partly. The shake of §3.1 is fast joint motion, so the speed and acceleration checks should flag
much of it and fixer A+ would clamp it. That treats the symptom frame by frame; lowering the
sampler noise removes it at the source for free. The wrong-hand problem of §3.2 is a possible pose,
so no joint-limit check will catch it.

## 5. Follow-up: sampler noise options

Two sampling options, both off by default (`sample_chunk`, `ChunkDiffusionGenerator`,
`scripts/eval_chunk_model.py`):

- `noise_scale` (`--noise-scale`): multiplies the fresh noise added at each of the 50 reverse
  steps. 1 is standard; 0 keeps only the starting noise.
- `persistent_noise` (`--persistent-noise`): the generator's first draw at each frame reuses one
  noise pattern per seed instead of a new one, so a seed's variation stays put from frame to frame.
  Re-draws of the same frame (fixer B) take the seed's next pattern, so they still differ.

The eval also reports **finger turn**: the mean angle a hand bone turns per frame, generated against
real (`chunk_eval.finger_turn`). It is reported only; the pass rules are unchanged. Real values
on these sets (11.4 val, 12.7 held out) are higher than on the "bed" clip (6.8) and include
MediaPipe's own tracking jitter.

### 5.1 Noise scale alone: shake against variety

v only, fresh noise each frame (val / held out):

| Noise scale | Path ratio | Finger turn °/frame | Seed spread | Spread/error | Energy |
|---|---|---|---|---|---|
| 1.0 | 3.90 / 5.08 | 48.5 / 50.5 | 0.070 / 0.053 | 1.29 / 1.06 | **9.6 / 12.8** |
| 0.5 | 2.05 / 2.92 | 23.2 / 26.9 | 0.044 / 0.032 | 0.67 / 0.53 | 10.7 / 15.0 |
| 0.3 | 1.47 / 2.28 | 14.3 / 18.0 | 0.031 / 0.020 | 0.40 / 0.32 | 11.9 / 16.6 |
| 0.0 | **0.91** / 1.69 | 4.1 / 8.2 | 0.0001 / 0.0001 | 0.00 / 0.00 | 14.4 / 19.5 |

Lowering the noise removes the shake and the variety together: at 0 every seed gives the same
motion (the starting noise is washed out by the 50 steps). No setting gives both. Mean error barely
moves (14.3 to 15.1 val).

### 5.2 Persistent noise: shake gone, variety kept

| Model, noise | Path ratio | Finger turn °/frame | Seed spread | Jump | Passes |
|---|---|---|---|---|---|
| v only, 1.0, fresh (reference) | 3.90 / 5.08 | 48.5 / 50.5 | 0.070 / 0.053 | 10.8 / 6.0 | 1 / 1 |
| v only, 1.0, persistent | **0.68** / 1.34 | 2.9 / 6.7 | **0.147 / 0.101** | 11.9 / 6.6 | 1 / 1 |
| v only, 0.5, persistent | **0.81** / 1.57 | 3.7 / 7.5 | 0.113 / 0.069 | 9.7 / 6.0 | 2 / 1 |
| v2_mse, 1.0, persistent | **0.85 / 1.08** | 3.0 / 6.1 | **0.256 / 0.140** | 6.5 / 1.7 | **2 / 2** |
| v2_mse, 0.5, persistent | 0.75 / **0.88** | 3.3 / 6.1 | 0.149 / 0.087 | 5.7 / 1.3 | 1 / 2 |

Spread/error, mean error and energy are per-chunk scores and do not change with persistent noise
(it only affects free runs). Reading:

- The shake is gone: wrist paths are now near real length.
- Seeds differ more than with fresh noise, about twice as much: a fixed pattern pushes a whole run
  one way, where fresh patterns averaged out over frames.
- **`v2_mse` with persistent noise at 1.0 is the first configuration to pass spread and path on both
  clip sets.** It still has twice the original's mean error, and the jump still fails.
- The fingers now move too little (3 to 7 °/frame against 11 to 13 real), and on "bed" each seed's
  hand holds one crumpled shape (`data/generation_cache/demo/bed_05636_v_only_persist.mp4`): the
  fixed noise pattern is baked into the hand. In that video seed 22 brings the right hand up toward
  the face late in the sign, as the real signer does; seed 11 keeps it at the chest. Both still
  raise the left hand.

## 6. Drifting noise, the checker and fixers, and SMPL-X noise (2026-12-12)

All on the v-only model (`chunk_model_v_only.pt`).

### 6.1 Drifting noise

`noise_drift` d (`ChunkDiffusionGenerator`, `--noise-drift` in `eval_chunk_model.py` and
`run_fixer_comparison.py`): at each new frame the noise pattern becomes
`sqrt(1 - d^2) * previous + d * fresh`, so it stays standard normal and changes slowly. d = 0 is
persistent noise, d = 1 fresh noise every frame. Re-draws of the same frame (fixer B) use an
independent fresh pattern and leave the drifting one alone.

| Noise (val / held out) | Path ratio | Finger turn °/frame (real 11.4 / 12.7) | Seed spread | Passes |
|---|---|---|---|---|
| fresh every frame | 3.90 / 5.08 | 48.5 / 50.5 | 0.069 / 0.053 | 1 / 1 |
| persistent (d = 0) | 0.68 / 1.34 | 2.9 / 6.7 | 0.146 / 0.101 | 1 / 1 |
| drift 0.1 | **0.84** / 1.61 | 5.0 / 8.6 | 0.146 / 0.099 | 2 / 1 |
| drift 0.2 | **1.06** / 1.80 | 7.8 / **10.9** | 0.141 / 0.096 | 2 / 1 |
| drift 0.4 | 1.56 / 2.35 | 14.4 / 16.8 | 0.118 / 0.088 | 1 / 1 |

Drift 0.2 is the best middle: validation wrist paths at real length, fingers moving at 70 to 85%
of the real rate (frozen hands gone), and the seed variety of persistent noise. Held-out paths are
still 1.8× too long and the first-frame jump (10.5 / 6.0) still fails. Videos:
`bed_05636_v_only_drift0.1.mp4`, `bed_05636_v_only_drift0.2.mp4`.

### 6.2 Hand shapes are off with any noise

Distance from each hand to the nearest MANO hand (median of the per-frame MANO fit error, "bed"
clip 05636, two seeds): real 14 mm; generated 22 to 25 mm with fresh, persistent or drifting
noise, and 21.7 mm with the noise off. So part of the "crumpled hand" is the model's own hand
shape, not the noise: the model has not learned which finger configurations real hands make
(§3.1). Replacing each generated hand with its MANO fit inside the loop
(`bed_05636_v_only_persist_mano.mp4`) makes every hand a possible hand by construction; it does not
make it the right handshape, and finger motion stays low (4.8 to 6.1 against 8.7 °/frame).

### 6.3 The checker and fixers on the v-only model

`scripts/run_fixer_comparison.py --chunk-model data/generation_cache/model/chunk_model_v_only.pt
--persistent-noise --plausibility configs/plausibility_limits_rh.yaml --max-clips 12`, the first
12 of Phase 2b's 24 held-out clips, free-running with windowed SMPL-X fits. Output:
`data/generation_cache/phase2c_v_only_persist/` (gitignored). The four configs ran as parallel
processes (`--no-real` on three of them), about 4 to 8 s per frame.

| Config | Flagged | Fail after fix | Jitter | Fixes / clip | Notes |
|---|---|---|---|---|---|
| real clips | 13.6% | (no fixer) | 2.89 | | |
| no fixer | 9.9% | 9.9% | 0.97 | | angle 26, speed 2, residual 1, jump 1 |
| A+ (smoothed project-clamp) | 11.2% | 8.9% | 1.05 | 2.8 | clears 3 of 27 angle flags |
| B (re-draw up to 4) | 9.2% | **0%** | 4.19 | 2.3 | 1.6 tries per fix, no fallback |
| C (guided) | 46% | 45% | blows up | 11.7 | diverges on 6 of 12 clips |

For comparison, the original model in Phase 2b was flagged on 0.4% of frames (against 13.3% for
real clips). It barely moved, so it rarely broke a limit.

- **The v-only model breaks limits less often than real clips do** (9.9% against 13.6%). Most flags
  are joint angles.
- **Fixer B clears every flag**, usually on the first or second re-draw. The cost is jitter
  (0.97 to 4.19): a re-drawn frame comes from a different noise pattern and steps away from its
  neighbours. Giving re-draws a drifted copy of the pattern instead of an independent one should
  remove most of that.
- **Fixer A+ fixes few of the angle flags.** Clamping the joint inside its range moves it back over
  the limit after the windowed re-fit.
- **Fixer C is broken with v-prediction.** On "bed", "black", "chair", "help" and "computer" the
  guided frames run off (jitter up to 7e5) and 96% of fixes fall back. It worked with the x0 model
  in Phase 2b, so the energy step most likely interacts badly with x0 recovered from v at
  high-noise steps. Not investigated yet.
- **On "bed" the checker flags 1 of 50 frames**, so fixing changes almost nothing there
  (`bed_05636_v_only_persist_fixerB.mp4`). As expected (§4), raising the wrong hand and odd but
  possible hand shapes pass every check.

Caveat: the joint-limit checks (`configs/generation_limits_v2.yaml`) were calibrated before the
left-handed signers were mirrored. The real-clip row here uses mirrored clips, so it is the fair
reference. Fixer C's limits were recalibrated on mirrored clips
(`configs/plausibility_limits_rh.yaml`).

### 6.4 SMPL-X noise after fitting (built 2026-12-13)

`generation/smplx_noise.py`: `smplx_noise(frames, profile, fitter, seed, mode)` fits the generated
clip (`FrameFitter.fit_clip`), builds a body-and-hands `ClipData` with an empty face
(`clip_from_fits`), runs only the profile's `body.*` and `fingers.*` entries (`joint_profile`; scene,
timing and face are switched off, so frame count and clock stay) and reads the landmarks back:

- `mode="delta"` (default): generated landmarks plus the change the noise made,
  `generated + (noisy SMPL-X - clean SMPL-X)`, on pose rows 11-16 and both hands.
- `mode="replace"`: pose rows 11-16 and hands become the noisy SMPL-X landmarks (hands moved onto
  the generated wrist), so every hand is a possible MANO hand.

Week-4 arm and finger noise draw one offset per clip, so the noise is smooth over time. Tests:
`tests/test_generation_smplx_noise.py`.

**Measured** on the 12 held-out clips of §6.3: v-only model, drift 0.2, seed 11, default week-4
profile (`body.joint_coupled_noise` and `fingers.joint_coupled_noise`), two SMPL-X draws. Medians
over clips; output `data/generation_cache/model/smplx_noise_drift0.2.json`.

| Track | Finger turn °/frame | Wrist path vs real | Hand MANO fit error |
|---|---|---|---|
| Real | 8.7 | 1.00 | 8.1 mm |
| Generated | 9.7 | 1.51 | 22.4 mm |
| + SMPL-X noise, delta | 9.9 / 10.0 | 1.51 | 22.4 mm |
| + SMPL-X noise, replace | 12.6 / 12.7 | 1.50 | 4.1 mm |

| | Right hand shape | Arm joints |
|---|---|---|
| Two SMPL-X draws apart | 9.3 mm | 18.8 mm |
| Delta draw vs generated | 4.4 mm | 8.8 mm |
| Replace draw vs generated | 17.5 mm | 20.1 mm |

- **Delta adds variety without shake.** Finger turn barely moves (9.7 to 9.9), and two draws differ
  by about 9 mm in hand shape and 19 mm at the arm joints.
- **Delta keeps the crumpled hands.** The MANO fit error stays at 22 mm, because the noise is added
  to the generated hand, not to a clean one.
- **Replace makes every hand a possible MANO hand** (4 mm) but adds frame-to-frame finger motion
  (12.6 °/frame against 8.7 real): each frame's MANO fit of a badly formed hand lands on a
  slightly different shape. It changes the hand by 17.5 mm, more than the noise itself.
- **The path is unchanged** (1.51 in every row): joint noise does not fix the long held-out paths.
- **Video:** `data/generation_cache/demo/bed_05636_v_only_drift0.2_smplx.mp4`: real, generated,
  two delta draws and one replace draw, with a right-hand close-up row.

**Smoothing the hand fits** (`hand_sigma`, frames; `smooth_fingers`). Smoothing only the finger
joints barely helped (12.7 to 11.4 °/frame at 3 frames): it removes the shape jitter (per-frame
hand-shape change with the palm rotation removed fell from about 9 mm to 4 mm on 4 clips, real
8 to 13 mm), but the whole hand's direction still jittered, and that direction is set by the arm
as well as the wrist joint. So the wrist is smoothed in the world frame and its local rotation
solved back under each frame's forearm. Replace mode, 12 clips, medians
(`data/generation_cache/model/smplx_noise_smooth_drift0.2.json`):

| `hand_sigma` | Finger turn °/frame | Hand MANO fit error | Two draws apart (hand) | vs generated (hand) |
|---|---|---|---|---|
| 0 | 12.6 | 4.1 mm | 9.3 mm | 17.5 mm |
| 1 | 10.5 | 4.1 mm | 9.4 mm | 18.8 mm |
| 2 | 8.1 | 4.1 mm | 9.5 mm | 19.8 mm |
| 3 | 6.7 | 4.1 mm | 9.5 mm | 20.8 mm |

Real is 8.7 °/frame, so `hand_sigma=2` with `mode="replace"` gives possible MANO hands that move
about as much as real ones, with the same draw-to-draw variety. 3 frames is stiller than real. The
hand shapes are still the MANO fits of the generated hands, so a badly formed generated hand stays
an odd (if possible) shape. Video: `data/generation_cache/demo/bed_05636_v_only_drift0.2_smplx_smooth.mp4`
(real, generated, one delta draw, two replace draws at `hand_sigma=2`).

So the split of §6.4's assessment holds: the generator (drift 0.1 to 0.2) picks the path, SMPL-X
noise varies how the arms and fingers do it. Neither fixes a badly formed hand; that needs the
generator to learn hand shapes (How_It_Works §10). Use replace mode with `hand_sigma=2`.

## 7. Open items

- Fixer C diverges with v-prediction (§6.3); fixer B's re-draws add jitter (re-draw from a drifted
  pattern instead).
- The left hand in "bed", the first-frame jump and the held-out path length are unchanged by any
  sampling option; they need the model or data changes in
  [`Generation_How_It_Works.md`](Generation_How_It_Works.md) §10.
- Joint-limit checks were calibrated on unmirrored clips (§6.3 caveat); saved outputs do not record
  mirroring.
- SMPL-X noise on generated clips (§6.4) needs a body-and-hands `ClipData` path.
