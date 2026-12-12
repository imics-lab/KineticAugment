# Chunk diffusion model retrain: results

Measured 2026-12-06 to 2026-12-12. Design:
`docs/superpowers/specs/2026-12-06-chunk-model-retrain-design.md`; plan:
`docs/superpowers/plans/2026-12-06-chunk-model-retrain.md`. How the model and training work:
[`Generation_How_It_Works.md`](Generation_How_It_Works.md).
Code: `src/kinetic_augment/generation/{chunk_diffusion,chunk_eval}.py`,
`scripts/{train_chunk_model,eval_chunk_model}.py`. Raw results (gitignored):
`data/generation_cache/model/` (`chunk_eval.json`, `chunk_eval_ablation.json`, `*_train.log`),
demo videos `data/generation_cache/demo/bed_05636_*.mp4`.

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

## 5. Open items

- Sampler noise scale as an option of `sample_chunk` and the generator (the test above patched the
  sampler; the repo has no such option yet), then re-evaluate v only at 0.3 to 0.5. Check that seed
  spread survives.
- A spread test that looks at how numbers vary together (for example the frame-to-frame finger
  turn of samples against real clips), so a shaking model cannot pass.
- Checker flag rate on the new models needs the SMPL-X loop (plan Task 4 Step 6). Before it:
  `scripts/run_fixer_comparison.py` still calibrates plausibility on unmirrored clips, and saved
  outputs do not record mirroring.
- Ideas for the model itself: [`Generation_How_It_Works.md`](Generation_How_It_Works.md) §10.
