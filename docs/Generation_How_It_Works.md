# How sign generation works (chunk diffusion model)

A plain-language guide to the sign generator, written 2026-12-12 for someone coming back to the
project. It covers the data, how a pose is stored, the model, the diffusion theory behind it, how
it is trained, how it generates a sign, how the check-and-fix loop wraps it, and what we know is
wrong. Results of the latest retrain: [`Generation_Chunk_Retrain.md`](Generation_Chunk_Retrain.md).
Earlier phases: [`Generation_Loop_Phase1.md`](Generation_Loop_Phase1.md),
[`Generation_Loop_Phase2b.md`](Generation_Loop_Phase2b.md).

## 1. The goal

Generate new, realistic MediaPipe landmark sequences of a named sign ("bed", "mother", ...) to use
as training data for the downstream sign classifier. Two things matter: **fidelity** (the motion
is the right sign and looks real) and **variety** (different seeds give different, still valid,
versions, so the classifier sees new examples rather than copies).

The generator never works alone. It runs inside the **generate-check-fix loop**
(`src/kinetic_augment/generation/loop.py`): the generator proposes the next frame, the frame is
fitted with SMPL-X, a checker tests it against joint limits learned from real signers, and a fixer
repairs frames that fail. Section 8 describes the loop.

## 2. Data

| | |
|---|---|
| Source | WLASL videos, run through MediaPipe; world landmarks (metres, centred near the hips) |
| Cache | `data/generation_cache/<clip_id>_hands.npz`, one file per clip (33 body + 2 x 21 hand landmarks per frame) |
| Clip list | `data/wlasl/clip_glosses.csv`: 334 clips, 39 signs (glosses) |
| Training clips | 132: WLASL `train` split, minus held-out signers |
| Validation clips | 37: WLASL `val` split, minus held-out signers (used for early stopping) |
| Held-out signers | 4, 10, 11, 17, 19, 31, 35 (`configs/generation_limits.yaml`): never trained on, used for testing |
| Left-handed signers | 31 and 116 (`configs/left_handed_signers.yaml`): their clips are mirrored back to right-handed on load |

**The dataset is small.** 132 training clips over 39 signs is a median of **3 clips per sign**
(minimum 1, maximum 6). "bed" has 3 training clips. Every training window is a slice of one of
those clips, so the 6,985 training windows are far less independent than the number suggests.

## 3. How a pose is stored (the representation)

The model does not see raw landmark positions. Each frame is turned into:

- **The root**: the position of the left hip (body landmark 23), in metres.
- **One unit direction per bone**: every landmark except the root has a parent in a skeleton tree
  (`skeleton_tree.py`: `BODY_PARENTS`, `HAND_PARENTS`); the bone is the arrow from the parent to
  the landmark, and only its direction (length 1) is stored. 33 body directions plus 21 per hand.
- **Hand presence**: whether each hand was detected in the frame.

That is 3 + 33x3 + 2x21x3 = **228 numbers per frame**. To turn directions back into landmarks, the
decoder walks down the tree and multiplies each direction by a **fixed bone length**, measured
from the first 16 real frames of the clip being continued (`SeedLengths`). So bone lengths cannot
drift: an arm can point anywhere but never stretch. Hands are stored hand-local (relative to their
own centre) and are drawn attached to the body's wrist.

Why directions: the first model predicted raw positions and its arms grew by about 9% over a clip.
Directions with fixed lengths remove that failure by construction (Phase 2b: arm length 0.997 of
the seed).

## 4. The model

A small transformer that reads recent frames and predicts the next few
(`chunk_diffusion.py`, `ChunkDenoiser`; 1.41 million parameters).

- **Context**: the last **16 frames** (k = 16). Each context frame is 230 numbers: the root
  relative to the last context frame, the 225 bone directions, and the two presence flags.
- **Chunk**: the model predicts the next **4 frames** (horizon = 4) at once, 228 numbers each.
- **Tokens**: 16 context tokens plus 4 chunk tokens, each projected to 128 numbers, plus a learned
  position code per slot.
- **Conditioning**, added to every token: the diffusion step (how noisy the chunk currently is), the
  **gloss** (a learned vector per sign; one extra "no sign" vector), and **progress** (how far
  through the clip the chunk starts, 0 to 1, so the model knows whether it is near the start, the
  middle or the end of the sign).
- **Body**: 4 transformer layers, 4 attention heads, width 128, dropout 0.2.
- **Output**: the 4 chunk tokens, projected back to 228 numbers each.
- **Presence head**: a separate small network that predicts, from the context and progress only
  (it does not see the gloss), the chance that each hand is visible in each chunk frame.

Every input and target number is **normalised**: its training mean is subtracted and it is divided
by its training standard deviation, one pair per number (`fit_normalisers`).

## 5. Diffusion, the theory

### 5.1 The idea

A diffusion model learns to **remove noise**. Training takes a real chunk `x0`, mixes it with random
Gaussian noise `eps` at a random strength, and teaches the network to undo the mixing. Generation
starts from pure noise and runs the network repeatedly, removing a little noise each time, until a
clean chunk is left. Because generation starts from random noise, different seeds give different
chunks: that is where variety comes from.

### 5.2 The noise schedule

There are **50 noise levels** (`Schedule`, cosine schedule of Nichol and Dhariwal). At level `t`,
the noisy chunk is

```
x_t = sqrt(abar_t) * x0  +  sqrt(1 - abar_t) * eps
```

`abar_t` falls from 0.9991 at the cleanest level (t = 0) to about 0 at the noisiest (t = 49). At
`t = 0` the chunk is 99.96% signal; at `t = 49` it is almost all noise.

### 5.3 What the network predicts: x0 or v

The network sees `x_t`, the level `t` and the context, and must output something from which the
clean chunk can be recovered. There are two common choices; this repo supports both
(`ChunkConfig.prediction`).

**x0-prediction** (the original model): the network outputs its guess of the clean chunk `x0`
directly. The loss is the squared error between the guess and the real `x0`.

The trap: when the network cannot tell what will happen next, the guess that minimises squared
error is the **average** of all the futures it has seen. If the future is uncertain (the hand could
go up or sideways), the average is a hand that barely moves. On top of that, the network learned to
mostly **ignore the noise** it was given. We measured this: when the input noise changes, the
original model's output changes by only 0.44 of what it should (the "noise sensitivity" or slope;
1.0 would be correct). A network that ignores its noise gives nearly the same output for every
seed. That is why the original model was slow and why all seeds looked alike.

**v-prediction** (Salimans and Ho, 2022): the network outputs

```
v = sqrt(abar_t) * eps  -  sqrt(1 - abar_t) * x0
```

a fixed mix of the noise and the clean chunk that depends on the level. From `v` and `x_t` the
clean chunk is recovered exactly:

```
x0 = sqrt(abar_t) * x_t  -  sqrt(1 - abar_t) * v
```

The point of `v` is that it keeps the network honest at every noise level. At very noisy levels,
`v` is mostly `-x0`, so the network must predict the chunk; at nearly clean levels, `v` is mostly
the noise, so the network must find the noise. It can no longer win by outputting one cautious
average and ignoring its input. In practice v-prediction gives samples that actually differ from
seed to seed and that follow the real spread of motions. (A side effect: at the cleanest level, the
formula returns almost exactly `x_t`, so a "does the output respond to noise" test at that level
passes for any v-model. `scripts/eval_chunk_model.py` therefore judges v-models on the
spread-versus-error test in section 7 instead.)

### 5.4 Relative targets

Separate from x0 versus v is **what the chunk numbers mean** (`ChunkConfig.relative`).

- **Absolute targets** (original): the chunk's bone directions are where each bone points.
- **Relative targets**: the chunk's bone directions are the **change** from the last context
  frame's directions. Decoding adds the last frame back. The root was already relative to the last
  frame in both modes.

The idea: most of each frame is already known (a bone rarely turns far in one frame), so asking for
the change makes "keep going from where you are" the easy default. It is meant to fix the jump at
the first generated frame and help the model continue motion rather than drift back to an average
pose. The cost: the target numbers now measure small differences, and normalisation (section 4)
scales those up, so the model spends its effort on fine, noisy frame-to-frame differences.

### 5.5 Sampling one chunk

`sample_chunk` / `_sample_loop`:

1. Start from pure Gaussian noise for the 4 x 228 chunk.
2. For each level from 49 down to 0: run the network, convert its output to a guess of `x0`
   (directly, or from `v`), then move part of the way from the current noisy chunk toward that
   guess (the DDPM posterior mean), and add a **fresh dose of noise** of a set size (the posterior
   variance). Fixer C can also nudge each guess with the gradient of a plausibility score here.
3. After level 0, the chunk is the sample.

Step 2's fresh noise matters for section 9: it is how diffusion produces variety, and whatever of it
the network fails to remove at later steps stays in the output.

Optional **classifier-free guidance** (`guidance > 1`) runs the network twice per step, with the
gloss and with the "no sign" token, and pushes the guess away from the no-sign answer. It is off
(1.0) by default. Training enables it by replacing the gloss with "no sign" 10% of the time.

## 6. Training

`scripts/train_chunk_model.py`. One training step:

1. Pick 256 random windows: 16 context frames plus the 4 frames after them, from the training clips.
2. **Augment**: rotate each window about the vertical axis by up to ±15°; scale its root motion by
   0.9 to 1.1; add a smooth random drift to the (normalised) context, up to a set strength
   (`--ctx-noise`, 0.1 in the latest runs, default 0.3). The drift teaches the model to cope with
   its own slightly-off earlier output when it generates, since it never gets a perfect history.
   Random left-right mirroring exists but is off: it would teach a left-handed version of every sign.
3. Pick a random noise level per window, noise the 4-frame target, and ask the network for `x0` or
   `v`. Replace the gloss with "no sign" for 10% of windows.
4. Loss: squared error on the prediction, counting only numbers that are real (missing landmarks and
   absent hands are masked out). Plus a separate cross-entropy loss for the presence head.
5. AdamW optimiser, learning rate 1e-3, weight decay 1e-2.

Every 500 steps the model is scored on the validation clips. Training stops after 6 checks without
improvement (at most 8,000 steps) and keeps the best snapshot: by validation squared error
(`--stop-on mse`, default) or by the energy score of real samples (`--stop-on energy`, section 7).
The presence head keeps its own best snapshot. On the laptop's GPU (MPS) a run takes 3 to 8 minutes.
Training uses one CPU thread by default (`--threads`).

Typical log (v-only run): validation error falls from 0.58 to 0.47 by step 3,500, then flattens,
while training error keeps falling: the model starts memorising the 132 clips. The presence head
is best after only 500 steps and gets worse after that, which is also overfitting.

## 7. How a model is judged

`scripts/eval_chunk_model.py`, functions in `src/kinetic_augment/generation/chunk_eval.py`. No
SMPL-X fitting is needed. Two clip sets: the 37 validation clips, and 40 held-out-signer clips
that start and end at rest.

| Measure | What it asks | Good value |
|---|---|---|
| Noise sensitivity (x0 models) | Does the output move when the input noise moves? | slope ≥ 0.8 |
| Spread / error ratio (v models) | Do seeds spread about as far as the model's error? About 1 if samples follow the real spread; about 0 if every seed gives the same answer | 0.5 to 2 |
| Path ratio | Generated wrist travel over the real clip's, 16-frame free run | 0.8 to 1.2 |
| First-frame jump | Size of the step into the first generated frame, over the real step size | ≤ 1 |
| Mean error | Distance of a sampled chunk from the real next 4 frames | lower |
| Energy score | Error and spread in one number (a proper scoring rule: it rewards samples that are both close and honestly spread) | lower |

## 8. Generating a sign, and the check-fix loop

`ChunkDiffusionGenerator`:

1. Start with the first 16 **real** frames of a clip (the seed). Bone lengths come from them.
2. Sample a 4-frame chunk with the last 16 frames as context, the sign's gloss and the progress.
3. **Keep only the first frame** of the chunk, append it, slide the window by one, and repeat with a
   **fresh random draw** each frame (a receding horizon, like model-predictive control).
4. Hand presence: a hand switches on when its predicted chance passes 0.7 and off below 0.3, and
   only after it has held its state for 3 frames (hysteresis, so hands do not flicker).

In the full loop (`loop.py`) each proposed frame is then fitted with SMPL-X (`fitting.py`), checked
(`checks.py`: joint angles against limits calibrated from real signers, plus speed, acceleration,
bone length, jumps and fit error), and if it fails, fixed (`fixers.py`):

- **A**: clamp the failing joints into their limits and cap speed.
- **A+**: A, plus caps on acceleration and the seed arm lengths restored.
- **B**: draw new proposals from the generator until one passes.
- **C**: re-sample with the plausibility energy (`plausibility.py`) steering the sampler.

The checker can catch impossible or too-fast poses. It cannot tell whether a plausible pose is the
right sign: raising the wrong hand is a perfectly possible pose.

## 9. What is wrong now, and why (2026-12-12)

From the investigation in [`Generation_Chunk_Retrain.md`](Generation_Chunk_Retrain.md) §3:

1. **Fingers all over the place (v-models).** The fingers are the sampler's leftover noise. The
   v-only model's finger bones turn 46° per frame (real: 6.8°) and the wrist moves 5.9 cm per frame
   (real: 1.0). Turn the sampler's per-step noise off and the same model moves like a real signer
   (1.25 cm and 7.3° per frame). Committing whole 4-frame chunks instead of one frame barely
   changes it, so this is not about stitching chunks together. The model has learned **how much
   each number varies** in real data, but not **how the numbers vary together**. Every finger bone
   gets its own random draw each frame, so the hand shakes, where a real hand changes shape as a
   whole and smoothly. With 132 training clips it has seen too little to learn that joint structure.
2. **Both hands raised.** Two of the three training clips of "bed" raise the left hand
   (05630 in 40% of frames, 05634 in 70%). The model learned "bed" as partly two-handed. The
   original model raises the left hand in every frame of the test clip, the v-only model in 77%.
   The presence head does not see the gloss, so it cannot learn which signs are one-handed.
3. **The original model barely moves.** 0.47 cm per frame against 1.0 real, fingers 1.7° against
   6.8°: the cautious average of section 5.3.
4. **The relative-only model moves like a real signer but does not make the sign.** On "bed" its
   wrist speed (0.81 cm per frame) and finger motion (6.5°) match the real clip and it never raises
   the left hand, but it does not bring the right hand to the face. Its mean error is the worst of
   the four because it drifts away from the real path.

**Update, same day:** two sampling options now exist (`noise_scale`, `persistent_noise`; results in
[`Generation_Chunk_Retrain.md`](Generation_Chunk_Retrain.md) §5). Lowering the noise removes the
shake but also the variety. Reusing one noise pattern per seed every frame removes the shake and
keeps (doubles) the variety, but freezes each seed's hand in one distorted shape.

**Update 2:** drifting noise (`noise_drift`, the pattern moves a little each frame) at 0.2 keeps the
variety and unfreezes the fingers. Even with the noise off, generated hands are further from any
real MANO hand than real hands are (22 against 14 mm), so the hand shapes themselves are part of
problem 1. With the checker and fixers on, the v-only model breaks limits less often than real
clips, fixer B clears every flag, and fixer C diverges. Details:
[`Generation_Chunk_Retrain.md`](Generation_Chunk_Retrain.md) §6.

## 10. Ideas worth trying

Each line is a direction, not a decision.

- **Slowly varying noise**: tried (`noise_drift`); 0.1 to 0.2 is the useful range
  ([`Generation_Chunk_Retrain.md`](Generation_Chunk_Retrain.md) §6.1).
- **Variety in SMPL-X joint space on top of the sampler**: built
  (`generation/smplx_noise.py`): fit the generated clip, run the week-4 arm and finger joint noise,
  read the change back. It adds smooth, seed-dependent variety without shake, but cannot fix a
  badly formed hand; replace mode with `hand_sigma=2` gives possible MANO hands that move like real ones ([`Generation_Chunk_Retrain.md`](Generation_Chunk_Retrain.md) §6.4).
- **Store hands as hand shapes, not 20 free bones**: a few PCA or MANO pose components per hand, so
  the fingers can only move together in ways real hands do. Directly targets problem 1.
- **More data per sign**: more WLASL clips and signers, or the other sign datasets; 3 clips per sign
  is very little for a 1.4-million-parameter model.
- **Generate the whole sign at once** instead of frame by frame: a sequence model over the full
  clip sees the whole shape of the sign and cannot drift.
- **Give the presence head the gloss**, or label one- and two-handed signs, for problem 2.
- **Score with the sign classifier**: the best test of "is this the right sign" is whether a
  trained classifier recognises it; the checker only tests "is this a possible pose".
