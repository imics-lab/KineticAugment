# Phase 2b: improved generator, checker and corrector — design

Status: chosen defaults (2026-11-30). The user asked for "an improved diffusion model, the per frame
validation checker (detector) and corrector" and said to start without further questions, so every
choice below is a ruling I made, not something they agreed to. Parents:
`2026-11-25-generate-check-fix-loop-design.md` (loop, checks, fixer A) and
`2026-11-29-next-frame-diffusion-model-design.md` (first model and its results).

## Why: what went wrong with the first version

| Problem (measured) | Cause | Fix in this phase |
|---|---|---|
| 49% of generated frames flagged, 395 fit-residual violations (real: 14) | Body predicted as free per-frame landmark deltas; bone-length errors add up (upper arm 1.13x by clip end, up to 1.6x) | Generate bone **directions** on a skeleton whose lengths are fixed from the seed frames |
| Drift over a rollout | Trained on one step from real context, used for ~40 steps on its own output | Smooth random-walk corruption of the context in training; receding-horizon chunks |
| No sense of where it is in the sign | 8-frame (0.27 s) context, one frame at a time | 16-frame context, predicts a 4-frame chunk, conditioned on clip progress t/T |
| Hands flicker in and out | Presence network no better than copying the last flag | Hysteresis plus a minimum run length on presence |
| Checker flags 15.6% of real frames | Per-joint 0.5% tails add up over ~40 joints; loop fits differ from calibration fits | Frame-level budget calibrated to 1%; loop and calibration use the same windowed fits |
| Bone stretch and joint jumps poorly detected (recall 3/9, 2/6) | Swing IK reproduces any bone direction; residual limit is loose | New positional checks: bone length against the seed, per-landmark speed in m/s |
| Fixer A doubles jerk (7.18 vs 3.13 m/s²) | Clamp and speed cap make steps; nothing limits acceleration | Fixer A+ adds an acceleration cap and bone-length projection |
| No fixer B or C | Stubs | B (resample) and C (guided sampling) built |

## 1. Generator: skeleton-constrained chunk diffusion model

- **Representation.** A fixed MediaPipe kinematic tree over the 33 body landmarks (root: left hip
  23; 32 bones, e.g. 23→24, 23→11, 11→12, 11→13→15→{17,19,21}, 12→14→16→{18,20,22}, 11→0→face
  points, hips→knees→ankles→feet) and the 21-point hand tree (wrist 0 → 20 finger bones). A frame
  is the root position plus one unit direction per bone. Bone lengths come from the seed frames
  (median over the k seed frames, per clip; a hand absent from the whole seed takes the training
  median hand). Decoding is forward kinematics, so lengths cannot drift by construction. The
  model predicts directions as free 3-vectors that are normalised after sampling.
- **Model.** DDPM, cosine schedule, 50 steps, predicts x0 (as before). Denoiser: small temporal
  transformer, d = 128, 4 layers, 4 heads, dropout 0.2. Tokens: 16 context frames plus a 4-frame
  noisy chunk, one token per frame; conditioning (diffusion step, gloss embedding with 10% null
  dropout, progress t/T) added to every token. Presence network: same context, predicts per-hand
  presence for the chunk.
- **Training.** Same split as Phase 2 (WLASL train minus held-out signers; val for early stopping;
  held-out signers untouched). Augmentation: rotation about the vertical axis ±15°, scale 0.9–1.1
  (applied to bone lengths, not directions), and left/right mirror with probability 0.5 (swap
  sides, flip x; a mirrored sign is a left-handed signer). Context corruption: smooth random-walk
  noise on the context directions with a per-window magnitude drawn from [0, σmax], σmax chosen
  from a small sweep on validation rollouts (not on validation MSE alone). AdamW, lr 1e-3 cosine,
  weight decay 1e-2, batch 256, early stopping on validation MSE.
- **Use.** Receding horizon: each `propose` samples a 4-frame chunk and returns its first frame, so
  the loop still checks and fixes one frame at a time. Presence uses hysteresis (turn on above
  0.7, off below 0.3) and a minimum run of 3 frames.
- **Code.** `generation/skeleton_tree.py` (trees, lengths, directions <-> landmarks, torch and
  numpy), `generation/chunk_diffusion.py` (model, sampler with an optional guidance hook,
  `ChunkDiffusionGenerator`), `scripts/train_chunk_model.py`. The first model stays untouched for
  comparison.

## 2. Checker (detector)

- **Same fits in loop and calibration.** The loop fits each new frame with `fit_clip` over a
  window of the last 7 accepted frames plus the new one and keeps the last fit
  (`FrameFitter.fit_window`). Calibration uses the same windowed fits. Measure and report the time
  per frame.
- **New checks** (each calibrated on real clips):
  - `bone`: length of the four arm bones (11–13, 13–15, 12–14, 14–16) relative to the seed
    skeleton's length, two-sided.
  - `jump`: per-landmark speed in m/s for 11–16 (body) and the hand centre, one-sided.
  - `flicker`: a hand that changes presence again within m frames of its last change, m set from
    real clips.
- **Frame-level budget.** One percentile q is shared by all one-sided limits and one band for all
  angle limits; q is chosen by bisection so that the share of calibration frames with any
  violation is 1%. Report the held-out false-positive rate as before. Write `configs/generation_limits_v2.yaml`
  (version 2); v1 stays for comparison.
- **Code.** Extend `checks.py` (new kinds; `check_frame` takes an optional seed-length context)
  and `calibration.py` (`calibrate_budget`), `scripts/calibrate_checks.py --budget 0.01 --window 8`.

## 3. Corrector (fixers)

- **A+ (`SmoothProjectClampFixer`).** Fixer A, then: cap angular acceleration (slerp toward the
  constant-velocity prediction from the last two accepted frames until within limit), and project
  arm bone lengths back to the seed lengths. Same interface as A.
- **B (`ResampleFixer`).** Calls `generator.propose(history, t)` up to N = 4 more times, keeps the
  first proposal that passes; if none passes, keeps the one with the smallest total normalised
  excess (sum of value/limit − 1) and passes it to A+.
- **C (`GuidedFixer`).** Re-samples the chunk with guidance: at each denoising step the predicted
  x0 is decoded to landmarks and a differentiable plausibility energy is added as a gradient step
  (reconstruction guidance). Energy, all in landmark space and calibrated on real clips: landmark
  speed and acceleration above cap, elbow and finger bend angles (angle between consecutive bone
  directions) outside range, hand-presence-weighted. Bone lengths need no term (fixed by the
  representation). Falls back to A+ if the guided frame still fails. Lives in
  `generation/plausibility.py` (torch energy) and `fixers.py`.
- B and C need the generator, so they take it in their constructor; the loop passes the step `t`.

## 4. Experiment: A / A+ / B / C

Held-out signers, free-running, the 12 Phase 1 clips plus 12 more (24 clips), seed per clip, k =
16 seed frames for the new model (8 for the old). Configurations: old model + none, new model +
none, new model + A, A+, B, C. Metrics per configuration: raw flag rate (before fixing), share of
frames still failing after the fix, fixes per clip, jitter (m/s²), bone-length variation, arm
growth, hand-present rate and flicker count, seconds per frame, and distance from each generated
clip to its nearest training clip of the same gloss (DTW on arm landmarks) to watch for copying.
Real clips through the same checks give the reference. Results go in
`docs/Generation_Loop_Phase2b.md`. The downstream classifier test is out of scope here.

## Targets (proposed, report regardless)

- Checker: held-out real false-positive rate ≤ 2% (budget 1% on calibration clips).
- New model, no fixer: flag rate within 2x the real rate; arm growth 1.00 ± 0.02.
- Fixers: after-fix failure rate below A's; A+ jerk below A's; C ≥ B ≥ A on motion quality.

## Non-goals and risks

- Not a large model or more raw data (only 334 local clips); the face stays out.
- Fixed seed lengths assume the seed frames are good; a bad seed propagates. Report seed quality.
- Mirroring is only valid because signers can be left-handed; it is off for HAR datasets.
- With 1–13 clips per gloss the model may copy training clips; the DTW nearest-neighbour metric
  watches for it.
