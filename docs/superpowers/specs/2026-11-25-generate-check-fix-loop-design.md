# Generate–check–fix loop for pose diffusion: design

Status: draft for approval (2026-11-25).

## Intent

A generator writes a sign clip one pose frame at a time. Before a frame is accepted, KineticAugment
checks it against an SMPL-X body (could a real body make this pose, this fast, after the previous
frame?). If the frame fails, a fixer repairs it. The accepted frame becomes context for the next
step.

The professor wants this for two things:

1. **More training data** for the sign classifier (landmark time series, see
   README § Classifier input).
2. **A generation result that carries over to other movements** (HAR). SMPL-X models a general
   body, so the checks are not specific to sign language. Only the speed limits are tuned for
   signing.

It is meant for small amounts of data. Per-frame fitting is slow, and that is accepted.

## Decisions made in conversation

- **Pose diffusion, not video.** The generator outputs landmarks. The checks run on its output
  directly, and the fixed frame goes straight back as context. Video can be rendered later from
  SMPL-X if needed.
- **Train our own small next-frame model** (Phase 2) on our own landmark clips. Published motion
  diffusion models (MDM, MotionDiffuse) output body only, with no fingers or face, so they can't
  produce signs.
- **Stand-in generator first** (Phase 1): real next frames with known, controlled damage. The checks
  and fixes are measured against known ground truth before any model is trained.
- **Fix approach A first, behind a swappable interface.** A = project and clamp. B (reject and
  resample) and C (guided sampling) are added once the model exists. Comparing A, B and C is the
  main experiment.

## Approaches considered for the fix

| | How it fixes a failed frame | Trade-off |
|---|---|---|
| **A. Project and clamp** (chosen first) | Fit to SMPL-X, clamp out-of-range angles, cap speed against the previous frame, read the landmarks back | Fast, same result every time, mostly existing code. Heavy clamping can make motion stiff or jerky |
| **B. Reject and resample** | Draw a new sample from the model, up to *N* tries, then fall back to A | Frames stay the model's own work. Costs compute, and needs a real model (a stand-in can't produce genuinely different samples) |
| **C. Guided sampling** | Plausibility penalty gradient inside the denoising steps (prior art: PhysDiff) | Best motion expected. Needs differentiable checks (SMPL-X in torch); most work |

## What exists today, and the gaps it creates

- `body_model/converter.py`: `fit_body` / `reconstruct_body` reproduce the observed arm bone
  directions on a fixed-length skeleton (one shape per clip from `shape.fit_shape`). **They
  enforce no joint limits.** Projection alone fixes bone lengths but accepts an elbow bent
  backwards.
- `body_model/hand_converter.py`: `fit_hands` / `reconstruct_hand` do the same for MANO hands
  (optimisation in torch, slower).
- `constraints/joint_limits.py` (`JointLimitConstraint`) and `body_model/joint_mapping.py`
  (`SMPLX_JOINT_LIMITS`, `FINGER_JOINT_LIMITS`, `THUMB_JOINT_LIMITS`): the limits are hand-written
  and unvalidated. **`check` compares the three axis-angle components against per-axis ranges as
  if they were Euler angles.** That is only roughly right for small rotations. Today these are
  wired only into the registry API's `mode='smplx'`.
- `constraints/velocity_limits.py` (`VelocityConstraint`, `SIGN_LANGUAGE_VELOCITY_LIMITS`): same
  axis-angle treatment, per-joint rad/s.
- Data: about 25 clips already have cached `*_world.npz` + `*_hands.npz` (`data/round_trip_eval/`,
  `data/test_output/`). The full footage is local in `data/metsis_new_unseen_sign_videos/`
  (334 WLASL clips, 39 glosses, about 33 signers, gitignored). `data/wlasl/clip_glosses.csv` gives
  each clip's gloss, signer and WLASL split. `scripts/extract_world_landmarks.py` and
  `scripts/extract_hand_landmarks.py` produce the caches.

Because of the two flagged gaps, **calibration comes before checking** (Phase 0 below). The limits
must first be shown to pass real MediaPipe frames, or every frame will be flagged.

**What the body fit covers.** `fit_body` solves the root (the torso as one rigid piece, from the
shoulders and nose) plus the shoulders and elbows (`swing_ik.SMPLX_ARM_BONES`,
`converter.ARM_CORRESPONDENCE`). Spine, neck, head and legs are not fitted. The wrist's rotation
comes from the hand fit's palm (`assembly.py`). So the checks cover the torso orientation,
shoulders, elbows, wrists and fingers. All other pose landmarks are passed through unchanged
(unchecked and unfixed). That suits upper-body signing. **For other movements (HAR) the legs and
spine must be added to the fit; that is Phase 2+ work, not built here.**

## Design

### Frame representation

One frame = body world landmarks (33×3, metres) + two hands' world landmarks (2×21×3) + validity
masks. Face is out of scope for v1 (my call: the face fit is the heaviest part and is not needed
to show the loop works). The classifier's image-normalised coordinates are not produced in v1.
Generated clips are in world space, and projecting them to image space is a later step.

### Phase 0: calibrate the checks on real data

First extract body and hand landmark caches for all 334 clips in
`data/metsis_new_unseen_sign_videos/`, with the existing extraction scripts, into a new gitignored
folder `data/generation_cache/`. Split the clips by signer: about 80% to set the limits, and
about 20% of signers held out to measure the false-positive rate. Then fit every clip (body + hands) and collect, per joint:

- the fitted rotations as a proper decomposition (intrinsic Euler in each joint's local frame, or
  swing/twist; builder's choice, documented);
- frame-to-frame angular speed and acceleration;
- the round-trip residual (bone-length error) per frame.

From these, set each check's threshold so that real frames pass, for example the 99.5th
percentile plus a margin. Report which hand-written limits real signing exceeds. Output a versioned
limits file (YAML in `configs/`). Its false-positive rate on held-out real clips is the first
number the professor sees.

### Settled details (my calls)

- **Body shape:** fitted once per generated clip with `shape.fit_shape` on the *k* seed frames only.
  The generated clip then keeps that shape, as a real body keeps its bone lengths. In the stand-in,
  the seed frames come from the source clip, which is the information a real generator would have.
- **Hands:** finger angles are checked in the hand's own frame (`fit_hands`, fitted per frame;
  its API has no warm start, and calibration batches whole clips). The wrist position belongs to the body (forearm end), and the wrist
  rotation comes from the palm, as in `assembly.py`. Hand speed checks use finger rotations only,
  so hand placement is judged through the body's elbow and shoulder.
- **Missing data:** a part that is undetected or low-visibility (hand not present, visibility below
  the cached threshold) is skipped. It is not checked, not used in calibration, and its speed
  history restarts at the next frame where it is seen. If either shoulder is missing (where
  `fit_body` raises), the frame passes through and is logged as unchecked.
- **Units:** speeds in rad/s and accelerations in rad/s², using each clip's own fps (from the
  `*_hands.npz` `fps` / `timestamp_ms`). The limits file stores per-second values.
- **Phase 1 targets (proposed, adjustable):** false-positive rate ≤ 1% of real held-out frames;
  recall ≥ 90% at clearly broken magnitudes; fixer A reduces the error to the clean frame
  (MPJPE) for every damage type; around ≤ 1 s per frame on a laptop CPU (report it, don't
  optimise for it).

### The checks (`Check` interface)

Each check takes the current frame's fit plus the previous accepted frames and returns violations,
each with a joint, a kind and a magnitude:

1. **Bone-length / fit residual**: per-landmark error the SMPL-X fit can't reproduce.
2. **Joint angles**: fitted rotations against the calibrated limits (body and fingers).
3. **Speed and acceleration**: against the previous accepted frames, using the calibrated limits.
   Sign-tuned and default limit sets are kept separate so other movements can swap them.

### The fixers (`Fixer` interface)

`fix(frame, fit, violations, history) -> frame`. Only **A** is built now:

1. Fit (already done by the checks).
2. Clamp each violating joint into its calibrated range in the same decomposition used to check it.
3. Cap angular speed against the last accepted frame (slerp toward the previous rotation until it is
   within the limit).
4. Read the landmarks back from SMPL-X (`reconstruct_body`, `reconstruct_hand`).
5. Re-run the checks once and record whether the fixed frame passes.

B and C get stub classes that raise `NotImplementedError`, so the interface is shaped for them.

### The stand-in generator (`Generator` interface)

`propose(history) -> frame`. The stand-in ignores the history and returns the real frame *t* of a
real clip. With probability *p* it first applies one damage of a known type and magnitude, and
records both:

- bone stretch (scale one bone by 1 ± δ),
- angle violation (rotate one joint past its calibrated limit by δ in SMPL-X space, then re-pose),
- jump (offset one arm joint by δ cm; whole-body jumps are left out because MediaPipe world landmarks are hip-centred),
- finger over-extension (hand version of the angle violation).

Limitation: because the stand-in ignores the history, it can't show errors building up over
time. That needs the Phase 2 model.

**Two history modes (my call).** A speed cap on frame *t* leaves the accepted history behind the
source clip, so the clean frame *t+1* could look like a jump and get capped again.

- **Teacher-forced** (default, used for the detection and repair metrics): after logging, the
  history receives the *clean* source frame. Each frame is judged on its own, with no cascades.
- **Free-running**: the history keeps the fixed frame, as it will with a real generator. Report the
  number of follow-on violations on undamaged frames as its own metric (a measure of how much fixer
  A's speed cap lags). Don't mix them into the false-positive rate.

### The loop

```
history = first k real frames
for t in k..T:
    frame = generator.propose(history)
    fit, violations = run_checks(frame, history)
    if violations: frame = fixer.fix(frame, fit, violations, history)
    history.append(frame); log(t, violations, damage_truth, fixed?)
```

The output is a generated clip in the same `.npz` layout as the cached clips, plus a per-frame
JSON log.

### Phase 1 metrics (stand-in)

- Detection: precision and recall per damage type and magnitude. False-positive rate on undamaged
  frames.
- Repair: mean per-joint position error (MPJPE) to the clean frame, before and after the fix. How
  often the fixed frame passes the checks again.
- Side effects: jitter and acceleration of the output clip compared with the source clip, to
  measure the stiffness A may add.

### Phase 2 (outlined, designed later)

A small next-frame pose diffusion model (MLP or small transformer over the last *k* frames,
conditioned on gloss), trained on extracted WLASL clips. It plugs in behind `Generator`. Then
add fixers B and C and run the A/B/C comparison: violation rate, fix rate, motion quality, and the
accuracy of a classifier trained with the generated clips. Rerunning on a HAR dataset with the
default speed limits is the "other movements" test.

## Goals, non-goals, anti-goals

- **Goals:** calibrated checks that pass real frames; fixer A; stand-in loop with the metrics
  above; interfaces ready for a real generator and fixers B/C.
- **Non-goals (now):** training the diffusion model, face, image-space output, speed at scale,
  collision checks (`constraints/collision/` stays off).
- **Anti-goals:** checks that flag ordinary real signing (an uncalibrated limit table would do
  this); building on `legacy/`; fixes that pass the checks but destroy the sign (watch the repair
  error, not just the pass rate).

## Placement (my calls)

- Code: new package `src/kinetic_augment/generation/` (`checks.py`, `fixers.py`, `standin.py`,
  `loop.py`, `calibration.py`), with its `index.md`.
- Scripts: `scripts/calibrate_checks.py`, `scripts/run_standin_loop.py`.
- Config: `configs/generation_limits.yaml` (written by calibration).
- Data: `data/generation_cache/` (gitignored, with an `index.md`) for the extracted landmark caches.
- Tests: `tests/test_generation_*.py`. Unit tests use synthetic frames; tests needing model files
  skip without them, as existing tests do.
- Reuse `converter`, `hand_converter`, `shape`, `kinematics`. Don't change `constraints/`
  behaviour for the registry API; wrap or reimplement the decomposition in `generation/`.

## Left to the builder

- The angle decomposition (Euler order per joint versus swing/twist), as long as checks and clamps
  use the same one.
- The percentile and margin used in calibration, reported with the false-positive rate.
- Damage magnitudes in the stand-in (cover from just past the threshold to clearly broken).
- Which signers are held out (seeded random, about 20% of signers, recorded in the limits file).
