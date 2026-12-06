# Chunk diffusion model retrain: real sampling and relative motion

Date: 2026-12-06. Status: approved. Builds on
`docs/superpowers/specs/2026-11-30-improved-generator-checker-corrector-design.md` §1 and the results in
`docs/Generation_Loop_Phase2b.md`.

## Intent

The chunk model (`src/kinetic_augment/generation/chunk_diffusion.py`) signs too slowly, and
different seeds give nearly the same clip. A diagnosis (2026-12-06) found the cause: the denoiser
barely uses its noisy input (output slope d x0 / d x_t about 0.09 at the cleanest step; ideal about
1), so sampling collapses to one deterministic "average future". Averaging cancels motion
(free-run wrist travel 0.67x real even on training clips), and the first generated frame jumps
3.5-6 cm toward a mean pose (real steps are 1.4-2 cm).

The user wants the model to match real signing first. Variation will come later from noise added at
every step, which only works once the model responds to noise. Staying close to the training data
is acceptable.

## Goals

1. The model samples: it responds to its noisy input, so different seeds differ.
2. Motion pace and amount match real signing; no first-frame jump.
3. Drop-in replacement: same `ChunkDiffusionGenerator` interface, so the loop, fixers and demo work
   unchanged.

Non-goals: the "ends at rest" behaviour driven by the progress input; a handedness or variant flag
(the two-handed "bed"); per-step noise for variation; more training data.

Anti-goals: a model that varies across seeds by jittering (higher flag rate or jerk than real); a
change that breaks the old model's weights or results.

## Approaches

- **A. v-prediction + relative targets (chosen).** The network predicts v = sqrt(abar)·eps −
  sqrt(1−abar)·x0; x0 is recovered for the sampler. v cannot be met by ignoring x_t at any noise
  level and stays well-conditioned at both ends.
- B. eps-prediction + relative targets. Standard, but x0 from eps is noisy at high noise levels,
  where the chunk's first frame is decided.
- C. Keep x0-prediction, re-weight the loss by noise level (min-SNR). Smallest change; least likely
  to fix a network that already ignores x_t.

## Design

1. **Prediction target.** A config field `prediction` (`"x0"` default for old bundles, `"v"` for
   new). Training loss is masked MSE on v. The sampler converts the network output to x0 before the
   existing posterior step, so guidance and the energy-guided fixer still act on x0.
2. **Relative motion.** A config field `relative` (default False for old bundles). When True, the
   target's direction part is the change from the last context frame's directions
   (`dirs_t − dirs_last`); decoding adds `dirs_last` back before renormalising. The root is already
   relative to the last context frame. Normalisers are fitted on the relative targets.
3. **Early stopping on sampling.** Periodic validation samples chunks for held-out-in-time windows
   of the validation clips and stops on a sampling score, not the all-step loss. The score combines
   the error of the sample mean and the seed spread (spread should approach that error), plus the
   first-frame jump against the real step.
4. **Bundles.** `ChunkBundle.save/load` store the two new config fields; old files load with the
   defaults and behave exactly as before. New weights go to
   `data/generation_cache/model/chunk_model_v2.pt`; `chunk_model.pt` stays.
5. **Evaluation script** (cheap, no SMPL-X fitting) reports per model:
   - noise sensitivity: slope d x0 / d x_t along data directions at steps 0, 20, 40;
   - free-run wrist path ratio generated/real;
   - first-frame jump vs real step;
   - seed spread vs sample-mean error;
   on validation clips of training signers and on held-out signers whose clips start and end at
   rest (signer 4 and others found by the rest test), not the trimmed clips of signers 10 and 11.

## Pass criteria

- Noise sensitivity ≥ 0.8 at step 0 along data directions (old model: 0.42; random directions 0.09).
- Free-run wrist path 0.8-1.2x real on both evaluation sets (old: 0.67x on training clips).
- Median first-frame jump ≤ the real per-frame step.
- Checker flag rate on generated frames no worse than the old model's (0.4%), measured later with
  the loop; this needs SMPL-X fits and is run only with the user's go-ahead.

## Constraints

- Training runs on MPS, about 5-20 min per run; ask the user before CPU/GPU-heavy runs (the laptop
  overheats).
- Python 3.9+, Black 100 cols on touched files only, no new dependencies, no `legacy/` imports;
  tests for new code; index.md rows for new files.

## Left to the builder

Exact form of the sampling score and its validation windows; v-target normalisation details;
training hyperparameters (keep the current defaults unless a run shows a reason).
