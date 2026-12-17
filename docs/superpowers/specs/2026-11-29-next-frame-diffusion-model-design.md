# Next-frame pose diffusion model (Phase 2, step 1): design

Status: chosen defaults (2026-11-29). The user said "Train it now" and opted out of the remaining
design questions for the model, so every choice below is a default I picked, not something they
agreed to. Parent design: `2026-11-25-generate-check-fix-loop-design.md`. Fixers B and C and the
A/B/C comparison come after this step and get their own design.

## Intent

Train a small model that proposes the next pose frame from the last k frames and a gloss, and plug
it in behind the `Generator` protocol (`generation/standin.py`), so the generate-check-fix loop can
run on real model output instead of the stand-in.

## Choices

| Topic | Choice | Why |
|---|---|---|
| Training clips | WLASL `train` split in `data/wlasl/clip_glosses.csv`, minus every clip of the 7 held-out signers in `configs/generation_limits.yaml` `meta.held_out_signers`: 132 clips, 9,493 frames, all 39 glosses | No WLASL val/test clip leaks in, and the later A/B/C runs stay on unseen signers |
| Validation (early stopping) | WLASL `val` clips of signers not held out | Model selection never touches the A/B/C test signers |
| Test (later A/B/C) | All clips of the 7 held-out signers (143 clips) | Same signers as the Phase 1 held-out set |
| Frame | Body 33×3 + hands 2×21×3 world landmarks (metres), as in `Frame` | The checker reads exactly this; no conversion loss |
| Target | Body: change from the previous frame. Hands: absolute (hand-local, as MediaPipe gives them). Each dimension standardised with training mean and std | Body deltas keep motion smooth; hand coordinates are already centred on the hand |
| Missing hands | Masked out of the loss; a separate small network (context only, no gloss) predicts hand presence (binary cross-entropy, threshold 0.5), snapshotted at its own best validation loss | 60% of hand-frames are undetected; the model must decide when a hand appears. A head sharing the denoiser's input overfit within 250 steps and lost to copying the last frame's flag |
| Context | Last k = 8 frames: body relative to the last frame's body, hands, hand-present flags; small Gaussian noise added to the context in training | Noise in the context trains the model to recover from its own drift during rollout |
| Conditioning | Gloss embedding (39 + 1 null), dropped to null 10% of the time (classifier-free guidance possible) | Lets one model generate any gloss, and allows unconditional sampling |
| Model | MLP denoiser: input projection, 4 residual blocks of width 256 with timestep, gloss and context embeddings (FiLM), dropout 0.2; 2.0M parameters with the presence network | 8.4k training windows are too few for a transformer to beat an MLP. Width 512 (6.2M) without regularisation overfit by step 500-2,500 |
| Diffusion | DDPM, cosine schedule, 50 steps, predicts the clean target (x0) | x0 prediction makes guidance in fixer C straightforward; 50 steps cost milliseconds per frame |
| fps | Native (24, 25 or 30); not resampled | The spread is small; the loop already uses each clip's own fps |
| Training | AdamW, lr 1e-3 with cosine decay, weight decay 1e-2, batch 256, 8k steps, context noise 0.1 (normalised units), augmentation: rotation about the vertical axis within ±15° and scale 0.9-1.1, applied to body and hands alike; denoiser kept at its best validation MSE; seed 0; Apple GPU (MPS) | Picked from a 3-config sweep (below); about 1 min of wall time |
| Outputs | Checkpoint and training log in `data/generation_cache/model/` (gitignored, with the data) | Same place as the caches it was trained from |

## Code

- `src/kinetic_augment/generation/diffusion.py`: dataset windows, normaliser, `NextFrameDenoiser`,
  the diffusion schedule and sampler, `DiffusionGenerator` (implements `Generator`; `damage` is
  always `None`).
- `scripts/train_next_frame.py`: builds the split, trains, writes the checkpoint and a JSON log
  (loss curves, wall time).
- `scripts/rollout_next_frame.py`: seeds the model with the first k real frames of held-out clips,
  generates the rest free-running, fits with `FrameFitter.fit_clip` (the batched fits the limits
  were calibrated on) and runs `check_frame`; reports the violation rate next to the real clip's
  own rate and `motion_jitter` of both.
- Tests in `tests/test_generation_diffusion.py`, on synthetic data, no model files.

## Training result (2026-11-29)

Sweep, 8k steps each, best validation pose MSE (normalised units): width 512 + dropout 0.1 0.183;
width 256 + dropout 0.1 + weight decay 1e-2 0.183; width 256 + dropout 0.2 + weight decay 1e-2 +
context noise 0.1 0.178 (chosen). The first unregularised run (width 512, 30k steps) reached 0.195
at step 2,500 and then overfit (training MSE 0.004, validation 0.64 at the end).

Final run (`scripts/train_next_frame.py` defaults): 8,437 training windows (132 clips), 2,452
validation windows (37 clips), 59 s on MPS. Validation MSE 0.228 at step 500, 0.182 at step 3,500
(kept), 0.185 at 8k; training MSE 0.088 at the end. Presence: validation accuracy 0.946 against
0.952 for copying the last frame's flag; on frames where presence changes the network is right
47% of the time (copying: 0%).

Free-running rollouts (`scripts/rollout_next_frame.py`, the 12 held-out-signer clips of Phase 1,
seed 0, k = 8, no fixer, batched fits as in calibration): 49% of generated frames flagged (195 /
399) against 15.6% of the same clips' real frames (62 / 398). Generated violations are mostly fit
residuals (395, real 14) and angles (169, real 38); speed and acceleration are at the real level
(23/21 against 22/22). Cause of the residuals: the upper arm grows over a rollout, 1.13x its seed
length by the end of the clip on average (real 0.99x; up to 1.6x), because the body is predicted
as per-frame changes and length errors add up. Bone-length variation 0.109 vs 0.041 real; jitter
4.08 vs 3.02 m/s²; hands present 48% vs 64%. Sampling costs 7 ms per frame on CPU; checking costs
about 0.3 s per frame (batched fits).

So the model produces the build-up of errors over time that the stand-in could not, which is what
fixers A, B and C are for. Arm growth is also a candidate for the next model change (predict
bone directions with fixed lengths, or anchor to the seed skeleton).

## Known risks

- With 1 to 13 clips per gloss the model may copy its training clips. Later evaluation must
  compare generated clips with their nearest training clip, not only check plausibility.
- Free-running rollouts drift; the rollout report measures it.
