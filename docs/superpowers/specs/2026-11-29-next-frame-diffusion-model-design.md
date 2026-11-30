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
| Missing hands | Masked out of the loss; a separate head predicts hand presence (binary cross-entropy, threshold 0.5) | 60% of hand-frames are undetected; the model must decide when a hand appears |
| Context | Last k = 8 frames: body relative to the last frame's body, hands, hand-present flags; small Gaussian noise added to the context in training | Noise in the context trains the model to recover from its own drift during rollout |
| Conditioning | Gloss embedding (39 + 1 null), dropped to null 10% of the time (classifier-free guidance possible) | Lets one model generate any gloss, and allows unconditional sampling |
| Model | MLP denoiser: input projection, 4 residual blocks of width 512 with timestep, gloss and context embeddings (FiLM), 6.2M parameters | 9.5k training windows are too few for a transformer to beat an MLP; it trains in minutes |
| Diffusion | DDPM, cosine schedule, 50 steps, predicts the clean target (x0) | x0 prediction makes guidance in fixer C straightforward; 50 steps cost milliseconds per frame |
| fps | Native (24, 25 or 30); not resampled | The spread is small; the loop already uses each clip's own fps |
| Training | AdamW, lr 1e-3 with cosine decay, batch 256, up to 30k steps, best checkpoint by validation loss, seed 0, Apple GPU (MPS) | Fits the Mac; minutes of wall time |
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

## Known risks

- With 1 to 13 clips per gloss the model may copy its training clips. Later evaluation must
  compare generated clips with their nearest training clip, not only check plausibility.
- Free-running rollouts drift; the rollout report measures it.
