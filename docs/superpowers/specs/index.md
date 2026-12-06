# Specs index

- `2026-11-07-week4-augmentations-design.md` — Week 4 design: nine new per-clip augmentations tagged face/body/fingers/temporal/scene, YAML profiles with ranges about 25% beyond the proven literature ranges.
- `2026-11-10-augmentation-lab-design.md` — Augmentation Lab design: a workbench to view and tune augmentations live (full mode, local server with models) or from a preloaded zip (share mode).
- `2026-11-25-generate-check-fix-loop-design.md` — Generate–check–fix loop: a pose generator proposes each frame, SMPL-X checks (fit residual, calibrated joint and speed limits) flag it, a swappable fixer repairs it; stand-in generator first, own small diffusion model later.
- `2026-11-29-next-frame-diffusion-model-design.md` — Phase 2 step 1: small gloss-conditioned next-frame pose diffusion model (MLP denoiser over the last 8 frames), trained on WLASL train clips of non-held-out signers, behind the `Generator` protocol.
- `2026-11-30-improved-generator-checker-corrector-design.md` — Phase 2b design: skeleton-constrained chunk diffusion generator, windowed checker with bone/jump/flicker checks and a 1% frame budget, fixers A+, B (resample) and C (guided sampling), and the A/A+/B/C comparison.
- `2026-12-06-chunk-model-retrain-design.md` — Chunk model retrain: v-prediction and motion relative to the last frame so the model samples instead of averaging, early stopping on sampling quality, pass criteria for motion pace and noise response.
- `index.md` — This index.
