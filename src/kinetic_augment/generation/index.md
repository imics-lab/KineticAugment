# src/kinetic_augment/generation/

| Item | Description |
|---|---|
| `__init__.py` | Public exports of the generation package |
| `angles.py` | Joint sets, bone axes and swing/twist angle decomposition (`swing_twist`, `compose`, `relative_angle`) |
| `calibration.py` | Limit calibration from fitted real clips: per-joint `calibrate` (v1) and frame-level-budget `calibrate_budget` (v2), held-out `false_positive_rate` and `handwritten_exceedances` |
| `checks.py` | `Limits`, YAML save/load, `SeedContext` and `check_frame` (residual, angle, speed, accel; v2 adds bone length, landmark jump and hand-presence flicker; hands checked on bend only) |
| `chunk_diffusion.py` | Phase 2b generator: skeleton-constrained chunk diffusion (temporal transformer over 16 context frames, 4-frame chunks, gloss and progress conditioning; x0 or v prediction, optional targets relative to the last frame), `ChunkBundle`, `sample_chunk` with a guidance hook, `ChunkDiffusionGenerator` with presence hysteresis, `to_right_handed` for left-handed signers |
| `chunk_eval.py` | Sampling metrics for the chunk model: energy score, noise response (x0 and network-only slopes), sample spread vs error, free run, wrist path, first-frame jump, real step, rest-to-rest test |
| `diffusion.py` | Next-frame pose diffusion model: training windows, `Normaliser`, `NextFrameDenoiser` (MLP plus hand-presence network), `augment_raw`, cosine `Schedule`, `sample`, `ModelBundle` and `DiffusionGenerator` (a `Generator`) |
| `fitting.py` | `FrameFitter`: per-frame and windowed (`fit_window`) SMPL-X fit of body and hands (`FrameFit`, `BODY_FITTED_MP`) and reconstruction from edited rotations |
| `fixers.py` | Fixer A (`ProjectClampFixer`), A+ (`SmoothProjectClampFixer`: adds accel cap and seed arm lengths), B (`ResampleFixer`: redraw up to N times) and C (`GuidedFixer`: guided chunk resampling) |
| `frames.py` | `Frame` type, `HandClip` <-> frames conversion and the signer-disjoint split |
| `standin.py` | Stand-in generator: replays a real clip and injects known damage (`StandInGenerator`, `apply_damage`, `Damage`, `Proposal`) |
| `loop.py` | `run_loop` (teacher and free mode) and `LoopResult`: propose, fit, check, fix, refit, log |
| `plausibility.py` | Differentiable landmark-space plausibility energy and its calibrated `PlausibilityLimits` (speed, acceleration, elbow and finger bend), used by fixer C |
| `smplx_noise.py` | SMPL-X joint noise on generated frames: body-and-hands `ClipData` from per-frame fits, then the week-4 `body.*` and `fingers.*` augmentations, read back as a delta or as SMPL-X landmarks, with optional smoothing of the hand fits over time (`smplx_noise`, `clip_from_fits`, `joint_profile`, `smooth_fingers`) |
| `skeleton_tree.py` | MediaPipe body and hand kinematic trees; landmarks <-> root plus unit bone directions on fixed bone lengths (numpy and torch) |
| `metrics.py` | `summarize` (recall, precision, fp_rate, MPJPE, re-pass rate) and `motion_jitter` |
| `index.md` | This index |
