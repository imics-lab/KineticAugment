# src/kinetic_augment/generation/

| Item | Description |
|---|---|
| `__init__.py` | Public exports of the generation package |
| `angles.py` | Joint sets, bone axes and swing/twist angle decomposition (`swing_twist`, `compose`, `relative_angle`) |
| `calibration.py` | Limit calibration from fitted real clips (`calibrate`), held-out `false_positive_rate` and `handwritten_exceedances` |
| `checks.py` | `Limits`, YAML save/load and `check_frame` (residual, angle, speed, accel violations; hands checked on bend only) |
| `diffusion.py` | Next-frame pose diffusion model: training windows, `Normaliser`, `NextFrameDenoiser` (MLP plus hand-presence network), `augment_raw`, cosine `Schedule`, `sample`, `ModelBundle` and `DiffusionGenerator` (a `Generator`) |
| `fitting.py` | `FrameFitter`: per-frame SMPL-X fit of body and hands (`FrameFit`, `BODY_FITTED_MP`) and reconstruction from edited rotations |
| `fixers.py` | Fixer A (`ProjectClampFixer`: clamp angles, cap speed, project through SMPL-X) and Phase 2 stubs `ResampleFixer`, `GuidedFixer` |
| `frames.py` | `Frame` type, `HandClip` <-> frames conversion and the signer-disjoint split |
| `standin.py` | Stand-in generator: replays a real clip and injects known damage (`StandInGenerator`, `apply_damage`, `Damage`, `Proposal`) |
| `loop.py` | `run_loop` (teacher and free mode) and `LoopResult`: propose, fit, check, fix, refit, log |
| `metrics.py` | `summarize` (recall, precision, fp_rate, MPJPE, re-pass rate) and `motion_jitter` |
| `index.md` | This index |
