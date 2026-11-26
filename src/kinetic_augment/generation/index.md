# src/kinetic_augment/generation/

| Item | Description |
|---|---|
| `__init__.py` | Public exports of the generation package |
| `angles.py` | Joint sets, bone axes and swing/twist angle decomposition (`swing_twist`, `compose`, `relative_angle`) |
| `checks.py` | `Limits`, YAML save/load and `check_frame` (residual, angle, speed, accel violations; hands checked on bend only) |
| `fitting.py` | `FrameFitter`: per-frame SMPL-X fit of body and hands (`FrameFit`, `BODY_FITTED_MP`) and reconstruction from edited rotations |
| `frames.py` | `Frame` type, `HandClip` <-> frames conversion and the signer-disjoint split |
| `index.md` | This index |
