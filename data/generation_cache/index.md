# data/generation_cache/

Landmark cache for the generate-check-fix loop. Built by `scripts/build_generation_cache.py`
from `data/metsis_new_unseen_sign_videos/` (334 clips). Contents are derived and not committed
(only this index is tracked); regenerate with the script.

| Item | Description |
|---|---|
| `<clip>_hands.npz` | One file per clip in the `HandClip` layout (`body_model.hand_observations.load_hand_clip`): hand world and image landmarks plus `pose_world` and `pose_visibility`, so no separate `_world.npz` is needed |
| `calibration_report.json` | Calibration report written by the calibration task (Task 6), when run |
| `standin/` | Output folder of the stand-in run (Task 10): per-clip outputs and logs, plus `standin_report.json`, the stand-in report (rewritten after every clip) |
| `index.md` | This index |
