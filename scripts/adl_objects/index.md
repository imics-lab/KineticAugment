# scripts/adl_objects/

Object and contact experiments on the ETRI activity clips. Run from the repo root with `.venv-objects/bin/python`.

| File | Description |
|---|---|
| `check_env.py` | Smoke test of `.venv-objects`: loads the SAM 2.1 small video predictor (`mps`, else `cpu`), runs Depth Anything V2 small on one frame of clip 1 and prints the device, depth shape and time per frame |
| `object_tracks.py` | Object localisation experiment on the ETRI clips: O1 raw Hands23 `obj_box`, O2 filled and smoothed box track (split at jumps), O3 SAM 2.1 masks per hand track, O4 (O3 from person-filtered boxes with negative pose-landmark points), body-leak metric and per-method verdicts; writes `<n>_tracks.npz`, `metrics.json` and a review MP4 per clip under `data/etri_activity3d/experiments/objects/` |
| `body_silhouettes.py` | Main-venv script: poses the SMPL-X fit per frame, projects and fills the mesh at 480x270 and writes `<n>_body_sil.npz` (packed silhouettes) for the object-mask body-leak metric |
| `index.md` | This index |
