# scripts/adl_objects/

Object and contact experiments on the ETRI activity clips. Run from the repo root. `check_env.py`, `object_tracks.py` and `depth_maps.py` use `.venv-objects/bin/python` (SAM 2.1 and Depth Anything weights); `body_silhouettes.py`, `body_corrections.py`, `object_3d.py` and `contact_methods.py` use the main `.venv/bin/python` with `PYTHONPATH=src`.

| File | Description |
|---|---|
| `check_env.py` | Smoke test of `.venv-objects`: loads the SAM 2.1 small video predictor (`mps`, else `cpu`), runs Depth Anything V2 small on one frame of clip 1 and prints the device, depth shape and time per frame |
| `object_tracks.py` | Object localisation experiment on the ETRI clips: O1 raw Hands23 `obj_box`, O2 filled and smoothed box track (split at jumps), O3 SAM 2.1 masks per hand track, O4 (O3 from person-filtered boxes with negative pose-landmark points), body-leak metric and per-method verdicts; writes `<n>_tracks.npz`, `metrics.json` and a review MP4 per clip under `data/etri_activity3d/experiments/objects/` |
| `body_silhouettes.py` | Main-venv script: poses the SMPL-X fit per frame, projects and fills the mesh at 480x270 and writes `<n>_body_sil.npz` (packed silhouettes) for the object-mask body-leak metric |
| `body_corrections.py` | Main-venv B1–B3 body-correction experiment (one-euro / Savitzky-Golay smoothing, head swing-twist clamp, RANSAC floor and foot pinning) on clips 1, 10, 24, 29; writes `metrics.json`, review MP4s and the clip 24 head JPEG under `data/etri_activity3d/experiments/body/` |
| `depth_maps.py` | Depth Anything V2 small per-frame relative inverse depth (480x270 float16 `<n>_depth.npz`) for the ETRI sample clips, with timing, stability metrics, cpu-fallback record and review JPEGs |
| `object_3d.py` | Main-venv Task 5 script: aligns Depth Anything inverse depth to the SMPL-X body depth (z-buffer, robust per-frame and per-clip fits), lifts O4/O3 masks to a 3D cloud and compares R1 wrist-anchored point, R2 depth-lifted cloud, R3 PCA box / cylinder and R4 wrist-relative pose; writes `<n>_objects3d.npz`, `metrics.json`, review MP4s and turntable JPEGs under `data/etri_activity3d/experiments/objects3d/` |
| `contact_methods.py` | Main-venv Task 6 script: compares contact detectors per hand and frame, C1 Hands23 object contact (C1-any adds body contact), C2 hand-box coverage by the O4 mask (O2 box fallback), C3 image-plane hand-vertex to object distance under 3 cm, C3-3D the full 3D version, C4 majority vote plus hysteresis (C4-alt votes with C3-3D), C3 threshold sweep and overlap baseline; writes `metrics.json` (kappa, windows, disagreement, verdicts), timeline PNGs and disputed-6 s MP4s under `data/etri_activity3d/experiments/contact/` |
| `index.md` | This index |
