# scripts/core4d/

CORE4D ground-truth validation of the ETRI object, contact and body methods. Run from the repo root with
`PYTHONPATH=src .venv/bin/python` (scripts that need SAM 2 or Depth Anything use `.venv-objects`). Outputs go
under `data/core4d/experiments/` and are never committed. Results and verdicts: `docs/CORE4D_Ground_Truth_Validation.md`.

| File | Description |
|---|---|
| `build_gt.py` | Frame-alignment check, per-sequence GT cache (`gt/<date>_<seq>.npz`), view selection (`gt/views.json`, 2 views per sequence) and overlay JPEGs; the GT npz keys are in its docstring |
| `run_landmarks.py` | Oracle crop video per view from the GT box, MediaPipe hands/pose/face on the crop, landmarks mapped back to full-frame coordinates, wrong-person check |
| `body_fit.py` | Full and arms body fits per view, scored against GT (MPJPE, PA-MPJPE, arm bar), body corrections B1 to B3 with verdicts and review videos |
| `run_hands23.py` | Hands23 on the crop videos (`.venv-hands23`), boxes mapped to full-frame normalised coordinates, ETRI JSON format |
| `depth_maps.py` | Depth Anything V2 small on the full camera frames per view (`.venv-objects`), ETRI depth npz format |
| `body_silhouettes.py` | Fitted-body silhouettes at the mask frames for the proxy body-leak metric (reuses the ETRI functions) |
| `object_tracks.py` | O1 to O4 per view (`.venv-objects`), importing the ETRI `object_tracks.py` logic with CORE4D frame alignment |
| `object_scores.py` | Scores O1 to O4 against GT masks (IoU, recall, false output, GT body leak), proxy-vs-GT leak correlation, verdicts, review MP4s |
| `object_3d.py` | R1 to R4 and depth alignment (a fitted body, b GT body, c metric, plus GT-registration-shifted b and c) against the GT object pose, for O4-with-O3-fallback and O3-only masks; imports the ETRI `object_3d.py`; turntables and MP4s |
| `contact_methods.py` | C1 to C4-alt on CORE4D (imports the ETRI `contact_methods.py`, mask variants O4-with-O3-fallback and O3-only) scored against GT hand-to-object contact: P/R/F1/kappa, window IoU, onset/offset errors, C3 and GT-threshold sweeps, Hands23 class confusion, timeline PNGs and disputed-view MP4s |
| `index.md` | This index |
