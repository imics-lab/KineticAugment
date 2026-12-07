# scripts/core4d/

CORE4D ground-truth validation of the ETRI object, contact and body methods. Run from the repo root with
`PYTHONPATH=src .venv/bin/python` (scripts that need SAM 2 or Depth Anything use `.venv-objects`). Outputs go
under `data/core4d/experiments/` and are never committed.

| File | Description |
|---|---|
| `build_gt.py` | Frame-alignment check, per-sequence GT cache (`gt/<date>_<seq>.npz`), view selection (`gt/views.json`, 2 views per sequence) and overlay JPEGs; the GT npz keys are in its docstring |
| `run_landmarks.py` | Oracle crop video per view from the GT box, MediaPipe hands/pose/face on the crop, landmarks mapped back to full-frame coordinates, wrong-person check |
| `body_fit.py` | Full and arms body fits per view, scored against GT (MPJPE, PA-MPJPE, arm bar), body corrections B1 to B3 with verdicts and review videos |
| `index.md` | This index |
