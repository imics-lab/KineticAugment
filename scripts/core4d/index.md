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
| `download_core4d.py` | Stdlib-only downloader: byte-range reads of single entries from the remote split zips (`leolyliu/CORE4D`), fetches only the sample's sequences; `--dry-run` lists without downloading |
| `sequences.json` | The 16 sequence ids of the sample (default for the downloader's `--sequences`) |
| `index.md` | This index |

## Reproducing the sample

Data: CORE4D-Real, Liu et al., "CORE4D: A 4D Human-Object-Human Interaction Dataset for Collaborative Object
REarrangement", CVPR 2025, licence CC BY 4.0 (cite the paper if anything built on it is published).
Nothing under `data/core4d/` is committed; the steps below rebuild it. Run from the repo root.

**Sequences.** `sequences.json` holds the 16 ids. Three of the first picks (20231108/131, 20231003_2/076,
20231018/025) were dropped because their segmentation masks are missing in the release; they were replaced by
20231108/111, 20231018/051 and 20231003_2/061. The downloader takes them from this file and copies the list to `data/core4d/sequences.json`, which `build_gt.py` reads.

**Views.** `build_gt.py --stage views` writes `experiments/gt/views.json`, deterministically from the GT npz
files: for each sequence, every (camera 1 to 4 not dropped for alignment, person 1 or 2) is a candidate scored by
`mean(person+object mask area / image area) * fraction of mask frames with all 22 body joints inside the image
and in front of the camera`. The best candidate is picked, then the best one on a different camera (any other
candidate if no other camera exists): 2 views per sequence, 32 in all. The view `20231030_044_c2_p1` is excluded
from every score (wrong person tracked in 198 of 199 frames; `core4d.EXCLUDED_VIEWS`), leaving 31.

**Order** (each step reads the previous steps' outputs under `data/core4d/experiments/`; all take `--root`):

| # | Command | Venv |
|---|---|---|
| 1 | `python scripts/core4d/download_core4d.py` (about 2.4 GB; `--dry-run` first) | any, stdlib only |
| 2 | `scripts/core4d/build_gt.py` (`--stage all`) | `.venv` |
| 3 | `scripts/core4d/run_landmarks.py` | `.venv` |
| 4 | `scripts/core4d/body_fit.py` | `.venv` |
| 5 | `scripts/core4d/run_hands23.py` | `.venv-hands23` |
| 6 | `scripts/core4d/depth_maps.py` | `.venv-objects` |
| 7 | `scripts/core4d/object_tracks.py` | `.venv-objects` |
| 8 | `scripts/core4d/body_silhouettes.py` | `.venv` |
| 9 | `scripts/core4d/object_scores.py` | `.venv` |
| 10 | `scripts/core4d/object_3d.py` | `.venv` |
| 11 | `scripts/core4d/contact_methods.py` | `.venv` |

Steps 2 to 4, 7 to 11 run as `PYTHONPATH=src <venv>/bin/python ...` (step 6 too, since it imports the package;
step 5 is standalone). SMPL-X, MANO and the face assets in `models/` are needed (`models/README.md`).
