# ADL extraction and interaction viewer: plan

**Goal:** a local web viewer for presenting the ADL (activities of daily living) work to the
professor on 2026-12-15. It shows, per clip, what each extraction looks like (MediaPipe, the
SMPL-X fits, Hands23, SAM 2 object tracks, 3D object estimates, contact methods) next to CORE4D
ground truth, and a second page that compares every method and tool we explored with the measured
numbers.

**Spec:** this file (no separate spec). Results it displays: `docs/CORE4D_Ground_Truth_Validation.md`,
`docs/ETRI_Object_Contact_Experiments.md`.

**Branch / worktree:** `feat/adl-full-body`, `/Users/bemnetbeshah/Workspace/cv-research/KineticAugment/.claude/worktrees/adl-full-body`.

## Global Constraints

- Static site in `demo/adl_viewer/`, served with `python3 -m http.server 8791 --directory demo/adl_viewer`.
  No build step, no npm packages. three.js `0.160.0` and D3 load from pinned CDN URLs
  (three as in `demo/round_trip/all.html`: `https://cdn.jsdelivr.net/npm/three@0.160.0/...`;
  D3 from cdnjs, exact version `7.9.0`: `https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js`).
- Generated data goes in `demo/adl_viewer/data/` and is git-ignored (dataset video, SMPL-X-derived
  joints). Only code, `index.md` files and docs are committed. Never commit licensed weights or
  dataset files.
- Python: 3.9-compatible syntax, Black (100 cols) on new or touched files only (explicit paths, never
  whole directories), run from the repo root with `PYTHONPATH=src` (the `.venv` package points at
  the main checkout). Use `.venv/bin/python`.
- No new dependencies (trimesh, fast_simplification, numpy, ffmpeg CLI are already present).
- Every new folder gets an `index.md`; update the nearest `index.md` for every added file
  (`demo/index.md`, `scripts/index.md` or `scripts/core4d/index.md`, `tests/index.md`, `tests/js/index.md`).
- Pure JS logic goes in a module that is both a browser global and `require`-able, tested with
  `node --test tests/js/*.test.js` (same pattern as `demo/etri_viewer/labels.js`).
- Commits: conventional messages, no AI attribution or Co-Authored-By lines.
- Laptop heat: no GPU work, at most 4 CPU threads, `nice -n 10` for long exports.
- Coordinates: CORE4D 3D data is camera frame (OpenCV: x right, y down, z forward), metres.
  Every 3D quantity shown is root-relative, root = mid-hip ((J1 + J2) / 2, as
  `kinetic_augment.augmentations.core4d.mpjpe_root_relative`), each skeleton or estimate relative
  to its own body's root (GT things to the GT root, estimates to the fitted root), exactly as the
  scoring did. The viewer converts to three.js (y up) by negating y and z.
- 2D overlays are stored in the cropped video's normalised coordinates [0, 1]: full-frame pixel p
  maps to `(p - box[x0, y0]) / side` using `data/core4d/experiments/crops/<view>_crop.json`
  (`boxes_xyxy` per frame, `side`). View frame i = crop-video frame i = index i of every per-view
  array (T frames).
- The 31 scored CORE4D views come from `data/core4d/experiments/gt/views.json` minus
  `core4d.EXCLUDED_VIEWS` (`20231030_044_c2_p1`); include the excluded view too but mark it
  `excluded: true` with the reason (wrong person).

## Per-view data schema (`data/views/<id>.json`)

Missing data is `null` (ETRI clips have no ground truth). Numbers: 3D in integer millimetres,
2D normalised to 4 decimals, so a view file stays under about 3 MB.

```
{
  "id", "dataset": "core4d" | "etri", "title", "action", "object", "fps", "T",
  "excluded": bool, "excluded_reason": str|null,
  "video": "videos/<id>.mp4",
  "flagged": [bool]*T,                    # wrong-person frames
  "skeleton": {"parents": [55 ints], "hand_joints": {...}},   # SMPL-X tree for drawing
  "mp_pose_edges": [[a,b],...], "mp_hand_edges": [[a,b],...],
  "two_d": {
    "mp_pose": T x 33 x 2, "mp_hands": T x 2 x 21 x 2 (null where absent),
    "gt_joints": T x 55 x 2 | null, "gt_other_person": T x 22 x 2 | null,
    "gt_obj_box": {frame: [x0,y0,x1,y1]} | null,        # mask frames only
    "person_box": T x 4,
    "boxes": {"left"|"right": {"O1","O2","O3","O4": T x 4 (null where none)}},
    "h23_class": T x 2 strings
  },
  "three_d": {
    "bodies": {"gt": T x 55 x 3 | null, "full": T x 55 x 3, "arms": T x 22 x 3,
               "mediapipe": T x 22 x 3, "b1_one_euro", "b2_head_clamp", "b3_foot_pin": T x 22 x 3},
    "gt_object": {"mesh": "objects/<name>.json" | null, "extents": [3], "centre": T x 3,
                  "rot": T x 3 x 3} | null,
    "objects": {"o3"|"o4fb": {"left"|"right": {"valid": T, "in_grasp": T,
                 "R1": T x 3, "R2": T x 3, "R4": T x 3,
                 "R3": {"center": T x 3, "axes": T x 3 x 3, "half": T x 3}}}}
  },
  "contact": {"gt": T x 2 bool | null, "gt_dist_mm": T x 2 | null,
              "methods": {"o3"|"o4fb": {"C1","C1_any","C2","C3","C3_3D","C4","C4_alt": T x 2 bool}}},
  "metrics": {small per-view numbers pulled from the metrics.json files, each with its source key}
}
```

`data/index.json`: list of `{id, dataset, title, action, object, T, excluded}`.
`data/objects/<name>.json`: `{"vertices": [...], "faces": [...]}` in the object model frame (mm),
decimated to at most 3000 faces.

---

### Task 1: CORE4D exporter

**Files:** create `scripts/export_adl_viewer.py`, `tests/test_export_adl_viewer.py`; may add a
small helper to `scripts/core4d/body_fit.py` that returns the per-method joint positions
`score_view` already computes (refactor `score_view` to use it, behaviour unchanged);
`.gitignore` line for `demo/adl_viewer/data/`; `demo/adl_viewer/index.md` (new) and
`demo/index.md`, `scripts/index.md`, `tests/index.md`.

Write the exporter that fills `demo/adl_viewer/data/` with `index.json`, `views/<id>.json` for all 32
CORE4D views (schema above), `objects/<name>.json` and `videos/<id>.mp4`.

- Sources (all under `data/core4d/experiments/`): `gt/<seq>.npz` (keys `c{k}_joints_cam`,
  `c{k}_joints_uv`, `c{k}_obj_centre`, `c{k}_obj_rot`, `c{k}_obj_box`, `mask_frames`,
  `obj_extents`, `obj_centre_model`, `obj_name`, `action`), `body/<view>_full.npz` / `_arms.npz`
  (fits; joint positions need SMPL-X forward kinematics: reuse `body_fit.py`'s `FitCtx.joints`,
  `body_corrections.apply_b1/apply_b2/apply_b3`, as `score_view` does), `landmarks/<view>_RGB_hands.npz`
  (`pose_image`, `image`, `present`; full-frame normalised 1920x1080), `landmarks/<view>_wrong_person.json`,
  `objects/<view>_tracks.npz` (`{side}_o1`, `_o2`, `_o3_box`, `_o4_box`, `person_box`; full-frame px),
  `objects3d/<view>_objects3d.npz` (`{o3,o4fb}_{side}_{r1,r2_gtk,r4,sbox_center,sbox_axes,sbox_half,valid,in_grasp}`,
  `fit_root`, `gt_root`, `gt_centre`), `contact/<view>_contact.npz` (`gt_h`, `gt_dist`, `h23_class`,
  `{o3,o4fb}_hyst_{C1,...}`), `crops/<view>.mp4` and `_crop.json`, the four `metrics.json`.
- Check the frame of each objects3d estimate in `scripts/core4d/object_3d.py` before subtracting
  `fit_root`; GT object = GT centre minus GT root.
- GT object mesh: find the model file for `obj_name` under `data/core4d/object_models/<category>/`,
  decimate with fast_simplification to <= 3000 faces; verify the pose convention (model frame,
  `obj_centre_model`, `c{k}_obj_rot`, `c{k}_obj_centre`) by projecting the posed mesh with the
  camera intrinsics and checking its 2D box against `c{k}_obj_box` on a mask frame. Fall back to a box
  from `obj_extents` if no model file matches, and say so in the report.
- Videos: re-encode each crop to 540x540 H.264 (`-crf 28 -preset veryfast -an -movflags +faststart`,
  `-threads 2`), skip if the output exists.
- CLI: `--views ID [ID ...]` (default all), `--out demo/adl_viewer/data`, `--skip-video`.
  Already-exported views are skipped unless `--force`.
- Tests (no model files needed; synthetic arrays): crop-coordinate mapping, root-relative conversion,
  rounding/size helpers, NaN -> null, index entry building, mesh JSON layout. Mark any test that
  needs licensed models or dataset files with a skip when they are missing.
- Run the exporter for all views (nice -n 10, at most 4 threads) and report the total data size and
  the per-view JSON size range.

### Task 2: clip viewer page

**Files:** create `demo/adl_viewer/index.html`, `viewer.js`, `scene3d.js`, `core.js` (pure
functions), `style.css`; `tests/js/adl_viewer.test.js`; update `demo/adl_viewer/index.md`,
`tests/js/index.md`.

- Layout: left sidebar list of clips from `data/index.json`, grouped by dataset, each row title,
  action and object, excluded clips greyed with the reason. Main area: video panel (left) and 3D
  panel (right) side by side, a contact timeline under both, a per-clip metrics strip.
- Video panel: the clip video with a canvas overlay. Toggles: MediaPipe pose, MediaPipe hands,
  GT 2D skeleton (target person, plus other person faint), object boxes O1 / O2 / O3 / O4 / GT box
  (each its own colour, legend), Hands23 class label near each hand, a red "wrong person" banner on
  flagged frames.
- 3D panel (three.js 0.160.0, OrbitControls): GT body skeleton (55 joints, bones from `parents`,
  spheres + cylinders), an estimated body chosen in a dropdown (`full`, `arms`, `mediapipe`,
  `b1_one_euro`, `b2_head_clamp`, `b3_foot_pin`), the GT object (posed decimated mesh, semi-
  transparent) and the estimated object chosen by two dropdowns: mask source (`o3`, `o4fb`) and
  representation (`R1` point, `R2` point, `R3` oriented box, `R4` point), both hands. Hands turn a
  highlight colour on frames where GT contact is true; a ring or second colour on frames where the
  selected contact method says contact. Ground grid, sensible default camera looking at the person
  from the recording camera's side. Works when GT is null (ETRI).
- Timeline: one row per hand for GT contact, then one row per hand for each contact method
  (C1, C1_any, C2, C3, C3_3D, C4, C4_alt) for the selected mask source, flagged frames row; a
  playhead; click or drag to seek.
- Controls: play/pause (space), step frames (left/right arrows), speed 0.25x/0.5x/1x, frame counter,
  a link to `compare.html`. 3D view and overlays follow the video frame
  (`floor(currentTime * fps)`, clamped to T-1; use `requestVideoFrameCallback` when present).
- Metrics strip: the view's `metrics` entries with their labels.
- `core.js` holds pure logic (frame from time, boolean runs -> timeline segments, crop-normalised to
  canvas pixels, camera-to-three.js axis flip, colour legend tables) with node tests.
- The page must load with no console errors on the exported data; show a clear message if
  `data/index.json` is missing (tell the user to run the exporter).

### Task 3: methods comparison page

**Files:** create `scripts/build_adl_compare.py`, `tests/test_build_adl_compare.py`,
`demo/adl_viewer/compare.html`, `compare.js`; update `demo/adl_viewer/index.md`,
`scripts/index.md`, `tests/index.md`; may extend `style.css`.

- `build_adl_compare.py` reads the CORE4D metrics (`data/core4d/experiments/{body,objects,objects3d,contact,depth}/metrics.json`)
  and ETRI metrics (`data/etri_activity3d/experiments/*/metrics.json`) and writes
  `demo/adl_viewer/data/compare.json`: every number the page shows, each with a `source`
  (`file#json.path`). Numbers must match the write-up docs; where the doc and a metrics file
  disagree, the metrics file wins and the report lists the mismatch.
- `compare.html` (D3 7.9.0) sections, in order:
  1. **Pipeline and tools**: a simple diagram RGB video -> MediaPipe -> SMPL-X fit (full / arms) ->
     corrections B1-B3; RGB -> Hands23 -> SAM 2 (O1-O4) -> depth (Depth Anything V2) -> 3D object
     (R1-R4) -> contact (C1-C4). Each tool with one line on what it gives and its verdict.
  2. **Body**: per-method root-relative and PA errors (MediaPipe, arms, full, B1-B3), the arm-bar
     numbers, wrong-person rate.
  3. **Finding the object (O1-O4)**: median IoU and recall for all / contact / no-contact frames,
     with the pass threshold drawn.
  4. **3D object (R1-R4)**: lateral and depth error, size error, R4 drift vs GT drift; depth gain.
  5. **Contact (C1-C4)**: F1 and Cohen's kappa per method with the pass rule drawn; Hands23 class
     coverage.
  6. **ETRI vs CORE4D verdicts**: table O-1, O-2, B-1, R-1, C-1, arm bar: ETRI verdict, CORE4D
     result, what changed.
  Each chart: plain-language one-line takeaway above it, source tooltip on hover, pass/fail colour.
  Plain words for a professor audience; define IoU, kappa, PA once.
- Tests: the JSON builder on small synthetic metrics dicts (paths, sources, missing-file handling).

### Task 4: ETRI clips in the viewer

**Files:** extend `scripts/export_adl_viewer.py` and its tests; update `demo/adl_viewer/index.md`
if needed.

- Add the 4 ETRI clips (ids `etri_1`, `etri_10`, `etri_24`, `etri_29`) with `dataset: "etri"` and
  all GT fields `null`: video from `demo/etri_viewer/clips/<n>_RGB.mp4` (re-encoded as in Task 1),
  MediaPipe from the ETRI landmarks, body fits from the ETRI round-trip cache
  (`scripts/run_etri_round_trip.py` / `data/etri_activity3d/cache`), object boxes from
  `data/etri_activity3d/experiments/objects/<n>_tracks.npz`, 3D estimates from
  `.../objects3d/<n>_objects3d.npz`, contact from `.../contact/<n>_flags.npz` or what
  `scripts/adl_objects/contact_methods.py` writes. Map whatever variant names ETRI uses onto the
  schema keys and note the mapping in `demo/adl_viewer/index.md`. Skip fields ETRI did not compute
  (null), never invent them.
- ETRI 2D coordinates: no crop video, so normalise to the full frame and set `crop: null`; the viewer
  already draws normalised coordinates over the video it is given.
- Run it and confirm the viewer loads each ETRI clip (no errors with null GT).
