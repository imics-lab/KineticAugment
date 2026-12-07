# CORE4D ground-truth validation of the ADL object, contact and body methods: plan

Spec: none separate. The owner's request is the authority. On 2026-12-01 they asked to
"find many ways to model the objects and run experiments to check which methods are the best, and
which don't work". On 2026-12-06 they asked to "try the new datasets". The owner chose CORE4D with
16 sequences, and has started the BEHAVE licence themselves; BEHAVE is out of scope here.

## Why CORE4D

The ETRI experiments (`docs/ETRI_Object_Contact_Experiments.md`) had no ground truth (GT). Several
verdicts were left as "needs owner review" or "untestable":

- O-1, O-2: object localisation.
- R-1: 3D object representations, wrist rotation unobserved.
- C-1: contact methods agree poorly (κ 0.03–0.35).
- B-1: body corrections were scored against the fit's own input.

CORE4D-Real provides, for each sequence:

- real RGB from 4 calibrated cameras;
- GT SMPL-X fits for two people;
- GT 6D object pose with the object mesh;
- GT person and object masks.

So every one of those methods can now be scored against truth. Branch `feat/adl-full-body`
(worktree `.claude/worktrees/adl-full-body`).

## Global Constraints

### Data

Data lives under `data/core4d/` (gitignored, CC BY 4.0, cite Liu et al., CVPR 2025). It was
downloaded by byte-range reads from Hugging Face `leolyliu/CORE4D`.

- `sequences.json`: the 16 sequence ids `"<date>/<seq>"`.
- `action_labels.json`: maps a sequence id to its action label.
- `<date>/<seq>/camera<c>/color.mp4` for `c` in 1..4: 1920×1080 at about 15 fps. Lengths differ per
  camera (for example 216, 222, 209, 213).
- `<date>/<seq>/camera<c>/timestamp.txt`: comma-separated nanosecond timestamps.
- `camera_parameters/<date>/camera<c>_intrinsic.json`: K is
  `np.array(j["intrinsic_matrix"]).reshape(3, 3).T`.
- `camera_parameters/<date>/camera<c>_extrinsic.txt`: a 4×4 **camera-to-world** matrix.
  World-to-camera is `np.linalg.inv(E)`. This was verified: projected GT joints land on the people,
  and camera z is +2.3 to 3.2 m.
- `human_object_motions/<date>/<seq>/`:
  - `person1_poses.npz` and `person2_poses.npz`: load with
    `np.load(p, allow_pickle=True)["arr_0"].item()`. This gives a dict with:
    - `joints (T,127,3)`: SMPL-X joints, world frame, metres. The first 55 follow the SMPL-X order
      our fit uses.
    - `vertices (T,10475,3)`.
    - `betas`, `global_orient`, `transl`, `body_pose (T,21,3)`.
    - `left_hand_pose` and `right_hand_pose`: 12 PCA components each.
  - `smooth_objposes.npy (T,4,4)`: object model to world.
  - `object_metadata.json`: `obj_name` such as `"Box001"`. The mesh is
    `object_models/<category>/<obj_name.lower()>_m.obj`, where `category` is `obj_name.lower()`
    with its trailing digits removed. The mesh is in metres.
  - `aligned_frame_ids.txt`: a CSV with T rows and 6 integer columns. The working hypothesis is that
    column `c-1` is the `color.mp4` frame index for camera `c`; columns 4 and 5 belong to the
    egocentric cameras.
    - Evidence: a foreground-vs-mask IoU scan on `20231108/108` put the best match at offset 0 for
      cameras 2/3/4 with columns 1/2/3.
    - Camera 1 matched column 1 shifted by −24, which equals column 0.
    - Task 1 must verify this on all 16 sequences.
- `human_object_segmentations/<date>/<seq>/camera<c>_mask.npz`: `arr_0 (M,1080,1920) uint8`.
  - Labels: 0 background, 1 person 1, 2 person 2, 3 object.
  - Mask `k` belongs to motion frame `3k` (M is about T/3).
  - Verified visually on `20231108/108`, where label 1 matches person 1's projected joints.

Every sequence has **two people** moving one large object (box, bucket, chair, desk, board or stick)
together. This is not fine single-person ADL; every write-up states it.

### Clip views

A clip view is (sequence, camera, target person). Task 1 picks **2 views per sequence**, which gives
32 clip views. Every later task runs on all 32 and names them `<date>_<seq>_c<c>_p<k>`.

### Oracle crop

MediaPipe and Hands23 run on a per-view crop video that follows the target person.

- The crop centre comes from the target's GT-projected joints, smoothed.
- The crop has a constant size per view.
- Landmarks and boxes are mapped back to full-frame coordinates.

This uses GT for **detection only**, never for pose. Every write-up calls it an oracle crop.

### Comparison frames and metrics

- **Comparison frames:** motion frames `t` whose aligned video frame exists for the camera. Mask
  metrics use only the frames `t = 3k`.
- **Joint metrics:** compare our SMPL-X joints 0–21 with GT joints 0–21 in the **camera frame**.
  Our fit's world frame is MediaPipe world, which is camera-oriented and hip-centred (x right,
  y down, z forward), the same axes as OpenCV camera coordinates. Report both:
  - root-relative MPJPE: subtract the mid-hip point `(J1 + J2) / 2` from each;
  - PA-MPJPE: per-frame similarity Procrustes.
  - Both in mm. Groups: arms (16–21), legs (1, 2, 4, 5, 7, 8, 10, 11), spine (0, 3, 6, 9),
    head (12, 15).
- **Object 2D truth:** mask label 3 in that camera. The GT box is its tight box. **Person truth:**
  the target's label.
- **Contact truth**, per hand per motion frame: a hand is in contact when the minimum distance from
  its GT hand vertices to the posed object mesh vertices is below **2 cm**. Also report 1, 3 and
  5 cm.
  - Hand vertices: SMPL-X vertices whose largest skinning weight is the wrist (20 left, 21 right)
    or a finger joint of that hand (left 25–39, right 40–54). Use the SMPL-X model under `models/`.
  - Densify the object mesh to at most 5 mm vertex spacing, or sample its surface at 5 mm, so that
    large flat faces do not hide contact.

### Verdicts

Every experiment's `metrics.json` lists the methods compared, the numbers per view and pooled, and a
verdict per method (`works`, `fails` or `needs owner review`) with a one-line reason. Verdicts use
the thresholds each task gives.

### Code

- Reusable, model-free logic goes in `src/kinetic_augment/augmentations/core4d.py`, with tests in
  `tests/test_core4d.py`. Tests use synthetic arrays and need no CORE4D files.
- Reuse the helpers in `augmentations/objects.py`, `object3d.py`, `body_fix.py`, `contact.py` and
  `etri.py`. Extend them only if needed, and keep ETRI behaviour unchanged.
- Scripts go in `scripts/core4d/`, which needs an `index.md`. Scripts that need SAM 2 or Depth
  Anything run under `.venv-objects/bin/python`. Others run under `PYTHONPATH=src .venv/bin/python`.
  MediaPipe is in the main `.venv`.
- Outputs (generated, never committed) go under `data/core4d/experiments/<area>/`.

### Commands and suite

- Main venv: `PYTHONPATH=src .venv/bin/python`.
- Tests: `PYTHONPATH=src .venv/bin/python -m pytest tests/`. The full suite must stay green
  (971 passed, 1 xfailed at the start). Run the full suite once per task at the end. Use targeted
  tests while working.

### Conventions

- Python ≥ 3.9. Black at 100 columns, run only on the new or changed files you pass explicitly.
- No new dependency in `pyproject.toml`.
- Update the nearest `index.md` for every added file. `data/core4d/index.md` is tracked through a
  `.gitignore` negation, the way `data/etri_activity3d/index.md` is.
- Commit messages carry no AI attribution line.
- Never commit CORE4D data, model weights or generated outputs.
- Long runs go in the background with a log file. Report wall time.

## Task 1: Loader, frame alignment check, GT cache and view selection

`src/kinetic_augment/augmentations/core4d.py` (model-free) provides:

- `load_cameras(root, date) -> {c: (K 3×3, world_to_cam 4×4)}`
- `project(points_world, K, world_to_cam) -> (uv, z)`
- `load_sequence(root, seq_id)`: returns joints, vertices and SMPL-X params for both people, object
  poses, the object mesh (vertices, faces), the alignment table and the action label.
- `hand_vertex_ids(lbs_weights) -> {"left": ids, "right": ids}`, using the rule in Global
  Constraints.
- `densify_surface(vertices, faces, spacing=0.005)`
- `contact_distance(hand_verts, obj_points) -> metres`
- `gt_contact(dist, thr=0.02)`
- `mpjpe_root_relative` and `pa_mpjpe`
- `crop_track(centres, sizes, frame_shape, margin=0.25, smooth=9) -> per-frame crop boxes` with
  constant size
- the frame-mapping helpers between crop pixels and full-frame pixels

Tests cover each function on synthetic data:

- a projection round trip;
- Procrustes recovering a known similarity;
- the contact distance with a known geometry;
- the crop staying inside the frame and keeping a constant size;
- the crop-to-full mapping round trip.

`scripts/core4d/build_gt.py` does the following.

1. **Alignment check.** For each sequence and camera, build a median-background foreground mask at
   240×135 (threshold 25 grey levels). Score each alignment column at offsets −40..40 by the mean
   IoU with the GT person+object mask.
   - Record the best (column, offset) per camera.
   - Rule: the hypothesis (column `c-1`, offset 0) holds if it is within 2 frames of the best and
     scores within 0.02 IoU of it, on at least 56 of the 64 sequence-camera pairs.
   - If the rule fails, find the right mapping, use it, document it in `metrics.json`, and drop any
     camera without a clear match.
2. **GT cache.** Per sequence, write `data/core4d/experiments/gt/<date>_<seq>.npz` with:
   - per camera: GT joints in the camera frame `(T,2,55,3)`, projected joints `(T,2,55,2)` and the
     aligned video frame per motion frame;
   - GT contact distance `(T,2 people,2 hands)`;
   - the object centre and rotation in each camera frame `(T,3)` and `(T,3,3)`;
   - object extents (the GT oriented-box dimensions in the model frame);
   - the GT object box per mask frame `(M,4)`, normalised, or NaN.
3. **View selection.** For each (camera, person), the score is the mean over mask frames of
   (target person mask area + object mask area), times the fraction of frames with at least 90% of
   joints 0–21 inside the image.
   - Pick the top 2 views per sequence, with distinct cameras where possible.
   - Write `data/core4d/experiments/gt/views.json`, listing each view's id, sequence, camera,
     person, score and frame counts.
4. **Overlay check.** Write one JPEG per view, `data/core4d/experiments/gt/<view>.jpg`: 3 frames
   with the GT mask, projected joints and the object box drawn.

Also:

- Add `data/core4d/index.md`, the `.gitignore` entries `/data/core4d/*` and
  `!/data/core4d/index.md`, `scripts/core4d/index.md`, and rows in `scripts/index.md`,
  `data/index.md` and `src/kinetic_augment/augmentations/index.md`.
- Add `scripts/core4d/index.md` and `data/core4d/index.md` to the AGENTS.md folder list.

Done when the tests pass, the alignment rule's result is in `metrics.json`, and 32 views and their
overlays exist.

## Task 2: Crops, MediaPipe landmarks and the full-body SMPL-X fit, scored against GT

`scripts/core4d/run_landmarks.py`:

- For each view, write the crop video `data/core4d/experiments/crops/<view>.mp4` from
  `core4d.crop_track`, plus `<view>_crop.json` with the per-frame crop boxes.
  - Size: the 95th percentile of the target's GT-projected joint box, plus a 25% margin, made
    square, and capped to the frame. Upscaling to at least 512 px is allowed.
  - Crop frames are video frames of that camera.
- Run the existing extractors on each crop video: `scripts/extract_hand_landmarks.py`
  (`extract_hands`) and `scripts/extract_face_landmarks.py` (`extract_face`).
- Map every image landmark back to full-frame normalised coordinates. Save
  `data/core4d/experiments/landmarks/<view>_RGB_hands.npz` and `<view>_RGB_face.npz`. They must use
  the same formats `etri.load_etri_inputs` reads, with width 1920 and height 1080.
- **Wrong-person check.** Per frame, compare the MediaPipe pose image landmarks (shoulders, elbows,
  wrists, hips) with both people's GT projections. Flag frames closer to the other person.
  - Report the rate per view.
  - Flagged frames are excluded from scoring and their count is reported.

`scripts/core4d/body_fit.py` (main venv):

- Fit every view with the existing full-body path (`etri.build_etri_clip(inputs, models,
  body="full")` and `body="arms"`). Write
  `data/core4d/experiments/body/<view>_full.npz` with `etri.save_cache`.
- Score both modes against GT on the comparison frames: root-relative MPJPE and PA-MPJPE per group
  and pooled. Also score the raw MediaPipe world landmarks with the same metrics, mapping MediaPipe
  pose indices to the matching SMPL-X joints (shoulders, elbows, wrists, hips, knees, ankles). That
  is the input's own error floor.
- **Body corrections B1–B3.** Apply each to the full-mode fit and score it against GT. Reuse the
  apply functions and settings of `scripts/adl_objects/body_corrections.py`; factor them into
  `body_fix.py` if needed.
  - B1: one-euro, and Savitzky–Golay.
  - B2: head clamp.
  - B3: floor pin.
- **B3 extra check:** compare foot skate under GT stance with the GT feet's own skate. The GT stance
  frames are the GT foot joints moving less than 2 cm/s.
- **Verdicts:**
  - A correction `works` if pooled root-relative MPJPE does not rise by more than 1 mm and its own
    target improves. The targets are acceleration error vs GT (B1), head-group error (B2) and foot
    skate error vs GT (B3).
  - It `fails` if MPJPE rises by more than 3 mm or the target does not improve.
  - Otherwise it is `needs owner review`.
- **Review MP4s:** one per correction, for the 2 views with the largest effect: GT mesh beside the
  fit with and without the correction, projected into the camera image.
- Also report whether the ETRI arm bar check (full vs arms median arm error ≤ 10 mm worse) holds on
  CORE4D, and give the arm error against GT for both modes.

## Task 3: Hands23, depth maps and object localisation O1–O4 against GT masks

- Run `scripts/run_hands23.py`'s detector on each crop video (stride 1; stride 2 if total wall time
  would exceed 3 h; record which). Map the boxes to full-frame normalised coordinates and write
  `data/core4d/experiments/hands23/<view>_RGB_hands23.json` in the ETRI JSON format.
- Run Depth Anything V2 small on the full camera frames of each view at 480×270. Write
  `data/core4d/experiments/depth/<view>_depth.npz` in the format of
  `scripts/adl_objects/depth_maps.py`.
- `scripts/core4d/object_tracks.py` (`.venv-objects`) builds O1, O2, O3 and O4 per view.
  - Use exactly the logic and settings of `scripts/adl_objects/object_tracks.py`. Import or factor
    out its functions rather than copying them.
  - The person box comes from the full-frame MediaPipe pose.
- Score each method against GT on the mask frames:
  - per-frame IoU with the GT object mask (O3 and O4 masks; O1 and O2 boxes vs the GT box), as the
    median and the fraction of frames with IoU ≥ 0.5;
  - recall: the fraction of frames where the object is visible (more than 500 GT pixels at 1080p)
    and the method has an output;
  - false-output rate: output when the object is not visible;
  - **GT body leak**: the fraction of the method's mask pixels on GT person pixels of either
    person.
  - Also score the ETRI proxy leak metric (from the fitted silhouette) against the GT leak, as the
    correlation over frames. Did the proxy measure what it claimed?
- **Verdicts:**
  - `works`: median IoU ≥ 0.5 and recall ≥ 0.6.
  - `fails`: median IoU < 0.3 or recall < 0.3.
  - Otherwise `needs owner review`.
- Write the metrics and review MP4s under `data/core4d/experiments/objects/`. The MP4s show the GT
  mask outline and each method's output, for the 3 best and 3 worst views.

## Task 4: 3D object representations R1–R4 and depth alignment against the GT object pose

`scripts/core4d/object_3d.py` (main venv) reuses `object3d.py` and the logic of
`scripts/adl_objects/object_3d.py`. It builds R1–R4 per view from the Task 2 fit, the Task 3
O4 masks (O3 as fallback) and the depth maps.

- **Depth alignment, separating the error sources.** Fit Depth Anything inverse depth to depth in
  three ways:
  - (a) the fitted body's depth, as on ETRI;
  - (b) the GT body depth: GT SMPL-X vertices in the camera frame, rendered as a z-buffer at
    480×270;
  - (c) on (b), also try the metric form `z = 1 / (a·inv + b)`.
  - Report the gain over a constant baseline for each, as on ETRI. This says whether the ETRI
    failure came from Depth Anything or from the fitted body depth.
- **Object position error:** the distance from each representation's object centre to the GT
  object centre in the camera frame (mm), as the median and 90th percentile.
  - R1: the hand-anchored point.
  - R2: the centroid of the lifted cloud.
  - R3: the box or cylinder centre.
  - R4: the predicted centre.
  - Compare it root-relative too: subtract the mid-hip point of the fit and of GT from each, because
    the fit has no metric root.
- **R3 size error:** the R3 box dimensions (sorted) against the GT extents (sorted), as relative
  error.
- **R4 rigidity test (now testable):** GT objects are rigid. Compare the R4 hand-relative pose
  stability with the GT hand-to-object relative pose over contact windows, using GT wrist joints and
  GT object poses. Report how much drift R4 shows against GT's drift. GT's drift should be near 0
  for a firm grasp.
- **Verdicts:**
  - `works`: median root-relative centre error ≤ 150 mm and (R3) median size error ≤ 30%.
  - `fails`: median error > 300 mm.
  - Otherwise `needs owner review`.
- Write the metrics, turntable JPEGs (GT box in green, method in red) and MP4s for 4 views under
  `data/core4d/experiments/objects3d/`.

## Task 5: Contact methods C1–C4 against GT contact

`scripts/core4d/contact_methods.py` (main venv) uses exactly the methods and settings of
`scripts/adl_objects/contact_methods.py`: C1, C1-any, C2, C3, C3-3D, C4 and C4-alt. Import or
factor them out; don't copy. They are computed per view, per target-person hand and per frame.

- Score each against GT contact at 2 cm, on the comparison frames, excluding wrong-person frames:
  - precision, recall, F1 and Cohen's κ vs GT;
  - window-level IoU: GT windows vs method windows after the method's own hysteresis;
  - onset and offset timing error, in frames, for matched windows.
- **Sweeps:** the C3 image threshold, and the GT threshold (1, 2, 3, 5 cm), to show sensitivity.
- **Hands23 classes:** report the confusion of Hands23 contact classes against GT contact. Does
  `object_contact` fire, and does the "other person" class fire when the hand holds the shared
  object?
- **Verdicts:**
  - `works`: F1 ≥ 0.7 and κ ≥ 0.5.
  - `fails`: F1 < 0.4.
  - Otherwise `needs owner review`.
- Write the metrics, timeline PNGs (GT row plus each method's row) for every view, and 6-second MP4s
  for the 4 most disputed views under `data/core4d/experiments/contact/`.

## Task 6: Write-up, ETRI comparison and owner review pack

- Write `docs/CORE4D_Ground_Truth_Validation.md`:
  - the data and the caveats: two people, large objects, oracle crop, about 15 fps, CC BY 4.0;
  - the alignment check result;
  - per experiment, a table of the numbers and verdicts;
  - a section **"What changes for the ETRI verdicts"**: for each of O-1, O-2, B-1, R-1 and C-1 and
    the arm bar, whether the GT result confirms, overturns or leaves open the ETRI conclusion, and
    why;
  - a short recommended method stack for objects, contact and body correction, with the numbers
    behind each choice.
- **Owner review pack:** `data/core4d/experiments/review/index.md`, listing each
  `needs owner review` item with its media path, what to look at and the question to answer. Items
  where GT itself looks wrong in the overlays also go here.
- Add the doc to `docs/index.md`. Update `scripts/core4d/index.md` and `data/core4d/index.md`.
- Every number in the doc must come from a `metrics.json`. Cite the file.
