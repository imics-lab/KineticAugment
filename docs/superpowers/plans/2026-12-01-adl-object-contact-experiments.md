# ADL object, contact and body-correction experiments: plan

Spec: none separate. The owner's request (2026-12-01) is the authority: "find many ways to model the
objects and run experiments to check which methods are the best, and which don't work"; methods for
object modelling, contact modelling, error correction and representing SMPL-X points; visualisations the
owner rates as good or bad when numbers do not settle it. The owner approved two new models in an
experiments-only venv: SAM 2.1 small and Depth Anything V2 small.

Branch `feat/adl-full-body` (worktree `.claude/worktrees/adl-full-body`). Builds on the full-body
SMPL-X fit (`docs/ETRI_Full_Body_Round_Trip.md`).

## Global Constraints

- Data: the four ETRI sample clips `1, 10, 24, 29`.
  - Video: `data/etri_activity3d/raw/sample/videos/<n>_RGB.mp4`, 1920×1080, 29.97 fps.
  - Hands23: `data/etri_activity3d/hands23/<n>_RGB_hands23.json`, stride 1, one entry per video frame
    (or null). Each hand record has `box` (normalised `[x0, y0, x1, y1]`), `side` (`left`/`right`),
    `score`, `contact` (`no_contact`, `object_contact`, `other_person_contact`, …), `grasp`, `obj_box`
    (normalised, or null), `obj_score`.
  - Full-body fit cache: `data/etri_activity3d/cache/<n>_full.npz`, with keys `rotations (T,55,3)`,
    `transl (T,3)`, `betas (300,)`, `body_ok (T,)`, `hand_valid (T,2)`, `fps`, `frames (T,)` (source
    frame index per row), `camera_scale (2,)`, `camera_offset (T,2)`, `camera_frame_scale (T,)`,
    `pose_world (T,33,3)`, `pose_image (T,33,2)`, `contact_windows_json`. All four clips have rows equal
    to source frames.
  - World frame: MediaPipe world, metres, y down, camera looking along +z. Normalised image point =
    `camera_scale * camera_frame_scale[t] * world[..., :2] + camera_offset[t]`; multiply by
    (1920, 1080) for pixels.
  - Mesh: `skeleton = load_face_models("models").skeleton`
    (`kinetic_augment.body_model.face_pipeline`), then
    `pose_mesh(skeleton, rotations[t], betas, transl[t])` (`kinetic_augment.body_model.assembly`), which
    returns `.vertices (10475,3)` and `.joints (55,3)`. Faces: `skeleton.model.faces`.
- Outputs (generated, never committed) go under `data/etri_activity3d/experiments/<area>/`. Each
  experiment writes a `metrics.json` and the review media it makes.
- Code:
  - Experiment scripts go in `scripts/adl_objects/`, which needs an `index.md`.
  - Reusable, model-free logic goes in `src/kinetic_augment/augmentations/objects.py`, with pytest
    tests in `tests/test_objects.py`, and must run under the main `.venv`.
  - Scripts that need SAM 2 or Depth Anything run under `.venv-objects` and are not imported by tests.
- Main venv: `PYTHONPATH=src .venv/bin/python`. Tests: `PYTHONPATH=src .venv/bin/python -m pytest tests/`;
  the full suite must stay green (currently 898 passed, 1 xfailed).
- Conventions:
  - Python ≥ 3.9. Black at 100 columns, run only on new or changed files you pass explicitly.
  - No new dependency in `pyproject.toml`.
  - Update the nearest `index.md` for every added file.
  - Commit messages end with no AI attribution line.
- Licensed or downloaded weights go under `models/` (gitignored) and are never committed.
- Every experiment states, in its `metrics.json`, which methods it compared, the numbers, and a one-line
  verdict per method: `works`, `fails` or `needs owner review`, with the reason.

## Task 1: Experiment environment and weights

Create `.venv-objects` in the MAIN checkout (`/Users/bemnetbeshah/Workspace/cv-research/KineticAugment/.venv-objects`)
with Python 3.11, and symlink it into the worktree as `.venv-objects`.
- Install `torch`, `torchvision`, `numpy`, `opencv-python`, `pillow`, `transformers`, and SAM 2 (the
  `sam2` package from `git+https://github.com/facebookresearch/sam2.git`, with
  `SAM2_BUILD_CUDA=0`). Also install the repo with `pip install -e .` so `kinetic_augment` imports.
- Download `sam2.1_hiera_small.pt` from
  `https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt` into the main
  checkout's `models/sam2/`.
- Download the Hugging Face snapshot `depth-anything/Depth-Anything-V2-Small-hf` into
  `models/depth_anything_v2_small/`.
- The worktree's `models` is already a symlink to the main checkout's `models/`; check that.
- Add `/.venv-objects` to `.gitignore`.
- Add `models/sam2/index.md` and `models/depth_anything_v2_small/index.md`. Track them with negation
  rules, the way `models/.gitignore` already does for other index files. Update `models/index.md` and
  `models/README.md` with source, licence (Apache-2.0 for both) and size.
- Smoke test, writing `scripts/adl_objects/check_env.py`:
  - load the SAM 2.1 small video predictor on `mps`, falling back to `cpu`;
  - run Depth Anything V2 small on one frame of clip 1;
  - print the device, the depth map shape and the time per frame.
- Create `scripts/adl_objects/index.md` and add the folder to `scripts/index.md` and to `AGENTS.md`'s
  folder list.
- Done when `.venv-objects/bin/python scripts/adl_objects/check_env.py` runs cleanly. Commit the
  `.gitignore`, index, README and script changes.

## Task 2: Object masks and box tracks (object localisation, methods O1 to O3)

Script `scripts/adl_objects/object_tracks.py` (runs in `.venv-objects`). For each clip, build per-hand
object tracks from Hands23 and compare three localisation methods:
- **O1, raw Hands23 box:** the `obj_box` of a hand, on frames where it is present.
- **O2, filled box track:** O1 with gaps of ≤ 15 frames filled by linear interpolation of the box
  corners, then smoothed by a centred moving average of 5 frames. Gaps over 15 frames split the track.
- **O3, SAM 2 masks:**
  - A track is a maximal run of O2 frames per hand.
  - Prompt the SAM 2.1 small video predictor with the O1 box on the first frame of the track, re-prompt
    on every 10th O1 frame, and propagate through the track.
  - Frames are resized so the long side is 1024.
  - Save the masks at 1/4 resolution (480×270) as packed bits.
- Pure helpers (interpolation, smoothing, box IoU, mask-to-box, jitter) go in
  `src/kinetic_augment/augmentations/objects.py`, with tests.
- Metrics per clip, method and hand:
  - coverage: frames located ÷ frames in Hands23 `object_contact` for that hand;
  - mean IoU between O3's mask box and O1's box on O1 frames;
  - jitter: median frame-to-frame acceleration of the box centre, in pixels per frame squared;
  - mask area coefficient of variation within each track.
- Output: `data/etri_activity3d/experiments/objects/<n>_tracks.npz` and `metrics.json`.
- Review media: for each clip, one MP4 crop that follows the person, at most 20 s, 2× speed allowed,
  1280 px wide, H.264 yuv420p, faststart. It shows O1 box (red), O2 box (yellow) and O3 mask (green,
  translucent) with a legend. Write it to `data/etri_activity3d/experiments/objects/review/`.

## Task 3: Per-frame depth (input for 3D lifting)

Script `scripts/adl_objects/depth_maps.py` (runs in `.venv-objects`).
- Run Depth Anything V2 small on every frame of each clip at its default input size.
- Save relative inverse depth at 1/4 resolution (480×270) as float16 in
  `data/etri_activity3d/experiments/depth/<n>_depth.npz`, with key `inv_depth (T,270,480)`.
- Record seconds per frame in `metrics.json`.
- Review media: for each clip, a JPEG of 3 frames, each shown beside its colour-mapped depth.

## Task 4: Body error corrections (methods B1 to B3)

The renders showed three faults: the head sinks into the chest when the person bends (clip 24), the feet
float or slide, and the frame-to-frame jitter. Script `scripts/adl_objects/body_corrections.py` (main
`.venv`), working from the cache, with reusable logic in `objects.py` or a new
`src/kinetic_augment/augmentations/body_fix.py` (tests in `tests/test_body_fix.py`).
- **B1, temporal smoothing:**
  - Convert each joint's axis-angle to a quaternion, make the signs continuous, and apply a one-euro
    filter (min_cutoff 1.0 Hz, beta 0.3) and a Savitzky-Golay filter (window 9, order 2).
  - Smooth `transl` the same way.
  - Compare raw, one-euro and Savitzky-Golay.
- **B2, head clamp:**
  - Limit the neck (joint 12) and head (joint 15) rotation relative to the spine3 parent to a
    plausible cone (neck ≤ 45° from rest, head ≤ 50°).
  - Swing-twist decompose and clamp the swing angle.
  - Report how many frames the clamp touches and whether the head then leaves the chest. The test: the
    head joint should sit above the shoulders' midpoint along the spine3 up axis.
- **B3, foot pinning:**
  - Estimate a floor plane by a RANSAC fit to the lowest foot joints (7, 8, 10, 11) over the clip.
  - Detect stance frames by foot speed < 0.1 m/s and height within 3 cm of the floor.
  - On stance runs, hold the foot's world position by adjusting `transl` (the whole body, averaged over
    both feet when both are in stance).
  - Report foot skate (mm/frame during stance) and penetration below the floor, before and after.
- Metrics for every variant:
  - pose-landmark round-trip error against the input pose, with rows 11–16 arms and 23–32 legs, in
    world mm and image px:
    - Rebuild the `ClipData` with `etri.build_etri_clip(etri.load_etri_inputs(n), models, "full")`.
    - Replace its rotations and transl with `clip.replace(...)`.
    - Run `build_outputs(clip, skeleton)`, then `etri.round_trip_errors`.
  - jitter: mean joint acceleration in m/s²;
  - foot skate and floor penetration.
  - Verdicts per method.
- Review media: one MP4 per clip at 1280 px, which shows the raw fit and the corrected fit (all three
  corrections stacked) side by side as meshes over the video, using the drawing approach of
  `scripts/view_body_hand_round_trip.py:draw_mesh`. Also a JPEG of the worst head frame in clip 24
  before and after B2.

## Task 5: 3D object representations (methods R1 to R4)

Depends on Tasks 2 and 3. Script `scripts/adl_objects/object_3d.py` (main `.venv`; reads the npz files
only). For every O3 track:
- **Depth alignment:** per frame, fit the scale and shift that map Depth Anything's inverse depth to the
  SMPL-X body's metric depth:
  - Use body vertices that project inside the person and are front-facing.
  - Least squares on inverse depth `1/z_body ≈ a·inv + b`, with a robust Huber or RANSAC loss.
  - Report the residual.
- **R1, hand-anchored point:** the object is a point at a fixed offset in the grasping hand's wrist
  frame, set from the median over the first 5 frames of the contact. This is the "carried along" model.
- **R2, depth-lifted point cloud:** the O3 mask pixels back-projected with the aligned depth through the
  weak camera (normalised image point → world x, y; depth → z). Gives a centroid and an extent per frame.
- **R3, oriented primitive:** a PCA-oriented box fitted to the R2 cloud, plus a cylinder alternative,
  both smoothed over the track.
- **R4, hand-relative rigid pose:** express R2's centroid and principal axes in the wrist frame. During
  the grasp, a rigid grasp means a constant relative pose.
- Metrics:
  - the depth alignment residual;
  - R1 vs R2 centroid distance over the track (how far the rigid-carry assumption is from what the
    depth sees);
  - R4 in-grasp rigidity: the standard deviation of relative translation in mm and of rotation in
    degrees;
  - R3 reprojection IoU against the O3 mask;
  - temporal jitter of each.
  - Verdicts.
- Review media: an MP4 per clip that overlays the body mesh, R1 (a sphere) and R3 (a wireframe box)
  on the video. Also a 3D turntable JPEG strip of one grasp per clip, showing the body mesh with R2 points
  and the R3 box.

## Task 6: Contact detection (methods C1 to C4)

Depends on Task 5. Script `scripts/adl_objects/contact_methods.py` (main `.venv`). Per clip, hand and
frame, compute a contact signal with:
- **C1, Hands23 + hysteresis:** the current `ClipData.contact.windows` from the cache.
- **C2, 2D overlap:** the fraction of the hand box (Hands23 `box`) covered by the O3 mask
  (or the O2 box when there is no mask) > 0.2.
- **C3, 3D proximity:** the minimum distance from the SMPL-X hand vertices to the R2 point cloud
  < 3 cm. Hand vertices: vertices whose largest skinning weight
  (`skeleton.model.lbs_weights`) is on a wrist or finger joint of that side (20/21 and 25–54).
- **C4, fused:** majority vote of C1–C3 per frame, then the same window hysteresis as `contact.py`.
- Put the frame-wise logic in `objects.py`, with tests.
- Metrics:
  - pairwise agreement (Cohen's κ) between methods;
  - window counts and mean lengths;
  - fraction of frames where the methods disagree.
- If `data/etri_activity3d/contact_labels/<n>_contact_labels.json` exists, use it for precision, recall
  and F1 per method. It does not exist yet, so mark the comparison `needs owner review`.
- Review media: per clip, a timeline PNG of the four methods' contact bars over time (rows C1 to C4,
  per hand). Also an MP4 of the most disputed 6 s, with the hand box, the object mask and the per-method
  contact flags drawn as text.

## Task 7: Owner review pack and write-up

Gather the review media from Tasks 2–6 into
`data/etri_activity3d/experiments/review/` with a numbered index.
- Each item has an ID (e.g. `O-1`), the question the owner should answer (good or bad, and why), and
  what to look at.
- Write `docs/ETRI_Object_Contact_Experiments.md`:
  - methods tried per area, numbers, verdicts (`works` / `fails` / `needs owner review`) and the
    owner-review questions;
  - a closing "what to use" recommendation per area.
- Link it from `docs/index.md`.
