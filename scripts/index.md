# scripts/

Run from the repo root.

| File | Description |
|---|---|
| `augment_trials.py` | Applies the Tier 1 augmentations (view, mirror, duration, arm joints, scale, uncentre, and all combined), drawn once per clip from the evidence ranges, through the SMPL-X body + MANO hand round trip; renders the meshes side by side and measures identity, bone lengths, wrist displacement, jitter and hands kept in frame |
| `audit_face_training.py` | Read-only synthetic, cache and optional fresh-fit probes supporting the V1.3 training-data audit; writes a separate JSON evidence file |
| `augment_face_trials.py` | Applies per-clip augmentations (yaw, mirror, scale, uncentre, arm pose, body shape, head turn, time warp) to the V1.3 body + hands + head pose, carries the observed face in the head frame, measures identity, face rigidity and hand-to-face distance, and renders one comparison video per clip |
| `build_generation_cache.py` | Caches MediaPipe landmarks (`<clip>_hands.npz`, the `HandClip` layout with pose world landmarks) for a folder of sign videos into `data/generation_cache/`, skipping clips already cached; `--videos` and `--out` override the defaults |
| `calibrate_checks.py` | Fits cached clips, calibrates the generate-check-fix limits on the calibration signers, measures held-out false positives and writes `configs/generation_limits.yaml` plus `data/generation_cache/calibration_report.json`; `--max-clips N` caps each side for a quick run |
| `build_lab_share.py` | Builds `dist/augmentation-lab.zip`, the offline Augmentation Lab (page, precomputed panes, meshes, frames) from the clip store; adds a missing clip from its video; the default third clip is a short one (at most 60 frames) |
| `convert_mano.py` | Converts licensed MANO .pkl files to chumpy-free .npz and fixes the left-hand shapedirs bug |
| `demo_week4.py` | Week-4 runs for the round-trip demo (imported by `export_round_trip_demo.py`): every ambitious-profile entry alone (time warp and frame drop once per mode) and the three profiles whole, written as `aug/<name>/` bundles with their draws, measures and source times, plus the `w4.base` original |
| `demo_smplx_augmentation.py` | Demo of SMPL-X-space augmentation (elbow bend, arm raise, body shape) via fit_body → edit → reconstruct_body; renders videos and measures each edit. Its clamps never pull an already out-of-range pose, so zero strength is the identity |
| `diagnose_residual.py` | Diagnoses round-trip error below the rigid-skeleton floor (MediaPipe non-rigidity) |
| `download_models.py` | Check SMPL-X model files (`--check`), fetch MediaPipe face assets (`--face`), print setup guidance |
| `evaluate_round_trip.py` | One-stop body + hand round-trip evaluation on any footage: extracts MediaPipe landmarks, scores SMPL-X body and MANO/SMPL-X hand round trips, writes a JSON report, optionally renders videos |
| `export_hand_variants.py` | Saves every clip's hands under both hand pipelines (one shape per track, with and without a per-frame scale) for a classifier comparison |
| `export_etri_viewer.py` | Exports ETRI sample clips (RGB + Kinect render videos, per-frame MediaPipe image landmarks as JSON, plus read-back landmarks and contact windows from the round-trip cache) for the `demo/etri_viewer/` side-by-side viewer |
| `export_adl_viewer.py` | Exports the CORE4D ground truth and every method's output (bodies, object estimates, contact, 2D overlays in crop coordinates, GT object meshes, 540 px crop videos); `--etri` adds the four ETRI clips (no ground truth, full-frame 2D, 960 px videos) to the git-ignored `demo/adl_viewer/data/` |
| `build_adl_compare.py` | Builds `demo/adl_viewer/data/compare.json` (git-ignored) for the methods comparison page from the CORE4D and ETRI `metrics.json` files; every number carries its `file#json.path` source; fails with a clear message when a required metrics file or key is missing |
| `run_etri_round_trip.py` | Runs the ETRI sample clips through the full-body and arms-mode round trips, caches the full-mode clip and writes the per-group error report (`data/etri_activity3d/{cache,report}/`, optional hand labels in `contact_labels/`) |
| `run_hands23.py` | Runs the Hands23 hand-object detector (hand boxes, side, contact state, grasp, held-object and second-object boxes) on a person crop of each ETRI frame; runs in `.venv-hands23` (setup in `external/index.md`); writes `data/etri_activity3d/hands23/` |
| `extract_hand_landmarks.py` | Extracts MediaPipe hand world and image landmarks with the paired pose and a geometric left/right assignment |
| `extract_face_landmarks.py` | Extracts MediaPipe FaceLandmarker landmarks, blendshapes and head matrix per frame, aligned frame-for-frame with `*_hands.npz` |
| `evaluate_face.py` | Runs the V1.3 phase-A gate over a landmark folder: runs the face pipeline per clip and reports every metric for hand-near-face frames and the rest |
| `export_round_trip_demo.py` | Exports one clip's full pose + hands + face round trip (MediaPipe → one SMPL-X per frame → MediaPipe read off the mesh), its errors and the image-space stream agreement for the `demo/round_trip/` viewer; `--smoothing` picks the settings (smoothing applied to the landmarks before fitting; default all, with jitter and how far smoothing moved the landmarks); `--augment` picks the Tier 1 augmentations written from the unsmoothed round trip for the augmentations page (default all; `--aug-draw` picks another of the clip's draws); `--week4` picks the week-4 runs (`demo_week4.py`, default all); `--sample N` takes the seeded 50-clip review order |
| `extract_face_features.py` | Writes versioned per-clip `_face_features.npz` archives with fitted geometry and reversible face streams; `--output-dir` selects the destination and `--depth-corrected` writes `_face_features_dc.npz` |
| `validate_face_integration.py` | Runs paired caches through the V1.3 pipeline or probes existing feature archives with multimodal/body-only classifiers, checks masks and re-posing, and writes JSON evidence separately |
| `extract_pose_only.py` | Spike (08925 head placement): runs the legacy MediaPipe `Pose` alone over one video and saves image/world landmarks, visibility and a validity mask to `<clip>_pose_only.npz` |
| `exp_head_placement.py` | Spike (08925 head placement): places the head three ways (neck at rest, ear-midpoint swing, 11-pose-face-point swing) on the pipeline's first-pass fit, measures residuals, head shift, hand-to-head distance and an independent Kabsch rotation; writes `<clip>_head_placement.npz`, mp4 and stills |
| `exp_frame_alignment.py` | O11 check across clips: per-frame world→image roll (2-D similarity, orthographic and 3-D fits), pose-face Kabsch vs R_head angle split into roll and swing, shoulder and eye-line tilts; prints the per-clip table behind `docs/O11_Frame_Alignment.md` |
| `extract_world_landmarks.py` | Extracts metric MediaPipe world landmarks and visibility, one MediaPipe instance per clip |
| `map_clip_glosses.py` | Maps every local WLASL clip to its gloss (from WLASL_v0.3.json) and marks whether it may be mirrored, using configs/mirror_blacklist.yaml; writes data/wlasl/clip_glosses.csv |
| `make_face_mirror.py` | Generates `src/kinetic_augment/augmentations/face_mirror.py` (the 478-point face mirror table) from the canonical face model by reflect-x Hungarian assignment |
| `measure_detector_agreement.py` | Measures how far MediaPipe's own landmarks move when one setting changes (context for the round trip) |
| `measure_hand_round_trip.py` | Measures the V1.2 hand round trip (MediaPipe hand → MANO / SMPL-X → landmarks) as an error ladder on the pilot clips |
| `measure_hand_scale_drift.py` | Measures how much of the hand round-trip error a per-frame scale about the wrist removes, and what MediaPipe's size drift follows |
| `measure_hand_dropout.py` | Measures real mid-clip hand-detection dropouts (interior run count, median / p90 / max length, run starts per detected hand-frame) over the cached round-trip hands |
| `measure_noise_floor.py` | Measures MediaPipe's frame-to-frame noise floor to set the round-trip error budget |
| `measure_round_trip.py` | Measures the shape-fitted identity round trip against the rigid-skeleton floor (the V1 gate), fitted and held out |
| `render_face_regions.py` | Renders the SMPL-X head-region segmentation (front and side views) to `docs/media/face_regions.png` for visual review (V1.3) |
| `run_standin_loop.py` | Runs the stand-in generate-check-fix loop (teacher and free modes, fixer A) on the held-out clips, writing per-clip outputs and logs plus `standin_report.json` with recall, MPJPE, jitter and Phase 1 target flags to `data/generation_cache/standin/`; `--max-clips N` for a quick run |
| `rollout_next_frame.py` | Free-running rollouts of the next-frame diffusion model on held-out clips, fitted and checked without a fixer next to the real clips; writes generated clips and `rollout_report.json` to `data/generation_cache/rollout/`; `--max-clips N` |
| `train_next_frame.py` | Trains the next-frame pose diffusion model on WLASL train clips of non-held-out signers (validation: WLASL val, same signers), writing `next_frame.pt` and `train_log.json` to `data/generation_cache/model/` |
| `study_shape_fit.py` | Reproduces the Step 10 shape-fit evidence: prior, identifiability, ladder, design sweeps, and adaptive IK |
| `view_body_hand_round_trip.py` | Renders one clip's stitched body (SMPL-X) + hand (MANO) round trip beside MediaPipe's 2-D output, with the SMPL-X body figure posed from the round-trip parameters |
| `view_face_round_trip.py` | Renders one clip's body + hands + face round trip (V1.3): MediaPipe 2-D with face landmarks, front and side views with the observed and SMPL-X face, nose and ears and hand-to-head lines, the posed SMPL-X mesh with the head tinted by region, error and hand-to-face distance strips; saves stills of the closest approach |
| `view_pose_face_proximity.py` | Spike (08925 head placement): renders hand-to-face proximity from pose-only landmarks (closest hand/face pair: 3-D, depth, image distance, CONTACT/NEAR) as video, front/side world views and a distance strip, plus stills |
| `view_proximity_round_trip.py` | Renders the hand-to-face proximity comparison video of a clip (V1.3): video with the projected SMPL-X head and per-hand readouts of image, original 3-D and depth-corrected 3-D distance, front and side views with original and corrected wrists, the corrected SMPL-X figure, and a strip of the three closest distances; saves stills where image near / corrected contact first occur |
| `view_round_trip.py` | Renders per-clip videos of the V1 round trip: input vs SMPL-X reconstruction, joints coloured by error, error-over-time strip |
| `visualize_hand_round_trip.py` | Fits the V1.2 hands on the pilot clips and draws how they are detected and how the MANO / SMPL-X round trip looks |
| `augment_week4_trials.py` | Week-4 visual trial: runs each enabled profile entry alone (probability 1) plus the whole profile on cached clips, renders one front-view panel per run over the base in grey, and writes the per-run draws, fallbacks and `report.measure` values to JSON |
| `adl_objects/` | Object and contact experiments on the ETRI activity clips (SAM 2, Depth Anything V2); runs in `.venv-objects`; see its `index.md` |
| `core4d/` | CORE4D ground-truth validation of the ETRI object, contact and body methods; see its `index.md` |
| `legacy/` | **Legacy.** Phase smoke scripts and old renderers |
| `index.md` | This index |
