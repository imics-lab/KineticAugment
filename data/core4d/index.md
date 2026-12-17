# data/core4d/

CORE4D-Real (Liu et al., "CORE4D: A 4D Human-Object-Human Interaction Dataset for Collaborative Object
REarrangement", CVPR 2025; CC BY 4.0), 16 sequences of two people carrying one large object, downloaded from
Hugging Face `leolyliu/CORE4D`. Everything here except this index is git-ignored.

| Item | Description |
|---|---|
| `sequences.json` | The 16 sequence ids `<date>/<seq>` (written when the download finished) |
| `action_labels.json` | Sequence id to action label |
| `<date>/<seq>/camera<c>/` | `color.mp4` (1920x1080, ~15 fps) and `timestamp.txt` for cameras 1 to 4 |
| `camera_parameters/<date>/` | Per-camera `intrinsic.json` and `extrinsic.txt` (camera-to-world 4x4) |
| `human_object_motions/<date>/<seq>/` | `person1_poses.npz`, `person2_poses.npz` (GT SMPL-X), `smooth_objposes.npy`, `object_metadata.json`, `aligned_frame_ids.txt` |
| `human_object_segmentations/<date>/<seq>/` | `camera<c>_mask.npz` (labels 0 background, 1 person 1, 2 person 2, 3 object; mask k is motion frame 3k) |
| `object_models/<category>/` | Object meshes `<name>_m.obj` in metres |
| `experiments/gt/` | Output of `scripts/core4d/build_gt.py`: `alignment.json`, `metrics.json`, `views.json`, `<date>_<seq>.npz` GT caches, `<view>.jpg` overlays |
| `experiments/crops/` | `<view>.mp4` oracle crop videos and `<view>_crop.json` per-frame boxes (`scripts/core4d/run_landmarks.py`) |
| `experiments/landmarks/` | `<view>_RGB_hands.npz`, `<view>_RGB_face.npz` (full-frame normalised, 1920x1080), `<view>_wrong_person.json`, `wrong_person.json` summary |
| `experiments/body/` | `<view>_full.npz`, `<view>_arms.npz` fit caches, `<view>_scores.pkl`, `metrics.json`, `review_b1.mp4 to review_b3.mp4` (`scripts/core4d/body_fit.py`) |
| `experiments/hands23/` | `<view>_RGB_hands23.json` Hands23 boxes (full-frame normalised, stride in each file) (`scripts/core4d/run_hands23.py`) |
| `experiments/depth/` | `<view>_depth.npz` (`inv_depth` (T,270,480) float16, `frames`) and `metrics.json` (`scripts/core4d/depth_maps.py`) |
| `experiments/objects/` | `<view>_body_sil.npz`, `<view>_tracks.npz` (O1 to O4), `metrics.json` (keys `pooled`, `pooled_by_set` all/contact/no_contact, per-view `by_set`, `owner_review`, `views_unranked`), `review_best_*.mp4`, `review_worst_*.mp4` (`scripts/core4d/object_*.py`) |
| `experiments/objects3d/` | `<view>_objects3d.npz` (dense per-frame arrays, keys `al_<a|b|c|bs|cs>_*` depth fits, `<var>_<side>_*` representations with var `o4fb` or `o3`, `gt_centre`, `gt_root`, `fit_root`, `gt_contact`, `gt_shift_px`), `<view>_objects3d.json` (per-track drift), `metrics.json` (adds `centre_error_decomposition` lateral/z split, `r4_drift.paired_tracks` and `ratio_is_upper_bound`, `depth_alignment.gt_registration_note`), `<view>_turntable.jpg`, `<view>_objects3d.mp4` for 4 views (`scripts/core4d/object_3d.py`) |
| `experiments/contact/` | `<view>_contact.npz` per-view flags (keys `<var>_raw_<method>`, `<var>_hyst_<method>`, `<var>_dist2d/3d`, `<var>_overlap`, `gt_dist`, `gt_h`, `h23_class`, `flagged`, var `o4fb` or `o3`), `metrics.json` (per method `windows.like_for_like|raw_runs|native_hysteresis`, `raw.low_kappa_warning`, top-level `low_kappa_warnings`, `hand_side_check`), `<view>_timeline.png` for every view, `<view>_disputed.mp4` for the 4 most disputed views (`scripts/core4d/contact_methods.py`) |
| `experiments/review/` | `index.md`: owner review pack for the CORE4D validation (one row per `needs owner review` item, open decision or doubtful GT case, with media paths and the question). Gitignored like the rest of this tree; write-up in `docs/CORE4D_Ground_Truth_Validation.md` |
| `experiments/logs/` | Run logs |
| `index.md` | This index |

## GT cache keys (`experiments/gt/<date>_<seq>.npz`)

T motion frames, M mask frames (`mask_frames[k] = 3k`), people ordered person 1, person 2, hands ordered
left, right, camera frame = OpenCV axes (x right, y down, z forward), metres.

| Key | Shape | Meaning |
|---|---|---|
| `obj_extents` | (3,) | Object box dimensions in the model frame |
| `obj_centre_model` | (3,) | Object box centre in the model frame |
| `obj_name`, `action` | () | Object name (e.g. `Box001`) and action label |
| `mask_frames` | (M,) | Motion frame of each mask |
| `contact_dist` | (T,2,2) | Min distance GT hand vertices to the 5 mm-densified object surface, [person, hand] |
| `c<c>_dropped` | () | True if camera c failed the alignment check (not used for views) |
| `c<c>_align_col`, `c<c>_align_offset` | () | Mapping used: video frame = `aligned_frame_ids[t, col] + offset` |
| `c<c>_video_frame` | (T,) | `color.mp4` frame per motion frame, -1 if unavailable |
| `c<c>_joints_cam` | (T,2,55,3) | GT joints in camera c's frame |
| `c<c>_joints_uv` | (T,2,55,2) | Projected joints, 1920x1080 pixels |
| `c<c>_obj_centre` | (T,3) | Object box centre in camera c's frame |
| `c<c>_obj_rot` | (T,3,3) | Object model-to-camera rotation |
| `c<c>_obj_box` | (M,4) | Tight box of mask label 3, x0 y0 x1 y1 normalised; NaN if under 100 px |
| `c<c>_mask_area` | (M,3) | Pixels of labels 1, 2, 3 at 1080p |

`experiments/gt/views.json`: list of `{id, sequence, camera, person (1 or 2), score, mean_mask_area_frac,
frac_joints_inside, n_mask_frames, n_mask_frames_inside, n_motion_frames, n_video_frames_mapped}`; the id is
`<date>_<seq>_c<c>_p<k>`.
