# ETRI object, depth, contact and body-correction experiments

Plan: `docs/superpowers/plans/2026-12-01-adl-object-contact-experiments.md`. Scripts: `scripts/adl_objects/`. Media and metrics are gitignored under `data/etri_activity3d/experiments/`; the review pack index is `data/etri_activity3d/experiments/review/index.md`.

## What was tried and why

The ADL work needs objects and contact, not only bodies. The question was: can we find the held object, put it in 3D, and say when the hand touches it, using only the RGB clip, MediaPipe, Hands23 and the SMPL-X fit? We ran five groups of experiments on four ETRI clips: 1 (eating with a fork), 10 (standing, seen in a mirror), 24 (kneeling, wiping with a cloth) and 29 (laundry on a rack). Object localisation (O1 to O4), per-frame depth, 3D object representations (R1 to R4), contact detection (C1 to C4) and body error corrections (B1 to B3). No ground-truth labels exist for objects or contact. So almost nothing can be called correct, only consistent or inconsistent. Verdicts use three labels: `works`, `fails`, `needs owner review`. Numbers are from the latest fix round of each task report.

## Object localisation (O1 to O4)

Method summary.

| Method | What it is |
|---|---|
| O1 | Hands23 `obj_box` on frames where the hand is in object contact |
| O2 | O1 boxes filled across gaps, smoothed, split into tracks (a track is cut when box area changes more than 4x or the centre jumps more than 1.5 diagonals) |
| O3 | SAM 2.1 small masks prompted with O1 boxes (first frame of each 250-frame chunk, then every 10th O1 frame) |
| O4 | O3 on person-filtered boxes, plus negative points on the body joints |

Person filter: an O1 box is "person-like" if its IoU with the person box is above 0.5 or its area is above 40% of it. Body leak is the share of mask area inside the SMPL-X silhouette.

Key numbers (latest round, pooled over clips and hands):

- Person-like O1 boxes: 0.81 of left-hand frames in clip 1, 0.72 (clip 10 right), 0.53 (24 right), 0.68 and 0.66 (clip 29).
- O2 cuts box-centre jitter by about 5 to 100x against O1 (clip 10 left 85.96 to 1.48 px/frame^2), but splitting raises the track count (clip 24 left 5 to 35, clip 29 left 6 to 53).
- Leak pooled: O3 0.47, O4 0.26. Coverage pooled: O3 0.99, O4 0.58. On the 1005 frames where both have a mask: leak 0.27 against 0.23. Most of O4's leak drop is mechanical: it drops person-like frames.
- A legitimately held object in front of the torso lies inside the silhouette (clip 1 leak 0.56 to 0.68 even for O4). Leak is relative, not absolute.

| Method | Verdict | Reason |
|---|---|---|
| O1 | fails | Often the whole person (see cross-cutting findings); `needs owner review` only on clips 24 left and 1 right |
| O2 | fails | Smooth, but it smooths wrong boxes; 32 to 53 tracks on clip 29; track ids are not object identities |
| O3 | needs owner review (fails on clip 1) | Full coverage (0.95 to 1.00). Per clip: `fails` on clip 1 left and right (body leak 0.65 and 0.71; clip 1 is the only rigid-object clip); `needs owner review` on clips 24 and 29 (leak 0.22 to 0.42, it climbs the forearm or leg) and on clip 10, which is forced to review (mirror reflection: the mask sits on the reflection, outside the body silhouette, so leak is trivially 0 and no label is trusted) |
| O4 | needs owner review (fails on clips 1 and 29) | Compact blobs where it fires. Per clip: `fails` on clip 1 left and right (leak 0.56 and 0.68, IoU vs O1 0.45 and 0.62) and on clip 29 left and right (coverage 0.48 and 0.44); `needs owner review` on clip 24 (coverage 0.93 left, 0.56 right) and on clip 10, forced to review (mirror reflection: leak trivially 0; the earlier `works` on clip 10 right rested on that zero leak) |

Every clip 10 object verdict (O1 to O4) is forced to `needs owner review` with the caveat "mirror reflection: leak trivially 0" (`apply_mirror_rule` in `object_tracks.py`, re-applied to the saved metrics with `--reverdict-only`).

Owner questions: what is the object in clips 24 and 29 (cloth or wiped area; laundry on the rack or in hand), and are O4's masks the right kind of mask. See O-1, O-2.

## Depth

Depth Anything V2 small, per frame, raw relative inverse depth resized to 480x270 (`<n>_depth.npz`, float16). Run on mps at 0.37 to 0.44 s per frame (clips 1, 10, 24, 29: 62 s, 197 s, 162 s, 286 s). Per-frame median level is steady: relative change 0.0008 to 0.0039. This metric cannot see per-pixel flicker.

| Item | Verdict | Reason |
|---|---|---|
| Depth Anything V2 small, as a relative depth map | needs owner review | Layering looks plausible on clip 24 (floor near, wall and window far, person separated); judged by eye (D-1) |
| Depth Anything V2 small, aligned to the SMPL-X body | fails | See the next section: alignment fails on all four clips |

## 3D object representation (R1 to R4) and depth alignment

Alignment fits `z = a*inv_depth + b` per frame to the SMPL-X body z-buffer. R1 to R4:

| Method | What it is |
|---|---|
| R1 | A point carried in the grasping wrist's frame (constant offset), compared with R2 |
| R2 | Mask pixels back-projected with the aligned depth (a point cloud per frame) |
| R3 | Box (PCA axes) or cylinder fitted to the cloud, scored by reprojecting onto the mask |
| R4 | Rigid hand-relative pose of the object in the wrist frame, scored by how constant it stays |

Depth alignment (per-frame fit):

| Clip | Kept / frames | Wrong-sign slope | Relative residual | Constant-depth baseline | Gain | Verdict |
|---|---|---|---|---|---|---|
| 1 | 3 / 143 | 140 | 0.27 | 0.27 | 1% | fails |
| 10 | 434 / 493 | 59 | 0.19 | 0.19 | 3% | fails |
| 24 | 270 / 445 | 174 | 0.14 | 0.17 | 17% | fails |
| 29 | 480 / 680 | 200 | 0.17 | 0.17 | -1% | fails |

Residuals are 27 to 90 mm against body depth spans of 140 to 330 mm. The fit uses all body-silhouette pixels except the dilated O4 masks, so tables, chairs and held objects that lie inside the silhouette contaminate it. Clip 1 is seated at a table, with 140 of 143 frames having a wrong-sign slope. Occlusion is therefore a third cause of the failed alignment, next to the depth model's error and the fit's z error, and none of the three has been examined separately. A cheap follow-up: fit on upper-torso and face pixels only, which a table rarely covers. A single (a, b) per clip is no better (0.19, 0.36, 0.19 on clips 10, 24, 29). R2 clouds come out flat: z extent is 1 to 16% of the in-plane extent.

Reprojection IoU of R3 (O4 tracks): box 0.49 to 0.80, cylinder 0.50 to 0.58 (per-frame fit), against a mask-hull ceiling of 0.78 to 0.91. R3 jitter after smoothing is 1 to 12 mm (centre), against 26 to 67 mm for the raw R2 centroid.

R1 to R2 distance after the fix round (in-grasp frames, O4): clip 24 left 74 mm, right 93 mm; clip 29 left 128 mm, right 173 mm. A fixed world point is often closer (clip 29 right 64 mm). R4 translation std on O4 is 92 to 131 mm on clips 24 and 29, about the same as the world std of the same centroid.

| Method | Verdict | Reason |
|---|---|---|
| Depth alignment | fails | Gain over a constant depth is -1% to 17%; wrong-sign slopes on up to 98% of frames (clip 1) |
| R2 depth-lifted cloud | fails | Inherits the alignment; z not usable. x and y do not depend on depth and are fine |
| R3 box or cylinder | needs owner review (2D consistency check only) | The box is fitted to the back-projection of the mask's own pixels and re-projected onto the same mask, so a high IoU is expected by construction. At the 2D threshold it would read `works` on clip 1 left, 10, 24 and 29, but the clip 1 left result rests on 3 valid frames and on the cylinder (IoU 0.55; box 0.49), not the box. Frames below the minimum of 5 give `needs owner review`. IoU 0.49 to 0.80 (clips 24 and 29 0.64 to 0.67 with the box). Owner item R-1 is the real test |
| R1 hand-anchored point | needs owner review | Untestable: wrist rotation is unobserved, clip 10 is a mirror, R2 reference fails |
| R4 rigid hand-relative pose | needs owner review | Same three caveats; the objects are also deformable |

Note: the first Task 5 report said R1 and R4 `fail` on clips 24 and 29 and `work` on clip 10. The fix round replaced every R1 and R4 label with `needs owner review`, and this table follows the fix round.

## Contact (C1 to C4)

| Method | What it is |
|---|---|
| C1 | Hands23 object contact (OBJECT only, body contact excluded), per frame; windows from the cached hysteresis |
| C2 | Hand box overlaps the O4 mask (O2 box as a rare fallback) |
| C3 | Min image-plane (world x, y) distance from hand vertices to the O4 mask points is under 3 cm; C3-3D uses full 3D distance to the R2 cloud |
| C4 | Strict majority of C1, C2, C3, then hysteresis; C4-alt votes C1, C2, C3-3D |

Sides use the nearest pose wrist everywhere, because the Hands23 left/right label disagrees with the nearest wrist on 24% of detections (clip 24) and 19% (clip 29). These are per-detection rates; the per-track rate is lower (clip 24 right O4 tracks 0.31, clip 24 left 0.03, clip 29 left 0.19 and right 0.08).

Raw per-frame kappa against C1 (object), the primary view:

| Clip | Hand | C2 | C3 | C3-3D | C4 | C4-alt |
|---|---|---|---|---|---|---|
| 24 | left | 0.28 | 0.35 | 0.35 | 0.62 | 0.71 |
| 24 | right | 0.08 | 0.03 | -0.00 | 0.13 | 0.11 |
| 29 | left | 0.28 | 0.28 | 0.04 | 0.37 | 0.32 |
| 29 | right | 0.07 | 0.16 | 0.07 | 0.28 | 0.20 |

Note: C4 and C4-alt kappa against C1 is against one of their own voters, so it is inflated and not independent evidence.

Post-hysteresis kappa is lower (clip 24 left C4 0.38, clip 29 right C4 0.09). C1 object positive rates range 0.02 to 0.68 of frames on the four clips. C3 sensitivity: the positive rate barely moves from 1 to 5 cm (spread 0.00 to 0.07), and an overlap-only baseline (any hand vertex on a mask pixel) has kappa 0.91 to 1.00 with C3 wherever defined.

| Method | Verdict | Reason |
|---|---|---|
| C1 | needs owner review | Flickers per frame (Hands23); fires on the wrong object when the box is the person |
| C2 | needs owner review | Capped by track coverage: 50 of 143 frames have a mask in clip 1 left |
| C3 | needs owner review | Reduces to mask overlap; "largely redundant with C2" on clip 29 left (kappa 0.69) |
| C3-3D | needs owner review | Fires on fewer frames; the 3D depth is untrustworthy, so it adds noise |
| C4, C4-alt | needs owner review | Not an independent fusion: C2 and C3 share the same masks. Clip 1 left C4-alt drops to 0.21 as C3-3D is empty |

No label file exists, so no precision, recall or F1 are written. The label comparison path is written but untested on real labels. Owner questions: C-1, C-2.

## Body corrections (B1 to B3)

| Method | What it is |
|---|---|
| B1 | Temporal smoothing of the fitted pose: one-euro (1.0 Hz, beta 0.3) and Savitzky-Golay (window 9, order 2) |
| B2 | Head swing-twist clamp (neck 45 deg, head 50 deg) |
| B3 | Floor RANSAC and foot pinning on stance frames (ramp 15 frames, no vertical snap by default) |

Jitter (mean joint acceleration, m/s^2), raw to stacked (SG, B2, B3): clip 1 3.83 to 1.41, clip 10 5.59 to 2.57, clip 24 51.09 to 14.20, clip 29 20.75 to 5.99. Round-trip error cost: one-euro adds +5.0 mm (clip 10) to +26.9 mm (clip 24) in the worst group, SG adds up to +1 mm on clips 1 and 10 but +9.4 mm (24) and +13.5 mm (29). Hands on clip 29 go from 8.3 mm to 21.8 mm with SG. The error is measured against the noisy input, which penalises smoothing.

B2: only clip 24 has a sunk head. 21 of 445 frames touched; the head-above-shoulders minimum rises from 47 to 115 mm (rest 161 mm); worst group error +0.2 mm. Clip 29: 4 frames touched, none near the minimum.

B3 own-stance skate (mm/frame): clip 1 1.98 to 1.19, clip 10 2.32 to 1.17. Jitter rises 4 to 5% (clip 1 3.83 to 3.99, clip 10 5.59 to 5.89). Low-passing the correction brings jitter back to the raw value but removes the skate gain, so translation-only pinning cannot cut skate without raising jitter. Clips 24 and 29 have no stance frame (kneeling or moving feet); nothing to pin.

| Method | Verdict | Reason |
|---|---|---|
| B1 one-euro | needs owner review | Jitter down 75 to 82%, but lag costs +5 to +27 mm of round-trip error and the hands lose detail |
| B1 Savitzky-Golay | needs owner review | Jitter down 60 to 72%; clean on clips 1 and 10; +9 to +14 mm on 24 and 29 |
| B2 head clamp | needs owner review | Single-clip evidence (clip 24); the literal test (head above shoulders) was never failed even raw |
| B3 foot pin | needs owner review | Clip 10 and 1 skate falls, jitter +4 to +5%; no stance on 24 and 29 |
| Stacked | needs owner review | Jitter about 54 to 72% lower, but clip 29 hands +13.5 mm |

The smoothing filters also push legs through the floor in places (clip 10 max penetration 17 mm raw, 81 mm with one-euro, 83 mm with SG, 82 mm stacked). This rules out SG or stacked smoothing for clip 10 as-is, until the floor or the penetration is constrained. Questions: B-1, B-2.

## Cross-cutting findings

1. **Hands23 often returns the person as the object.** Person-like O1 boxes are 11% to 81% of O1 frames per hand (above). This is the main failure of O1 to O3 and of contact C1 and C2, and it is why O4 exists.
2. **The depth alignment fails, and MediaPipe world z is hip-centred.** The z used for the SMPL-X body is coarse, so aligning a monocular depth map to it gives a per-frame fit that explains nothing beyond a constant. The report cannot separate the Depth Anything error from the fit's z error. On clip 1 the correlation is even positive. R2 z should not be consumed.
3. **The wrist rotation is unobserved.** MediaPipe misses the hands on ETRI, so the cached local rotation of joints 20 and 21 is zero on nearly every grasp frame (hand_valid 0 to 8% on clips 10, 24, 29; the exception is clip 1 left, 91%). The wrist frame is then just the elbow chain. R1 and R4 cannot be judged until the hand orientation is observed.
4. **The objects are deformable.** A cloth being wiped and laundry on a rack are not rigid, so a rigid hand-relative pose (R4) is the wrong model. Only clip 1 (a fork) has a rigid object.
5. **Clip 10 is a mirror reflection.** Hands23 detects the mirrored hands, so object tracks sit on the reflection. Its R1 and R4 passes (world std 4 to 6 mm) are uninformative; its object-based contact results are meaningless. C1 is unaffected.
6. **C3 reduces to mask overlap.** Occlusion gives a near-0 mm image-plane distance: the median hand-to-object distance is 0.35 to 0.67 mm on 24 left, 29 left and 29 right (and 0.65 mm on clip 1 right). The exceptions are clip 24 right, 233.9 mm, and clip 1 left, 60.85 mm; clip 10 (a mirror clip) is also far off: left 488.5 mm, right 309.7 mm. The 1, 3 and 5 cm thresholds span only about 1 to 4 mask pixels (one 480x270 mask pixel is about 0.7 to 1.3 cm in world units), which partly explains why C3 equals overlap. So C3 cannot tell contact from overlap along the camera axis where the hand sits on the mask.

## What to use now

| Area | Recommendation | Caveat |
|---|---|---|
| Object localisation | O4 where it fires, and O2 as a coarse box; drop tracks under 5 frames; treat track ids as non-identity | Coverage 0.44 to 0.56 on clips 24 right and 29; the object definition is the owner's call (O-1) |
| Depth | Per-pixel Depth Anything depth as the 3D source is not validated | The alignment failed on all four clips, but occlusion by tables, chairs and held objects was never excluded; try an upper-torso and face fit first. Good as a qualitative relative map |
| 3D object | Keep x and y from the mask (depth-free), take z from the hand (wrist or hand mesh depth), treat R3 as a 2D-driven primitive; its reprojection IoU is circular and not a validation | No evidence about rigid objects; one rigid clip (clip 1) |
| Contact | Report C1 object windows and C2 side by side; do not fuse until labels exist | No labels; C4 is not validated; C3 adds little beyond overlap |
| Body corrections | Savitzky-Golay for clips with little hand motion; B2 clamp is cheap and safe where it fires; B3 only on stance clips | Smoothing cost on hands (clip 29 +13 mm); a per-group choice (body smoothed, fingers left alone) is untested |

## What would settle the open questions

| Question | What settles it |
|---|---|
| Which contact method is right | Owner contact labels: frame ranges for hand-on-object on clips 24 and 29 (and 1 for the fork). The code compares C1 and C4 windows and frame-wise precision, recall, F1 as soon as a label file exists |
| Is the SMPL-X depth right | The ETRI Kinect v2 skeletons (below) as a metric 3D reference for the fit's z; this would also tell whether Depth Anything or the fit z is at fault |
| Do rigid objects work | More clips and more rigid-object classes (cups, bottles, phones); only the fork in clip 1 is rigid, and its R-metrics have 0 to 3 valid frames |
| Whether a rigid carry holds | Observed wrist or hand orientation (hand pose on grasp frames) |
| Whether Hands23 side labels or the nearest wrist is right | More clips; the mismatch is 19 to 24% on clips 24 and 29 |

## Datasets

**ETRI access.** From ETRI's download guideline ([PDF, dated 2021-02](https://ai4robot.github.io/resources/etri-activity3d-guideline.pdf)): the full ETRI-Activity3D needs an account on ETRI's NANUM portal, a signed and scanned agreement uploaded per data post, and ETRI's approval. The posts are RGB (the PDF states 296.4 GB in 10 files, 10 subjects each, but the four parts it shows are 33.8, 36.5, 36.3 and 35.0 GB; the two do not reconcile, so no total is derived here), Depth map (4.1 TB in 100 files) and Skeleton+BodyIndex (64.1 GB in 4 files). Alternatively, ETRI will copy the data to a mailed external hard drive (4.44 TB for the full set). The owner is starting that process.

**Kinect skeletons.** From the [project page](https://ai4robot.github.io/etri-activity3d/): the dataset ships Kinect v2 3D skeletons (25 joints, CSV, 20.83 GB). That is body only: no fingers beyond hand-tip and thumb, and no face. It is useful as a metric 3D reference for checking the SMPL-X fit's depth.

**Alternatives** (`docs/augmentation-evidence/reports/ADL datasets with objects and 3D labels.md`): the top picks are ParaHome (home ADL, SMPL-X, object 6D pose, per-frame contact, open download; the README lists no RGB), Toyota Smarthome (real elderly ADL, RGB and 3D skeletons, no objects or contact) and BEHAVE (RGB-D, SMPL plus object plus contact, non-commercial; lab-ish carrying, not fine ADL).

## Limitations

From the controller rulings and the deferred review minors.

| Source | Limitation |
|---|---|
| Plan | No separate spec; the owner's 2026-12-01 request is the authority, so the rulings are provisional |
| Ruling R4 | Hands23 boxes are full-frame normalised, not crop-relative; the first run was killed and redone |
| Ruling R5 | O3 masks were kept after the failure check, not rerun; O4 (filter plus negative points) was added instead |
| Ruling R7 | O2 and O3 tracks are fragmented (clip 29: 53 tracks) and this is real; O4 is primary, tracks under 5 frames dropped, track ids are not identities; O3 is for comparison only |
| Ruling R8 | C3 uses image-plane distance as primary because R2 z is untrustworthy, so it over-detects contact for objects in front of or behind the hand |
| Objects | Leak exclusion covers only Hands23 hand boxes; pooled leak is area-weighted; the `_v1` mask reuse; chunk-boundary re-prompting doubles some prompts; O3 jitter is quantised at 1/4 resolution |
| Depth | float32 full-clip copy in the stability metric; CPU fallback load event drops the exception text; fallback never triggered in the real run |
| Body | Swing-only cone can exceed 45/50 combined; one-euro mixes units; the error against noisy input penalises smoothing; vertical snap is off by default; the 1.05 jitter gate is not disclosed in the report; stacked clip 10 penetration (82 mm against 17 mm raw) is unconstrained |
| 3D | The linearisation `z = a*inv + b` is assumed; the `a < 0` drop rule selects flattering frames (clip 1 keeps 3 of 143); flat clouds make R3's third axis arbitrary; R3 is judged in 2D |
| 3D | Hands23 side vs nearest wrist: a track uses the majority side, not per-frame switching; the per-track mismatch is 0.31 on clip 24 right (O4), against 24% per detection on clip 24 overall |
| Contact | No labels; kappa(C4, C1) is self-referential since C4 votes C1; the C3 sweep has no 0 cm row (it could never fire; the overlap baseline is the 0 cm case); the raw C1 uses `pose_observed` as a visibility proxy and differs from the cached windows by up to 9% of frames on clip 24; redundancy flag is keyed to C2 only |
| General | Four clips only; a single rigid object (clip 1); a mirror clip; no ground truth anywhere |

## Owner review items

Index with files and questions: `data/etri_activity3d/experiments/review/index.md`. All answers are pending.

| ID | Subject | Answer |
|---|---|---|
| O-1 | First-pass object tracks (O1, O2, O3), clips 24 and 29: is the cloth or the wiped area the object; laundry on the rack or in hand | pending |
| O-2 | O3 against O4 masks, clips 24 and 29: right kind of mask; is the draped garment the target | pending |
| O-3 | Clip 1 fork: do masks sit on the fork | pending |
| D-1 | Depth review frames, four clips: plausible layering | pending |
| B-1 | Clip 24 head clamp and raw against corrected: believable head; smoothing better or lagging | pending |
| B-2 | Clip 10 foot pinning: feet planted without a pull | pending |
| R-1 | Clip 24 turntable and objects3d: box tracks cloth in x and y | pending |
| C-1 | Clip 24 contact timeline and disputed clip: right hand on the cloth in the grey 6 s; flicker acceptable | pending |
| C-2 | Clip 29 contact timeline and disputed clip: which flags match | pending |

The media are gitignored. To regenerate (run from the repo root; the object and depth scripts need `.venv-objects` with SAM 2.1 small and Depth Anything V2 small weights in `models/`; the others use the main `.venv`):

| Step | Command |
|---|---|
| Hands23 detections | `scripts/run_hands23.py` (existing) |
| Body silhouettes | `PYTHONPATH=src .venv/bin/python scripts/adl_objects/body_silhouettes.py` |
| O1 to O4 tracks, masks, review MP4s | `PYTHONPATH=src .venv-objects/bin/python scripts/adl_objects/object_tracks.py` (about 62 min on mps) |
| Depth maps and review JPEGs | `.venv-objects/bin/python scripts/adl_objects/depth_maps.py` |
| Body corrections, MP4s, head JPEG | `PYTHONPATH=src .venv/bin/python scripts/adl_objects/body_corrections.py` |
| R1 to R4, alignment, turntables | `PYTHONPATH=src .venv/bin/python scripts/adl_objects/object_3d.py` |
| Contact C1 to C4, timelines, disputed MP4s | `PYTHONPATH=src .venv/bin/python scripts/adl_objects/contact_methods.py` (about 20 s) |
| Contact sheets (O-2, O-3) | `ffmpeg -i <objects review mp4> -vf "select='not(mod(n\,60))',scale=640:-2,tile=3x2" -frames:v 1 <out>.jpg` |

Then copy each file into `data/etri_activity3d/experiments/review/` with its ID prefix.
