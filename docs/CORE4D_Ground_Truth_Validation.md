# CORE4D ground-truth validation of the ETRI object, contact and body methods

Plan: [`superpowers/plans/2026-12-06-core4d-ground-truth-validation.md`](superpowers/plans/2026-12-06-core4d-ground-truth-validation.md).
Scripts: [`../scripts/core4d/`](../scripts/core4d/index.md). Data, media and every `metrics.json` are gitignored under
`data/core4d/experiments/`. Owner review pack: `data/core4d/experiments/review/index.md` (also gitignored).
Reproducing (sequence list, view-selection rule, download and run order): [`../scripts/core4d/index.md`](../scripts/core4d/index.md#reproducing-the-sample).

The ETRI experiments ([`ETRI_Object_Contact_Experiments.md`](ETRI_Object_Contact_Experiments.md)) had no ground
truth, so nothing there could be called correct, only consistent. CORE4D has SMPL-X bodies, object poses, object
masks and hand-to-object distances for every frame. This document runs the same methods against that ground
truth (GT), says what each result is, and says what it does to the ETRI verdicts.

Every number below comes from one of five files. Each section names its file.

| Tag | File |
|---|---|
| GT | `data/core4d/experiments/gt/metrics.json` |
| BODY | `data/core4d/experiments/body/metrics.json` |
| OBJ | `data/core4d/experiments/objects/metrics.json` |
| 3D | `data/core4d/experiments/objects3d/metrics.json` |
| CON | `data/core4d/experiments/contact/metrics.json` |

## The data and its caveats

CORE4D-Real (Liu et al., "CORE4D: A 4D Human-Object-Human Interaction Dataset for Collaborative Object
REarrangement", CVPR 2025), licence CC BY 4.0. Cite the paper if any of this is published. 16 sequences, four
cameras each, 1920x1080 at about 15 fps (`data/core4d/index.md`).

What was scored (GT, BODY):

| Item | Value |
|---|---|
| Sequences | 16 |
| Views selected (2 per sequence) | 32 |
| Views scored | 31 (one view, `20231030_044_c2_p1`, is excluded: 198 of 199 frames are the wrong person) |
| Frames in the 32 views | 5320 |
| Frames scored for body error | 4498 (4667 unflagged, minus 169 with no usable MediaPipe output, presumed; the contact scores use 4666) |
| Frames flagged wrong-person | 653 (12.3%), in 10 of 32 views |

Caveats that matter for every table:

1. **Two people carry a large object.** This is not single-person fine ADL. The objects are large (boxes, boards and
   buckets). ETRI clips are one person with a fork, a cloth or laundry. The CORE4D object
   is rigid, which ETRI mostly lacked, but the target person often does not touch it.
2. **Oracle crop.** MediaPipe and Hands23 run on a crop cut around the GT person box (95th percentile box, 25%
   margin). A real pipeline would have to find the person first. All CORE4D numbers are therefore best-case
   for detection.
3. **Wrong person.** On some frames MediaPipe locks onto the partner. Three views are mostly the partner:
   `20231030_044_c2_p1` (198 of 199 frames), `20231003_2_007_c3_p2` (136 of 259), `20231018_088_c2_p2` (52 of 84)
   (BODY `views`). Flagged frames are excluded from every score.
4. **About 15 fps**, and object masks exist for every third motion frame (mask k is motion frame 3k).
5. **Two people, one object.** Hands23 sees the partner's hand on the same object. Contact GT is "target
   person's hand within 2 cm of the object surface" (CON `gt_threshold_m` 0.02).
6. **GT is not perfect.** The GT person silhouette overlaps the GT person mask with IoU 0.53 to 0.60, peaking
   at frame offset 0 (3D `depth_alignment.gt_registration_note`). That is registered, but it is mesh-versus-mask
   detail, not exact.

## Frame alignment check

Source: GT `alignment`. The camera video frame for motion frame t was assumed to be column c-1 of
`aligned_frame_ids`, offset 0. The check compares GT mask against the projected GT body over a +-40 frame scan.

| Item | Value |
|---|---|
| Camera pairs | 64 |
| Pairs where the hypothesis is within 2 frames and 0.02 IoU of the best | 63 |
| Needed by the rule | 56 |
| Result | holds |
| Dropped pair | `20231030/093` camera 3 |

Caveat in the file: several pairs have their best offset at the +-40 scan edge, so some passes rely on the
0.02 IoU tolerance. Later checks support the mapping independently: object-mask IoU and contact kappa both peak at
offset 0 (reviews of Tasks 3 to 5; those checks are in the task reviews, not in a `metrics.json`).

## Body: MediaPipe and the SMPL-X fit against GT

Source: BODY. Errors in mm, mean over all (frame, joint) samples of the 31 views. Three error types:
root-relative (hips removed), PA (similarity-aligned) and rotation-only (a per-frame rigid rotation removed,
no scale). P8 is shoulders, elbows, wrists, hips; P12 adds knees and ankles; P22 is the 22 body joints.

| Group (aligned on) | MediaPipe | arms mode | full mode |
|---|---|---|---|
| arms (P8) | 217 / 95 / 120 | 224 / 102 / 131 | 210 / 89 / 111 |
| pooled P8 | 177 / 93 / 108 | 176 / 98 / 112 | 165 / 88 / 98 |
| legs (P12) | 153 / 99 / 110 | n/a | 169 / 115 / 128 |
| pooled P12 | 185 / 110 / 130 | n/a | 190 / 115 / 138 |
| spine, head, feet (P22) | n/a | n/a | 113 / 66 / 69, 232 / 77 / 141, 339 / 156 / 225 |
| pooled P22 | n/a | n/a | 193 / 101 / 132 |

Each cell is root-relative / PA / rotation-only.

Reading:

- **The fit adds little.** Full mode gains 12 mm on pooled P8 root-relative (165 against 177) and loses
  5 mm on P12 (190 against 185). It does not reduce the error of its own input.
- **Most of the input error is global orientation, not pose.** Removing the per-frame rotation takes
  MediaPipe P8 from 177 to 108 mm, so up to about 69 mm is orientation (an oracle: the rotation is removed per frame using GT). The median rotation angle of MediaPipe world
  against GT is 22.9 degrees (range 10.8 to 44.3 over 31 views). Full mode is further off: 26.5 degrees.
- What remains (108 to 130 mm rotation-only, 93 to 110 mm PA) is the pose error of the input.
- Head and feet are the worst joints (232 and 339 mm root-relative), as they are least observed.

### Arm bar

The ETRI bar says full mode must not be more than 10 mm worse than arms mode on median arm error.

| Measured against | full median | arms median | delta | bar |
|---|---|---|---|---|
| The MediaPipe input (ETRI definition) | 28.0 mm | 15.2 mm | +12.8 mm | exceeded |
| GT (root-relative arm joints) | 182.3 mm | 196.6 mm | -14.4 mm (full better) | holds |

### Corrections B1 to B3

Rule: `works` if pooled P22 root-relative MPJPE does not rise more than 1 mm and the correction's own target
improves; `fails` if MPJPE rises more than 3 mm or the target does not improve.

| Correction | dMPJPE (mm) | Own target | Verdict |
|---|---|---|---|
| B1 one-euro | +0.18 | acceleration error vs GT 8.48 to 3.93 m/s^2 | works |
| B1 Savitzky-Golay | -1.02 | acceleration error vs GT 8.48 to 3.44 m/s^2 | works |
| B2 head clamp (touched 140 frames) | +0.00 | head error 232.37 to 232.38 mm | fails |
| B3 foot pin | 0.00 | skate error vs GT 17.78 to 17.10 mm/frame | works (nominal) |
| B3 foot pin, calibrated up vector | 0.00 | 17.78 to 17.11 mm/frame | works (nominal) |

- B3's MPJPE half is vacuous: it only edits translation, which root-relative MPJPE ignores. A gain of 0.7 mm
  out of 17.8 mm is not practical. The fit has no global translation (median spread 0.038 m), so its feet slide on
  walking frames, and the pin cannot fix that. The fit's stance detector finds 584 foot-frames, of which 295 are GT
  stance (GT has 884).
- B1 review media use views dominated by wrong-person frames, so their "large effect" (up to 71 mm) is
  smoothing across person switches. Do not read it as a smoothing result.

## Objects: O1 to O4 against GT masks

Source: OBJ. 31 views, 1715 mask frames (984 with a visible GT object, over 500 px). Verdict rule: `works` if
median IoU >= 0.5 and recall >= 0.6; `fails` if median IoU < 0.3 or recall < 0.3. IoU is over visible frames
with an output. O4 has 1565 frames because it drops wrong-person frames.

Methods are those of the ETRI doc: O1 Hands23 object box, O2 filled and smoothed boxes, O3 SAM 2.1 masks
prompted with O1 boxes, O4 O3 on person-filtered boxes plus negative points on the body.

Pooled, by frame set. "Contact" means the target's hand is within 2 cm of the GT object (688 mask frames,
378 visible). "No contact" is the other 1027 (606 visible).

| Set | Method | median IoU | frac IoU >= 0.5 | recall | false-output | GT body leak | verdict |
|---|---|---|---|---|---|---|---|
| all | O1 | 0.179 | 0.333 | 0.911 | 0.888 | | fails |
| all | O2 | 0.206 | 0.304 | 0.955 | 0.930 | | fails |
| all | O3 | 0.037 | 0.410 | 0.950 | 0.930 | 0.630 | fails |
| all | O4 | 0.000 | 0.248 | 0.750 | 0.819 | 0.466 | fails |
| contact | O1 | 0.633 | 0.601 | 0.947 | 0.855 | | works |
| contact | O2 | 0.597 | 0.570 | 0.984 | 0.900 | | works |
| contact | O3 | 0.850 | 0.732 | 0.976 | 0.900 | 0.358 | works |
| contact | O4 | 0.151 | 0.386 | 0.705 | 0.803 | 0.178 | fails |
| no contact | O1 | 0.005 | 0.154 | 0.888 | 0.912 | | fails |
| no contact | O2 | 0.039 | 0.130 | 0.937 | 0.952 | | fails |
| no contact | O3 | 0.000 | 0.200 | 0.934 | 0.952 | 0.809 | fails |
| no contact | O4 | 0.000 | 0.169 | 0.779 | 0.831 | 0.670 | fails |

Reading:

- The plan's verdict (all frames) is **fails for all four**. That verdict depends on which frames count: O1 to O3
  work when the target person touches the object and fail when they do not. They are hand-anchored, so they
  output something on nearly every frame (false-output 0.80 to 0.95 in every set). Which set the verdict
  should use is an owner decision (`owner_review` in the file; review pack item 1).
- **O4 fails in both subsets.** Under contact its IoU is 0.15 and recall 0.71. It leaks less (0.18 against 0.36
  for O3 on contact frames) because it throws away the object together with the body.
- Per-view O3 and O4 scores are bimodal (some views near 0, some high). The worst views are mostly ones where the
  object is carried by the partner (see `review_worst_1_*.mp4`; this reading is from the task report, not a metric).

Proxy leak. ETRI's body-leak proxy (mask area inside the fitted-body silhouette, target person only) was
checked against GT leak onto either person.

| Method | proxy mean | GT either-person mean | Pearson vs either person | Pearson vs target-only (hands excluded) |
|---|---|---|---|---|
| O3 | 0.20 | 0.45 | 0.61 | 0.81 |
| O4 | 0.09 | 0.38 | 0.17 | 0.61 |

In frames where GT leak is above 0.05, the proxy is under 0.02 in 293 of 951 (O3) and 362 of 729 (O4). The
proxy follows leak onto the target's own body but cannot see the partner, so it does not measure total
leakage.

## 3D objects and depth alignment: R1 to R4

Source: 3D. Two mask variants were run: `o4fb` (O4, with O3 as the per-frame fallback; 3890 O4 frames and 1743 O3
frames) and `o3` (O3 only). They differ by a few percent and never change a verdict; `o4fb` is shown.

### Depth alignment

Per-frame fit of Depth Anything V2 small to a body z-buffer, as in ETRI. Gain is the improvement of the median
relative residual over a constant-depth baseline. Common frames (2717) are those usable by all variants.
"Kept" is the share of 4666 unflagged frames with a correct-sign slope.

| Alignment | kept | gain on common frames | median residual (mm) |
|---|---|---|---|
| (a) fitted body, affine (ETRI) | 0.88 | 0.29 | 66.6 |
| (b) GT body, affine | 0.69 | 0.41 | 62.9 |
| (c) GT body, metric `1/(a*inv+b)` | 0.69 | 0.40 | 63.5 |

Reading: replacing the fitted body by the GT body lifts the gain only from 0.29 to 0.41, and a version with the GT
body shifted in time gives 0.36 (`b_shifted_gt_body_affine`), so the GT gain depends on how well the GT mesh sits on
the image (silhouette IoU 0.53 to 0.60). Even with GT z the gain is 0.36 to 0.41, so Depth Anything's relative depth
is clearly not affine-consistent with true depth on a person; the metric form is no better. For the ETRI question
of the depth model or the fit's z: the fit's z costs at most 0.07 to 0.12 of gain, and the depth model costs at
least as much (and likely more, since the GT figure is itself depressed by misregistration). The numbers do not
give a share.

### Centre error

Camera-frame GT object box centre, root-relative (mid-hip subtracted), median / p90, mm. The fit has no metric root,
so absolute errors (about 2.8 m for every method) only measure that offset. Verdict rule: `works` if median <= 150 mm
(and R3 size error <= 30%), `fails` if median > 300 mm. R1, R2 and R4 are judged on centre only.

| Rep | all (n 5633) | GT contact (n 2034) | no contact (n 3599) | Verdict |
|---|---|---|---|---|
| R1 hand-anchored point | 798 / 1475 | 544 / 922 | 948 / 1978 | fails |
| R2 mask lifted with depth | 723 / 1473 | 480 / 774 | 922 / 1923 | fails |
| R3 box centre | 695 / 1454 | 465 / 741 | 891 / 1884 | fails |
| R4 hand-relative rigid pose | 765 / 1519 | 507 / 834 | 944 / 1948 | fails |

R3 size error (sorted box dims against GT extents, median relative error): 0.62 all, 0.47 contact, 0.71 no contact;
the bar is 0.30. The `o3`-only variant gives the same picture (R3 684 / 464 mm; size 0.60 / 0.42).

Lateral against depth split (R3, `o4fb`, root-relative medians, mm):

| Set | lateral (x, y) | signed z (negative = nearer the camera) |
|---|---|---|
| all | 385 | -449 |
| contact | 221 | -351 |
| no contact | 582 | -547 |

On contact frames depth is the larger part of the error (351 mm of z against 221 mm lateral; 351 / (221 + 351) is
61%, a rough share, not a decomposition of the 3D error). The prediction sits nearer the camera because the visible
front surface lies about half an object depth in front of the GT box centre (the file's own note), plus the fit's root z
error. Lateral error alone, 221 mm, is still above the 150 mm bar. That lateral figure is the camera-frame x and y of a
box fitted to the depth-lifted cloud, so it contains the perspective effect of the z error and the fit's root error;
treat it as an upper bound for lifted x,y. Image-plane error (pixels, or lateral error using GT depth) was not
measured. A control that skips the fit entirely (mask
lifted with GT intrinsics and the metric depth fit, camera frame) has a median error of 780 mm on all frames and
503 mm on contact frames (`r2_gtk_camera_frame`), so the Depth Anything lift is itself about 0.5 m off.

### R4 rigidity

Drift of the object pose in the wrist frame, per track (std; median over tracks; `o4fb`):

| Frames | R4 translation / rotation | GT translation / rotation | n tracks |
|---|---|---|---|
| GT contact | 187 mm / 32.4 deg | 44.7 mm / 7.6 deg | 140 |
| Hands23 in-grasp | 171 mm / 30.6 deg | 103 mm / 9.1 deg | 385 |

R4 drift is about 4 times GT drift on contact frames (paired per-track ratio 3.97 translation, 3.90 rotation).
On the looser Hands23 set the translation ratio is 1.56. **Treat the ratio as an upper bound**: the R4 object
rotation comes from PCA box axes (axis and sign ambiguity) and the fitted wrist rotation is unobserved; neither was
separated out (`r4_drift.ratio_is_upper_bound`). GT drift is not zero either (45 mm, 7.6 deg), so a rigid grasp is
only approximately true even in GT.

## Contact: C1 to C4-alt against GT

Source: CON. 31 views, 4666 unflagged frames, 9332 hand-frames, GT positive rate 0.332 at 2 cm. Raw per-frame flags,
pooled over views and both hands. Rule: `works` if F1 >= 0.7 and kappa >= 0.5; `fails` if F1 < 0.4; else `needs
owner review`. Settings are ETRI's.

| Method | P | R | F1 | kappa | Verdict `o4fb` / `o3` |
|---|---|---|---|---|---|
| C1 Hands23 object contact | 0.46 | 0.59 | 0.51 | 0.22 | review / review |
| C1-any | 0.38 | 0.62 | 0.47 | 0.09 | review / review |
| C2 hand box on mask | 0.30 | 0.30 | 0.30 | -0.06 | fails / fails |
| C3 image distance to mask | 0.41 | 0.40 | 0.40 | 0.11 | review / fails |
| C3-3D | 0.45 | 0.14 | 0.21 | 0.07 | fails / fails |
| C4 vote of C1, C2, C3 | 0.39 | 0.42 | 0.40 | 0.09 | review / review |
| C4-alt | 0.40 | 0.30 | 0.34 | 0.08 | fails / fails |

**No method works, and no method is a usable detector.** Every "needs owner review" here comes from F1 alone and
every one carries `low_kappa_warning` (kappa 0.09 to 0.22, where 0 is chance and 0.5 is the bar). The file lists
seven such warnings (`low_kappa_warnings`). The F1 rule is too lenient at a 33% base rate.

Windows (hysteresis windows from the same function on GT and on each method's raw flags; 63 GT windows; match at
IoU >= 0.3; errors are method minus GT in frames, median / median-abs). Use this block, not the `native_hysteresis`
block: C1's native windows carry extra Hands23 padding and are not comparable.

| Method | method windows | matched | mean IoU | onset | offset |
|---|---|---|---|---|---|
| C1 | 165 | 39 | 0.57 | 0 / 13 | +2 / 9 |
| C2 | 188 | 17 | 0.49 | +6 / 8 | 0 / 7 |
| C3 | 170 | 22 | 0.51 | +7.5 / 12.5 | 0 / 7 |
| C4 | 188 | 26 | 0.53 | +3.5 / 8 | -0.5 / 7 |

There is no systematic early or late bias, but every method fragments (2.5 to 3 times too many windows) and finds
at most 62% of the GT windows (C1). Earlier text in the Task 5 report claiming C1 starts early was a window
construction artifact and is withdrawn.

Sweeps. C3's image-distance threshold from 1 to 8 cm moves F1 from 0.36 to 0.44 and kappa from 0.08 to 0.13; the
mask-overlap baseline is 0.37 / 0.09. The threshold is not the problem. Moving the GT threshold from 1 to 5 cm
changes C1 F1 from 0.49 to 0.53 and kappa from 0.21 to 0.24; conclusions do not depend on 2 cm.

Hands23 classes against GT contact (target's hand, 9332 hand-frames):

| Class | frames | GT contact | P(GT contact given class) |
|---|---|---|---|
| object_contact | 4633 | 2083 | 0.45 |
| no_detection | 1873 | 667 | 0.36 |
| no_contact | 1509 | 239 | 0.16 |
| other_person_contact | 1317 | 109 | 0.08 |

`object_contact` covers 67% of GT-contact frames but also fires on 41% of GT-no-contact frames. The
`other_person_contact` class is on 3.5% of GT-contact frames, so it does not mark the shared object.
21.5% of GT-contact frames have no Hands23 detection.

Hand side. Pooled C1 kappa is 0.224 as is, 0.192 with GT hands swapped everywhere and 0.240 without the three
views that score better swapped by > 0.1 (`20231030_093_c1_p2`, `20231020_083_c1_p1`, `20231020_083_c4_p1`)
(`hand_side_check`). So there is no systematic left-right bug. The effect on the headline is +0.016 kappa.

## What changes for the ETRI verdicts

CORE4D differs from ETRI (two people, large rigid objects, oracle crop), so these are statements about whether
ETRI's conclusions survive ground truth, not proof they hold on ETRI.

**O-1: what is the object (cloth, wiped area, laundry on a rack or in hand).** Leaves open. CORE4D has one rigid
carried object, so it cannot say what the ETRI object should be. It shows that the O1 to O3 verdict depends on who holds
the object: O3 IoU is 0.85 when the target's hand is on it and 0.00 when it is not. A "no contact" frame here often
has the partner carrying the object while the target's hand is on something small, a case that cannot occur in ETRI
(one person, the object is always that hand's object). `metrics.json` cannot separate "held by nobody" from "held by
the partner only", so the gate claim is limited: a hand-on-object gate is needed only if another person or a
distractor can hold the object. ETRI's own failure was Hands23 returning the person as the object, which CORE4D does
not test.

**O-2: O3 against O4 masks.** Overturns O4 as the primary mask for large rigid carried objects; the ETRI garment case
is open. ETRI preferred O4 because it leaked less. On GT it does leak less (0.18 against 0.36 on contact frames) but it
misses the object: IoU 0.15 and recall 0.71 even under contact, against O3's 0.85 and 0.98. The negative points and
person filter remove object together with body, and CORE4D objects are large boxes held in front of the body. ETRI
clips are deformable cloth and laundry that overlap the body, where body overlap is the dominant failure and where O3
itself leaked 0.65 on ETRI's only rigid clip. O3's own GT body leak here is 0.36 on contact frames and 0.63 on all
frames. Needs a check on ETRI-like objects.

**B-1: head clamp and smoothing.** Splits. The head clamp (B2) is confirmed safe and found inert: it touched 140
frames and the head error moved from 232.37 to 232.38 mm, so ETRI's "cheap and safe where it fires" holds but
there is no measured benefit (ETRI's sunk-head case, clip 24, is unmeasured here). On smoothing, CORE4D addresses ETRI's
worry only for body joints at about 15 fps. ETRI measured cost against its own noisy input (+5 to +27 mm). Against GT,
Savitzky-Golay lowers pooled P22 root-relative error by 1.0 mm and acceleration error from 8.48 to 3.44 m/s^2, and
one-euro costs +0.18 mm. The arms group shows no extra error (root-relative 210.1 mm unsmoothed, 209.4 Savitzky-Golay,
211.9 one-euro; rotation-only 111.1, 110.2, 110.7). At a baseline error near 190 mm a 1 mm change is noise. ETRI's real
costs were elsewhere: hands (clip 29, 8.3 to 21.8 mm with Savitzky-Golay) and leg-floor penetration (clip 10, 17 mm raw
to 81 to 83 mm smoothed). CORE4D scores body joints only, with no fingers and no floor measure, so those costs are
untested here. Caveat: the review videos for B1 are on wrong-person-heavy views and are not evidence.

**R-1: does the box track the object well enough for rough x and y, z not trusted.** Confirms the z half; the x,y
half is not tested. Depth-derived z is wrong, as ETRI said (signed z -351 mm on contact frames, mostly front-surface
bias; the depth fit gains 0.29 to 0.41 over constant depth). The only x,y number is the lateral error of the
depth-lifted box, 221 mm on contact frames and 582 mm without contact, above the 150 mm bar; it includes the z error's
perspective effect, so it is an upper bound for lifted x,y. ETRI's recommendation was image-plane x,y from the mask,
and image-plane accuracy was not measured. R3 size is 47% off on contact frames. ETRI's R3 reprojection IoU was
circular; the 3D test fails.

**C-1: is the hand on the object in the disputed 6 s, and is the flicker acceptable.** Partly overturns. ETRI
recommended C1 and C2 side by side and not fusing; CORE4D confirms C1 alone and drops C2 (kappa -0.06). It answers
"flicker acceptable" with no. C1 is the best single flag (F1 0.51, kappa
0.22) but flickers (165 windows for 63 GT windows) and gives false positives on 35% of GT-no-contact frames (2160 of 6234). The C4 fusion that ETRI
could not validate is worse than C1 (F1 0.40, kappa 0.09 against 0.51 and 0.22), so fusing C1, C2 and C3 hurts.
C3 performs like the mask-overlap baseline (F1 0.37, kappa 0.09 against C3's 0.40 and 0.11).

**The 10 mm arm bar.** Confirms the number, overturns its use as a quality gate. Against the MediaPipe input
full mode is 12.8 mm worse than arms mode, so the bar is exceeded as on ETRI clips 1, 24 and 29. Against GT, full
mode is 14.4 mm better (182.3 against 196.6 mm median). The bar measures distance from the input, which is not
accuracy; staying close to a wrong input is not a virtue. The full fit's real problem is global orientation (26.5
degrees median against GT), not arm drift.

## Recommended method stack

Each choice is backed by the numbers above, and each says where it is untested.

**Objects.**
- Use O3 (SAM 2 masks prompted by Hands23 boxes). On CORE4D a gate on "target's hand on the object" matters because
  the partner can hold the object; with a GT contact gate O3 reaches median IoU 0.85 (works); without a gate it is
  0.04 and 93% of invisible-object frames still get an output. Not tested end to end: the practical gate would be C1,
  whose precision is only 0.46. Whether a gate is needed on one-person ETRI clips is open.
- Caveat: O3 leaks onto the body (GT body leak 0.36 on contact frames, 0.63 on all frames).
- Drop O4 as primary for large rigid objects (IoU 0.15 under contact); ETRI's garments are not tested.
- For location, image-plane x and y from the mask is untested here (no image-plane error was measured; the depth-lifted
  lateral error is 221 mm on contact frames, an upper bound). Do not trust any depth-lifted z (R2 is 480 mm, the
  GT-intrinsics control is 503 mm). Do not assume the object is rigid in
  the wrist frame (R4 translation drift 187 mm against GT 45 mm; upper bound).
- Take object size from a model or prior, not from R3 (size error 0.47 on contact frames).

**Contact.**
- No method qualifies as a detector (best F1 0.51, kappa 0.22). If a contact signal is needed now, report Hands23
  `object_contact` (C1) alone as a soft cue (recall 0.59, precision 0.46), and say so.
- Do not fuse C1, C2, C3 (C4 kappa 0.09). Drop C2 for large rigid objects (kappa -0.06; it depends on the O4 masks) and C3-3D (recall 0.14).
- Treat C1 windows as unreliable in length (62% of GT windows found, 76% of C1 windows false); timing of the
  windows that do match has no systematic bias (onset median 0, offset +2 frames) but is loose (median absolute onset
  error 13 frames over 39 matched windows).

**Body.**
- Keep the full fit only for pose that is judged by eye; its numbers are not better than MediaPipe's (P12 190 against
  185 mm). If one correction is used, use B1 Savitzky-Golay on body joints: -1.0 mm and acceleration error 8.48 to 3.44 m/s^2
  (hand and floor-penetration costs seen on ETRI are untested here).
- Skip B2 (no effect, fails) and B3 (0.7 mm of 17.8 mm skate; nominal).
- The largest error component is global orientation (an upper bound of about 69 mm of 177 on P8; median 22.9 degrees). Fixing
  orientation is worth more than any of B1 to B3.
- Screen for the wrong person before any of this: 12.3% of crops lock onto the partner, even with an oracle crop.

## Limitations

- 31 scored views from 16 sequences; two views per sequence share an object and motion, so the effective sample is
  smaller than the frame counts.
- Verdict thresholds were set before the runs and not tuned. The O-method verdict depends on the frame set (above).
- The oracle crop makes detection-dependent numbers (wrong person, Hands23 yield) optimistic.
- Contact distances for the methods come from the fitted body, GT from GT meshes. Part of the contact error is fit error.
- The alignment scan is weakly discriminative at its edges (above); object-mask and contact-kappa offset sweeps agree
  with the mapping, but those sweeps are only in the task reviews.
- Facts not in a `metrics.json` and therefore not used above: MediaPipe hand and face detection yield on the crops, and
  the per-view wrist-error pixel values behind the hand-side explanation (the task reports have them).
- ETRI `contact_methods.py` was refactored for this work; it was not re-run on ETRI data (the Hands23 files are no
  longer on disk).
