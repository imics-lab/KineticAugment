# Generate–check–fix loop: Phase 1 results

Branch `feat/generate-check-fix-loop`, 2026-11-26. Design: `docs/superpowers/specs/2026-11-25-generate-check-fix-loop-design.md`. Code: `src/kinetic_augment/generation/`. All numbers below are as measured; nothing was tuned to hit a target.

## Summary

The loop runs end to end: a stand-in generator proposes frames with known damage, SMPL-X-based checks flag them, fixer A (project and clamp) repairs them. Of the Phase 1 targets, one is met (angle recall) and the rest are not. The checks flag about 16% of undamaged real frames, detect bone stretch and joint jumps poorly, and fixer A roughly doubles motion jerk. The likely causes are below; some are measured and some are still hypotheses.

## What was run

| Item | Value |
|---|---|
| Clips cached | 334 WLASL clips (body + hand world landmarks), `data/generation_cache/` |
| Calibration split | by signer, seed 0: 191 clips (13,817 frames) set the limits; 143 clips (6,627 frames) held out; held-out signers 4, 10, 11, 17, 19, 31, 35 |
| Limits | `configs/generation_limits.yaml`, version 1: angles 0.25–99.75 percentile band plus 10% margin; speed, acceleration, residual 99.5th percentile (one-sided, x1.1) |
| Stand-in | 12 held-out clips (seeded, a damage seed per clip), k = 8 seed frames, p = 0.2, both history modes, 399 frames per mode |
| Damage | 79 damaged frames per mode (n per kind and magnitude in the recall table); 4 kinds, 3 magnitudes each |

## Calibration (Phase 0)

| Quantity | Value |
|---|---|
| False-positive rate, held-out real frames | 0.1005 (666 / 6,624 frames flagged) |
| Same, in-sample (calibration clips) | 0.073 (1,001 / 13,765) |
| Held-out flags by kind (a frame can carry several) | angle 456, accel 267, speed 255, residual 108; shoulders (joints 16, 17) account for 352 of the joint attributions |
| Residual limits | 6.5 cm body, 43 mm hand |
| Batched fit time | 0.10 s per frame |

Structural cause. Each limit is a per-joint 0.5% tail, and a frame is flagged if any of about 40 joints exceeds its limit. The union of those tails gives about 7% even on the data that set the limits, and about 10% on new signers. The fix is to calibrate a frame-level budget (choose the percentile so the union rate is 1%) rather than a per-joint one. The brief said not to tune, so the limits stand as measured.

Hand-written limits. The existing `SMPLX_JOINT_LIMITS` flag the elbows in nearly every real frame: held-out, right elbow 6,604 and left elbow 6,083 of 6,627 frames (99.7% and 91.8%); calibration clips, 13,235 and 12,636 of 13,817 frames (95.8% and 91.5%). Left shoulder 717 held-out frames, right shoulder 41. They are unusable without the calibration.

## Stand-in results

Recall, caught / n damaged frames. A frame counts as caught with at least one violation. Teacher-forced mode; free-running differs in two cells, marked.

| Kind | smallest magnitude | middle | largest |
|---|---|---|---|
| angle_violation (rad: 0.1 / 0.3 / 0.6) | 5/5 | 6/7 | 9/10 |
| finger_violation (rad: 0.1 / 0.3 / 0.6) | 6/6 | 3/5 | 4/5 |
| bone_stretch (fraction: 0.1 / 0.2 / 0.4) | 4/6 | 3/6 | 3/9 (free: 4/9) |
| joint_jump (m: 0.03 / 0.06 / 0.12) | 0/7 (free: 1/7) | 3/7 | 2/6 |

| Metric | Teacher-forced | Free-running |
|---|---|---|
| Precision | 0.490 (48 / 98 flagged frames) | 0.515 (50 / 97) |
| False-positive rate | 0.157 (50 / 319 undamaged, implied) | 0.159 |
| False-positive rate, raw | 0.157 | 0.219 (70 / 319, implied) |
| Re-pass rate after fix | 0.439 | 0.317 |
| Follow-on violations | 0 | 23 |
| Unchecked frames (a shoulder missing) | 1 | 1 |
| Seconds per frame (single-frame fits) | 2.06 | 2.15 |
| Motion jitter, output vs source (m/s², per-clip mean, 12 clips) | 7.18 vs 3.13 | 7.21 vs 3.13 |

False-positive rates vary widely by clip: 0.0 on two clips, 0.72 on clip 63667 and 0.67 on clip 12314 (teacher mode, per-clip). Per-clip figures rest on a handful of frames.

MPJPE to the clean frame, before and after fixer A (mm):

| Kind | Before | After (teacher) | After (free) |
|---|---|---|---|
| angle_violation | 26.62 | 14.18 | 14.26 |
| bone_stretch | 6.64 | 6.32 | 5.70 |
| finger_violation | 5.01 | 4.94 | 4.94 |
| joint_jump | 3.42 | 3.73 | 3.73 |

Fixer A raises output jerk to 2.3 times the source (7.18 vs 3.13 m/s²). This is the stiffness and jerk side effect the spec warned about.

## Phase 1 targets

| Target | Teacher-forced | Result |
|---|---|---|
| False-positive rate <= 1% | 15.7% (free 15.9%, raw 21.9%) | not met |
| Recall >= 90% at largest magnitude: angle | 0.90 (9/10) | met, conditional (restricted draws) |
| Recall: finger | 0.80 (4/5) | not met, conditional (restricted draws) |
| Recall: bone_stretch | 0.33 (3/9) | not met |
| Recall: joint_jump | 0.33 (2/6) | not met |
| MPJPE after < before: angle, bone_stretch, finger | yes | met |
| MPJPE after < before: joint_jump | 3.42 -> 3.73 mm | not met |
| About 1 s per frame (report only) | 2.06 s | reported |

Angle and finger recall are conditional on restricted damage draws. Angle damage draws swing only (twist is unobservable, below), and finger damage draws only 6 joints (27, 29, 32, 33, 37, 48) that were chosen because they were caught on one clip, 01988. Recall for unrestricted angle and finger damage would be lower, and the stated figures partly hold by construction. The 90% at n = 10 and n = 5 also carries wide uncertainty.

## Findings

**Twist is unobservable from landmarks (measured).** Hand fits of the same frame differ by up to 3.3 rad in finger and wrist twist while the landmarks agree within about 1 mm. For body joints, a twist pushed past a limit does not move the landmarks, because swing IK returns the minimal-twist solution. Hand and wrist checks therefore use the bend angle only, and body angle damage draws swing only. Twist limits on the body joints are effectively unused. Abnormal twist, such as a finger rotated about its own axis, goes undetected, and MediaPipe landmarks cannot show it either.

**Single-finger bend violations are often absorbed by the refit (measured).** The hand fit redistributes a bend across the finger chain, so the violation disappears. On clip 01988 about 55 of 90 finger draws were caught. This is why finger damage was restricted to the 6 joints caught every time.

**Calibration and the loop use different hand fits (measured on one clip).** Calibration used batched hand fits over whole clips. The loop fits single frames, and the two give different hand rotations. On one clip this raised the loop's false-positive rate to 0.125–0.155, against 0.073 on the calibration side. Part of the 15.7% above comes from this mismatch. Calibrating on single-frame fits would cost an estimated 6–17 h.

**Bone stretch and joint jumps are poorly detected (measured; explanation is hypothesis).** Recall at the largest magnitude is 3/9 and 2/6. Hypothesis: swing IK reproduces any bone direction, so a displacement perpendicular to the bone changes only an angle, and is caught only if that angle exceeds the angle or speed limits. The fit's mean translation absorbs part of an along-bone error. The calibrated residual limit (6.5 cm) is also loose, compared with damages of 3 to 12 cm. Joint jump is the one kind where fixer A made MPJPE worse (3.42 -> 3.73 mm).

**Free-running false positives are overstated (measured).** `follow_on` covers only the frame right after a damaged, fixed frame. An acceleration flag two frames later is still counted as a false positive, so the free-running 0.159 is somewhat high.

**Limits of the body fit (by design).** The torso is one rigid piece, and only shoulders and elbows are fitted, plus wrists from the hand palm. Legs, spine and head are not fitted. This suits upper-body signing and must be extended before use on HAR.

**Sample size.** The full held-out run (about 6.6k frames per mode) would take about 15 h at 2.1 s per frame, so 12 clips were run. Per-kind counts are 5 to 10 frames, so single recall values move by 10 to 20 points per frame.

## Next steps

- Calibrate a frame-level budget so the union false-positive rate is 1%.
- Calibrate on single-frame fits, or batch the loop's hand fits over a short window.
- Add stronger positional checks (bone length, per-landmark position against the fit) for stretch and jumps.
- Reduce fixer jerk, for example by smoothing the correction over neighbouring frames.
- Then train the small next-frame diffusion model and compare fixers A, B and C.
