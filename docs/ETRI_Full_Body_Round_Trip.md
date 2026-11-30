# ETRI full-body round trip (2026-11-30)

Full mode (`fit_body(..., body="full")`, `run_clip(body_mode="full")`) on ETRI clips 1, 10, 24 and 29,
measured with `python scripts/run_etri_round_trip.py`. Per-clip tables: `data/etri_activity3d/report/`.

## Arm quality bar

Design decision 13: median arm-joint (shoulder, elbow, wrist) world error in full mode may exceed
arms mode by at most 10 mm per clip, compared over rows both modes place.

| clip | frames (pelvis rooted) | before | + full-mode shape | + least-squares translation (current) |
|---|---|---|---|---|
| 1 | 143 (143) | +97.3 EXCEEDS | +39.4 EXCEEDS | +10.8 EXCEEDS |
| 10 | 493 (493) | +38.0 EXCEEDS | +27.0 EXCEEDS | +5.5 PASS |
| 24 | 445 (444) | +91.9 EXCEEDS | +66.5 EXCEEDS | +21.7 EXCEEDS |
| 29 | 680 (680) | +50.6 EXCEEDS | +57.6 EXCEEDS | +17.8 EXCEEDS |

The bar is not met on clips 1, 24 and 29. Raised with the owner; not tuned further.

## Group errors in full mode (world mm / image px)

| clip | group | before | current |
|---|---|---|---|
| 1 | head (coarse) | 90.8 / 47.5 | 23.1 / 17.1 |
| 1 | torso | 55.9 / 25.6 | 23.8 / 16.9 |
| 1 | arms | 105.4 / 20.6 | 19.2 / 15.1 |
| 1 | legs | 87.0 / 26.0 | 102.1 / 21.4 |
| 1 | hands | 12.2 / 7.0 | 6.9 / 6.2 |
| 10 | head (coarse) | 34.0 / 18.4 | 22.2 / 10.7 |
| 10 | torso | 27.9 / 17.3 | 14.3 / 19.5 |
| 10 | arms | 49.6 / 30.3 | 18.9 / 28.2 |
| 10 | legs | 31.4 / 16.2 | 43.9 / 14.2 |
| 24 | head (coarse) | 74.4 / 30.6 | 28.5 / 11.2 |
| 24 | torso | 56.3 / 12.7 | 38.6 / 11.6 |
| 24 | arms | 106.7 / 20.5 | 43.0 / 14.2 |
| 24 | legs | 89.1 / 20.7 | 110.7 / 18.7 |
| 29 | head (coarse) | 38.7 / 25.2 | 31.5 / 17.7 |
| 29 | torso | 49.0 / 20.0 | 38.2 / 21.1 |
| 29 | arms | 66.8 / 18.3 | 45.2 / 18.8 |
| 29 | legs | 93.5 / 21.5 | 83.1 / 23.7 |
| 29 | hands | 9.0 / 11.6 | 8.3 / 11.7 |

Observed frames (current): left/right arm 143/143, 0/493, 432/249, 136/680; left/right leg
143/143, 493/493, 347/300, 238/658 (clips 1/10/24/29). Contact: unverified (no labels).

## Diagnosis

With the translation on the hip centre and the shape fitted to the arms alone, every arm joint
carried the shoulder-midpoint error (arm error ~= shoulder-midpoint error, 49-110 mm):

- **Torso length.** MediaPipe's hip-midpoint to shoulder-midpoint distance was 31-95 mm shorter than
  the arm-shaped SMPL-X body's (431-472 vs 497-526 mm), stable within a clip. Rotation cannot close
  a length gap.
- **Hip landmarks are not joint centres.** MediaPipe's hips are 1.5-1.9x wider than SMPL-X's hip
  joints, so hip width is never a shape target; the torso length uses the hip midpoint.
- **Chord direction.** The hip-to-shoulder direction was also 4.5-9 deg off (33-75 mm sideways).
- **Not the nose.** Dropping the nose apex left the error the same or worse.

## Fixes

1. Full-mode shape (`fit_shape(..., body="full")`): also fits torso length and the four leg bone
   lengths, on frames where those landmarks are visible. The torso gap falls to 19/4/19/10 mm. The
   plausibility bound stops the rest (|betas| reaches the bound on clips 1, 24, 29), and the shared
   shape moves the arm lengths a little away from the arms-only optimum. The bound is the same
   0.95 quantile, but full mode's chi-square degrees of freedom rise with the extra observed
   lengths (5 to up to 10), so the radius on |betas| is looser (about 3.33 to 4.28, some 29%): full
   mode accepts bodies that arms mode would reject. The torso-length target is the straight
   hip-centre to shoulder-midpoint distance averaged over all observed frames, bent and kneeling
   ones included, which biases it short (a torso target from upright frames only would address it).
2. Translation by least squares over both shoulders and the hip centre, instead of the hip centre
   alone. The arms gain; the legs pay (world error up 12-22 mm on clips 1, 10, 24; down on 29 thanks
   to the shape fit). Image error is barely affected, because the per-frame camera absorbs
   translation.

Rejected: anchoring the shoulders by turning spine3 and the collars (the design's original remedy).
It needed median spine3 rotations of 20-49 deg and collar rotations up to 81 deg, which no person
can do, and still missed clips 24 and 29 (+11.7, +18.6 mm). A lower torso/leg weight
(`TORSO_AND_LEG_WEIGHT` 0.3, 0.1, 0) does not meet the bar either (best clip 24: +17.9).

## What limits the remaining error

The residual is the torso the plausibility bound will not fit (10-19 mm on clips 1, 24, 29) plus the
hip-to-shoulder direction mismatch. Neither can be removed by rotation or translation without
either an implausible body or moving the error onto the legs.
