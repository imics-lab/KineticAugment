# Week 5: face and finger augmentations — what we have, whether it works, what to add

Date: 2026-11-25. Code at `chore/repo-cleanup` (3fa640f). Numbers from
`scripts/measure_face_finger_augs.py` on the 19 cached round-trip clips in `data/round_trip_eval`
that have a signing span (13630 has none), 30 seeds per clip and augmentation, default ranges.

## 1. Inventory

Four registered augmentations act on the fingers or the face. Two more touch them indirectly.

| Augmentation | Region | What it does | Draw | Default / ambitious / literature |
|---|---|---|---|---|
| `fingers.joint_coupled_noise` (`augmentations/fingers.py`) | fingers | Adds a flexion offset to every finger's MCP and PIP; DIP follows PIP × 0.667. Neighbouring fingers (index→middle→ring→pinky) correlated at 0.5; thumb independent. Same offsets on both hands as mirror images. **No handshape check.** | once per clip, σ 3.75°, truncated ±7.5° | on / on / off |
| `fingers.handshape_jitter` (`augmentations/fingers.py`, `handshape.py`) | fingers | Rotates every finger joint on all three axes (flexion, twist, abduction). Non-selected fingers and the thumb σ 7.5°; selected fingers σ 3.75°, their flexion σ 2°; truncated 2σ. Rejects a draw that moves a finger state, spread class or thumb class across a threshold by more than 5°; up to 5 redraws, then no change. Symmetric signs (both hands same signature) get identical offsets. | once per clip | off / on / off |
| `face.expression_jitter` (`augmentations/face.py`) | face | **Rewritten (Task 4):** edits the 478 landmarks directly in mm in the head frame (brows, upper eyelids, cheeks, gaze; lips scale only if switched on) and updates the blendshape scores to match. Rigid skull points never move. The ridge map below is the old behaviour. | once per clip, σ 1.25 mm brows, 0.75 mm eyes/cheeks, 4° gaze | off / on / off |
| `temporal.hand_dropout` (`timing.py`) | hands (whole) | NaN runs of 1–10 frames on a hand. | per clip rate 0–0.05 | off / on / off |
| `scene.mirror` (`scene.py`, `face_mirror.py`) | all | Swaps hands, mirrors the 478 face points and the `*Left`/`*Right` blendshapes. | p = 0.5 | on / on / on |
| `body.*` arm noise, location jitter | arms | Moves the wrist, so the hand moves relative to the face. Neck and head are deliberately untouched. | | |

The handshape classifier behind the guard (`handshape.py`): per finger, signed bend (MCP + PIP
inter-bone angles) → extended < 40° ≤ curved < 110° ≤ flexed; spread wide ≥ 25°
(index–pinky proximal bones); thumb abducted ≥ 45°. "Selected" = median state extended or curved.

Nothing else touches the fingers or face: no hand-shape (MANO betas), no head pose, no face shape,
no face dropout, no per-frame finger motion.

## 2. Does each one do what we want?

What we want, from Grounding §1/§3 and the tolerance report: **finger variation that stays within
the handshape category** (handshape is perceived categorically), anisotropic by finger role,
fingertip paths preserved; **face variation that never touches lexical mouth patterns** and is
large enough to matter in the landmarks the classifier reads. Yardsticks: round-trip fingertip
error 3.3 mm (V1_2_Findings); natural within-clip face-point spread 1.3 mm (this run).

### Fingers

| Measure (570 runs each) | Coupled noise | Handshape jitter |
|---|---|---|
| Fingertip shift, mean (thumb / index / middle / ring / pinky) | 4.7 / 4.3 / 4.6 / 3.1 / 3.7 mm | **12.4** / 4.4 / 5.6 / 5.8 / 4.6 mm |
| Fingertip shift, p95 (worst run) | 7.6 mm (17.8) | 15.3 mm (35.0) |
| Runs that cross a class threshold by > 5° (what the guard checks) | 7.4% (13/19 clips) | 0% |
| Runs that change the clip's handshape signature (median finger states, spread, thumb) | 8.2% | **11.2%** |
| Hand-frames with any finger state changed | 10.1% (max 73.9%) | 8.5% (max 58.8%) |
| Clips left unaugmented (no valid redraw) | — | 13.0% |
| PIP/DIP twist + abduction | 0 | 3.7° rms, max 14.9° |

Verdict:
- **Both are real, visible augmentations** — fingertips move 1–4× the round-trip error. Good.
- **Coupled noise has no category guard** and changes the handshape signature in 8% of runs. It is
  on in the default profile.
- **The handshape guard has a blind spot.** It ignores frames where the original lies within 5° of a
  threshold, so a finger sitting near 40° or 110° can cross freely. That is how 11% of guarded runs
  still change the clip-level signature. The margin was meant for noisy single frames, not for
  fingers that sit near a threshold all clip.
- **The thumb is the most moved and least protected digit.** Its tip moves 12 mm on average (2–3×
  the other fingers) because CMC rotation on three axes at σ 7.5° swings the whole thumb. The guard
  only checks thumb bend (which read "extended" in every hand of all 19 clips, so it carries no
  information) and abduction ≥ 45°. Thumb position (across vs beside the fingers, opposed or not)
  separates handshapes such as A/S/E and is not checked. Grounding asked for large jitter on "the
  thumb of open handshapes"; the code applies it to every handshape.
- **PIP and DIP get twist and abduction** (up to 15°). These are 1-DOF hinges; off-axis rotation
  there is anatomically implausible. Grounding called for SignAvatars' joint limits; none are
  enforced.
- 13% of clips silently get no handshape jitter (fallback after 5 redraws).

### Face

| Measure (14 clips with ≥ 30 face frames) | Brows | Eyes | Cheeks/nose | Mouth/jaw (off) |
|---|---|---|---|---|
| Face-point shift, mean | 0.27 mm | 0.40 mm | **0.00 mm** | 0.29 mm |
| Face-point shift, p95 (worst clip) | 0.63 mm (0.99) | 0.89 mm (1.22) | 0.00 | 0.75 mm (1.17) |
| Share of the score offset left after clipping to [0, 1] | 82% | 86% | 49% | 65% |

Clips falling back to "scores only": 5 of 19 (one clip has no face at all). Face width ≈ 138 mm.

Verdict: **expression jitter is close to a no-op on the landmarks.** Under 1 mm on a 138 mm face is
below the clip's own expression spread (1.3 mm) and almost certainly below MediaPipe's face jitter.
Cheeks/nose does nothing. The causes are in the per-clip ridge fit:
- Within one citation clip most scores barely move (median score SD 0.01; 71% of scores sit
  near 0). `cheekSquint*` and `noseSneer*` are exactly 0 in the clips checked, so their weights
  are exactly 0.
- The ridge penalty (α = 0.01) is about 100× the median eigenvalue of XᵀX (1.3e-4), so most
  directions are shrunk to almost nothing. Without the penalty the map explodes (millions of mm
  for constant scores). A per-clip fit cannot be both stable and responsive.
- With 51 regressors and 30–88 frames the in-sample R² (0.93) is overfit and says nothing.
- Scores near 0 lose negative offsets to clipping, so the edit is biased toward "more expression"
  (cheeks/nose keeps only 49% of its offset, all positive).
- How much a clip's face moves depends on how expressive that signer was in that clip, not on σ.

The blendshape scores themselves do change, but the classifier reads landmarks, so only the point
shift counts.

## 3. What to fix, and what we could add

### Fix the existing ones (small, local changes)

| # | Change | Why |
|---|---|---|
| F1 | Add a clip-level signature check (`feature_signature` before == after) to the handshape guard, alongside the per-frame margin check | closes the 11% blind spot |
| F2 | Put the same guard on `fingers.joint_coupled_noise`, or turn it off by default until it has one | 8% signature change, on by default |
| F3 | Restrict PIP/DIP to flexion only (twist/abduction σ = 0 on slots 1–2), keep 3 axes on MCP and thumb CMC | hinge joints |
| F4 | Thumb: scale thumb σ by the handshape (large only when the thumb is abducted / hand open) and add a thumb-position feature (thumb tip relative to the index–pinky MCP line and the palm plane) to the guard | thumb is the most moved, least checked digit |
| F5 | Report the fallback rate per profile run (already in `draw["fallback"]`); count it in the trial JSON | 13% silent no-ops |
| E1 | Replace the per-clip ridge map with one **pooled map** fitted on all cached clips' (scores → head-frame offsets from each clip's median face, scaled by face width). Expose a per-group mm target instead of a score σ | makes the jitter actually move points, consistently across clips |
| E2 | Draw offsets relative to the clip's score level (e.g. in logit space, or symmetric around the current value) instead of add-then-clip | removes the "more expression" bias |

E1 is worth doing only if face expression matters for the classifier. Per earlier decisions the face
is mainly the anchor for hand-to-face proximity and expression is secondary; check that before
investing.

### Candidate new augmentations

Ranked by expected value for a raw-MediaPipe sign classifier and by risk.

| Candidate | Region | Idea | Evidence / risk |
|---|---|---|---|
| **Finger-level dropout / occlusion** | fingers | NaN or freeze individual fingers' points for short runs, as MediaPipe does under self-occlusion; GISLR / fingerspelling `FingersDrop` precedent | realistic detector failure, no meaning change; measure real per-finger dropout like `measure_hand_dropout.py` did for hands |
| **Face dropout runs** | face | NaN face runs, mirroring `temporal.hand_dropout` | 5 of 19 clips already have < 30 face frames, so missing face is normal in the data; cheap and safe |
| **Low-pass finger drift** | fingers | slow (< 1 Hz) within-clip wobble on top of the constant offset; spec §5.2 planned `drift_deg` but it was never built | signers' handshapes are not frozen; must pass the same guard per frame |
| **Small head pose offset** | face/head | constant per-clip head yaw/pitch of a few degrees relative to the torso | real between-signer variation; but moves the face against the hands (hand-to-face proximity) and nods/shakes are grammatical, so constant offset only, gated by `report.hand_face_cm_min` |
| **Hand proportions (MANO betas)** | fingers | finger length / palm width per signer | likely at the MediaPipe noise floor, as body shape was (see body-shape verdict); measure the spread first |
| **Rare-handshape oversampling** | fingers | apply handshape jitter more often to rare handshape signatures | tolerance report: generated handshape data helped most on rare classes |
| Face shape (FLAME betas) | face | identity change of the face mesh | low value; the classifier does not need face identity; skip |
| Blink timing | eyes | add/remove blinks | needs time-varying expression; low value |

Not to add: mouth/jaw jitter (lexical mouthing, Grounding Excluded), crossing handshape
categories, one-hand mirroring.

### Measurement still owed

The finger ranges have no measured basis. The tolerance report's agenda item 1 still applies:
MANO joint-angle spread per handshape signature across WLASL signers of the same gloss, split by
selected and non-selected fingers. That would replace the "3° / 6° estimate widened 25%" with data.

## 4. Follow-up research (2026-11-25)

Per-sign finger data (ASL-LEX 2.0), measured finger-angle bounds and label-safe face ranges are in
[`augmentation-evidence/reports/Finger and face augmentation evidence.md`](<augmentation-evidence/reports/Finger and face augmentation evidence.md>).

## 5. After the week-5 changes (measured)

Same 19 cached clips (13630 has no signing span), 30 seeds per clip and augmentation, default
ranges (`drift_fraction` 0), measured with `scripts/measure_face_finger_augs.py measure` on the
week-5 branch. The handshape-jitter drift row uses the ambitious profile's `drift_fraction` 0.5.
Face rows use the 18 clips with at least one valid face frame (one clip has none).

### Fingers (570 runs each)

| Measure | Coupled, before | Coupled, after | Jitter, before | Jitter, after | Jitter + drift 0.5, after |
|---|---|---|---|---|---|
| Runs failing `handshape_preserved` (per-frame class change or signature change) | not checked | **0%** | not checked | **0%** | **0%** |
| Runs that change the clip's handshape signature | 8.2% | **0%** | 11.2% | **0%** | **0%** |
| Runs crossing a class threshold by > 5° | 7.4% | 0% | 0% | 0% | 0% |
| Fingertip shift, mean thumb / index / middle / ring / pinky (mm) | 4.7 / 4.3 / 4.6 / 3.1 / 3.7 | 4.2 / 3.7 / 4.3 / 2.8 / 3.1 | 12.4 / 4.4 / 5.6 / 5.8 / 4.6 | 4.5 / 3.2 / 4.0 / 3.8 / 3.2 | 4.7 / 3.6 / 4.3 / 4.3 / 3.4 |
| Fingertip shift p95 (worst run), mm | 7.6 (17.8) | 6.9 (17.7) | 15.3 (35.0) | 7.4 (17.9) | 8.6 (26.4) |
| Hand-frames with any finger state changed | 10.1% | 7.8% | 8.5% | 5.4% | 6.1% |
| No valid redraw (clip left unaugmented) | n/a | 0% | 13.0% | **0%** | 0% |
| Mean redraws / mean applied scale | n/a | 0.15 / 0.93 | n/a | 0.18 / 0.91 | 0.26 / 0.88 |
| PIP/DIP twist + abduction (rms, max) | 0 | 0 | 3.7°, 14.9° | **0°, 0°** | 0°, 0° |

Targets met: signature change 0% (was 8.2% and 11.2%), fallback 0% (was 13%), PIP/DIP off-axis 0.
The thumb tip now moves 4.5 mm instead of 12.4 mm, in line with the other fingers (the thumb is
large only when the thumb is open). Fingertip shifts are 1 to 1.5 times the round-trip error
(3.3 mm); they are smaller than before, which is the price of the guard. The "strict flip"
column the script also prints (any frame crossing a threshold at 0° margin) is about 80% for all
three rows; it counts frames that sit on a threshold in the original and is not a target.

### Face (18 clips with face frames; face width 139 mm, natural within-clip point spread 1.3 mm)

| Measure | Before | After |
|---|---|---|
| `face.expression_jitter` brows, mean over all non-rigid points | 0.27 mm | 0.10 mm |
| eyes | 0.40 mm | 0.02 mm |
| cheeks/nose | 0.00 mm | 0.02 mm |
| gaze (iris points) | not measured | 0.02 mm |
| brows, p95 over all non-rigid points | 0.63 mm | 0.74 mm |
| eyes / cheeks/nose / gaze p95 over all non-rigid points | 0.89 / 0.00 / n/a | 0.09 / 0.08 / 0.00 mm |
| brows, mean / p95 over the points moved by > 0.1 mm | n/a | 0.58 / 1.39 mm |
| eyes | n/a | 0.44 / 0.84 mm |
| cheeks/nose | n/a | 0.24 / 0.61 mm |
| gaze | n/a | 1.02 / 1.21 mm |
| `face.blinks`, head frame: share of valid frames that change / blinks per clip | n/a | 12.5% / 1.30 |
| `face.blinks`, mean over points moved by > 0.1 mm | n/a | 1.82 mm |
| `face.head_pose`, world frame, non-rigid points, mean / p95 | n/a | 4.71 / 6.12 mm |

Read these carefully. Pooled over all 468 non-rigid points, the expression numbers are **not
larger than before** (brows 0.10 vs 0.27 mm, eyes 0.02 vs 0.40 mm): the new edits move only the
points of one group with a short falloff (brows 8 mm, cheek anchor 12 mm), and the other points
stay exactly still, where the old ridge map moved many points a little. The meaningful figure is
the points that move: brows 0.6 mm mean (up to 3 mm cap, σ 1.25 mm), eyes 0.4 mm, gaze 1.0 mm,
cheeks 0.2 mm. These are of the order of the clip's own expression spread (1.3 mm) but not
clearly above it, and cheeks/nose remain small because the MediaPipe cheek set gives a single
anchor point. Whether this is enough for the classifier is untested; the head pose offset (4.7 mm,
a rigid shift of the whole face against the hands) is the only face change well above the spread.
The old score-offset bias (add then clip) is gone because the edit is now in landmarks.

Seed-level noise: p95 columns are averaged over clips and seeds; the "moved" columns depend on
the 0.1 mm threshold.

### Status of the fixes in section 3

| # | Status |
|---|---|
| F1 clip-level signature in the guard | done (`handshape_preserved`); signature change 11.2% to 0% |
| F2 guard on `fingers.joint_coupled_noise` | done; 8.2% to 0% |
| F3 PIP/DIP flexion only | done (off-axis 0) |
| F4 thumb scaled by handshape, thumb-position feature in the guard | done; thumb tip 12.4 to 4.5 mm |
| F5 fallback reported | done (`fallback`, `redraws`, `scale` in the draw); fallback 13% to 0% (the guard now halves the scale instead of giving up: mean scale 0.91) |
| E1 pooled map with mm targets | replaced by direct landmark edits in mm (no regression map at all) |
| E2 offsets not biased by clipping | done (landmark edits, scores derived from them) |
| New: finger drift (`drift_fraction`), blinks (`face.blinks`), head pose (`face.head_pose`), face dropout (`temporal.face_dropout`) | done |

One bug found while measuring: `ExpressionJitter.apply` crashed when any group was disabled and
`frame_noise_mm` was 0 (shape mismatch). Fixed in `augmentations/face.py` with a regression test
in `tests/test_week4_face.py`.

### Still open

- ASL-LEX per-sign gating of the finger ranges (selected fingers per gloss instead of the
  median-state heuristic).
- Finger-level dropout.
- Upper-face transfer between clips.
- Exclusion list of signs whose meaning depends on the face or finger detail jittered here.
- Removing blinks already present in a clip (`face.blinks` only inserts).
- Hand proportions (MANO betas) and rare-handshape oversampling, from section 3.
