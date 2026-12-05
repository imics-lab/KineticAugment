# Generation loop, Phase 2b: results

Measured 2026-12-01/02. Design: `docs/superpowers/specs/2026-11-30-improved-generator-checker-corrector-design.md`.
Code: `src/kinetic_augment/generation/{skeleton_tree,chunk_diffusion,checks,calibration,plausibility,fixers,loop}.py`;
scripts `scripts/calibrate_checks.py`, `scripts/train_chunk_model.py`, `scripts/run_fixer_comparison.py`.
Raw results (gitignored): `data/generation_cache/phase2b/` (per clip and config JSON plus
`comparison_report.json`), `data/generation_cache/calibration_v2_report.json` and
`data/generation_cache/calibration_v2_cv_report.json`.

## Summary

- The new skeleton-constrained chunk model is a large step up from the first model. On 24 held-out
  clips, 0.4% of its frames are flagged (old model: 30.5%), arm length stays at 0.997 of the seed
  (old: 1.087) and its jitter (2.59 m/s²) is close to real clips (2.46).
- The checker v2 does **not** transfer to new signers: 1% of calibration frames are flagged by
  construction, but 10.9% of held-out real frames (13.3% on the 24 comparison clips). Joint-angle
  limits cause almost all of it. Widening the angle bands by a signer cross-validated margin
  (0.25) brings it to 6.0%: better, still well above the ≤ 2% target. An earlier CV run chose
  margin 3.0, which reported 2.7% only because it had effectively disabled the angle check.
- The fixer comparison has almost no signal. The new model produced only 3 flagged frames in
  709, so A, A+, B and C each acted on 2 frames, in two clips of one gloss ("computer"), and none
  of them made those frames pass. No ranking of the fixers can be drawn from this run.
- The new model is flagged far *less* than real held-out clips and sits closer to training clips
  (nearest-training DTW 0.170 vs 0.214 for real). It produces "average" motion of the training
  signers. That is good for plausibility and a warning for diversity.

## 1. Checker v2 calibration

60 calibration clips and 60 held-out clips (subsampled, seed 0), windowed fits (window 8), budget
1% shared across all checks.

| | Frames | Flagged | Rate |
|---|---|---|---|
| Calibration signers | 4,398 | 43 | 0.98% |
| Held-out signers | 2,805 | 306 | **10.9%** |

Held-out violations by kind: angle 320, residual 32, accel 28, speed 18, bone 14, jump 6. Shared
tail mass p = 0.0007. Fit cost: 10.9 s per frame per worker when run as 8 parallel workers (1.65 s
per frame measured alone in Task 2; the parallel figure is inflated by contention).

Reading: per-joint angle bands fitted on one set of signers are too narrow for new signers. The new
checks (bone, jump) carry little of the false-positive load.

### 1b. Recalibration with signer cross-validated angle margin (Task 6)

Same 60 + 60 clips, budget 1%, angle bands widened by a margin chosen with 5 signer-grouped folds
on the calibration clips (target out-of-fold rate 1.5%). If no margin reaches the target, the rule
takes the smallest margin with the lowest out-of-fold rate. Limits:
`configs/generation_limits_v2_cv.yaml`; report `data/generation_cache/calibration_v2_cv_report.json`.

| Angle margin | Out-of-fold rate | Angle flags (out of fold) |
|---|---|---|
| 0.1 | 3.00% | 30 |
| 0.25 to 3.0 | 2.43% | 0 |

No margin reached 1.5%, so the rule picked the smallest margin with the lowest rate: **0.25**.
Any margin from 0.25 gives the same out-of-fold rate; the rest of the out-of-fold load is speed
69, accel 64, jump 14, bone 12, residual 2.

An earlier version of the rule took the largest margin (3.0) when the target was missed. That
was a mistake. The margin widens each band by margin × width on both sides, so at 3.0 a band is
seven times its width: 40 of the 44 angle bands exceeded the full rotation range, and the angle
check was effectively disabled. Its "angle 0" and 2.7% result came from removing the check, not
from transfer across signers. That file has been replaced.

| | Frames | Flagged | Rate |
|---|---|---|---|
| Held-out signers, v2 | 2,805 | 306 | 10.9% |
| Held-out signers, v2 + CV margin 0.25 | 2,805 | 167 | **6.0%** |

Held-out violations by kind: angle 110, residual 32, accel 28, speed 18, bone 14, jump 6. The
non-angle counts are unchanged from v2; the margin cut angle flags from 320 to 110. Flagged
joints are mostly the wrists (17: 88, 16: 33, 19: 24). Calibration-side rate is 0.98%. The target
(≤ 2%) is missed by 4 points. Angle limits on the wrists still do not transfer to new signers, and
the out-of-fold estimate (2.4%) was optimistic for these held-out signers. This calibration reused the
cached fits, so no timing was measured.

The false-positive counts here include frames 0 to 15, which have little or no speed and
acceleration history. The comparison in section 2 counts only frames from t = 16, which is part
of why 10.9% here and 13.3% there differ.

## 2. Comparison: generators × fixers

24 held-out clips, free-running, k = 16 seed frames (the same first 16 real frames for every
config; the old model reads its last 8), per-clip seed, limits `configs/generation_limits_v2.yaml`,
guide scale 1.0 for C. "Real" is the real continuation through the same checks.

| Config | Raw flag rate | After fix | Fixes / clip | Jitter (m/s²) | Bone CV | Arm growth | Hand present | Flicker / clip | Nearest-train DTW | s / frame |
|---|---|---|---|---|---|---|---|---|---|---|
| real | 13.3% | 13.3% | – | 2.46 | 0.035 | 0.996 | 0.57 | 3.25 | 0.214 | – |
| old model, none | 30.5% | 30.5% | – | 4.12 | 0.079 | 1.087 | 0.43 | 3.46 | 0.228 | 4.7 |
| new model, none | 0.4% | 0.4% | – | 2.59 | 0.000 | 0.997 | 0.57 | 1.21 | 0.170 | 4.9 |
| new + A | 0.3%* | 0.3% | 0.08 | 2.59 | 0.000 | 0.997 | 0.57 | 1.21 | 0.170 | 4.0 |
| new + A+ | 0.3%* | 0.3% | 0.08 | 2.59 | 0.000 | 0.997 | 0.57 | 1.21 | 0.170 | 4.9 |
| new + B | 0.3%* | 0.3% | 0.08 | 2.58 | 0.000 | 0.997 | 0.57 | 1.21 | 0.170 | 4.1 |
| new + C | 0.3%* | 0.3% | 0.08 | 2.64 | 0.000 | 0.997 | 0.57 | 1.21 | 0.170 | 5.1 |

The "0.3%*" fixer rows are 2 of 709 frames. The new_none row's 0.4% is 3 of 709.

Checker v2 has `flicker_min_run: 1` in both limits files, which makes the flicker check a no-op
(a run shorter than 1 never occurs). The flicker numbers in the table come from the metric, not
the check.

\* With a fixer the raw rate counts frames flagged before fixing; 2 frames were flagged and fixed
in each fixer config (the third new_none flag, in clip 12317, did not recur once the earlier frame
was changed). After every fixer both frames still failed: B used all 4 resamples and fell back to
A+ both times; C's guided chunk failed and fell back to A+ both times. Bone CV is 0 for the new
model by construction (lengths fixed from the seed). Seconds per frame are wall-clock under two
parallel runs and other load, so treat them as rough; most of the cost is the windowed SMPL-X fit,
not the generator or fixer.

The violation kinds of the two failing frames were not recorded in this run, so the reason the
fixers failed is unknown. The fixers address different kinds. A clamps angle, speed and
residual. A+ adds acceleration and arm bone length. No fixer addresses `jump` or `flicker`; B and C
fall back to A+. If the frames failed on a `jump`, every fixer fails by construction. The script
now writes each flagged frame's kinds, joints and outcome to the per-clip JSON and reports
after-fix failures by kind, but the comparison was not rerun.

## 3. Targets

| Target | Result |
|---|---|
| Checker held-out false-positive rate ≤ 2% | **Missed**: 10.9% with v2; 6.0% with the CV angle margin 0.25 |
| New model flag rate within 2× real | Met (0.4% vs 13.3%; far below) |
| New model arm growth 1.00 ± 0.02 | Met: 0.997 |
| After-fix failure rate below A's | Not testable: 2 flagged frames per config, all fixers left both failing |
| A+ jerk below A's | Not testable (identical: 2.59) |
| C ≥ B ≥ A on motion quality | Not testable; C's jitter is slightly higher (2.64) on the two touched clips |

## 4. Findings

1. **The representation fix worked.** Fixing bone lengths from the seed and generating
   directions removed the arm stretch (1.087 → 0.997) and nearly all checker flags. Hand
   hysteresis cut flicker below real (1.2 vs 3.3 per clip).
2. **The checker's angle limits are the weak part.** They flag one real held-out frame in ten.
   Calibrating an angle margin with signers held out (section 1b) chose 0.25 and cut the
   held-out rate to 6.0%, still well over the target. Angle flags on the wrists (joints 16, 17, 19)
   remain at 110 frames. A first CV run looked better (2.7%) only because margin 3.0 had
   effectively disabled the angle check. The comparison in section 2 still uses the v2 limits.
3. **The fixers are untested on real failures.** The new model rarely fails, so this setup cannot
   rank them. A meaningful test needs frames that fail: either the old model's output (30.5%
   flagged) through each fixer, or injected faults (bone stretch, joint jumps) on the new model.
4. **Watch for copying and low diversity.** Generated clips are closer to their nearest training
   clip than real held-out clips are (0.170 vs 0.214) and less flagged than real data. Before using
   them as classifier training data, measure diversity across seeds and the downstream classifier
   effect.
