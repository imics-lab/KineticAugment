# Anatomical feasibility statistics: design

Date: 2026-11-30. Branch: `feat/augmentation-validation`. Builds on
`2026-11-17-augmentation-validation-design.md`.

## Intent

The validator checks that each week-4 augmentation did what its draw promised. It does not say
whether the generated sign is something a human body could do. The owner wants to know, across a
whole generated run, how often each augmentation pushes the body past what is anatomically
feasible, and by how much. This is a run-level report for tuning ranges, not a per-sample gate.

## Goals

- For every validated sample, measure five kinds of infeasibility at every pose-changing chain
  step, before and after the step:
  1. **joint past limit**: a body or finger joint angle outside its limit;
  2. **too fast**: a body joint turning faster than its speed limit;
  3. **hand into head**;
  4. **hand into body** (torso, the other arm);
  5. **hand into hand**.
- Count a violation for a step only where the step made things worse than its input at that frame
  (or, for timing steps, than its input's clip-level worst; see below).
- Write a run-level table to `validation/summary.json` and `validation/summary.md`: one row per
  chain entry plus a "whole sample" row (final clip vs source), one column per kind.
- Report the source clips' own infeasibility once per run as a baseline (fitting noise).

## Non-goals

- No per-sample pass or fail. Feasibility never changes a sample's or step's `status`, the exit
  code of `scripts/validate_samples.py`, or the existing attention table.
- No fixing, clamping or rejecting of samples.
- No new limit values. Limits come from the existing tables (below), as they are.
- No finger speed limits (the tables have none); no face or jaw feasibility.
- No PyBullet or other new dependency.

## Anti-goals

- A measurement that cannot be made (invalid frame, missing hand, no limit for that joint) is
  counted as not evaluated, never as zero or feasible.
- The measurement must not call the augmentation code it judges. Forward kinematics, angle
  extraction and distances are written in the validator (`validation/`), from the clip's own
  `rotations`, `rest_joints` and `parents`.
- Source fitting noise must not be blamed on an augmentation: a joint already past its limit in
  the input only counts if the step pushes it further past.

## Limits (owner's choice: the existing January tables, for now)

- **Body joints:** `SMPLX_JOINT_LIMITS` in `src/kinetic_augment/body_model/joint_mapping.py`, per
  joint `{x, y, z: (min, max)}` radians. *Builder's call, flagged:* read against the joint's local
  axis-angle vector component by component, the same way the old `JointLimitConstraint.check`
  (`constraints/joint_limits.py`) does. This is approximate for large rotations; the report says
  so in a footnote. Joints not in the table (collars, eyes, jaw, pelvis) are not evaluated.
- **Fingers:** `FINGER_JOINT_LIMITS` and `THUMB_JOINT_LIMITS`, given by motion, not joint. Map
  them to MANO joints: per finger, joint 1 = MCP (flexion and abduction), 2 = PIP, 3 = DIP; thumb
  joint 1 = CMC (flexion and abduction), 2 = MCP, 3 = IP. Angles are the joint's rotation vector
  projected on the flexion and abduction axes of the per-joint basis the finger checks already
  build from `rest_joints` (`checks/hands_face.py::_joint_bases`, validator code, so reuse is
  allowed). Twist is not evaluated.
- **Speed:** `SIGN_LANGUAGE_VELOCITY_LIMITS` in `constraints/velocity_limits.py`, rad/s per body
  joint. Speed at frame t = angle of `R_t^T R_{t+1}` over `times_s[t+1] - times_s[t]`, both frames
  `body_ok`.
- **Known mismatch, kept on purpose (owner's decision, 2026-11-30):** on source clip 01991 the
  table puts the elbows past their y limit on 98-100% of frames (worst 62°) and the right wrist
  past its z limit on 100% (worst 38°), because the table labels elbow flexion as x while in the
  SMPL-X T-pose the elbow bends about y. The table is used unchanged anyway; the report states
  this mismatch next to the body joint-limit column. Shoulders, spine, neck and speed looked
  plausible on that clip.
- **Next (separate work):** replace the table with ranges learned from the real fitted clips.
  Keep the limits behind one loader in `feasibility.py` so that swap touches only the loader.
- The report header names the limit source ("joint_mapping.py / velocity_limits.py, January 2026,
  uncited") so a later swap to data-driven limits is visible.

## Contact geometry

- **Hand points:** per hand, the SMPL-X wrist and 15 finger joints, posed by validator forward
  kinematics, plus five fingertip points extrapolated past each distal joint along the distal
  bone by 0.8 of that bone's length (*my call*: no skinning, so no mesh and no call into
  `outputs.py`). Only hands with `hand_valid` at that frame.
- **Body as capsules:** head (head joint, jaw), torso (spine3/neck down to pelvis), upper arm
  and forearm of each side, and for hand-into-hand, the other hand's palm and finger bones.
  *My call:* capsule radii are fixed fractions of segment lengths read from the clip's current
  `rest_joints` (for example forearm radius = a fraction of elbow-to-wrist length, torso radius
  = a fraction of shoulder width, head radius = a fraction of neck-to-head length), so they
  follow `body.limb_length_scaling` with no mesh. The builder picks the fractions, states them in
  code, and sanity-checks them once against a skinned rest mesh in a test. Coarse radii are
  acceptable because only added depth counts. A hand is never tested against its own forearm
  capsule.
- **Validity:** joint limits, speed and the torso and arm capsules use frames with `body_ok`;
  finger limits and hand points use `hand_valid` for that side; a contact frame needs both
  (*my call*; no stricter hand-fit gate).
- **Penetration depth** = max(0, radius - distance to axis) per hand point; a frame's value is the
  worst point. Hand-into-head is the head capsule only; hand-into-body is torso plus the other
  arm; hand-into-hand is the other hand's capsules.
- Signs legitimately touch the face and the other hand. The worse-than-input rule handles that:
  only added depth counts.

## Worse-than-input rule

- For each kind, measure every frame of the step's `before` and `after` clip. The excess is
  `max(0, value - limit)` (angles, speeds) or the penetration depth (contacts).
- **Same frame count** (all non-timing steps): a frame counts for the step when
  `after_excess - before_excess > margin`. Margins: 1° for angles, 5°/s for speed, 2 mm for
  contact. The added amount is that difference.
- **Timing steps** (`temporal.time_warp`, `temporal.frame_drop`; frames do not align): per joint
  or contact kind, compare the clip-level worst excess, after vs before; a sample counts when the
  after worst exceeds the before worst by the margin. Speed is the kind these steps can change.
- Clip-level comparisons for timing steps can be swayed by one noisy source frame; the report
  footnotes this.
- **Whole-sample row:** the same comparison between the final clip and the source clip (clip-level
  worst when frame counts differ, per frame otherwise).

## Which steps are measured

Pose-changing clip-stage entries: `fingers.joint_coupled_noise`, `fingers.handshape_jitter`,
`body.tier1_arm_joints`, `body.joint_coupled_noise`, `body.limb_length_scaling`,
`body.movement_size`, `body.location_jitter`, `temporal.time_warp`, `temporal.frame_drop`.
Scene entries (rigid transforms of the whole scene), `face.expression_jitter` and the outputs-stage
`temporal.hand_dropout` do not change the body's own pose and are listed as "not measured".
Gated or skipped steps (`gated` or `draw is None`) are not counted in that row's denominator.

## Where it lives

- `src/kinetic_augment/validation/feasibility.py`: limits loading, validator forward kinematics,
  angle and speed measures, capsules and penetration, `measure_clip(clip, ctx) -> ClipMeasures`
  and `compare(before, after) -> StepFeasibility`.
- `validate_sample` adds a `"feasibility"` block to each sample report: per measured step and for
  the whole sample, per kind, whether it counted, the added excess, the worst frame and the joint
  or region most affected; plus per kind the number of frames not evaluated. The source clip's
  own measures go in a `"source_baseline"` block.
- `_summarise` / `_markdown` add a **Feasibility** section:
  - table rows = measured entries + "whole sample"; columns = the five kinds;
  - cell = `k / n samples` (n = samples where the entry applied), median and worst added excess
    with units, and the top three joints or regions;
  - a baseline line per kind: share of source clips past a limit and worst excess;
  - the limit-source footnote and the axis-angle approximation footnote.
- Tests in `tests/test_validation_feasibility.py` with synthetic clips: a joint pushed past its
  limit counts; one already past and unchanged does not; a faster time warp counts as too fast;
  a hand moved into the torso capsule counts; an invalid frame is not evaluated, not zero; the
  summary table aggregates counts correctly. Plus a smoke run on a cached real clip.

## Approaches considered

- **A. Per-step measurement during replay (chosen).** Attributes each violation to the
  augmentation that added it; reuses replay snapshots; costs forward kinematics per step.
- **B. Final sample vs source only.** Cheaper, but a sample with five applied entries cannot say
  which one caused the problem. Kept only as the "whole sample" row.
- **C. A separate script over a run.** Leaner validator, but a second tool and a second report.

## Left to the builder

Capsule endpoints in detail, vectorisation, JSON field names within the shapes above, how many
regions the "top" lists show beyond three, and test fixtures.
