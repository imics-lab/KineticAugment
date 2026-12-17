# ADL full-body SMPL-X starting point: design

Date: 2026-11-29. Status: approved by the owner on 2026-11-29 (approach A, contact windows added).

## Intent

KineticAugment fits MediaPipe landmarks to SMPL-X, edits the body, and reads it back as MediaPipe
landmarks. That path was built for sign language and fits only the arms (plus MANO hands and a
FLAME-style face). The project is starting on activities of daily living (ADL) with the
ETRI-Activity3D dataset, where people stand, walk, kneel, bend and sit, and interact with objects.

The goal is a **starting point for ADL augmentations**: every ETRI clip loaded as a whole-body SMPL-X
sequence (body, legs and MANO hands), with the hand-object contact information from Hands23 carried
alongside, in the same clip structure the existing augmentation chain works on, and read back as
full MediaPipe-format landmarks. No augmentations are being designed now. The owner said future
augmentations will mostly act on the **human body**, so body fidelity is the priority and objects
stay a light annotation.

Background: `docs/ETRI_Hands23_vs_MediaPipe.md` (why Hands23 is the hand-object source) and
`docs/augmentation-evidence/reports/Object handling for ADL augmentation.md` (why contact matters to
body edits).

## Goals

1. **Whole-body fit.** Fit the SMPL-X root, spine, hips, knees, ankles and feet, in addition to the
   arms, from MediaPipe's 33 world pose landmarks, frame by frame.
2. **Hands without a face.** Keep MANO hands wherever MediaPipe found them, even though every ETRI
   face is blurred and the head fit is never reliable.
3. **Contact carried with the clip.** Store the Hands23 per-frame, per-hand results (hand found,
   contact state, held-object box, scores) on the clip, matched to the SMPL-X left and right hands.
4. **Full readback.** Read all 33 MediaPipe pose landmarks back from the posed SMPL-X body (today
   only the six arm rows are filled), plus the two 21-point hands.
5. **ETRI in, measured.** A loader and a cache step for the ETRI clips, and a round-trip report per
   clip and per joint group (torso, arms, legs, hands) so the fit quality is known before anyone
   augments on top of it.
6. **Visible.** The ETRI viewer (`demo/etri_viewer/`) can show the read-back landmarks next to the
   extracted ones.

## Non-goals

- New augmentations, or tuning existing ones for ADL.
- Face fitting on ETRI (faces are mosaicked; the head stays at rest pose apart from what the pose
  landmarks give).
- 3D objects: no object meshes, 6-DoF object poses, depth, or physics. Hands23 boxes stay 2D.
- Video-to-SMPL-X regressors (SMPLer-X, Multi-HMR, GVHMR, WHAM): approach B, deferred.
- Recovering the hands MediaPipe misses (e.g. rerunning MediaPipe Hands on crops around Hands23 hand
  boxes). It is the obvious next step but separate work.
- Downloading the full ETRI dataset; the four sample clips are the test bed.

## Anti-goals (would be a failure even if it works)

- **Changing sign-language results.** The whole-body fit is opt-in. With it off, the existing arm-only
  fit, readback and tests must produce identical output.
- Leg and spine fitting that makes the arm fit worse.
- New dependencies (the project rule), or anything that needs a GPU.
- Silently invented geometry: a joint the landmarks don't support must be marked as not observed,
  not presented as fitted.

## Constraints

- Python 3.9+, Black at 100 characters on new code only, tests for new code, code under
  `src/kinetic_augment`, scripts in `scripts/`.
- No new dependencies. Hands23 itself stays in its separate `.venv-hands23`; this work only reads its
  JSON output (`data/etri_activity3d/hands23/`).
- SMPL-X and MANO models are licensed local files (`models/`).
- MediaPipe world landmarks are metric 3D *estimates* from one image, centred between the hips. Depth
  errors (leaning, kneeling) will carry into the fit; the round-trip report must make them visible.
- The downstream classifier reads raw MediaPipe landmarks (image and world). Output fidelity to the
  input landmarks is the measure of success, not anatomical truth.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Extend the existing analytic fitter (`converter.fit_body` + `swing_ik`) to the whole body | Faithful to the MediaPipe input the classifier reads; runs on CPU; no new dependencies; reuses readback and the augmentation chain. Weak where MediaPipe's own 3D is wrong. |
| B | A video-to-SMPL-X regressor (SMPLer-X, Multi-HMR, GVHMR, WHAM) | Better 3D and occlusion handling, but GPU, heavy new dependencies, mostly non-commercial licences, and its body won't match MediaPipe's landmarks, so the round trip drifts from what the classifier sees. |
| C | B as initialisation, refined to the MediaPipe landmarks with A | Most accurate; most work; carries B's costs. |

The owner chose **A** on 2026-11-29. B can be tried later as a spike if A's 3D is poor on kneeling or
bending clips.

## How it works today (relevant parts)

- `face_pipeline.run_clip(hands: HandClip, face: FaceClip, models)` is the round trip. Per clip it
  fits one body shape (`shape.fit_shape`) and MANO hands per track; per frame it calls
  `converter.fit_body(pose_world[t], visibility >= 0.5, skeleton)`, then `assembly.attach_hands`,
  `fit_head`, `pose_mesh`.
- `fit_body` sets the root from the shoulder axis plus the nose (falling back to the hips), solves
  only `SMPLX_ARM_BONES` with `solve_swing_ik` (generic over a list of bones), hangs unobserved arm
  bones, and sets translation from the mean arm residual. It needs both shoulders.
- Hands count as valid only when `geometry_valid_mask(head_reliable, ...)` holds, so with no face,
  every hand is dropped (`face_pipeline.py:499`).
- `augmentations/clip.py: clip_from_result` builds the `ClipData` the chain runs on (55 joint
  rotations, translation, betas, hand and face data, a weak camera, a scene transform).
- `augmentations/outputs.build_outputs` reads back MediaPipe-layout outputs but fills only pose rows
  11-16.
- The ETRI `<n>_RGB_hands.npz` files are valid `HandClip`s (schema 1) and the `<n>_RGB_face.npz`
  files are valid `FaceClip`s with no valid frame.

## Design (decided)

1. **Opt-in whole-body mode.** A single switch (e.g. `body="full"` vs the default `"arms"`) on the
   fit and the readback. Default behaviour is untouched.
2. **Root from the pelvis.** In full mode the root rotation comes from the hip axis and the
   hip-to-shoulder direction, and translation from the pelvis, instead of the shoulders and the arm
   residual. Torso bend between pelvis and shoulders is spread over the SMPL-X spine joints.
3. **Legs and feet by swing IK.** Hip, knee and ankle bones (and the foot from the heel and foot-index
   landmarks) are added as bones to `solve_swing_ik`, using its existing "skip unobserved bones"
   behaviour. Unobserved leg bones stay at rest and are flagged as not placed, never invented.
4. **Neck and head from pose landmarks.** Without a face fit, the neck and head take a coarse
   orientation from the nose, eyes and ears in the pose landmarks, flagged as coarse.
5. **Hands without a face.** In full mode, hand validity no longer requires a reliable head; it
   still requires the body fit and the existing wrist-correction checks.
6. **Contact annotation.** A per-clip contact track built from the Hands23 JSON: per frame and per
   anatomical side, whether a hand was found, its contact state, the object box (image coordinates)
   and scores. Hands23 sides are matched to the SMPL-X sides by nearest pose wrist when the two
   disagree. It rides on `ClipData` (or next to it) through the chain; transforms that swap sides
   (mirror) swap it. It is data only: nothing enforces contact yet.
7. **Full readback.** `build_outputs` in full mode fills all 33 pose rows from the posed SMPL-X joints
   and surface points (face points from head vertices, foot points from foot vertices).
8. **ETRI loader, cache and report.** Load `data/etri_activity3d/landmarks/<n>_RGB_{hands,face}.npz`
   and `data/etri_activity3d/hands23/<n>_RGB_hands23.json` into one clip; a script runs the round
   trip on all ETRI clips, caches the result, and writes a report of read-back vs input error per joint
   group, per clip, plus how many frames had each limb observed.
9. **Viewer.** `scripts/export_etri_viewer.py` adds the read-back landmarks; the viewer can draw them
   over or next to the extracted ones.

## Decisions made after review (designer's calls, open to the owner's correction)

A builder review raised four points. None needed the owner; each is settled here.

10. **Scope of full mode: ADL only.** Full mode is built and validated for ETRI. It must not crash on
    upper-body sign clips: on a frame where either hip is unreliable it falls back to today's
    shoulder-rooted torso and marks the legs not placed. It is not tuned or measured on sign data.
11. **Image-space readback.** The classifier reads image coordinates too, so the report covers both
    world and image error. In full mode the camera is fitted on all observed pose rows (not only the
    arms) with a **per-frame scale**, smoothed over time, because ETRI people walk towards and away
    from the camera. Arm-only mode keeps today's single-scale `WeakCamera`. Scene augmentations that
    use the camera must accept the per-frame scale; that is part of this work.
12. **Unobserved landmarks are output and flagged.** The readback emits all 33 pose rows (MediaPipe
    always does), positioned from the posed body, plus a per-row **observed mask** on the outputs: true
    only where that landmark was fitted from input (coarse head rows 0-10 are flagged coarse, not
    observed). The mask travels through `ClipData`, the cache and the viewer, so nothing invented is
    presented as fitted, and a classifier can use it the way it uses MediaPipe visibility.
13. **Arm quality bar.** Moving the root to the pelvis will shift the shoulders. The report compares
    full mode with arm-only mode on the same ETRI clips. Accepted: median arm-joint (shoulder, elbow,
    wrist) world error rises by at most 1 cm per clip. If a clip exceeds it, add a final step that
    anchors the shoulders to their observed positions through the spine before solving the arms.

## Contact windows (owner's decision, 2026-11-29)

Hands23 decides contact per frame from the 2D image, with no time or 3D check. On ETRI it is often
right but also misses (a fork hand marked "no contact"), mislabels (hand-to-mouth as "other person"),
flickers frame to frame, and 10% of its hand boxes are not near either pose wrist. So the contact
annotation (Design point 6) is turned into **contact windows** by a rule, and the rule is checked
against hand labels.

14. **Raw labels kept.** The per-frame Hands23 results stay on the clip unchanged, so the rule can
    change later.
15. **Window rule.** Per anatomical hand:
    - drop Hands23 hands whose box is far from the matching pose wrist;
    - merge labels: "object" = object contact; "self" and "other person" = body contact (on ETRI,
      almost always the person's own body or face);
    - smooth in time: a window opens after a few consecutive contact frames and closes after a few
      without; short gaps are filled and single-frame blips ignored;
    - a cheap body cross-check raises or lowers each window's confidence, never replaces Hands23: the
      wrist is nearly still during a hold, and near the head for hand-to-mouth.
    Each window records hand, kind (object or body), start and end frame, confidence, and the
    object box over the window. Thresholds are the builder's to choose and must be named constants.
16. **Hand-labelled check.** The owner labels contact start and end per hand on the four sample
    clips in the ETRI viewer (a labelling mode that writes a small JSON file of windows per clip).
    The report compares rule windows with labels: missed contacts, false contacts, and start and end
    timing error. Until labels exist the report says the contact numbers are unverified.

## Left to the builder

- Exact visibility thresholds for legs and feet (ETRI leg visibility is often low when seated or
  kneeling), and whether to smooth over short gaps.
- How torso bend is split across spine joints, and how the pelvis frame is defined when one hip is
  unreliable.
- Which SMPL-X vertices stand in for the MediaPipe face and foot points in the readback.
- Where the contact track lives (a field on `ClipData` or a sibling structure) and how each existing
  scene transform treats it.
- Body-shape fitting in full mode (whether `fit_shape` should use leg lengths).
- File layout, function names, tests, and the report format.
- Whether `fit_clip_camera` needs adjusting when hands are mostly missing (not yet checked).

## Done means

- The four ETRI sample clips go through the full-mode round trip without errors, with a report of
  per-group error and observed-frame counts.
- Read-back landmarks are visible in the ETRI viewer next to the extracted ones.
- Contact windows are computed for all four clips and shown in the viewer; the viewer has a labelling
  mode, and the report compares windows with labels once the owner has labelled the clips.
- Every existing test passes and the arm-only path gives identical output.
- New code has tests that run without the licensed models where possible (skipping otherwise, as
  the existing V1 tests do).
