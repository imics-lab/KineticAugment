# docs/

| Item | Description |
|---|---|
| `00_Introduction.md` | Introduces skeletal-motion augmentation and the framework’s motivation |
| `01_Core_Principles.md` | Explains physical plausibility and task-level semantic constraints |
| `04_Task_Specific_Profiles.md` | Explains how YAML profiles select and configure augmentations |
| `05_Validation_Framework.md` | Describes checks for physical validity and task-level quality |
| `06_Roadmap.md` | Current status (early stage) and the planned Phases 6 to 9 |
| `07_Object_Aware_Constraints.md` | Planned (Phase 7): contact and penetration against objects, floor and scene |
| `08_Differentiable_Losses_and_Violation_Report.md` | Planned (Phase 8): constraints as losses and as a per-frame, per-joint report |
| `09_Plausibility_Metrics_and_Validation.md` | Planned (Phase 9): floor and object metrics, validation on recorded grasps |
| `Augmentation_Validation_Proposal.md` | Claude-reviewed design for raw MediaPipe validation: missingness, per-part coverage, mathematical tests, compatibility inventory, and implementation gates |
| `Augmentation_Grounding.md` | Research-grounded catalogue of meaning-preserving augmentations (tiers, invariant checks, ASL-LEX gating), the augmentation trials (2026-10-11, Tier 1 rework 2026-10-29), and recommended ranges from the 2026-11-02 tolerance report |
| `augmentation-evidence/` | Source-level evidence notes behind `Augmentation_Grounding.md` (sign linguistics, SLR augmentation literature) and the research reports with their notes (tolerances, finger/face, ADL objects, and the week-6 glossary of 351 candidate SLR and ADL augmentations), each claim with URL and verification label |
| `GLOSSARY.md` | Defines terminology used throughout the framework documentation |
| `Generation_Loop_Phase1.md` | Phase 1 results for the generate–check–fix loop: calibration false-positive rate, stand-in recall and repair numbers, targets met, findings and next steps |
| `Generation_Loop_Phase2b.md` | Phase 2b results: checker v2 calibration (held-out false-positive rate), skeleton-constrained chunk model vs first model, fixers A/A+/B/C comparison, targets and findings |
| `Generation_How_It_Works.md` | Plain-language guide to the chunk diffusion sign generator: data, bone-direction representation, model, diffusion theory (x0 vs v-prediction, relative targets), training, sampling, check-fix loop, known problems and ideas |
| `Generation_Chunk_Retrain.md` | Chunk model retrain results: v-prediction and relative-target ablation, evaluation table, investigation of hand shake (sampler noise), both-hands raising (training data) and gloss use |
| `Mirror_Unsafe_Signs.md` | Which signs cannot be mirrored (absolute-direction glosses, HEART by caution), the blacklist, and a check of our 334 clips (all 39 glosses safe) |
| `Week4_Decisions_and_Questions.md` | Brief week-4 decisions and open questions for the advisor (2026-11-11) |
| `Week5_Face_Finger_Augmentations.md` | Week-5 review of the face and finger augmentations: inventory, measured behaviour on 19 clips, fixes and candidate additions |
| `V1_Findings.md` | Presentation-ready summary of what V1 established: the result, findings, decisions, and open questions |
| `V1_Problem_Scope.md` | Scopes the MediaPipe ↔ SMPL-X round-trip conversion task and its success criteria |
| `V1_Review_Assessment.md` | Empirical test of the external V1 approach review: claim verdicts, missed errors, and recommended next steps (2026-10-05) |
| `V1_2_Assumptions.md` | V1.2 assumption ledger, dependency map, verification order, and failure traces |
| `V1_2_Findings.md` | Measured V1.2 hand round-trip results, assumption status and next steps |
| `V1_2_Implementation_Evidence.md` | Measurements taken while implementing V1.2 (synthetic gates, batch coupling, extraction determinism), kept with their provenance |
| `V1_3_Face_Design.md` | Approved V1.3 design: SMPL-X neck, head and jaw from FaceLandmarker, signed hand-to-face distances with ASL-LEX regions, and the face stream |
| `V1_3_Findings.md` | Phase-A gate results for the V1.3 face fit: head pose, jaw, ear placement, hand-to-head distances, the depth-gap diagnostic, and the F1–F6 verdicts (2026-10-07) |
| `V1_3_Training_Data_Audit.md` | Independent audit of face features for landmark-based recognition, including tests, geometry risks, research comparisons and proposed training gates (2026-10-11) |
| `V1_3_Audit_Evidence.json` | Cache fingerprints, synthetic counterexamples and fresh fitting measurements supporting the training-data audit |
| `V1_3_Face_Integration_Results.md` | Real-cache coverage, geometric and masking regressions, reproduction commands, and recognition-data limitations for the V1.3 integration |
| `V1_3_Face_Integration_Evidence.json` | Compact machine-readable aggregate and per-clip evidence from the real-cache validation |
| `V1_3_Head_Placement_Spike_08925.md` | One-clip spike: pose-only proximity, 11-point pose-face head placement, depth correction, and a roll traced to pose-world face points (2026-10-18) |
| `O11_Frame_Alignment.md` | Cross-clip test of O11 (2026-10-18): pose-world vs image roll is ~1-2°, so no roll correction is needed; the pose-face Kabsch vs R_head gap comes from pose-world face distortion; pitch/yaw still open |
| `Week_2_Findings.md` | Round trip on 20 unseen clips, what its error is made of (systematic vs varying), and the agreed plan for metrics and smoothing (2026-10-07) |
| `Hand_Pipeline_Variants.md` | The two saved hand pipelines (one shape per track, with and without a per-frame scale), what differs between them, their files, and how to compare them on a classifier (2026-10-29) |
| `Augmentation_Ranges.md` | Proven against used range for every week-4 augmentation, the 25% rule, and the three week-4 profiles |
| `augmentation-lab.md` | The Augmentation Lab: share mode and full mode, building the zip, and using saved settings |
| `media/` | Images and placeholder assets referenced by documentation |
| `research-guide/` | Source-grounded research onboarding, verification status, and practical learning roadmap |
| `superpowers/` | Design specs (`specs/`) |
| `legacy/` | **Legacy.** Outdated original architecture, catalogue and roadmap docs |
| `index.md` | This index |
