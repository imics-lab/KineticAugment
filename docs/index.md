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
| `augmentation-evidence/` | Source-level evidence notes behind `Augmentation_Grounding.md` (sign linguistics, SLR augmentation literature) and the tolerance report with its notes, each claim with URL and verification label |
| `CORE4D_Ground_Truth_Validation.md` | The ETRI object, contact and body methods scored against CORE4D ground truth (31 views, 16 sequences): alignment check, per-experiment numbers and verdicts, what changes for the ETRI verdicts, and the recommended method stack |
| `ETRI_Full_Body_Round_Trip.md` | Full-mode round trip on the four ETRI clips: arm quality bar before/after, group errors, why the arms drifted, the full-mode shape and translation fixes |
| `ETRI_Hands23_vs_MediaPipe.md` | Hands23 vs MediaPipe (Hands and the object detector) for hands and held objects on the four ETRI sample clips; why Hands23 replaced the object detector |
| `ETRI_Object_Contact_Experiments.md` | Object localisation, depth, 3D object, contact and body-correction experiments on four ETRI clips: methods, numbers, verdicts, what to use, limitations and the owner review items |
| `GLOSSARY.md` | Defines terminology used throughout the framework documentation |
| `Generation_Loop_Phase1.md` | Phase 1 results for the generate–check–fix loop: calibration false-positive rate, stand-in recall and repair numbers, targets met, findings and next steps |
| `Mirror_Unsafe_Signs.md` | Which signs cannot be mirrored (absolute-direction glosses, HEART by caution), the blacklist, and a check of our 334 clips (all 39 glosses safe) |
| `Week4_Decisions_and_Questions.md` | Brief week-4 decisions and open questions for the advisor (2026-11-11) |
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
| `superpowers/` | Design specs (`specs/`) and implementation plans (`plans/`) |
| `legacy/` | **Legacy.** Outdated original architecture, catalogue and roadmap docs |
| `index.md` | This index |
