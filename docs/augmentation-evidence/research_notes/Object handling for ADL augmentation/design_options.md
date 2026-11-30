# Design options for handling objects in skeleton augmentation for ADL recognition

Research notes, 2026-11-25. Scope: how KineticAugment (MediaPipe landmarks -> SMPL-X/MANO -> anatomical
edits -> MediaPipe landmarks) could represent and preserve hand-object / body-object interaction for
ADL datasets such as ETRI-Activity3D. Dates are flagged per source. Claims from search snippets that
were not checked against the full paper are marked "(snippet)".

## Q1. Object-agnostic options: what is safe without modelling objects?

### Takeaway
Without any object signal, the only principled lever is to treat the hand (wrist + fingers) as an
end-effector whose world trajectory is "owned" by the object during contact, and either (a) restrict
edits to body parts and time spans not in contact, or (b) keep the end-effector target fixed and
re-solve IK for the rest of the arm. The literature supports the masked-regularisation and
"keep close pairs close" ideas, but I found no paper that detects hand-object contact from human hand
kinematics alone and validates it; that detector would be a home-grown heuristic.

### Cited Findings
- InterAct (arXiv 2509.09555, Sep 2025, preprint) re-optimises human motion after an edit with
  `E_aug = E_align + E_reg + E_s`: `E_align` preserves the human-object vertex distance matrix,
  weighting each pair by the inverse square of its original distance (close pairs preserved most
  strictly); `E_reg` keeps *non-interacting* body parts near their original pose via a mask; `E_s` is
  smoothness. 300 optimisation iterations on body pose. — [InterAct](https://arxiv.org/html/2509.09555v1)
- InterAct discards augmented samples when the displacement is unreasonable, when there is significant
  human-object or self-penetration, or when alignment fails (high loss or excessive jitter), i.e. an
  explicit "generate, check, reject" filter. — [InterAct](https://arxiv.org/html/2509.09555v1)
- The interaction-mesh idea (Ho, Komura & Tai, "Spatial relationship preserving character motion
  adaptation", ACM TOG / SIGGRAPH 2010, pre-2019 but foundational) encodes spatial relationships
  between body parts and objects as a mesh; editing that minimises mesh deformation keeps those
  relationships and reduces interpenetration, and applies to interactions with and without contact. —
  [SIGGRAPH archive](https://history.siggraph.org/?p=105435);
  [Northumbria portal](https://researchportal.northumbria.ac.uk/en/publications/spatial-relationship-preserving-character-motion-adaptation/)
- The interaction mesh is still the dominant tool in 2025-2026 retargeting: OmniRetarget (arXiv
  2509.26633) uses it for humanoid loco-manipulation with hard constraints (foot sticking,
  non-penetration, joint/velocity limits); DexOAK (arXiv 2610.26762) minimises an interaction-graph
  Laplacian over a joint hand-object graph then fine-tunes with contact and non-penetration losses;
  C2Dex (arXiv 2608.07045) uses Laplacian coordinates over a hand-object volumetric graph. (snippet) —
  [OmniRetarget](https://arxiv.org/pdf/2509.26633); [DexOAK](https://arxiv.org/pdf/2610.26762);
  [C2Dex](https://arxiv.org/pdf/2608.07045)
- Kinematics-only phase segmentation: a CMU study splits grasping into pregrasp / static grasp /
  manipulation using fingertip-polygon area (hand preshape) and hand speed, without object vision
  (pre-2019, glove-era work). — [CMU RI](https://ri.cmu.edu/publications/determination-of-motion-breakpoints-in-a-task-sequence-from-human-hand-motion)
- A 2025 paper on grasp prediction from local finger motion dynamics warns that relying solely on the
  hand trajectory in global tracking space "may lead to misinterpretations and data leakage". (snippet) —
  [Grasp Prediction based on Local Finger Motion Dynamics](https://arxiv.org/html/2506.10818v1)
- HANDdata (2023) logs wrist/finger kinematics plus proximity sensing with touch and lift-off events,
  usable as ground truth to validate a kinematics-only contact detector. —
  [HANDdata, PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10290694/)
- Robot-side analogue: segmenting at end-effector velocity zero-crossings to find contact transitions.
  (snippet) — [arXiv 2605.17601](https://arxiv.org/pdf/2605.17601)

### Inferences
- **Option A0, "global-only edits" (cheapest, days).** Augmentations that apply one rigid or uniform
  transform to *everything* (body and, implicitly, the unseen object) cannot break hand-object
  relations: viewpoint rotation, global scale, translation/uncentre, mirroring, uniform time
  warp/speed. In KineticAugment these are already the Tier 1 global ops (`augmentations/tier1.py`:
  mirror, view, duration, scale, uncentre). They are object-safe by construction, with one caveat:
  mirroring changes handedness, which is label-safe for "drinking" but would turn a right-handed
  pour into a left-handed one (plausible for ADL, unlike some signs).
- **Option A1, "edit only the non-contact chain" (days to 1-2 weeks).** Mask edits to body parts not
  involved in the interaction (legs, torso lean, head, the *free* arm), in the spirit of InterAct's
  `E_reg` mask. Needs a per-clip or per-class "active hand" label, which can be inferred from wrist
  speed (the hand that moves more is active) or set per class.
- **Option A2, "end-effector lock + IK re-solve" (1-3 weeks).** Detect probable contact windows from
  hand kinematics (low wrist speed + stable finger flexion/closed preshape + hand near a body landmark
  such as the mouth for eating/drinking). Inside windows, keep the wrist world position (and optionally
  orientation) fixed and re-solve shoulder/elbow with the existing IK (`body_model/swing_ik`) so arm
  angle edits become elbow-swivel / shoulder redistributions that keep the hand on target. Outside
  windows, blend back to the freely edited motion. This is the skeleton-only version of "keep close
  pairs close".
- **Hand-to-body contacts are already observable.** For ADL, many key contacts are hand-to-face
  (eating, drinking, taking medicine, phone call, brushing teeth). These can be preserved without any
  object: keep hand-to-mouth/ear distance at its original value during frames where it is small. This
  reuses the "hand proximity to face" priority already in the project for sign language.
- **Risk:** without objects, A2 cannot tell "holding a cup on the table" from "resting the hand";
  locking both is conservative, which is safe but reduces augmentation diversity.

### Gaps
- I found no validated, published detector of hand-object contact onset/offset from 3D hand
  landmarks alone for ADL video; precision/recall of such a heuristic is unknown and would need
  measuring (e.g. against HANDdata events or a small hand-labelled ETRI subset).
- No paper found that quantifies how much arm-angle augmentation hurts ADL classifiers when contact is
  *not* preserved (i.e. whether the classifier even notices).

## Q2. Lightweight object representations and how skeleton+object models encode them

### Takeaway
Recognition papers that add objects to skeletons use very small representations: a centre point with
class and confidence (ST-VGCN, 2025), or 9 keypoints of a 3D bounding box (H2O, 2021), added as extra
graph nodes. Gains range from about +1 to +8 points on body-scale datasets and about +20 points on an
egocentric hand dataset. These are cheap to get from a 2D detector and fit naturally as "extra
landmarks" next to the MediaPipe output.

### Cited Findings
- ST-VGCN (arXiv 2501.05066, Jan 2025, preprint, no venue listed): each object node is
  `position (centre point) ⊕ detection confidence ⊕ CLIP-encoded class attribute`. About 2 million
  object nodes on "NTU RGB+D+Object 60" (13 object types), produced by a self-trained YOLOv5l detector.
  — [ST-VGCN](https://arxiv.org/html/2501.05066v1)
- ST-VGCN connects object nodes to skeleton nodes with **unidirectional** edges (object -> skeleton),
  so padded empty object nodes do not inject noise. — [ST-VGCN](https://arxiv.org/html/2501.05066v1)
- ST-VGCN four-stream gains from adding object nodes: NTU60 X-Sub 93.4 -> 96.7 (+3.3), X-View
  98.0 -> 99.2, NTU120 X-Sub 86.4 -> 87.9, X-Set 90.2 -> 91.9, factory dataset JXGC24 83.3 -> 91.4
  (+8.1). On JXGC24, position alone added 1.3 points and class attributes alone 2.7 (text and table
  disagree on the combined value: 3.5 vs 3.9). — [ST-VGCN](https://arxiv.org/html/2501.05066v1)
- ST-VGCN's "Random Node Attack" augmentation adds 1-3 object nodes with random position, confidence
  and category during training. Without it, a fake "book" node dropped accuracy to 58.7% (model
  over-predicted "Reading"); with it accuracy stayed ~95.8%. — [ST-VGCN](https://arxiv.org/html/2501.05066v1)
- H2O (Kwon et al., ICCV 2021): object input to the interaction-recognition GCN is 9 keypoints
  (8 corners + centre of the 3D bounding box) plus 21 keypoints per hand = 51 nodes, input 3x200x51.
  Hands-only 58.92% vs hands + object 79.25% (my reading of Table 3a; the hand-only row label is
  inferred). The graph topology between hands and object is learned (TA-GCN). —
  [H2O ar5iv](https://ar5iv.arxiv.org/html/2104.11181);
  [ICCV 2021 paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Kwon_H2O_Two_Hands_Manipulating_Objects_for_First_Person_Interaction_Recognition_ICCV_2021_paper.pdf)
- Kim et al., "Skeleton-based Action Recognition of People Handling Objects" (WACV 2019): two-stream
  GCN over a human-pose graph and an "object-related human pose" graph tied to object position in space
  and time; claims to beat skeleton-only SOTA on an open benchmark and own datasets (details not on the
  abstract page). — [arXiv 1901.06882](https://arxiv.org/abs/1901.06882)
- Skeleton-aware GCN for HOI *detection* (arXiv 2207.05733, 2022) models human keypoints and object
  keypoints as graph nodes. (snippet) — [arXiv 2207.05733](https://arxiv.org/pdf/2207.05733)
- ADL-specific fusion: Hashemifard, Climent-Pérez & Florez-Revuelta (arXiv 2603.04509, 2026) fuse a
  video 3D-CNN, a skeleton GCN and an object-detector context stream with cross-attention on Toyota
  Smarthome, arguing that many indoor activities are defined by how objects are manipulated. (snippet) —
  [arXiv 2603.04509](https://arxiv.org/abs/2603.04509)
- VPN (ECCV 2020) reports that simple multi-modal fusion has limited performance on ADL and uses
  pose-driven attention on video instead. (snippet) —
  [VPN, ECCV 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123540069.pdf)
- ETRI-Activity3D (IROS 2020): 112,620 samples, 55 classes, 100 subjects (50 elderly, 50 young),
  Kinect v2 RGB + depth + 25-joint skeletons; many classes are object-centric (eating with a fork,
  pouring water, taking medicine). — [arXiv 2003.01920](https://arxiv.org/abs/2003.01920v2);
  [project page](https://ai4robot.github.io/etri-activity3d-en)

### Inferences
- **Option B1, "object as extra landmark(s)" (1-3 weeks).** Run a 2D detector (e.g. YOLO-class) on
  the RGB frames, keep the box centre (and optionally 4 corners) plus class id/embedding and
  confidence, and emit them as extra rows next to the MediaPipe landmarks, in the same normalised image
  coordinates the classifier already consumes. ETRI also has depth, so a rough 3D centre is available
  by sampling the depth map at the box centre.
- **Augmenting B1 is simple if the object is attached to a frame.** Global ops (view, scale, mirror,
  uncentre, speed) apply to object points exactly as to landmarks. For local edits (arm angles, hand
  moves), during detected contact the object point is rigidly attached to the wrist frame (store its
  offset in the wrist/hand local frame, re-apply after the edit); outside contact it stays fixed in
  the world. This is "object follows the hand when held, stays put otherwise".
- Random Node Attack shows the classifier can shortcut on object class; object-node dropout/jitter is
  itself a useful augmentation and a check that the model still uses motion.
- The classifier would need a new input slot for object nodes; this changes the downstream model,
  which the current KineticAugment output contract (MediaPipe format only) does not cover.

### Gaps
- No found paper reports object-node gains specifically on ETRI-Activity3D.
- No paper found that augments skeleton+object-node data with rigid attach/detach logic and measures
  its effect; ST-VGCN's augmentation is adversarial noise, not geometry-consistent editing.

## Q3. Full 3D options: meshes, primitives, contact maps, 6DoF objects next to SMPL-X

### Takeaway
Full 3D HOI is well studied in graphics (contact-preserving retargeting, HOI synthesis with contact
and penetration losses) and there are now tools to get 6DoF objects from video (FoundationPose,
2024) and template-free hand+object shape (HOLD, 2024). Plugging these into a 25-joint / MediaPipe
ADL pipeline is a multi-month project; a middle path is coarse primitives (cylinder for cup, box for
phone) posed relative to the MANO hand.

### Cited Findings
- InterAct (2025) "contact invariance" augmentation: displace the object trajectory uniformly, then
  re-optimise the human to keep the same contacts; grew data from 21.81 h to 30.70 h (InterAct-X).
  It does not vary object size. — [InterAct](https://arxiv.org/html/2509.09555v1)
- InterAct hand correction: a contact-promotion loss pulls hand vertices to the object only where
  ground truth shows contact, balanced by penetration, smoothness and a finger range-of-motion prior
  derived from GRAB. — [InterAct](https://arxiv.org/html/2509.09555v1)
- ContactOpt (Grady et al., CVPR 2021): DeepContact predicts target contact regions on hand and object;
  DiffContact is a differentiable contact model; MANO pose/translation/rotation are optimised to match.
  It allows up to 2 mm interpenetration as a soft-tissue approximation, weights missing contact 3x more
  than unexpected contact (hovering looks worse than slight penetration), and fails on thin objects.
  Code: facebookresearch/contactopt. — [ContactOpt](https://arxiv.org/abs/2104.07267v1);
  [GitHub](https://github.com/facebookresearch/contactopt)
- TOCH (Zhou et al., ECCV 2022): object-centric, point-wise "TOCH fields" encode hand position relative
  to the object over time, including near-but-not-touching frames; a temporal denoising autoencoder
  learns plausible fields and a hand is refit; beats ContactOpt on HO-3D. Metrics reused later: MPJPE,
  solid intersection volume, contact IoU. — [TOCH project](https://virtualhumans.mpi-inf.mpg.de/toch/);
  [arXiv 2401.15987](https://arxiv.org/pdf/2401.15987)
- HOI-Swap (NeurIPS 2024) swaps the in-contact object in *video* with diffusion, noting that HOI motion
  is tied to object shape and function; it works on pixels, not motion data. —
  [HOI-Swap](https://arxiv.org/html/2406.07754v2)
- PAD-HOI (arXiv 2606.22806, 2026) trains on simulated diverse object topologies to reduce overfitting
  to mocap object shapes. (snippet) — [PAD-HOI](https://arxiv.org/pdf/2606.22806)
- MeshRet (arXiv 2410.20986, 2024) moves from skeleton-level to dense mesh interaction via a
  "DMI field" of pairwise body-surface relations to cut interpenetration and contact errors. (snippet) —
  [MeshRet](https://arxiv.org/html/2410.20986v2)
- FoundationPose (NVIDIA, CVPR 2024): one model for 6D pose estimation and tracking of novel objects
  from a CAD model or a few reference images, no fine-tuning, ~32 Hz tracking. —
  [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Wen_FoundationPose_Unified_6D_Pose_Estimation_and_Tracking_of_Novel_Objects_CVPR_2024_paper.html);
  [arXiv 2312.08344](https://arxiv.org/abs/2312.08344v2)
- HOLD (Fan et al., CVPR 2024 Highlight): category-agnostic joint reconstruction of an articulated hand
  and held object from monocular video, no object template and no 3D HOI annotations; code at
  zc-alexfan/hold. — [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Fan_HOLD_Category-agnostic_3D_Reconstruction_of_Interacting_Hands_and_Objects_from_CVPR_2024_paper.html);
  [GitHub](https://github.com/zc-alexfan/hold)
- CHOIS (arXiv 2312.03913, 2023) evaluates HOI synthesis with contact precision/recall/F1, contact
  percentage, and hand penetration from an object SDF (cm). — [CHOIS](https://arxiv.org/pdf/2312.03913)

### Inferences
- **Option C1, "primitive proxies" (3-6 weeks).** Per class, a fixed primitive (cup = cylinder r~4 cm,
  h~10 cm; phone = box; spoon/fork = thin capsule) attached to the MANO palm frame during contact
  windows. Gives a real penetration/contact check (signed distance of MANO vertices to the primitive)
  and lets object size be augmented (scale the primitive, re-solve fingers to keep contact). Size priors
  are hand-set, so it is a proxy, not a measurement.
- **Option C2, "6DoF object tracking + meshes" (2-4+ months).** FoundationPose/HOLD-style tracking on
  ETRI RGB(-D), object meshes per class, contact maps, InterAct-style re-optimisation after each edit.
  Gives the most valid augmentations (object displacement, object swap, size change) but is a research
  project in itself and depends on tracking quality on low-resolution, third-person, elderly-home video.
- **Option C3, "learned HOI generation" (multi-month+).** Train or adopt an HOI diffusion model to
  synthesise new interactions; out of scope for a weeks-scale augmentation study.
- Thin ADL objects (fork, spoon, toothbrush, pills) are exactly ContactOpt's failure case, so
  penetration-based checks will be unreliable there.

### Gaps
- I did not verify FoundationPose's input requirements (whether depth is required) or HOLD's runtime;
  both matter for ETRI. Need the papers' method sections.
- No found work reports 3D object tracking quality on ETRI-Activity3D or similar elderly-home video.

## Q4. How each option interacts with typical augmentations

### Takeaway
Global transforms are safe for every option. Local arm/hand edits are only safe when the edit is
re-solved against a contact target (A2/B1 attach/C1-C2 contact losses). Object-centred augmentations
(object swap, size, trajectory perturbation) require at least a primitive (C1); InterAct's
"move object, re-solve human" is the published template.

### Cited Findings
- InterAct's augmentation is "object trajectory perturbation + human re-solve" with interaction
  filtering; this is the only found published HOI-motion augmentation recipe. —
  [InterAct](https://arxiv.org/html/2509.09555v1)
- ST-VGCN's Random Node Attack is object-node noise injection for skeleton+object models. —
  [ST-VGCN](https://arxiv.org/html/2501.05066v1)
- HOI-Swap notes motion is tied to object shape and function, so object swap without changing the hand
  motion is not generally valid. — [HOI-Swap](https://arxiv.org/html/2406.07754v2)

### Inferences
Augmentation x option matrix (S = safe as is, R = safe if re-solved, X = breaks / not possible):

| Augmentation | A0 global only | A1 masked | A2 lock + IK | B1 object point | C1 primitive | C2 full 3D |
|---|---|---|---|---|---|---|
| Viewpoint rotation | S | S | S | S (rotate object too) | S | S |
| Global scale | S | S | S | S | S (scale object or not: choice) | S |
| Mirror | S (handedness flips) | S | S | S (mirror object) | S | S |
| Speed / time warp | S (uniform) | S | S if windows warped too | S | S | S |
| Arm-angle edits | X | S on free arm only | R (IK keeps wrist) | R (object rides wrist) | R | R |
| Body-shape / limb scale | X | X | R | R | R + penetration check | R |
| Finger edits | X | X during contact | X during contact | X during contact | R (contact loss) | R |
| Object size change | n/a | n/a | n/a | partial (box size) | R | R |
| Object swap | n/a | n/a | n/a | class-token swap only | partial | R (HOI-Swap warns) |
| Object trajectory perturbation | n/a | n/a | n/a | R (move point, IK hand) | R | R (InterAct) |

- Body-shape/limb-scale edits were already found to be at MediaPipe's noise floor for SLR in this
  project; for ADL they additionally break reach unless re-solved.
- Non-uniform time warps must warp the contact windows consistently (contact flags are per frame).

### Gaps
- No empirical evidence found on which of these matter most for ADL classifier accuracy; would need an
  ablation on ETRI.

## Q5. Detecting contact onset/offset and validating augmented samples

### Takeaway
With 3D object geometry, contact is a distance threshold (2 cm contact / 10 cm no-contact in BEHAVE
and InterAct; 5 cm hand-joint-to-object in some CHOIS follow-ups) and validation uses penetration
depth/volume, contact ratio/F1 and jitter, with rejection of failures. Without objects, contact must be
inferred from hand speed, preshape and proximity to body landmarks, and validated on a labelled subset.

### Cited Findings
- InterAct contact indicator: 1 if min hand-object chamfer distance <= 0.02 m (following BEHAVE),
  0 if > 0.10 m, linear in between (`-12.5 d + 1.25`). — [InterAct](https://arxiv.org/html/2509.09555v1)
- InterAct metrics: penetration = max negative signed distance of human vertices to object surface,
  averaged per sequence; contact ratio = fraction of human vertices within a threshold; plus user
  study. OMOMO: correction raised contact 0.071 -> 0.131, penetration 0.009 -> 0.007 m; augmentation
  kept contact 0.137 but penetration rose to 0.011 m. — [InterAct](https://arxiv.org/html/2509.09555v1)
- CHOIS-family metrics: contact precision/recall/F1, contact percentage, hand penetration from object
  SDF; thresholds vary across papers (5 cm joint-to-surface vs 4 mm vertex), so numbers are not
  comparable across papers. A CVPR 2026 supplement notes contact and penetration trade off: deep
  penetration can still score as stable contact. (snippet) — [CHOIS](https://arxiv.org/pdf/2312.03913);
  [CVPR 2026 supp](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Jung_Decoupled_Generative_Modeling_CVPR_2026_supplemental.pdf)
- TOCH metrics: MPJPE, solid intersection volume, contact IoU. —
  [arXiv 2401.15987](https://arxiv.org/pdf/2401.15987)
- Grasp-quality contact detection (Nguyen & Cosgun, arXiv 2501.06987, 2025) needs hand and object
  pose; flags slow grasps as "in contact" before the grasp is stable (transition false positives).
  (snippet) — [arXiv 2501.06987](https://arxiv.org/html/2501.06987v1)
- Kinematic breakpoints: hand speed + fingertip preshape area segment pregrasp / grasp / manipulation
  (pre-2019). — [CMU RI](https://ri.cmu.edu/publications/determination-of-motion-breakpoints-in-a-task-sequence-from-human-hand-motion)

### Inferences
- Object-free validation checks KineticAugment could run per augmented clip: (1) during locked windows,
  wrist drift from the original target < tolerance (e.g. a few cm); (2) hand-to-mouth distance in
  eating/drinking windows preserved within tolerance; (3) joint limits and jitter (already in the
  week-4 stack); (4) reject-and-resample on failure, matching the project's generate-check-fix loop.
- With C1 primitives: add MANO-to-primitive signed distance (penetration) and contact ratio, thresholds
  taken from InterAct/BEHAVE (2 cm / 10 cm), with ContactOpt's ~2 mm soft-tissue allowance.
- A contact detector should use hysteresis (separate on/off thresholds, minimum window length) to avoid
  flicker; InterAct's two-threshold soft indicator is a ready template.

### Gaps
- No published thresholds for kinematics-only contact detection on MediaPipe or Kinect data.
- Physics-based plausibility (simulation of held object) was not researched in depth here.

## Q6. Feasibility for one researcher, and the ranked menu

### Takeaway
Weeks-scale: A0 (already done), A1, A2 and B1. One to two months: C1 primitives with penetration
checks. Multi-month: C2 full 6DoF tracking with meshes and contact maps, or learned HOI generation.

### Cited Findings
- Off-the-shelf pieces exist: YOLO-class detectors used to label 2M object nodes on NTU (ST-VGCN), RGB
  and depth in ETRI-Activity3D, FoundationPose and HOLD with public code, ContactOpt code. —
  [ST-VGCN](https://arxiv.org/html/2501.05066v1); [ETRI](https://arxiv.org/abs/2003.01920v2);
  [FoundationPose](https://arxiv.org/abs/2312.08344v2); [HOLD](https://github.com/zc-alexfan/hold);
  [ContactOpt](https://github.com/facebookresearch/contactopt)

### Inferences
Ranked menu, cheapest first:

1. **A0 Global-only augmentation** (done; 0 extra effort). View, scale, mirror, uncentre, uniform speed.
   Valid for all ADL clips; no diversity in arm/hand configuration.
2. **A1 Masked edits** (days). Edit only non-active limbs/torso/head; active hand set per class or by
   wrist speed. Valid; limited diversity.
3. **A2 Contact-window detection + end-effector lock + IK re-solve** (1-3 weeks). Biggest win per
   effort: arm-angle edits stay usable for ADL. Validity depends on the contact heuristic; needs a small
   labelled set to measure it.
4. **B1 Object as extra landmark(s) with attach/detach** (1-3 weeks on top of A2; needs RGB and a
   detector run over the dataset). Lets the classifier see objects (+1 to +8 pts on body-scale
   benchmarks per ST-VGCN; ~+20 pts hand-scale per H2O) and enables object-node jitter/dropout and
   object-trajectory perturbation. Changes the classifier input contract.
5. **C1 Per-class primitive proxies on MANO** (3-6 weeks). Adds real penetration/contact validation and
   object size augmentation; proxies are approximate and thin objects are unreliable.
6. **C2 Tracked 6DoF objects + meshes + InterAct-style re-optimisation** (2-4+ months). Most valid
   and most expressive (object swap, displacement); highest risk from tracking quality on ETRI video.
7. **C3 Learned HOI generation** (multi-month+). Out of scope for an augmentation study.

### Gaps
- Effort estimates above are my judgement, not sourced.
- Unknown whether the downstream ADL classifier benefits more from object nodes (B1) or from more
  diverse but object-free body augmentation (A2); this is the key experiment to run first.
