# Object handling in skeleton-based HAR / ADL: prior work survey

Scope: how published skeleton/pose-based action recognition handles objects: (a) ignore, (b) fuse,
(c) augment with or without object awareness. Notes compiled 2026-11-25. Links marked "(not fetched
this session)" are cited from prior knowledge of the paper; their identity is standard, but specific
numbers from them were not re-verified here and are kept out of Cited Findings.

## Q1. In skeleton-only HAR, which classes fail because of objects? Any per-class confusion analysis?

### Takeaway
Yes, and the result is consistent across models: on NTU-60 the bottom classes are hand-centric
object actions (writing, reading, play with phone/tablet, type on keyboard, eat meal), sitting near
57-75% per-class accuracy against ~90%+ overall. About a quarter of all PoseC3D errors fall in five
confusing pairs, almost all object-defined. Adding finger joints recovers a lot (reading +19 to +26
pts). Adding RGB (which carries the object) cuts the pair confusions by 60-90%.

### Cited Findings
- PoseC3D (Duan et al., CVPR 2022, arXiv Apr 2021): on NTU-60 X-Sub "over 27% failure cases are of
  the top 5 confusion pairs" and "It is hard to distinguish these pairs of actions with human
  skeletons only." Confusion score S = n_ij + n_ji, Pose-only / RGB+Pose (Table 19):
  Read vs Play with phone/tablet 67 / 13; Write vs Type on keyboard 57 / 20; Write vs Play with
  phone/tablet 50 / 5; Take a selfie vs Point to sth with finger 48 / 10; Read vs Write 44 / 24.
  — [Revisiting Skeleton-based Action Recognition (PoseC3D)](https://ar5iv.labs.arxiv.org/html/2104.13586)
- PoseC3D overall: pose-only NTU-60 X-Sub 94.1%; RGBPose 97.0 (X-Sub) / 99.6 (X-View); NTU-120
  pose-only 86.9 (J+L), RGBPose 95.3 X-Sub / 96.4 X-Set. The paper gives no per-class accuracies,
  only the pair counts above. — [PoseC3D](https://ar5iv.labs.arxiv.org/html/2104.13586)
- NTU60-X (Trivedi et al., arXiv Jan 2021): bottom-5 NTU-60 classes per model, with gains when
  finger joints are added (NTU60-X). Examples: MS-G3D Writing 57.41% -> 72.96%, Reading 72.43% ->
  92.28%, Eat meal 71.43% -> 79.85%; PA-ResGCN Reading 67.65% -> 94.12%, Type on keyboard 74.91% ->
  91.61%; DSTA-Net Play with phone/tablet 71.06% -> 86.91%. Authors attribute failures to "fine
  finger movements" (Kinect gives only 2 finger joints per hand), not to objects. Adding face joints
  lowered overall DSTA-Net accuracy (90.91 body+fingers vs 88.97 body+fingers+face).
  — [NTU60-X / NTU-X](https://arxiv.org/html/2101.11529v3)
- NTU60-X also names "eat meal," "writing," and "reading" as the most confused NTU-60 classes.
  — [NTU60-X v2](https://arxiv.org/html/2101.11529v2.pdf)
- A skeleton-image method reports reading is often classified as playing with phone.
  — [Action Recognition with Domain Invariant Features of Skeleton Image (arXiv 2111.11250)](https://arxiv.org/pdf/2111.11250)
- GAP (Xiang et al., ICCV 2023), language-description supervision: classes gaining >4% on NTU-120
  include "writing", "open a box", "eat meal", "wield knife". It stays poor on "cutting paper",
  "taking a selfie", "play magic cube", "play with phone/tablet". The authors say these are
  object-related, "making it challenging to recognize them using skeleton data."
  — [Generative Action Description Prompts (arXiv 2208.05318)](https://arxiv.org/pdf/2208.05318)
- LA-GCN calls "reading" and "writing" process-like classes that look alike in node relationships.
  — [LA-GCN (arXiv 2305.12398)](https://arxiv.org/pdf/2305.12398.pdf)
- π-ViT (Reilly & Das, CVPR 2024) on Toyota Smarthome CS (mean class accuracy): pose-only 57.5,
  RGB-only TimeSformer 68.4, π-ViT 72.9. The paper notes PoseC3D (pose-only) "exhibits
  significantly lower accuracy in real-world scenarios, particularly in Smarthome." Top per-class
  gains from pose-induced RGB: Drink.FromGlass +33.3, Use Tablet +13.3, Drink.FromBottle +11.4, Eat
  Snack +13.7, Make Tea (Boil Water) +12.5.
  — [π-ViT supplemental](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Reilly_Just_Add__CVPR_2024_supplemental.pdf);
  [π-ViT paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Reilly_Just_Add__Pose_Induced_Video_Transformers_for_Understanding_Activities_CVPR_2024_paper.pdf)
- VPN (Das et al., ECCV 2020, RGB + 3D pose attention) on Toyota Smarthome: 60.8 CS / 43.8 CV1 /
  53.5 CV2 per the Papers with Code listing (metric not stated there).
  — [VPN on PwC](https://www.paperswithcode.com/paper/vpn-learning-video-pose-embedding-for);
  [VPN paper](https://arxiv.org/pdf/2007.03056)
- ETRI-Activity3D: 55 daily activities, 112,620 samples (RGB, depth, skeleton), 100 subjects,
  elderly-oriented. The abstract gives no per-class or object analysis.
  — [ETRI-Activity3D (arXiv 2003.01920)](https://arxiv.org/abs/2003.01920)

### Inferences
- The "object classes" problem on NTU is two problems that the literature often runs together.
  Finger resolution: NTU60-X shows most of reading/typing is recoverable from fingers alone. Object
  identity: drink vs eat, phone vs book, cup vs bottle, which no hand pose resolves.
  MediaPipe Hands (21 kp/hand) already removes the first problem, so the user's residual confusions
  will be the second kind.
- On real-world ADL (Smarthome), pose-only is ~11 points below RGB-only (57.5 vs 68.4 mean class
  acc), much worse than on NTU. Object-heavy ADL datasets are harder for pure skeletons than NTU
  suggests.
- The per-class gains for object classes from RGB or object input run to tens of points. The
  aggregate gains are only 1-3 points, so headline accuracy hides them.

### Gaps
- No per-class skeleton-only results found for ETRI-Activity3D, PKU-MMD or N-UCLA object classes.
- PoseC3D gives pair confusion counts, not per-class accuracy, for RGBPose vs pose.

## Q2. Methods that fuse objects with pose: what object representation do they use?

### Takeaway
Four families exist. (1) RGB as an implicit object channel, steered by pose: VPN, PoseC3D RGBPose,
π-ViT; this is the dominant ADL practice. (2) Explicit object nodes in the skeleton graph, using
detector centre + class embedding or bbox: Wen et al. 2025, OHA-GCN, 2G-GCN, HOKEM. (3) Egocentric
hand-object 3D: hand joints + object 6D pose or 3D bbox corners (H2O, CaSAR); hand pose + sparse RGB
(HandFormer). (4) Language priors as a stand-in (GAP). Explicit 3D object pose appears only on
egocentric hand-object benchmarks, where it is ground truth.

### Cited Findings
- Wen et al. 2025, "Improving Skeleton-based Action Recognition with Interactive Object
  Information" (arXiv Jan 2025, no venue listed). Object = graph node with centre position,
  detector confidence, and class attributes encoded by the CLIP text encoder. YOLOv5l detector with
  self-training pseudo-labels. Builds NTU RGB+D+Object 60 (13 object types, ~2M object nodes).
  4-stream gains: NTU-60 X-Sub 93.4 -> 96.7, X-View 98.0 -> 99.2, NTU-120 X-Sub 86.4 -> 87.9, X-Set
  90.2 -> 91.9, industrial JXGC 24 83.3 -> 91.4. Joint-only X-Sub 91.9 -> 96.1. Reading and writing
  are named as improved (figure only). The paper's text says +3.5%, which conflicts with its table
  (+3.9). — [arXiv 2501.05066](https://arxiv.org/html/2501.05066v1)
- OHA-GCN, "Skeleton-based Action Recognition of People Handling Objects" (WACV 2019): a two-stream
  GCN over the human pose plus an "object-related human pose" graph.
  — [arXiv 1901.06882](https://arxiv.org/pdf/1901.06882)
- 2G-GCN (ECCV 2022): a geometric level from human skeletons + object bounding boxes, fused with
  visual features, for multi-person HOI recognition in video.
  — [arXiv 2207.09425](https://arxiv.org/pdf/2207.09425)
- HOKEM (2023): extracts object keypoints from bboxes (richer than the box centre), then a GCN over
  human + object keypoints. — [arXiv 2306.14260](https://arxiv.org/pdf/2306.14260.pdf)
- Scene-aware HOI recognition (2025): skeleton + fixed object nodes + scene info + multi-task
  learning. — [arXiv 2509.09067](https://arxiv.org/html/2509.09067v3)
- CaSAR (Lin et al., arXiv Sep 2023, ETH/Pollefeys group): prior egocentric skeletal methods use 3D
  hand joints + the 8 corners of the object's 3D bbox. CaSAR adds contact points (hand joints that
  meet the object) and distant points. 91.3% on H2O, 98.4% on FPHA.
  — [arXiv 2309.10001](https://arxiv.org/abs/2309.10001)
- HandFormer (Shamil et al., ECCV 2024): dense 3D hand pose + sparsely sampled RGB frames. Pose-only
  beats prior skeleton methods at 5x fewer FLOPs. RGB adds +2.08% on Assembly101 and +7.44% on H2O.
  The authors say recognizing such actions from hand pose alone is ill-posed because "hand
  skeletons lack explicit information about the interacting objects."
  — [arXiv 2403.09805](https://arxiv.org/abs/2403.09805); [ECCV PDF](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01025.pdf)
- H2O gives 3D poses of both hands and 6D pose of manipulated objects for egocentric interaction
  recognition (36 classes). Assembly101 has 3D hand poses but no object poses (1,300+ fine-grained
  classes). HOI4D has 3D hand pose, rigid and articulated object pose, and action segmentation.
  — [HandFormer](https://arxiv.org/pdf/2403.09805); [Assembly101 CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Sener_Assembly101_A_Large-Scale_Multi-View_Video_Dataset_for_Understanding_Procedural_Activities_CVPR_2022_paper.pdf);
  [HOI4D](https://arxiv.org/html/2203.01577v4)
- VPN (ECCV 2020): pose runs through a GCN to produce spatio-temporal attention over RGB features,
  plus a pose-RGB embedding alignment loss. π-ViT (CVPR 2024) distils 2D/3D pose into a video
  transformer during training only, so it needs no pose at inference.
  — [VPN](https://arxiv.org/pdf/2007.03056); [π-ViT](https://arxiv.org/pdf/2311.18840)
- HCMFN: skeleton-guided fusion of RGB/depth/flow, evaluated on NTU-60/120, PKU-MMD, N-UCLA and
  Toyota Smarthome.
  — [ResearchGate](https://www.researchgate.net/publication/375122264_Human-centric_multimodal_fusion_network_for_robust_action_recognition)
- H2OTR (Cho et al., CVPR 2023) reconstructs hands and object end to end for egocentric interaction
  recognition on H2O (not fetched this session; no numbers cited).

### Inferences
- For third-person ADL with no 3D object GT (NTU, ETRI, Smarthome), the cheapest effective object
  representation in the literature is detector class + 2D/3D centre per frame, appended as an extra
  graph node near the hand. It gives +3-4 pts on NTU-60 X-Sub joint stream (Wen et al.).
- None of the third-person methods use object 6D pose. That representation exists only on
  egocentric or mocap datasets.
- The representation hierarchy used in practice runs: class label < bbox / centre < bbox corners or
  keypoints < contact points < 6D pose + mesh.

### Gaps
- No public per-class numbers for object-node fusion on ETRI-Activity3D or Toyota Smarthome.
- Did not verify H2OTR or Assembly101 numbers.

## Q3. Skeleton augmentation literature: does any of it preserve hand-object contact or augment the object?

### Takeaway
Mainstream skeleton augmentation ignores objects: rotation, shear, scale, joint noise, temporal
crop and resample, mix/CutMix-style body-part swaps, GAN/VAE/diffusion/text-conditioned generators.
I found one skeleton-HAR paper that augments the object channel, Wen et al. 2025's Random Node
Attack, which adds fake object nodes for robustness. I found no skeleton-HAR augmentation that
explicitly preserves hand-object contact when it perturbs the body. Contact-preserving editing does
exist, in HOI synthesis and retargeting (graphics/robotics), but it is not used as HAR augmentation.

### Cited Findings
- SkeleMixCLR (2022): topology-aware spatio-temporal crop-and-mix of skeleton sequences for
  contrastive self-supervised learning. — [arXiv 2207.03065](https://arxiv.org/pdf/2207.03065)
- A 2024 study (Electronics 13(4):747) categorizes skeleton augmentation (geometric, temporal,
  noise, GAN, diffusion) and benchmarks it across CNN/LSTM models.
  — [MDPI Electronics 2024](https://www.mdpi.com/2079-9292/13/4/747)
- CoCoDiff (2025): text-guided latent diffusion that diversifies skeleton action features.
  — [arXiv 2504.21266](https://arxiv.org/pdf/2504.21266)
- Generative Data Augmentation for Skeleton Action Recognition (Dong et al., FG 2026, arXiv Apr
  2026): label-conditioned transformer generator with a fidelity/diversity dropout, evaluated on
  HumanAct12 and NTU-VIBE. The abstract does not mention objects.
  — [arXiv 2604.14933](https://arxiv.org/abs/2604.14933)
- SkeletonX (2025): cross-sample feature aggregation for data-efficient skeleton HAR.
  — [arXiv 2504.11749](https://arxiv.org/pdf/2504.11749)
- Wen et al. 2025, Random Node Attack: during training, inject 1-3 random object nodes (random
  position, confidence, class) to counter bias from object nodes. Under a "book" node attack,
  accuracy is 58.7 without the augmentation vs 95.8 with it. Clean accuracy drops slightly
  (96.1 -> 95.8). This is the only object-side augmentation in skeleton HAR that I found.
  — [arXiv 2501.05066](https://arxiv.org/html/2501.05066v1)
- CaSAR notes that errors in the contact map propagate into action recognition errors, so contact
  is fragile as an input feature. — [arXiv 2309.10001](https://arxiv.org/pdf/2309.10001)
- Contact- or geometry-aware synthesis exists outside HAR. GEARS turns static grasps into dynamic
  hand sequences. ManiDext does diffusion hand-object manipulation synthesis. TopoRetarget does
  interaction-preserving retargeting. HOGSA uses 3D Gaussian-splatting augmentation for bimanual HOI
  understanding (image-based).
  — [GEARS](https://arxiv.org/html/2404.01758v1); [ManiDext](https://arxiv.org/pdf/2409.09300);
  [TopoRetarget](https://arxiv.org/pdf/2606.16272); [HOGSA](https://arxiv.org/html/2501.02845v1)
- Synthetic HOI images with contact annotations beat an augmentation baseline on interaction metrics
  for egocentric HOI detection (image domain, not skeleton).
  — [arXiv 2603.29733](https://arxiv.org/html/2603.29733)

### Inferences
- Standard geometric skeleton augmentations (arm-joint rotation, scale, shear) can silently break
  the implicit object. A hand that holds a cup to the mouth and is rotated away no longer "drinks."
  The skeleton-HAR literature does not measure this label-corruption risk.
- When objects are in the input, augmentation must also make the model robust to detector noise
  (Wen et al.'s Random Node Attack). Object-identity swap (cup <-> bottle at a fixed hand trajectory)
  looks unexplored as a counterfactual augmentation.

### Gaps
- Could not confirm the details of the 2023 transformer-guided diffusion skeleton augmentation
  (arXiv 2302.13434) or the ICASSP 2025 "SkeletonMix"; both appear only as references.
- No paper found that reports how body augmentation affects per-class accuracy on object classes.

## Q4. ADL / HOI datasets with 3D object annotation alongside body pose

### Takeaway
Full-body + 3D object pose datasets exist (GRAB, BEHAVE, InterCap, HODome, CHAIRS, ParaHome, plus
the 2025-26 aggregators InterAct and SituHOI), but they are built for capture and generation, not
action classification. Only a few carry action labels usable for HAR: ParaHome (home activities),
H2O and HOI4D (egocentric hands), Assembly101 (hands, no object pose). The HAR benchmarks the user
targets (NTU, ETRI, Smarthome, PKU-MMD, N-UCLA, Kinetics-skeleton) have no object annotations.

### Cited Findings
- BEHAVE (CVPR 2022): first full-body HOI dataset with multi-view RGB-D, SMPL + object fits and
  annotated contacts; ~4.1 h, 20 objects (InterAct table).
  — [arXiv 2204.06950](https://arxiv.org/pdf/2204.06950); [InterAct](https://arxiv.org/html/2509.09555v1)
- CHAIRS (ICCV 2023): 16.2 h, 46 participants, 81 articulated and rigid sittable objects; object
  pose estimated from whole-body mocap.
  — [Full-Body Articulated HOI](https://openaccess.thecvf.com/content/ICCV2023/papers/Jiang_Full-Body_Articulated_Human-Object_Interaction_ICCV_2023_paper.pdf)
- ParaHome (CVPR 2025): natural home setting with wearable mocap for body and hands plus object
  tracking; 486 min, 207 captures, 38 participants. — [arXiv 2401.10232](https://arxiv.org/html/2401.10232v2)
- InterCap: RGB-D, ~223-233 clips, ~0.62 h, 10 objects (sources differ). HODome: 176 clips, ~2.82 h,
  21 objects. InterAct aggregates several of these to ~21.8 h.
  — [InterAct](https://arxiv.org/html/2509.09555v1); [SituHOI](https://arxiv.org/pdf/2610.23980)
- HOT3D: egocentric Aria/Quest 3 + mocap, ~13.88 h (SituHOI table).
  — [SituHOI](https://arxiv.org/pdf/2610.23980)
- HOI4D: egocentric 4D with 3D hand pose, rigid and articulated object pose, action segmentation.
  — [HOI4D](https://arxiv.org/html/2203.01577v4)
- H2O: egocentric two-hand 3D pose + object 6D pose, 36 interaction classes.
  — [HandFormer](https://arxiv.org/abs/2403.09805)
- Other datasets in the requested list, not fetched this session (identity only, no stats cited):
  GRAB (arXiv 2008.11200, whole-body grasps with SMPL-X + object mesh pose), ARCTIC (2204.13662,
  bimanual articulated objects, MANO+SMPL-X), OakInk (2203.15709, hand-object with affordances),
  TACO (2401.08399, bimanual tool use), Nymeria (2406.09905, egocentric full-body mocap with
  language, Meta Aria). These links are cited from memory; check before relying on them.

### Inferences
- Several of these datasets (GRAB, ARCTIC, BEHAVE, InterCap, ParaHome) are released in SMPL-X / SMPL
  + MANO with object meshes, the same body model KineticAugment fits to. That makes them a natural
  source of object-conditioned priors: hand-to-object offsets and grasp shapes per object category.
- ParaHome is the closest to third-person ADL with object pose and activity labels.

### Gaps
- Could not extract SituHOI's full comparison table (binary PDF). Nymeria stats not found.

## Q5. Consensus / best practice, and open gaps the user could contribute to

### Takeaway
Consensus: pure skeletons hit a ceiling on object-defined classes, and the field's fix is to add
RGB, often pose-guided, rather than model the object explicitly. Augmentation stays object-agnostic.
The clearest open gap is object-aware, contact-preserving augmentation of body+hand landmark
sequences, with per-class evaluation on object-heavy ADL classes. Nobody does it, and the
KineticAugment SMPL-X stack fits it well.

### Cited Findings
- Fusion with RGB fixes most skeleton confusions (pair counts drop 67 -> 13, 50 -> 5), but some
  remain (Read vs Write 44 -> 24). — [PoseC3D](https://ar5iv.labs.arxiv.org/html/2104.13586)
- The ADL community (Das, Reilly and others) moved toward pose-guided RGB models because pose-only
  underperforms on real-world ADL. — [π-ViT](https://openaccess.thecvf.com/content/CVPR2024/papers/Reilly_Just_Add__Pose_Induced_Video_Transformers_for_Understanding_Activities_CVPR_2024_paper.pdf)
- Explicit object nodes give +1.5 to +3.3 pts aggregate on NTU and +8.1 on an object-defined
  industrial dataset. — [Wen et al. 2025](https://arxiv.org/html/2501.05066v1)
- Language priors help process-like object classes (writing, eat meal) but not object-identity
  classes (phone, cutting paper). — [GAP](https://arxiv.org/pdf/2208.05318)
- Egocentric work describes hand pose alone as ill-posed for object actions.
  — [HandFormer](https://arxiv.org/abs/2403.09805)

### Inferences (candidate contributions, in rough order of fit)
1. **Contact-preserving body augmentation.** When editing arms, scale or view on the SMPL-X fit,
   keep hand-to-target relationships (hand-mouth for drink/eat, hand-ear for phone call, hand-table
   for write/type) via IK constraints, and measure per-class label preservation on object classes.
   No HAR augmentation paper does this; the closest are graphics retargeting methods (TopoRetarget,
   GEARS).
2. **Per-class audit of existing augmentations.** Report how standard skeleton augmentations
   (rotation, shear, arm-joint noise) change per-class accuracy on object-heavy classes. The
   literature reports only aggregate accuracy.
3. **Lightweight object channel plus its augmentation.** If an object node is added (class + centre
   near the hand, as in Wen et al.), augment it: detector-noise jitter, dropout, class swaps among
   confusable objects, and the Random-Node-Attack style. Hand-object relative position should stay
   consistent under body augmentation.
4. **Object-category grasp priors from SMPL-X HOI datasets** (GRAB, ARCTIC, ParaHome) to vary
   finger shape plausibly per object, instead of generic finger noise.
5. **Honest scoping.** Object-identity pairs (cup vs bottle, book vs phone) are not recoverable from
   landmarks alone. Augmentation cannot fix them, and a paper should say so and separate them from
   finger-resolution confusions, which landmark augmentation can help.

### Gaps
- No direct evidence on whether MediaPipe-landmark classifiers (rather than Kinect/NTU skeletons)
  show the same per-class object failures on ETRI or Smarthome. This needs an experiment.
