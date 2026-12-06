# HOI synthesis, editing and contact-preserving retargeting for SMPL-X ADL augmentation

Scope: methods and code that (a) keep hand-object and object-mouth/table contacts consistent when a
SMPL-X body is edited, (b) synthesise hand-object or full-body interaction motion from object, action
or text conditions, (c) give penetration or physics checks. Researched 2026-11-25. About 15 tool
calls; several repos could not be checked directly. Each gap is listed rather than filled from memory.

## Grasp and hand-object synthesis (GrabNet, GOAL, SAGA, TOCH, ContactOpt, ManipNet, ArtiGrasp, Text2HOI, DiffH2O, GraspXL, UniHOI, ManipTrans)

### Takeaway
Hand-only HOI generators exist with released code, but most output MANO or robot hands, not a full
SMPL-X body, and licences vary from MIT to non-commercial to GPL. Text2HOI (MIT) and GrabNet
(non-commercial, MANO, trained on GRAB) are the most directly usable for "hand grasping a known
object mesh". GraspXL and ManipTrans target dexterous or robot hands inside a simulator and are a poor
fit for a landmark augmentation pipeline.

### Cited Findings
- GrabNet takes a 3D object mesh and predicts several MANO hand grasps. It is trained on a right-hand-only subset of GRAB. Pretrained CoarseNet and RefineNet weights come from the GRAB website, and there is a Colab demo. Licence: MPI "non-commercial scientific research purposes" software licence; commercial use requires ps-licensing@tue.mpg.de. Dependencies: MANO, bps_torch, PyTorch3D, psbody-mesh. — [GrabNet GitHub](https://github.com/otaheri/GrabNet)
- Text2HOI (CVPR 2024) generates 3D hand-object interaction motion from text. The GitHub repo is MIT-licensed; the project website is CC BY-SA 4.0. — [Text2HOI GitHub](https://github.com/JunukCha/Text2HOI); [Text2HOI arXiv 2404.00562](https://arxiv.org/abs/2404.00562); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Cha_Text2HOI_Text-guided_3D_Motion_Generation_for_Hand-Object_Interaction_CVPR_2024_paper.pdf)
- DiffH2O (SIGGRAPH Asia 2024) is diffusion-based hand-object interaction synthesis from text. The arXiv listing says "code and data will be made public upon acceptance". The search could not confirm that the release happened. — [DiffH2O arXiv 2403.17827](https://arxiv.org/abs/2403.17827v2); [project page](https://diffh2o.github.io)
- GraspXL generates objective-driven grasping motions for 500k+ objects with different dexterous hands. Work and dataset are CC BY-NC 4.0, and it needs a (free) RaiSim physics licence. — [GraspXL GitHub](https://github.com/zdchan/GraspXL)
- ManipTrans (CVPR 2025) is dexterous bimanual manipulation transfer through residual learning, with GPL v3 code. — [ManipTrans GitHub](https://github.com/ManipTrans/ManipTrans)

### Inferences
- For ADL clips, the realistic use of hand-only models is narrow: refine or re-grasp the MANO hand pose on a fixed object mesh after a body edit, rather than generate whole activities. GrabNet and Text2HOI can produce MANO pose parameters, which the existing `hand_*` MANO path in `body_model/` could ingest. That still needs an object mesh and object 6-DoF pose per frame, which MediaPipe input does not provide.
- GPL v3 (ManipTrans) would be viral if vendored into the MIT-licensed `kinetic_augment` package. Keep it out of the package, or use it only as an external tool.
- GraspXL and ManipTrans are simulator and robot-hand oriented (RaiSim, residual RL). The cost of adapting them to a MediaPipe-landmark output looks high relative to the benefit.

### Gaps
- Not verified this session (repo, licence and status unchecked): GOAL (CVPR 2022, full-body grasp motion, MPI), SAGA (ECCV 2022), TOCH (ECCV 2022, temporal hand-object refinement), ContactOpt (CVPR 2021, contact-based grasp refinement, Meta), ManipNet (SIGGRAPH 2021), ArtiGrasp (3DV 2024) and UniHOI. Candidate repos to check: github.com/otaheri/GOAL, github.com/JiahaoPlus/SAGA, github.com/facebookresearch/ContactOpt. Most MPI-origin code (GOAL, SAGA) is likely under the same non-commercial MPI licence as GrabNet. That is an inference, not checked.
- DiffH2O code release status is unconfirmed.
- No source found giving GPU requirements for these hand models.

## Full-body HOI synthesis (CHOIS, OMOMO, InterDiff, HOI-Diff, ROAM, COUCH, HOIAnimator, TriDi, InterDreamer, 2025-2026 successors)

### Takeaway
CHOIS (ECCV 2024, MIT code, SMPL-X, pretrained weights) is the most practical released full-body HOI
generator. However, it and OMOMO are trained on OMOMO's 15 large objects (mop, vacuum, boxes) with no
detailed hands, so they do not cover cups, phones or utensils. The 2025 InterAct benchmark
consolidates GRAB, BEHAVE, InterCap, OMOMO and others into 217 objects, including GRAB's mugs,
wineglass, phone, cup and teapot. It uses HOI-Diff as its text and action baseline, which makes
InterAct plus HOI-Diff the most relevant starting point for small-object ADL. Its data is
CC BY-NC-SA, and it inherits each sub-dataset's licence.

### Cited Findings
- CHOIS (Li, Clegg, Mottaghi, Wu, Puig, Liu; ECCV 2024; arXiv 2312.03913) generates synchronised human and object motion from language plus sparse object waypoints. — [arXiv](https://arxiv.org/abs/2312.03913v2); [project page](https://lijiaman.github.io/projects/chois)
- CHOIS repo: MIT licence, SMPL-X (downloaded separately). It provides training, testing and evaluation code plus pretrained models on Google Drive, and uses OMOMO objects and 3D-FUTURE objects for unseen-object tests. Environment: Ubuntu 20.04, Python 3.8, CUDA 11.3, PyTorch 1.11. Training data needs about 32 GB of disk, and first-time processing takes over an hour. No GPU/VRAM figure is given. — [chois_release GitHub](https://github.com/lijiaman/chois_release)
- HOI-Diff (text-driven 3D HOI via diffusion; arXiv 2312.06553, CVPR 2025 HuMoGen workshop). The repo is MIT-licensed. Its TODO list showed dataset preparation and parts of the main code unreleased at snapshot time. — [HOI-Diff GitHub](https://github.com/neu-vi/HOI-Diff); [arXiv](https://arxiv.org/html/2312.06553); [CVPRW paper](https://openaccess.thecvf.com/content/CVPR2025W/HuMoGen/papers/Peng_HOI-Diff_Text-Driven_Synthesis_of_3D_Human-Object_Interactions_using_Diffusion_Models_CVPRW_2025_paper.pdf)
- HOI-Diff authors used 10 OMOMO objects for training and 5 for testing; OMOMO has 15 objects. — [InterAct arXiv 2509.09555 / HOI-Diff search summary](https://arxiv.org/html/2509.09555v1)
- InterAct (arXiv 2509.09555, Sep 2025; venue not stated in v1) is a large HOI benchmark that consolidates GRAB, BEHAVE, InterCap, CHAIRS, HODome, OMOMO, IMHD and adds corrected hands. Object counts: GRAB 51, BEHAVE 18, InterCap 10, CHAIRS 92, HODome 21, OMOMO 15, IMHD 10; InterAct 217 in total (168 train and 29 unseen test objects for object-conditioned generation). It defines six tasks: text-conditioned, action-conditioned, object-to-human, human-to-object generation, interaction prediction, and interaction imitation. Data licence: CC BY-NC-SA, plus each sub-dataset's original licence. — [InterAct arXiv](https://arxiv.org/html/2509.09555v1)
- InterAct baselines: HOI-Diff for text and action conditioning ("the only publicly available option that fit"), OMOMO for object-to-human, InterDiff (adapted to markers) for interaction prediction, PhysHOI for imitation in simulation. CHOIS is discussed but not benchmarked because it needs conditions beyond text. — [InterAct arXiv](https://arxiv.org/html/2509.09555v1)
- Body models and hands per dataset (InterAct Table 1): GRAB, InterCap, CHAIRS and OMOMO use SMPL-X; BEHAVE, HODome and IMHD use SMPL-H. Hands are marked absent for BEHAVE and OMOMO; BEHAVE hand poses are described as often inaccurate. — [InterAct arXiv](https://arxiv.org/html/2509.09555v1)
- Small handheld ADL-relevant objects named in InterAct: GRAB train has toothbrush, mug, scissors, knife, flashlight, waterbottle, eyeglasses, coffeemug, wineglass and bowl; GRAB test has phone, cup and teapot. InterCap has fantabottle and racket (train) and cup (test). No handheld items are named for OMOMO (mop, vacuum, plastic box). — [InterAct arXiv](https://arxiv.org/html/2509.09555v1)
- GRAB: 10 subjects, 51 everyday objects, whole-body SMPL-X with MANO hands. Intents are pass, lift, offhand and use. Example files include mug drink and mug pass sequences. Object meshes come from ContactDB, whose object table pairs cup/"drink from", wine glass, cell phone/"talk on" and toothbrush/"brush teeth". — [GRAB arXiv 2008.11200](https://arxiv.org/pdf/2008.11200); [GRAB GitHub](https://fr.github.com/otaheri/GRAB); [ContactDB arXiv](https://arxiv.org/pdf/1904.06830); [Task-oriented HOI paper (intent list)](https://arxiv.org/pdf/2303.13129)
- Other 2024-2026 HOI generation works surfaced but not checked for code: HIMO (multi-object, SMPL-X with fingers, text-driven HIMO-Gen, 2024), InterPose (2025, ~73.8K captioned sequences extracted from video with SMPL-X; code "will be made public"), MP-HOI (2026 text-driven HOI), GIRAF (2026, articulated objects), auto-regressive diffusion HOI (arXiv 2503.16801), zero-shot HOI synthesis with multimodal priors (arXiv 2503.20118). — [HIMO](https://arxiv.org/pdf/2407.12371); [InterPose](https://arxiv.org/pdf/2509.00767v2); [MP-HOI](https://arxiv.org/html/2602.10659); [GIRAF](https://arxiv.org/pdf/2607.07880); [AR diffusion HOI](https://arxiv.org/pdf/2503.16801); [Zero-shot HOI](https://arxiv.org/pdf/2503.20118)

### Inferences
- Category match to ADL: GRAB (and InterAct's GRAB portion) is the only well-established source with mug/cup drinking, phone and utensil-like objects (knife, toothbrush) in SMPL-X with MANO hands. OMOMO, CHOIS, BEHAVE and InterCap are dominated by large objects (boxes, chairs, mops) and do not match "drinking/eating/phone/pouring". Pouring (teapot, waterbottle) exists only as GRAB objects; there is no evidence of an explicit "pour" intent label.
- GRAB was captured standing, with intents (pass/lift/offhand/use) that are not ADL class labels. Generated "use mug" motions would show a standing lab subject, not seated eating. For a classifier that reads raw MediaPipe landmarks, the realistic route is to take only the upper-body and hand portion, then project it through the existing SMPL-X to MediaPipe readout.
- Adapting any of these to MediaPipe-landmark output is mechanically easy, because they output SMPL-X (or SMPL-H) parameters and the project already has an SMPL-X to MediaPipe readout. The hard part is the input side: the classifier never sees the object, so generated clips mainly add new arm and hand trajectories, and the object only matters as a constraint during generation.
- Every training dataset here (GRAB, BEHAVE, InterCap: MPI non-commercial; InterAct: CC BY-NC-SA) restricts commercial use, independent of the MIT code licences of CHOIS and HOI-Diff.

### Gaps
- Not verified this session (code, licence, objects unchecked): OMOMO's own repo licence (InterAct says OMOMO "does not indicate" a licence), InterDiff (ICCV 2023), ROAM, COUCH/CNet, HOIAnimator, TriDi, InterDreamer, HOIGPT. Searches for HOIGPT returned nothing.
- ARCTIC (bimanual articulated objects such as a phone, scissors, ketchup bottle) and FullBodyManipulation (OMOMO) were not checked directly.
- No GPU/VRAM requirement was found for CHOIS or HOI-Diff. Typical motion-diffusion training fits on a single 24 GB GPU, but this is not sourced.

## Contact-preserving retargeting and editing (IK with end-effector targets, contact-aware retargeting, physics tracking, penetration and SDF tools)

### Takeaway
No released method was found that retargets or edits a body while explicitly preserving contact with
an external hand-held object. Published contact-aware retargeting (Villegas et al. 2021, R2ET,
MeshRet) preserves self-contact and ground contact. A practical approach for this project is
therefore its own optimisation: after an anatomical edit, pin the object (or its mouth/table target)
as an end-effector constraint and solve IK for the arm, then re-run hand pose refinement with a
penetration loss. Physics trackers like PHC exist but do not handle fingers or objects.

### Cited Findings
- Contact-Aware Retargeting of Skinned Motion (Villegas et al., ICCV 2021, arXiv 2109.07431) identifies self-contacts and ground contacts in the source motion and optimises the retargeted motion to keep them while reducing interpenetration. One listing says code and data are available for research at prox.is.tue.mpg.de (not verified). Adobe also holds a related US patent, "Contact-aware retargeting of motion". — [arXiv](https://arxiv.org/pdf/2109.07431); [ResearchGate](https://www.researchgate.net/publication/354627398_Contact-Aware_Retargeting_of_Skinned_Motion); [USPTO patent 12033261](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12033261)
- R2ET (arXiv 2303.08658, 2023) is skinned retargeting with a shape-aware module for interpenetration and missing contacts. Code: github.com/Kebii/R2ET. — [arXiv](https://arxiv.org/abs/2303.08658)
- MeshRet (arXiv 2410.20986, 2024) models dense geometric interactions between body parts during retargeting. Code: github.com/abcyzj/MeshRet. — [arXiv](https://arxiv.org/html/2410.20986v1)
- Spatially Adaptive Interaction Guidance (arXiv 2605.19355, 2026) preserves contact and near-body proximity by anchor alignment. It states its formulation handles only ground contact, not external objects. — [arXiv](https://arxiv.org/html/2605.19355v1)
- PHC (Perpetual Humanoid Control) is a physics-based motion imitation controller. It is built on Isaac Gym/IsaacGymEnvs, with IsaacLab evaluation code added Aug 2025 and MuJoCo used for visualisation. It supports SMPL and SMPL-X humanoids (SMPL-X added Aug 2024). Fingers are an open TODO ("Add support for smplx/h (fingers!!!)") and `freeze_hand=True` is used. It has no object manipulation. It needs an NVIDIA CUDA GPU (examples run up to 1024 parallel envs). The README defers licensing to upstream repos. — [PHC GitHub](https://github.com/ZhengyiLuo/PHC)
- PhysHOI is used by InterAct as the interaction-imitation (physics) baseline for HOI in simulation. — [InterAct arXiv](https://arxiv.org/html/2509.09555v1)
- torch-mesh-isect (mesh_intersection): a BVH-based CUDA detector for (self-)intersections with a conical 3D distance-field penetration loss (Tzionas et al. IJCV 2016). Separate meshes (hand + object) must be fused into one mesh, and batches need equal face counts. Licence: MPI non-commercial; the method is described as NVIDIA-patented, so NVIDIA also requires a licence. Tested only on Python 3.6, CUDA 10.0 and PyTorch 1.0, with old dependencies. — [torch-mesh-isect GitHub](https://github.com/vchoutas/torch-mesh-isect)
- TRUMANS (scene-interaction modelling, CVPR 2024) reports that turning off its human/object motion augmentation increased penetration in an ablation. — [Scaling Up Dynamic HSI Modeling](https://pku.ai/publication/hoi2024cvpr/paper.pdf)

### Inferences
- For this project's edits (arm joint angles, body scale, view, speed, mirror, fingers), contact is easiest to keep with a per-frame constraint on the existing SMPL-X fit. Treat the wrist or palm-to-object transform from the original clip as rigid, and either move the object with the hand (hand-anchored edits such as arm angle changes) or hold the object and solve arm IK (world-anchored contacts such as mouth or table). That reuses `swing_ik` and the kinematics already in `body_model/` and needs no new dependency.
- Mouth contact (drinking, eating) can be kept the same way: keep the cup rim or hand-to-mouth vector fixed relative to the head joint after edits that move the head or arm.
- For a penetration check without the old CUDA/MPI tool, an SDF query of the hand vertices against an object mesh (for example in PyTorch3D or kaolin) would be a lighter option. Neither library's licence or API was checked this session.
- Physics tracking (PHC, PhysHOI) brings an Isaac Gym/IsaacLab GPU stack and no finger support in PHC. Its cost seems out of proportion for a landmark augmentation pipeline.

### Gaps
- PyTorch3D (BSD-style) and kaolin (Apache-2.0) licences and their SDF/point-to-mesh APIs were not verified this session.
- The current availability of the Villegas 2021 code at prox.is.tue.mpg.de was not confirmed.
- No released method found specifically for HOI-contact-preserving retargeting of human body edits. The 2026 paper above explicitly lists external objects as unsupported.

## Has HOI synthesis been used as data augmentation for action recognition?

### Takeaway
No source was found that uses 3D HOI motion synthesis (CHOIS, HOI-Diff, GrabNet and similar) to
augment an action recognition classifier. The closest evidence is generic (object-free) generative
skeleton augmentation, which reports gains mostly in low-data regimes, and synthetic egocentric
hand-object images for HOI detection, which help with few real labels but do not replace real data.

### Cited Findings
- Spatial-temporal transformer-guided diffusion augmentation for skeleton action recognition (arXiv 2302.13434) reports that adding synthetic sequences improves three recognisers, peaking at about 40% synthetic data, and beats two motion-generation competitors. — [arXiv](https://arxiv.org/html/2302.13434)
- Generative data augmentation for skeleton action recognition (arXiv 2604.14933, 2026) uses a label-conditioned diffusion model. It reports gains when real training data is limited, on HumanAct12 and Refined NTU RGB+D. — [arXiv](https://arxiv.org/html/2604.14933v1)
- CoAMD (arXiv 2604.17090, 2026) couples a motion diffusion model with a recognizer that guides generation, claiming SOTA across 13 benchmarks. — [arXiv](https://arxiv.org/abs/2604.17090)
- GenPrior (arXiv 2608.02236, 2026) uses text-to-motion priors for zero-shot skeleton action recognition. — [arXiv](https://arxiv.org/html/2608.02236v1)
- Kinetic Mining in Context (arXiv 2512.11654) is few-shot action synthesis through text-to-motion distillation. — [arXiv](https://arxiv.org/pdf/2512.11654)
- Synthetic data for egocentric HOI detection (Leonardi et al., ECCV 2024): with 10% real labels, Overall AP rose by +5.67 (EPIC-KITCHENS VISOR), +8.24 (EgoHOS) and +11.69 (ENIGMA-51). Synthetic-only training lags because of photorealism, grasp accuracy and diversity, and in-domain synthetic data beat out-of-domain by 27.91 AP. The IJCV 2026 extension concludes synthetic data cannot fully replace real data. — [arXiv 2312.02672](https://arxiv.org/abs/2312.02672); [IJCV 2026](https://link.springer.com/article/10.1007/s11263-026-02838-8)
- Synthetic-to-real ADL recognition by generating novel action appearances (arXiv 2208.01910) is related ADL work at the video level. — [arXiv](https://arxiv.org/pdf/2208.01910)
- AgentHOI (2026) generates 37K extra HOI video clips for diversity. The search could not show whether they were evaluated for recognition. — [arXiv](https://arxiv.org/pdf/2607.22241)

### Inferences
- The evidence supports a modest expectation: generative motion augmentation helps when real data is scarce, but in-domain realism matters a lot (27.91 AP gap in-domain vs out-of-domain). HOI generators trained on standing GRAB/OMOMO lab captures would be out-of-domain for seated ADL clips, so the safer first step is contact-preserving edits of real clips rather than wholesale generation.
- Because the classifier sees only body and hand landmarks, the object's main value is as a constraint that keeps edited trajectories plausible (hand reaches the mouth, stays at the table). It is not a feature the model sees.

### Gaps
- No paper found that trains an ADL/HAR classifier on HOI-diffusion-generated (CHOIS, HOI-Diff, Text2HOI) motion and reports recognition accuracy.
- No ADL-specific (Toyota Smarthome, NTU ADL subset, ETRI-Activity3D) generative-augmentation result found within the search budget.

## Practical feasibility summary (code, licence, GPU, adaptation to MediaPipe output)

### Takeaway
The lowest-risk path is to use in-house IK constraints for contact preservation and treat GRAB (with
GrabNet or Text2HOI for hand re-grasping) as a source of small-object priors. CHOIS and HOI-Diff are
the only MIT-licensed released full-body generators found, but their trained objects do not match
ADL unless retrained on InterAct's GRAB portion. Every data source is non-commercial.

### Cited Findings
- MIT code: CHOIS, HOI-Diff, Text2HOI. — [CHOIS](https://github.com/lijiaman/chois_release); [HOI-Diff](https://github.com/neu-vi/HOI-Diff); [Text2HOI](https://github.com/JunukCha/Text2HOI)
- Non-commercial: GrabNet (MPI), torch-mesh-isect (MPI plus NVIDIA patent), GraspXL (CC BY-NC 4.0 plus RaiSim licence), InterAct data (CC BY-NC-SA), GRAB/BEHAVE/InterCap (MPI non-commercial). — [GrabNet](https://github.com/otaheri/GrabNet); [torch-mesh-isect](https://github.com/vchoutas/torch-mesh-isect); [GraspXL](https://github.com/zdchan/GraspXL); [InterAct](https://arxiv.org/html/2509.09555v1)
- Copyleft: ManipTrans (GPL v3). — [ManipTrans](https://github.com/ManipTrans/ManipTrans)
- Environment pins: CHOIS (CUDA 11.3, PyTorch 1.11, Python 3.8), torch-mesh-isect (CUDA 10.0, PyTorch 1.0), PHC (Isaac Gym, CUDA 11.6). — [CHOIS](https://github.com/lijiaman/chois_release); [torch-mesh-isect](https://github.com/vchoutas/torch-mesh-isect); [PHC](https://github.com/ZhengyiLuo/PHC)

### Inferences
- Output adaptation is cheap: all full-body generators here emit SMPL-X (or SMPL-H, which maps to SMPL-X bodies and MANO hands), which the project's existing SMPL-X to MediaPipe readout can consume. Domain gap (standing lab subjects, no seated ADL) and object coverage are the real costs.
- On a Mac development machine (this repo's environment), the CUDA-only tools (torch-mesh-isect, Isaac Gym/PHC) cannot run locally. CHOIS and HOI-Diff inference would need a CUDA box.
- The SMPL-X and MANO model licences (non-commercial) already apply to the project, so the extra dataset licences do not change its research-only status. They would block any commercial use.

### Gaps
- GPU memory and runtime for CHOIS and HOI-Diff inference were not found.
- Whether CHOIS can be fine-tuned on GRAB small objects was not checked. It conditions on object geometry (BPS) and waypoints, which suggests it can be, but that is not sourced.
