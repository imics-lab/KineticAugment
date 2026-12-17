# Context-level augmentations for ADL recognition: objects, contact, scene, physics, synthetic humans, ageing, occluders, cameras

Scope note. This builds on `docs/augmentation-evidence/reports/Object handling for ADL augmentation.md`, which already covers object nodes (ST-VGCN Random Node Attack), contact-window locking with IK re-solve, InterAct's "displace object, re-solve human, reject" recipe, the primitive-proxy idea and the perception tool stack. Those items are not repeated here except as cross-references.

Evidence labels used in every catalogue row:
- **[REC]** published with evidence for recognition (a classifier was trained with the augmentation and measured).
- **[GEN]** published generator/tool, no recognition evidence found.
- **[SPEC]** speculative (our proposal, no source applies it this way).

Input labels: **SKEL** = acts on the SMPL-X/landmark sequence alone; **OBJ** = needs object geometry, class or trajectory; **SCENE** = needs scene geometry; **RGB** = needs pixels/rendering; **MODEL** = needs a trained generator or simulator.

Verification note. Rows marked "(URL from background knowledge, not re-fetched this session)" cite well-known arXiv IDs that were not opened in this research pass; the report writer should treat their details as unverified. All other URLs were returned by search or fetched in this pass.

## Hand-object interaction (HOI) synthesis and editing

### Takeaway
There is a large, mature family of HOI generators (static grasps, full-body grasps, text/object-conditioned HOI motion, HOI forecasting), but no source was found in which their output was used to train an action or activity classifier; the only HOI-side evidence of downstream gains is for detection and hand-pose estimation, and it shows a large in-domain vs out-of-domain synthetic gap. All of these are [GEN] for ADL recognition, and most generators are trained on standing lab captures (GRAB) or large objects (OMOMO/CHOIS), not seated elderly ADL with utensils.

### Cited Findings
- A broad search for "HOI synthesis data augmentation action recognition" found no paper showing generated hand-object motion improving an action classifier; closest work targets hand-object detection (HOI-Synth benchmark, synthetic egocentric images with automatic contact/box/mask labels) and hand-pose estimation — [HOI-Synth, arXiv 2603.29733 (2026)](https://arxiv.org/abs/2603.29733); [HandBooster, arXiv 2403.18575 (2024)](https://arxiv.org/html/2403.18575v1)
- Synthetic egocentric HOI images added up to +11.69 AP with only 10% real labels, but in-domain synthetic data beat out-of-domain synthetic data by 27.91 AP (detection, not recognition) — [Leonardi et al., arXiv 2312.02672 (2023/24)](https://arxiv.org/abs/2312.02672v3)
- InterAct augments a 3D HOI dataset by (1) applying a random displacement to the object trajectory over all timesteps, then re-optimising the human with a contact-distance alignment loss and rejection; data grew from 21.81 to 30.70 h; evaluated on generation quality, no classifier gain reported — [InterAct, arXiv 2509.09555 (2025)](https://arxiv.org/pdf/2509.09555)
- GEARS turns static grasps into dynamic hand sequences using local hand-object geometry, motivated by the observation that static grasp data is easy to obtain and diverse in object geometry and grasp type — [GEARS, arXiv 2404.01758 (2024)](https://arxiv.org/pdf/2404.01758)
- TACO is a bimanual tool-action-object dataset that benchmarks compositional action recognition alongside HOI forecasting and grasp synthesis — a candidate source of object-swap pairs (same action, different tool) — [TACO, arXiv 2401.08399 (2024)](https://arxiv.org/html/2401.08399v2)
- HOI-Swap reports that swapping the object in a video without changing the hand motion is not generally valid: grasp and motion must adapt to object shape — [HOI-Swap, arXiv 2406.07754 (2024)](https://arxiv.org/html/2406.07754v2)
- GRAB is the established SMPL-X+MANO whole-body grasp dataset with mugs, cups, phones, toothbrushes, knives and teapots; captured standing with pass/lift/offhand/use intents; GrabNet generates MANO grasps for unseen object meshes — [GRAB/GrabNet, arXiv 2008.11200 (ECCV 2020)](https://arxiv.org/pdf/2008.11200)
- Generators named in the brief (URLs from background knowledge, not re-fetched this session; all [GEN]): GOAL whole-body approach-and-grasp motion for SMPL-X — [arXiv 2112.11454 (CVPR 2022)](https://arxiv.org/abs/2112.11454); SAGA stochastic whole-body grasp with affordance — [arXiv 2112.10103 (ECCV 2022)](https://arxiv.org/abs/2112.10103); ContactGen contact-map-driven grasp synthesis — [arXiv 2310.03740 (ICCV 2023)](https://arxiv.org/abs/2310.03740); GraspXL large-scale physics-based grasp motion over many objects — [arXiv 2403.19649 (ECCV 2024)](https://arxiv.org/abs/2403.19649); IMoS intent-conditioned whole-body object interaction — [arXiv 2212.07555 (Eurographics 2023)](https://arxiv.org/abs/2212.07555); OMOMO object-motion-guided full-body motion — [arXiv 2309.16237 (SIGGRAPH Asia 2023)](https://arxiv.org/abs/2309.16237); CHOIS controllable HOI from text + waypoints — [arXiv 2312.03913 (ECCV 2024)](https://arxiv.org/abs/2312.03913); Text2HOI text-guided 3D hand-object motion — [arXiv 2404.00562 (CVPR 2024)](https://arxiv.org/abs/2404.00562); InterDiff HOI forecasting with physics-informed correction — [arXiv 2308.16905 (ICCV 2023)](https://arxiv.org/abs/2308.16905); HOIDiffusion is an image (not motion) generator for HOI images — [arXiv 2403.12011 (CVPR 2024)](https://arxiv.org/abs/2403.12011)
- Prior report: CHOIS/OMOMO are trained on ~15 large objects (mop, vacuum, box) without detailed hands; HOI generators do not cover ADL utensils — [Object handling report, citing InterAct](https://arxiv.org/html/2509.09555v1)

### Catalogue entries
| # | Augmentation | One-line mechanism | Inputs | Evidence | Key sources | Label-safety risk |
|---|---|---|---|---|---|---|
| H1 | Grasp re-synthesis per object class | Replace MANO finger pose during contact windows with a GrabNet/ContactGen/GraspXL grasp for a proxy mesh of the class object (cup, spoon, phone) | SKEL+OBJ+MODEL | [GEN] | GRAB/GrabNet 2008.11200; ContactGen 2310.03740; GraspXL 2403.19649 | Medium: wrong grasp type can turn "drink from cup" into "hold phone"; must keep class-consistent object |
| H2 | Grasp-type swap within class | Sample a different valid grasp taxonomy type (power vs precision, two-handed vs one) for the same object, same wrist path | SKEL+OBJ+MODEL | [SPEC] | builds on GRAB/GEARS | Medium: some classes are defined by grasp (pinch for pill) |
| H3 | Object swap / retarget (cup→mug→glass→bottle) | Swap the proxy mesh, re-solve hand and arm with contact-preserving optimisation | SKEL+OBJ+MODEL | [GEN] | InterAct 2509.09555; HOI-Swap 2406.07754 warns motion is shape-tied | High where ETRI/Toyota split classes by object (Drink.FromCup vs FromBottle) — swap only within a class's object family |
| H4 | Object-size / weight scaling | Scale proxy mesh; re-solve grasp aperture and arm; optionally slow lift for heavier object | SKEL+OBJ | [SPEC] | ContactOpt thin-object failure (prior report) | Low-medium |
| H5 | Object trajectory displacement with human re-solve | Shift where the object is picked/placed (table height, side), re-solve body; reject on penetration/jitter | SKEL+OBJ (+SCENE) | [GEN] | InterAct 2509.09555 | Low if contact preserved; doubles as scene-height augmentation |
| H6 | Static-grasp-to-motion | Animate a static grasp into approach-grasp-release to create missing approach phases | SKEL+OBJ+MODEL | [GEN] | GEARS 2404.01758 | Low |
| H7 | Text/intent-conditioned HOI generation for rare classes | Generate whole-body HOI clips ("person takes a pill from a bottle") with CHOIS/IMoS/Text2HOI and add as extra samples | MODEL (+OBJ) | [GEN] | CHOIS 2312.03913; IMoS 2212.07555; Text2HOI 2404.00562 | High: standing lab style, object set mismatch; needs a plausibility gate |
| H8 | HOI forecasting continuation | Use InterDiff-style forecasting to extend/alter the post-contact phase | MODEL+OBJ | [GEN] | InterDiff 2308.16905 | Medium |
| H9 | Approach-phase variation | Re-time and re-path only the reach (pre-contact) segment while locking the contact segment | SKEL | [SPEC] | builds on contact-window locking (prior report) | Low; the discriminative contact segment is untouched |
| H10 | Bimanual role swap | Swap active/support hand (pour with left, hold with right) on bimanual HOI | SKEL | [SPEC] | TACO 2401.08399 as source of bimanual structure | Low for ADL (handedness is not a class), but breaks per-hand object association |

### Inferences
- The cheapest high-value HOI edits (H9, H10, H5 via IK) need no learned generator; learned grasp/HOI generators (H1, H7) add object-shape realism but bring the GRAB/OMOMO domain gap that the 27.91-AP in-domain vs out-of-domain result warns about.
- Because the classifier reads only landmarks, the observable effect of H1–H4 is in finger landmarks and wrist path; object swap only changes landmarks to the extent grasp aperture and arm path change.

### Gaps
- No published action/activity-recognition experiment trains on HOI-generator output (GrabNet, GOAL, SAGA, CHOIS, OMOMO, Text2HOI, IMoS, InterDiff). This is the single biggest open question in this area.
- Details of GOAL, SAGA, ContactGen, GraspXL, IMoS, OMOMO, CHOIS, Text2HOI, InterDiff, HOIDiffusion were not re-verified in this pass (URLs from background knowledge).

## Human-scene interaction (furniture, reach heights, obstacles)

### Takeaway
Scene-aware motion data and generators exist (HUMANISE, TRUMANS, LINGO, SceneDiffuser) and could vary sitting surfaces, reach heights and obstacle avoidance, but no source was found that uses them to augment an activity classifier. For a landmark-only classifier the scene is invisible; its value is as a constraint that produces plausible posture variation (seat height changes hip/knee angles, shelf height changes arm elevation).

### Cited Findings
- HUMANISE aligns AMASS motions with ScanNet indoor scenes and adds language: 19.6k motion sequences in 643 scenes; introduces language-conditioned motion generation in 3D scenes — [HUMANISE, arXiv 2210.09729 (NeurIPS 2022)](https://arxiv.org/pdf/2210.09729)
- TRUMANS is described by its authors as the largest mocap human-scene-interaction dataset: ~15 h of interactions across 100 indoor scenes, whole-body motion plus part-level object dynamics, frame-wise action labels; paired with an autoregressive diffusion model for arbitrary-length HSI — [TRUMANS, arXiv 2403.08629 (CVPR 2024)](https://arxiv.org/html/2403.08629v2)
- LINGO provides 16 h of fully text-annotated long-term motion with dynamic object interaction in 120 scenes spanning 40 motion types, captured with VR-projected scenes — [LINGO, arXiv 2410.03187 (2024)](https://arxiv.org/html/2410.03187v2)
- A 2025 paper argues for reciprocal scene-aware motion synthesis and analysis (synthesis helping understanding) — [arXiv 2503.00371 (2025)](https://arxiv.org/pdf/2503.00371)
- SceneDiffuser: generic scene-conditioned diffusion for pose generation, motion generation and planning (URL from background knowledge, not re-fetched) — [arXiv 2301.06015 (CVPR 2023)](https://arxiv.org/abs/2301.06015)
- ElderSim places its synthetic elderly characters in four residential houses (living room, bedroom, kitchen, bathroom) with 35/55 classes involving objects (rigid, articulated e.g. vacuum, deformable e.g. jacket), one object model per activity — [ElderSim, arXiv 2010.14742 (IEEE Access 2021)](https://ar5iv.labs.arxiv.org/html/2010.14742)

### Catalogue entries
| # | Augmentation | One-line mechanism | Inputs | Evidence | Key sources | Label-safety risk |
|---|---|---|---|---|---|---|
| S1 | Seat-height / furniture swap | Change the implied seat height (chair, sofa, bed edge, toilet, wheelchair) and re-solve hips/knees/pelvis height with feet planted | SKEL (+SCENE proxy plane) | [SPEC] | HUMANISE/TRUMANS as distribution source | Low for upper-body classes; medium for sit-down/stand-up (changes dynamics) |
| S2 | Support-surface height (table, counter, sink) | Shift the height of hand-contact targets, re-solve arms/trunk lean via IK | SKEL (+SCENE plane) | [SPEC] | InterAct object displacement 2509.09555 is the nearest recipe | Low-medium |
| S3 | Reach-height variation (shelf, cupboard, floor) | Re-target the reach endpoint up/down, add trunk flexion or tip-toe as needed | SKEL | [SPEC] | TRUMANS reaching data as prior | Medium: "pick up from floor" vs "take from shelf" may be distinct classes |
| S4 | Obstacle-induced path variation | Insert a virtual obstacle along walking segments, re-plan root trajectory (detour, sidestep) | SKEL+SCENE (+MODEL) | [GEN] | SceneDiffuser 2301.06015; TRUMANS 2403.08629 | Low for non-locomotion classes |
| S5 | Scene-conditioned regeneration | Regenerate the whole clip conditioned on a new scene + text label | MODEL+SCENE | [GEN] | HUMANISE 2210.09729; LINGO 2410.03187 | High: label drift; standing-actor style |
| S6 | Room/location re-placement | Move the root to a different room layout position and facing (global transform consistent with floor) | SKEL | [SPEC] (global ops already in Tier 1) | — | Very low |
| S7 | Constrained-space posture (narrow bathroom, kitchen corner) | Limit elbow/shoulder abduction by an invisible wall plane, re-solve | SKEL+SCENE proxy | [SPEC] | — | Low |

### Inferences
- S1–S3 and S7 can be expressed as IK targets plus plane constraints inside the existing SMPL-X + `swing_ik` machinery, without importing any scene dataset; datasets are useful only to set realistic height distributions.

### Gaps
- No source found using HSI datasets or scene-aware generators to augment ADL/HAR classifiers.
- No sourced distributions of home furniture heights were collected in this pass.

## Physics-based augmentation (simulation, balance, fatigue, effort, load)

### Takeaway
Physics tracking controllers (DeepMimic, PHC/PULSE) and physics-guided diffusion (PhysDiff) are used to clean or expand motion datasets for animation (PARC), but no source was found that uses physics simulation to augment a skeleton action classifier. Load, fatigue and balance perturbations are therefore [SPEC] for recognition.

### Cited Findings
- PhysDiff projects each denoised diffusion step through a physics-simulator motion-imitation module to make motion physically plausible, and reports a trade-off between plausibility and motion quality as projection steps increase — [PhysDiff, arXiv 2212.02500 (ICCV 2023)](https://ar5iv.labs.arxiv.org/html/2212.02500)
- PARC uses physics-based augmentation to iteratively expand a motion dataset: a physics tracking controller imitates generated motions in simulation to correct artifacts; target is character control, not recognition — [PARC (SIGGRAPH 2025)](https://www2.cs.sfu.ca/~kkyin/papers/parc.pdf)
- SimDiff constrains diffusion with a simulator for physically plausible generation and re-implements PhysDiff's projection as a baseline — [SimDiff, arXiv 2509.20927 (2025)](https://arxiv.org/pdf/2509.20927)
- PDP: physics-based character animation via diffusion policy — [PDP, arXiv 2406.00960 (2024)](https://arxiv.org/html/2406.00960v2)
- Prior report: PHC runs in Isaac Gym with no fingers and no objects — [PHC repo](https://github.com/ZhengyiLuo/PHC)
- PHC (perpetual humanoid control) and PULSE (universal latent motion space from PHC) (URLs from background knowledge, not re-fetched) — [PHC, arXiv 2305.06456 (ICCV 2023)](https://arxiv.org/abs/2305.06456); [PULSE, arXiv 2310.04582 (ICLR 2024)](https://arxiv.org/abs/2310.04582); DeepMimic tracking — [arXiv 1804.02717 (SIGGRAPH 2018)](https://arxiv.org/abs/1804.02717)
- Searches for "physics-based augmentation for skeleton action recognition" returned only non-physics generative augmenters (label-conditioned diffusion, transformer-guided diffusion) — [Dong et al., arXiv 2604.14933 (FG 2026)](https://arxiv.org/pdf/2604.14933); [Jiang et al., arXiv 2302.13434 (2023)](https://arxiv.org/pdf/2302.13434)

### Catalogue entries
| # | Augmentation | One-line mechanism | Inputs | Evidence | Key sources | Label-safety risk |
|---|---|---|---|---|---|---|
| P1 | Physics-tracking cleanup of edited clips | Run every augmented clip through a tracking controller; keep the simulated (feasible) result or reject if tracking fails | SKEL+MODEL | [GEN] | PHC 2305.06456; PARC; PhysDiff 2212.02500 | Low, but PHC has no fingers: hands must be re-attached afterwards |
| P2 | External push / balance perturbation | Apply a simulated perturbation force mid-clip; controller recovers (stagger, arm flail) | SKEL+MODEL | [GEN] (controllers support it) | PHC; DeepMimic 1804.02717 | Medium: may create fall-like motion; risky if "fall" is a class |
| P3 | Carried-load posture | Add a virtual mass to the hand(s) and let the controller (or a heuristic trunk counter-lean + slower lift) adapt posture | SKEL+MODEL (or SKEL heuristic) | [SPEC] | — | Low-medium |
| P4 | Fatigue / effort scaling | Lower controller torque limits or slow velocity profile and reduce range late in the clip | SKEL+MODEL | [SPEC] | — | Low |
| P5 | Ground/foot-contact re-projection | Enforce foot contact and remove floating/sliding after body edits | SKEL | [GEN] | PhysDiff 2212.02500 | Very low; a quality filter more than diversity |
| P6 | Physics-plausibility rejection gate | Use simulator tracking error as a reject/accept score in the generate-check-fix loop | SKEL+MODEL | [SPEC] | PARC uses tracking to correct generated motion | None (filter) |

### Inferences
- In KineticAugment, physics is most defensible as a checker (P1, P5, P6) rather than a diversity source; P2–P4 are plausible ADL-relevant diversity but unevidenced.

### Gaps
- No source found applying PHC/PULSE/PhysDiff/DeepMimic to augment a classifier.
- No sourced biomechanics numbers on posture change versus carried load or fatigue were collected in this pass.

## Synthetic human datasets used for action-recognition augmentation

### Takeaway
This is the one area with direct recognition evidence, including on ETRI-Activity3D itself. ElderSim (KIST SynADL, 55 ETRI-matched classes, 462k clips) improves ETRI accuracy modestly for skeleton models in-domain (+0.2 to +3.0 points) and strongly for RGB cross-dataset (+13 to +16 points). SURREACT improves unseen-viewpoint accuracy by ~15–17 points (RGB). Text-to-motion-derived data helps few-shot skeleton recognition (+23.1 points reported) and sensor HAR, especially for under-represented classes.

### Cited Findings
- ElderSim (Unreal Engine 4 + Maya) generates RGB and 2D/3D skeletons of 55 elderly daily-activity classes, motion from mocap of elderly subjects; 15 characters (13 elderly-modelled, mean age 69.92), 4 houses, 5 lighting conditions; KIST SynADL = 462k samples, 28 viewpoints — [ElderSim, arXiv 2010.14742 (IEEE Access 2021)](https://ar5iv.labs.arxiv.org/html/2010.14742); [project page](https://ai4robot.github.io/ElderSim)
- ElderSim on ETRI-Activity3D, top-1 %, real-only → real+KIST SynADL: cross-subject Glimpse 80.22→83.53 (+3.31), ST-GCN (2D skeleton) 83.36→84.04 (+0.68), VA-CNN (3D skeleton) 81.98→82.20 (+0.22); cross-view Glimpse 79.97→81.59 (+1.62), ST-GCN 77.88→80.84 (+2.96), VA-CNN 79.72→80.00 (+0.28) — [ElderSim](https://ar5iv.labs.arxiv.org/html/2010.14742)
- ElderSim cross-age (train elderly → test young, and reverse): ST-GCN +0.60 / +1.06, VA-CNN +0.48 / +0.12, Glimpse −1.06 / +2.41 — [ElderSim](https://ar5iv.labs.arxiv.org/html/2010.14742)
- ElderSim cross-dataset NTU-120 (25 matched activities) → ETRI: Glimpse 39.99→54.79 (+14.80), ST-GCN 46.92→49.76 (+2.84), VA-CNN 43.00→46.32 (+3.32); authors attribute RGB's larger gain to background information — [ElderSim](https://ar5iv.labs.arxiv.org/html/2010.14742)
- A 2025 pose-transfer paper criticises ElderSim as lacking photorealism and real-world motion imperfections — [arXiv 2506.09411 (2025)](https://arxiv.org/html/2506.09411v1)
- SURREACT (Varol, Laptev, Schmid, Zisserman) fits 3D bodies to real action videos and re-renders them with varied body shape, clothing, viewpoint, non-uniform frame sampling and motion interpolation between people performing the same action; adding SURREACT to limited real data raised unseen-viewpoint accuracy 53.6→69.0% on NTU RGB+D and 49.4→66.4% on UESTC — [SURREACT, arXiv 1912.04070 (IJCV 2021)](https://arxiv.org/pdf/1912.04070); [project page](https://www.di.ens.fr/willow/research/surreact)
- Pose transfer with a modified ExAvatar (3D Gaussian avatars, new identities, new backgrounds): on 16 Toyota Smarthome classes (Cook.cut, Drink.Fromcup, Pour.Fromkettle, Usetelephone, Maketea.Insertteabag, etc.) ResNet 20.46→51.15%, SlowFast 38.35→55.64%; NTU subset ResNet 8.66→42.98%, SlowFast 26.75→36.29% (small-data regime, 225 real per class) — [arXiv 2506.09411 (2025)](https://arxiv.org/html/2506.09411v1)
- Kinetic Mining adapts a text-to-motion model into an action-to-motion generator (CLIP alignment of sparse labels to rich text) and reports +23.1 accuracy points in a few-shot skeleton recognition setting — [Kinetic Mining, arXiv 2512.11654 (2025)](https://arxiv.org/html/2512.11654v2)
- NVIDIA SynthDa adds controlled proportions of synthetic avatar data to strengthen rare-but-important actions while keeping the natural class distribution; its repo includes a text-to-motion component — [NVIDIA SynthDa blog](https://developer.nvidia.com/blog/improving-synthetic-data-augmentation-and-human-action-recognition-with-synthda)
- IMUGPT: LLM-written activity descriptions → T2M-GPT motion → virtual IMU; IMUGPT 2.0 adds a motion-relevance filter and diversity metrics that cut generation effort by ≥50% — [IMUGPT 2.0, arXiv 2402.01049 (IMWUT 2024)](https://arxiv.org/pdf/2402.01049)
- A 2025 comparative study found virtual IMU data (text-derived and video-derived) significantly improves HAR over real or classically augmented data alone, especially under limited data and for under-represented classes; text-derived adds semantic diversity, video-derived is more motion-accurate, and combining both is best — [arXiv 2506.07612 (2025)](https://arxiv.org/html/2506.07612v1)
- Label-conditioned diffusion augmentation for skeleton action recognition explicitly trades diversity vs fidelity — [Dong et al., arXiv 2604.14933 (FG 2026)](https://arxiv.org/pdf/2604.14933)
- BEDLAM's demonstrated value is for 3D pose/shape estimation (synthetic-only training reaching state of the art), not action recognition — [BEDLAM, arXiv 2306.16940 (CVPR 2023)](https://arxiv.org/pdf/2306.16940)
- PSP-HDRI+ is a human-centric synthetic pre-training generator (PeopleSansPeople + HDRI backgrounds); no action-recognition results found — [search result, arXiv 2207.05025](https://arxiv.org/pdf/2207.05025v1.pdf) (title/attribution of this ID not confirmed in this pass)
- SynthAct (Schneider et al., 2024) uses Unity to create synthetic action videos for robotics — [as cited in arXiv 2506.09411](https://arxiv.org/html/2506.09411v1)
- A 2026 bias paper notes AMASS's range of motions may limit action-recognition use — [arXiv 2604.17971 (2026)](https://arxiv.org/pdf/2604.17971)
- SURREAL, AGORA, BABEL, HumanML3D (URLs from background knowledge, not re-fetched): SURREAL synthetic SMPL renders for pose/segmentation — [arXiv 1701.01370 (CVPR 2017)](https://arxiv.org/abs/1701.01370); AGORA synthetic multi-person images for SMPL-X fitting — [arXiv 2104.14643 (CVPR 2021)](https://arxiv.org/abs/2104.14643); BABEL frame-level action labels on AMASS — [arXiv 2106.09696 (CVPR 2021)](https://arxiv.org/abs/2106.09696); HumanML3D text-motion pairs — [project page (CVPR 2022)](https://ericguo5513.github.io/text-to-motion/)

### Catalogue entries
| # | Augmentation | One-line mechanism | Inputs | Evidence | Key sources | Label-safety risk |
|---|---|---|---|---|---|---|
| D1 | ElderSim / KIST SynADL skeleton mixing | Add synthetic elderly ADL skeletons for the 55 ETRI classes to training; convert to MediaPipe format via the SMPL-X round trip | external data | [REC] on ETRI (+0.2 to +3.0 skeleton) | ElderSim 2010.14742 | Low (same class set); risk of synthetic-motion style shortcut |
| D2 | Re-render real motion with new bodies/viewpoints (SURREACT-style) | Fit SMPL to real clips, re-render with varied shape/clothing/view | RGB+MODEL | [REC] (+15–17 pts unseen view, RGB) | SURREACT 1912.04070 | Low; for a landmark classifier the equivalent is virtual camera + shape (already Tier 1) |
| D3 | Motion interpolation between same-class performers | Blend two subjects' motions of the same class (in SMPL-X pose space after time alignment) | SKEL | [REC] (as part of SURREACT) | SURREACT 1912.04070 | Low-medium; blends can cancel discriminative peaks |
| D4 | Non-uniform frame sampling | Sample frames at irregular intervals during training | SKEL | [REC] (part of SURREACT) | SURREACT 1912.04070 | Low |
| D5 | Pose transfer onto new identities | Reenact real ADL motion with new avatars and backgrounds | RGB+MODEL | [REC] on Toyota Smarthome (RGB, small-data) | arXiv 2506.09411 | Low |
| D6 | Text-to-motion for rare/missing ADL classes | Generate class clips from text ("an old person slowly takes a pill and drinks water") with a T2M model, filter by relevance | MODEL | [REC] skeleton few-shot (+23.1) and IMU HAR | Kinetic Mining 2512.11654; IMUGPT 2402.01049; 2506.07612 | Medium-high: object-defined classes collapse to the same arm motion; needs a relevance filter (IMUGPT 2.0) |
| D7 | Label-conditioned diffusion augmentation | Train a class-conditioned diffusion on the real set and sample new sequences | MODEL | [REC] (skeleton HAR) | Dong 2604.14933; Jiang 2302.13434 | Medium; fidelity/diversity trade-off |
| D8 | Mocap retrieval by text (BABEL/HumanML3D) | Retrieve AMASS segments labelled with ADL-like verbs and retarget to many SMPL-X shapes | external data | [SPEC] for ADL | BABEL 2106.09696; HumanML3D | Medium; AMASS coverage of ADL is limited (2604.17971) |
| D9 | Body-shape bank retargeting (BEDLAM/AGORA shapes) | Re-pose a clip onto many SMPL-X betas | SKEL | [GEN] for recognition | BEDLAM 2306.16940; AGORA 2104.14643 | Low; note project memory says body-shape aug was scrapped for SLR at noise floor |
| D10 | Synthetic-proportion control | Mix synthetic samples at a controlled ratio per class, upweighting rare classes | data policy | [REC] (SynthDa framing; IMU HAR) | SynthDa blog; 2506.07612 | Low |

### Inferences
- For a landmark classifier, ElderSim's skeleton results (ST-GCN, VA-CNN) are the right reference, not Glimpse: expect low single-digit gains in-domain and larger cross-view/cross-dataset gains. ElderSim's biggest skeleton gain was cross-view (+2.96), consistent with SURREACT's viewpoint finding.
- KIST SynADL is the only synthetic set with ETRI's exact class list and elderly mocap; it is the obvious first external-data experiment, subject to licence/availability (not checked).

### Gaps
- KIST SynADL licence and download status were not checked.
- Kinetic Mining's per-class (rare vs common) breakdown was not available in the search snippet.
- No published result on Toyota Smarthome with skeleton-only synthetic augmentation was found.

## Ageing and clinical motion variation

### Takeaway
Pathological-gait generators (GAITGen, PGcGAN, LLM-conditioned gait, linear normal/Parkinsonian blends) and stroke-movement GANs show recognition gains for clinical classification, but all target gait or reaching, not ADL activity classes. Elderly motion data is scarce and "old-style" acting by young actors is unconvincing, so ageing augmentations for ADL are [SPEC] beyond ElderSim's elderly mocap and cross-age results.

### Cited Findings
- GAITGen disentangles pathology from motion in impaired gait; adds PD-GaM (1,701 walking segments, 30 people with Parkinson's, UPDRS-gait scored); synthetic data raised downstream F1 0.66→0.74 on participant-held-out test; clinicians discriminated real vs synthetic near chance — [GAITGen, arXiv 2503.22397 (NeurIPS 2025)](https://arxiv.org/html/2503.22397v2); [NeurIPS page](https://nips.cc/virtual/2025/133934)
- LLM-conditioned pathological gait synthesis (GPT-2 with pathological tokeniser) on 3D skeletons: GRU 91.08→92.77% with synthetic, but CNN dropped 90.17→87.97% (LOSO) — gains are model-dependent — [arXiv 2606.06048 (2026)](https://arxiv.org/html/2606.06048)
- PGcGAN pathology-conditioned GAN on 3D pose keypoint trajectories improved GRU, LSTM and CNN recognition — [arXiv 2603.14409 (2026)](https://arxiv.org/html/2603.14409)
- A vision-based Parkinsonian stage classifier trained on synthetic examples made by linearly blending normal and Parkinsonian gait to simulate severity levels — [Sensors 22(12):4463 (2022)](https://mdpi.com/1424-8220/22/12/4463)
- A GCN on pose-estimation skeletons for PD gait tested several skeleton augmentations — [PMC, PMID 37430892 (2023)](https://pmc.ncbi.nlm.nih.gov/articles/pmid/37430892)
- Conditional GANs generating stroke-survivor reaching kinematics raised activity classification from ~63–66% to ~80% (wearables) — [arXiv 2406.09451 / Sensors 24(21):6861 (2024)](https://arxiv.org/abs/2406.09451v1)
- For hemiparetic wearable data, rotation augmentation helped most for low-performing individuals and small subsets — [Sensors 24(5):1618 (2024)](https://www.mdpi.com/1424-8220/24/5/1618/htm)
- Musculoskeletal simulation generated synthetic wearable signals for post-stroke gait markers — [Sci. Rep. 2020, PMC7351784](https://pmc.ncbi.nlm.nih.gov/articles/PMC7351784)
- Survey of 41 public mocap datasets: only 8 include older adults; 4 contain young actors labelled "old style", whose motions look overly controlled; full-body data available for 75 of 121 older-adult participants — [arXiv 2511.11713 (2025)](https://arxiv.org/html/2511.11713v1)
- MotionPersona conditions an autoregressive motion diffusion model on SMPL-X shape and text and can produce e.g. an elderly shuffling gait — [MotionPersona, arXiv 2506.00173 (2025)](https://arxiv.org/html/2506.00173v1)
- Motion style transfer by adaptive statistics fusion (style clip → content clip) — [AStF, arXiv 2511.04192 (2025)](https://arxiv.org/html/2511.04192v1)
- ElderSim cross-age skeleton results are small but positive (+0.1 to +1.1), suggesting elderly mocap adds limited transferable variation for ETRI — [ElderSim](https://ar5iv.labs.arxiv.org/html/2010.14742)

### Catalogue entries
| # | Augmentation | One-line mechanism | Inputs | Evidence | Key sources | Label-safety risk |
|---|---|---|---|---|---|---|
| A1 | Global slowing (bradykinesia-like) | Time-stretch with reduced peak velocity and longer pauses | SKEL | [SPEC] for ADL (uniform speed already Tier 1) | — | Low |
| A2 | Tremor injection | Add 4–6 Hz-style oscillation to wrist/fingers/head with amplitude envelope (frequency band not sourced in this pass) | SKEL | [SPEC] | — | Low-medium: may mimic "brushing teeth"/"shaking" motions |
| A3 | Stooped / kyphotic posture | Add thoracic flexion and forward head, re-solve hand targets so contacts hold | SKEL | [SPEC] | — | Low with contact lock |
| A4 | Reduced range of motion | Clamp shoulder elevation / hip flexion to reduced limits, re-solve end-effectors | SKEL | [SPEC] | — | Medium: overhead reaches may become impossible |
| A5 | Unilateral weakness (hemiparesis) | Reduce speed/ROM on one side, shift tasks to the other hand, add circumduction in gait | SKEL | [REC] for stroke wearables (GAN) only | 2406.09451 | Medium |
| A6 | Parkinsonian gait features | Shuffling (short steps), reduced arm swing, festination; via GAITGen-style disentangled pathology code or linear blending | SKEL (+MODEL) | [REC] for gait classification | GAITGen 2503.22397; Sensors 2022 blends; PGcGAN 2603.14409 | Medium for locomotion classes |
| A7 | Age-conditioned regeneration / style transfer | Transfer "elderly" style onto young-subject clips (MotionPersona / style transfer) | MODEL | [GEN] | MotionPersona 2506.00173; AStF 2511.04192 | Medium: "old style" acted data unrealistic (2511.11713) |
| A8 | Assistive-device posture (cane, walker) | Lock one hand to a virtual cane/walker handle during locomotion, add trunk lean | SKEL+OBJ proxy | [SPEC] | — | Medium: occupies a hand needed by some classes |
| A9 | Wheelchair-seated variant | Retarget upper-body activity onto fixed seated lower body; wheel-push pattern for locomotion | SKEL | [SPEC] | none found | High for sit/stand/walk classes; low for upper-body ADL |
| A10 | Severity interpolation | Blend normal and pathological versions of a clip at random weight | SKEL | [REC] (PD gait, Sensors 2022) | mdpi 1424-8220/22/12/4463 | Low-medium |

### Inferences
- A2–A4 and A9 are the most ADL-specific and fit the SMPL-X pipeline directly, but none has any recognition evidence.
- The CNN degradation in 2606.06048 is a warning that synthetic clinical motion can hurt some architectures; per-model evaluation is needed.

### Gaps
- No clinical sources were fetched for numeric ageing parameters (gait-speed decline, tremor frequency bands, kyphosis angles, ROM limits by age); these must be sourced before A1–A4 are parameterised.
- No wheelchair activity-recognition synthetic-skeleton work was found.

## Multi-person and occluder augmentation

### Takeaway
Occlusion augmentation (joint and body-part dropping, dataset-driven masking) has recognition evidence for skeleton models; two-person interaction augmentation exists; but no source was found that inserts a caregiver/second person into single-person ADL clips, or models furniture-occluded lower bodies specifically.

### Cited Findings
- Adaptive Spatial Masking drops joints in proportion to how often they go missing in real data, plus KMeans+KNN imputation of occluded joints; builds occluded NTU-60/120 benchmarks — [Chen et al., arXiv 2309.12029 (2023/24)](https://arxiv.org/html/2309.12029v3)
- Removing whole body parts during training to simulate occlusion (Sensors 2025), citing Angelini et al. (structured joint-group removal) — [Sensors 25(4):1163 (2025)](https://www.mdpi.com/1424-8220/25/4/1163)
- One-shot skeleton recognition under occlusion: random joint dropping and structured occlusion benchmarks on three datasets (Trans4SOAR) — [arXiv 2202.11423 (2022)](https://arxiv.org/pdf/2202.11423v2)
- Parts-Mamba reports up to 12.9% accuracy gains on occluded NTU-60/120 (architecture, not augmentation) — [arXiv 2511.16860 (2025)](https://arxiv.org/pdf/2511.16860)
- Two-person interaction augmentation with skeleton priors reports gains on several activity classifiers — [arXiv 2404.05490 (2024)](https://arxiv.org/pdf/2404.05490)
- Prior report: ST-VGCN Random Node Attack (fake object nodes) is the only object-side augmentation found — [ST-VGCN, arXiv 2501.05066](https://arxiv.org/html/2501.05066v1)

### Catalogue entries
| # | Augmentation | One-line mechanism | Inputs | Evidence | Key sources | Label-safety risk |
|---|---|---|---|---|---|---|
| O1 | Furniture occluder (lower-body loss) | Mask hips/knees/ankles below a random horizontal plane (table, bed) for spans of frames, mimicking MediaPipe missing/low-visibility landmarks | SKEL | [REC] for body-part dropping in general | Sensors 2025; 2309.12029 | Low; high for leg-defined classes |
| O2 | Dataset-driven missing-landmark masking | Drop landmarks with the empirical per-joint missing rate observed in ETRI MediaPipe output (hands often missed) | SKEL | [REC] | 2309.12029 | Low |
| O3 | Partial out-of-frame | Translate/scale so the body crosses the frame edge; set out-of-frame landmarks missing | SKEL | [SPEC] (follows from O1/O2) | — | Low-medium |
| O4 | Self/object occlusion of hands | Drop or jitter the occluded hand's landmarks when the wrist is behind torso/object from the camera's view (visibility from SMPL-X mesh depth) | SKEL | [SPEC] | — | Low |
| O5 | Second person insertion (caregiver) | Insert another person's skeleton (from another clip) at a plausible distance, as a distractor for person-selection and occluder | SKEL (multi-person input) | [REC] for two-person interaction aug (different task) | 2404.05490 | Medium: wrong-person tracking may swap the main subject |
| O6 | Caregiver-assisted variant | Add assistance contact (caregiver hand on arm) with small arm displacement | SKEL+MODEL | [SPEC] | — | Medium |
| O7 | Occluder-induced landmark noise | Increase jitter and lower visibility scores near occluder edges rather than hard dropping | SKEL | [SPEC] | — | Low |

### Inferences
- O1–O4 can be generated physically consistently from the SMPL-X mesh and a virtual camera/occluder plane, which is a distinctive capability of the KineticAugment fit compared with random joint dropping.

### Gaps
- No ADL-specific multi-person or caregiver insertion study found.

## Camera and home-installation variation

### Takeaway
Viewpoint augmentation has the strongest evidence among context augmentations (SURREACT +15–17 points on unseen views; ElderSim's biggest skeleton gain was cross-view). ETRI's own data uses robot viewpoints at low heights; ElderSim encodes concrete robot (0.7 m, 1.2 m, 36° spacing) and surveillance (1.5 m, 2.2 m, room corners) camera layouts that can be reused as sampling distributions for virtual cameras.

### Cited Findings
- ElderSim robot viewpoints: cameras on a circle/semicircle around the character at user-set angle and height; KIST SynADL uses 36° spacing at 0.7 m and 1.2 m (20 robot views); plus 8 surveillance cameras at 1.5 m and 2.2 m in room corners — [ElderSim](https://ar5iv.labs.arxiv.org/html/2010.14742)
- ETRI-Activity3D (as summarised by ElderSim): 112,564 samples, 55 classes, 100 subjects (50 elderly, 50 young), 8 robot viewpoints — [ElderSim](https://ar5iv.labs.arxiv.org/html/2010.14742); [ETRI-Activity3D, arXiv 2003.01920](https://arxiv.org/pdf/2003.01920)
- SURREACT: side-view (90°) test accuracy drops to ~40% for a baseline trained on other views; synthetic multi-view data raised unseen-view accuracy 53.6→69.0% (NTU) — [SURREACT](https://www.di.ens.fr/willow/research/surreact)
- ElderSim cross-view skeleton gains: ST-GCN +2.96, VA-CNN +0.28 on ETRI — [ElderSim](https://ar5iv.labs.arxiv.org/html/2010.14742)
- Toyota Smarthome: fixed home cameras recording elderly ADL (URL from background knowledge, not re-fetched) — [Das et al., ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Das_Toyota_Smarthome_Real-World_Activities_of_Daily_Living_ICCV_2019_paper.pdf)

### Catalogue entries
| # | Augmentation | One-line mechanism | Inputs | Evidence | Key sources | Label-safety risk |
|---|---|---|---|---|---|---|
| C1 | Robot-height camera sampling | Virtual pinhole camera at 0.7–1.2 m on a circle around the subject, re-project 3D to MediaPipe-normalised 2D | SKEL | [REC] (ElderSim/SURREACT viewpoint gains) | ElderSim 2010.14742; SURREACT 1912.04070 | Low |
| C2 | Ceiling / corner surveillance camera | Camera at 1.5–2.2 m+ with steep downward tilt; foreshortening of legs | SKEL | [REC] (ElderSim surveillance views in training mix) | ElderSim | Low |
| C3 | Moving robot camera | Smoothly varying camera pose during a clip (robot approaching/turning) | SKEL | [SPEC] | — | Low-medium (camera motion vs body motion confound) |
| C4 | Wide-angle / fisheye distortion | Apply radial distortion model to projected landmarks | SKEL | [SPEC] | — | Low |
| C5 | Distance / resolution degradation | Move camera farther, then add landmark noise scaled by apparent size; drop fingers below a pixel threshold | SKEL | [SPEC] | — | Low |
| C6 | Low-light / night noise proxy | Increase landmark jitter and dropout to emulate night-time detection failures (ElderSim varies lighting in RGB) | SKEL | [SPEC] for landmarks; [REC] for RGB lighting variety as part of ElderSim | ElderSim | Low |
| C7 | Camera roll / mounting tilt | Small roll and pitch of the virtual camera | SKEL | [SPEC] (Tier 1 view op covers part) | — | Low |

### Inferences
- C1, C2 and C7 are already expressible with KineticAugment's Tier 1 view operation; the new contribution is sampling camera poses from ETRI/ElderSim-like robot and surveillance distributions instead of generic rotations, and adding lens and distance effects (C4, C5) in the landmark output format.

### Gaps
- Exact ETRI robot camera heights/distances were not verified from the ETRI paper in this pass (only via ElderSim's summary of 8 robot views).
- No source on fisheye/wide-angle augmentation for skeleton HAR was found.
