# ADL datasets with objects and 3D labels (alternatives to ETRI-Activity3D)

Date: 2026-12-01. Web-only survey; nothing downloaded. "(V)" = verified on the official page or repo during this survey. "(U)" = taken from search snippets or papers, not confirmed on an official page; re-check before relying on it. The licence column reports what the page said; where a page was silent, it says "not stated".

Pipeline needs, for scoring: RGB video of a whole body from a third-person or robot-like view (MediaPipe body, hands, face must be detectable), plus useful labels (3D skeleton, SMPL-X, hand pose, object pose, contact), plus light access. Fit is 1 (poor) to 5 (strong).

## Comparison

| # | Dataset (year) | View | Modality | Scale | Annotations | Access | Licence | Elderly | Fit | Reason |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **ParaHome** (arXiv 2024, CVPR 2025) | Multi-view third-person, 70 RGB cameras in a home mock-up, plus mocap | Annotations (V); RGB videos not listed in the README (V) | 38 subjects, 207 sequences, 486 min, 22 scanned articulated objects (V) | SMPL-X shape and pose (`smplx_seq`, Jan 2025), body and hand joints, object 6D pose, articulated joint states, per-frame contact, per-action text (V) | Open Google Drive links, no form (V) | CC BY-NC-SA 4.0, non-commercial (V) | No | 4 | Best labels for home ADL with SMPL-X, objects and contact; but RGB frames apparently not shipped, so landmarks would have to come from rendered or re-rendered views. Confirm with authors. |
| 2 | **BEHAVE** (CVPR 2022) | Multi-view third-person, 4 Kinect RGB-D, 5 environments | RGB-D, masks, point clouds | 8 subjects, 20 objects, 321 sequences (V), roughly 15k frames per release batch (U) | SMPL registrations, object mesh fits, human-object contact, masks, camera poses (V) | Open download, accepting licence (V); sequences about 140 GB | Max-Planck non-commercial research only; faces must be blurred in publications (V) | No | 4 | Real RGB, whole body, SMPL plus object plus contact. Lab-ish carrying and moving of boxes, chairs, bags, not fine ADL. SMPL not SMPL-X (U). |
| 3 | **InterCap** (GCPR 2022 / IJCV 2024) | Multi-view third-person, 6 RGB-D cameras | RGB-D | 10 subjects, 10 objects, 223 videos, 67,357 multi-view frames (V) | SMPL-X body (with hands), object pose, contact (SMPL-X and contact confirmed in the paper; the page itself says "pseudo ground-truth 3D body and object meshes") | Registration plus licence on the Max-Planck site (V) | Research only; commercial via ps-licensing@tue.mpg.de (V) | No | 4 | SMPL-X fits plus real RGB from several views; only 10 objects and short interactions. |
| 4 | **GRAB** (ECCV 2020) | Mocap only, whole-body | Rendered preview videos only; no real RGB (V) | 10 subjects, 51 objects (V) | Whole-body SMPL-X with hands and face, object 6D pose, contact computed from meshes (V) | Registration, licence, sign-in (V) | Research; commercial via ps-licensing (V) | No | 2 | Gold SMPL-X grasp motions, but no real RGB for MediaPipe; useful only as a prior or for synthetic renders. |
| 5 | **ARCTIC** (CVPR 2023) | Multi-view (9 allocentric plus 1 egocentric, U), third-person plus ego | RGB video | 10 subjects, 2.1M frames (V), 11 articulated objects (U) | MANO and SMPL-X, 3D hand and object meshes, dynamic contact (V) | Login on site (V) | Website CC BY-SA 4.0; dataset terms not stated on the page, check licence at download (V) | No | 3 | Real RGB plus SMPL-X, but bimanual manipulation of a few articulated objects, close-up hands; weak for whole-body ADL. |
| 6 | **HUMOTO** (arXiv 2025, ICCV 2025) | Mocap capture; dual Kinect for objects; videos are rendered | 4D mocap, rendered images; real RGB not confirmed (V) | 735 to 736 sequences, 7,875 s, 63 objects with 72 articulated parts (V) | Mixamo-rigged body, hand gloves, object poses; not SMPL-X natively (V, SMPL-X needs retargeting, U) | 10% subset public on GitHub; full set by manual request form (V) | Adobe Research Licence v1.1; commercial by enquiry (V) | No | 2 | Cooking and household scripts, high quality, but no real RGB and no native SMPL-X. |
| 7 | **CORE4D** (CVPR 2025) | Third-person 4 allocentric RGB-D plus ego RGB (U: 36 cameras in paper) | RGB-D, ego RGB, segmentation | 1.0K real sequences, 37 objects, plus 10K synthetic (U) | Human-object-human poses (SMPL-X via `smplx` package, U), object poses, segmentation, action labels (V) | Open: Hugging Face and OneDrive (V) | CC BY 4.0, commercial allowed (V) | No | 3 | Open licence and real RGB, but two-person box and chair rearrangement; SMPL-X format not stated on the page. |
| 8 | **Toyota Smarthome** (ICCV 2019; Untrimmed TSU 2020) | Third-person, 7 fixed Kinect v1 views in an apartment | RGB, depth, 3D skeleton (13 joints, from RGB, V1.2 refined) | 18 seniors aged 60 to 80 (V); 16,115 clips, 31 classes (trimmed), 536 videos, 51 classes (TSU) (V) | 3D skeletons and activity labels; no objects, no hand or SMPL-X, no contact (V) | Request form with work email, about 3 days (V) | Academic research only (V) | Yes, older adults | 4 | Closest to ETRI in spirit (real ADL, elderly, RGB). Low resolution (640 x 480), no objects, so it supports the same pipeline but not object-contact work. |
| 9 | **NTU RGB+D 120** (2019) | Third-person, 3 Kinect v2 views, lab | RGB, depth, IR, 25-joint skeleton | 106 subjects, 120 classes, 114,480 samples (U) | Skeleton, no objects, no SMPL-X, no contact | Register, request form, Release Agreement, manual review (V) | Academic; redistribution and commercial use restricted (U) | Partly (age range wide; not elderly-focused) | 3 | Same access friction as ETRI, so not an alternative for the approval problem. Includes object-use classes, but no object labels. |
| 10 | **PKU-MMD** (2017) | Third-person, 3 Kinect v2 views | RGB, depth, IR, 25-joint 3D skeleton | 1,076 long videos, 51 classes (41 daily plus 10 interaction), 66 subjects (U) | Skeleton and temporal action labels; no objects (V) | Project page at ICST PKU (V), IRISA mirror lists a zip (U); terms not found | Not stated | No | 2 | Daily actions with skeletons, but no hands or objects and little new over NTU. |
| 11 | **Charades** (2016) | Mostly handheld, home, crowd-sourced; not whole-body consistent | RGB video | 9,848 videos, 157 actions, 46 object classes (V) | Action intervals, object class labels; no 3D, no pose | Open download (V) | AI2 Non-Commercial Use Licence (V) | No | 2 | Large real-home ADL with object names, but no 3D labels and unstable body visibility. |
| 12 | **Ego-Exo4D** (CVPR 2024) | Ego plus 4 to 5 exocentric GoPros | RGB, Aria sensors | 1,286 h, 5,035 takes, 740 participants (V) | Keystep and proficiency labels; manual 3D body (about 376K) and hand (about 68K) poses on a subset (U); no SMPL-X | Sign licence at lab22.ai, about 2 days approval (V) | Licence-based, terms not on the page; research (V) | No | 3 | Large and light access, but skill tasks (cooking, bike repair, sports) and sparse 3D pose labels. |
| 13 | **Assembly101** (CVPR 2022) | 8 static third-person plus 4 egocentric views | RGB, multi-view; 3D hand poses | 4,321 videos, 101 toy vehicles (V) | Fine-grained actions, 3D hand poses; no SMPL-X, no object poses (U) | GitHub annotations; videos via request (U) | CC BY-NC 4.0 (V) | No | 2 | Procedural tabletop assembly; whole body mostly occluded behind the table. |
| 14 | **TACO** (CVPR 2024) | 8 allocentric RGB plus egocentric RGB-D | RGB-D | Large tool-action-object set, 2.5K sequences (U) | Hand-object pose and mesh annotations (V) | GitHub (V) | CC BY 4.0 (V) | No | 2 | Bimanual tool use with tight hand crops, hands only, no body fits. |
| 15 | **OakInk2** (CVPR 2024) | Multi-view bimanual, 4 allocentric plus ego (U) | RGB (images) | 4.01M frames, 5 views (U) | 3D human, hands and objects; MANO and SMPL-X not named on the page; task primitives and affordance (V) | Hugging Face annotations; preview status (V) | CC BY-NC-SA 3.0 on Hugging Face mirror (U) | No | 2 | Complex task completion with objects; mostly hands and tabletop. |
| 16 | **GigaHands** (CVPR 2025) | Multi-view, 51 camera views | RGB videos, 10 views per archive | 56 subjects, 417 objects, 34 h, 14k clips (U) | MANO hand poses, object meshes, 84k text annotations (U) | Globus download (U) | CC BY-NC 4.0 (U) | No | 2 | Large and hand-rich, but hands only. |
| 17 | **HOI4D** (CVPR 2022) | Egocentric only | RGB-D | 4,000+ sequences, 9 participants, 800 objects, 610 rooms (V) | 3D hand pose, object pose, segmentation, action labels (V) | Direct download, Baidu mirror (V) | CC BY-NC 4.0 (V) | No | 1 | Egocentric only; fails the third-person requirement. |
| 18 | **H2O** (ICCV 2021) | Multi-view, 5 cameras RGB-D (V; 4 exo plus 1 ego, U) | RGB-D | 4 subjects (U) | Hand 3D pose, 6D object pose, interaction labels (V) | Direct download (V) | Not stated, ETH copyright (V) | No | 2 | Table-top hands only, few subjects. |
| 19 | **SituHOI** (arXiv 2026) | Moving single RGB-D camera, 16 indoor rooms | RGB-D | 18,429 clips, 86 h (V) | Estimated SMPL-X motion, object trajectories, scene scans, language (V) | "Will be released upon acceptance" (V), not yet available | Not stated | No | 3 | Whole-body indoor scene HOI with SMPL-X, but labels are estimated and release pending. Watch for release. |

## Notes

- Elderly-focused: Toyota Smarthome and TSU (18 seniors, 60 to 80) is the only dataset in this list that is explicitly elderly. NTU RGB+D includes some older subjects but is not elderly-focused. No dataset here has SMPL-X and elderly subjects together.
- Commercial use: only CORE4D (CC BY 4.0) and TACO (CC BY 4.0) are clearly permissive. Everything else is academic or non-commercial, or does not state a licence.
- Several pages did not state counts or licences (ARCTIC subjects, CORE4D subjects, H2O, OakInk2, PKU-MMD); those cells are marked "not stated" or (U).
- "Newer 2025-2026" candidates found: ParaHome SMPL-X release (Jan 2025), HUMOTO (ICCV 2025), CORE4D V2 (July 2025), GigaHands (CVPR 2025), SituHOI (late 2026, pending release). I did not find a 2026 home ADL dataset with multi-camera RGB plus SMPL-X plus contact plus open access.

## Recommendation (top 3)

1. **ParaHome**: the only candidate that combines home ADL scenes, SMPL-X, hand and body joints, object 6D pose and per-frame contact, openly downloadable. Gap: the README lists no RGB video, so first email the authors (or check the Drive folders) about RGB; if absent, use renders as stand-ins for the MediaPipe stage and treat it as a ground-truth benchmark for SMPL-X plus object plus contact.
2. **Toyota Smarthome (and TSU)**: the only elderly ADL set with real RGB from fixed third-person views, with a light request form. It has 3D skeletons but no objects or hands, so use it for the body and face pipeline, not contact work.
3. **BEHAVE** (with **InterCap** as the close second): real multi-view RGB-D with SMPL (InterCap: SMPL-X), object fits and contact, open download. Best way to test hand-object and body-object contact with real video, even though motions are carrying tasks, not fine ADL.

Practical combination: Toyota Smarthome for elderly RGB realism, BEHAVE or InterCap for real-RGB contact validation, ParaHome for SMPL-X ground truth.

## Sources

- Toyota Smarthome: https://project.inria.fr/toyotasmarthome
- HUMOTO: https://jiaxin-lu.github.io/humoto , https://github.com/adobe-research/humoto , https://arxiv.org/abs/2504.10414
- ParaHome: https://jlogkim.github.io/parahome , https://github.com/canoneod/ParaHome , https://arxiv.org/abs/2401.10232
- BEHAVE: https://virtualhumans.mpi-inf.mpg.de/behave/ , https://virtualhumans.mpi-inf.mpg.de/behave/license.html
- InterCap: https://intercap.is.tue.mpg.de/ , https://arxiv.org/abs/2209.12354
- ARCTIC: https://arctic.is.tue.mpg.de/
- GRAB: https://grab.is.tue.mpg.de/
- HOI4D: https://hoi4d.github.io/
- CORE4D: https://github.com/leolyliu/CORE4D-Instructions , https://arxiv.org/abs/2406.19353
- OakInk2: https://www.oakink.net/v2/ , https://arxiv.org/abs/2403.19417
- H2O: https://taeinkwon.com/projects/h2o/
- Ego-Exo4D: https://ego-exo4d-data.org/ , https://arxiv.org/abs/2311.18259
- NTU RGB+D 120: https://rose1.ntu.edu.sg/dataset/actionRecognition/
- PKU-MMD: https://www.icst.pku.edu.cn/struct/Projects/PKUMMD.html , https://arxiv.org/abs/1703.07475
- Charades: https://allenai.org/data/charades
- Assembly101: https://assembly-101.github.io
- TACO: https://github.com/Satorinal/TACO , https://arxiv.org/abs/2401.08399
- GigaHands: https://github.com/brown-ivl/GigaHands , https://arxiv.org/abs/2412.04244
- SituHOI: https://arxiv.org/abs/2610.23980
