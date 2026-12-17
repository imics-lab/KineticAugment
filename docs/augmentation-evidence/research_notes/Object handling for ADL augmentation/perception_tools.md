# Perception tools for detecting, tracking and modelling objects in ADL videos

Scope: open-source libraries and pretrained models that could add object information (class, 2D box/mask,
depth, 3D pose/shape relative to hand/body) to a MediaPipe -> SMPL-X augmentation pipeline (Python >= 3.9,
torch; Mac laptop plus possible CUDA box). Research date: 2026-11-25.

Evidence legend: items marked **[verified]** were checked against a primary page (repo README, model card,
vendor licence page) during this session. Items marked **[prior knowledge, re-verify]** come from the
researcher's background knowledge of the canonical repo and were not re-fetched in this session; the URL is
the canonical source to check. The report writer should not state those licences as settled without that check.

## 1. 2D detection and open-vocabulary detection

### Takeaway
For a research pipeline the licence-clean defaults are RF-DETR (Apache 2.0 in N/S/M/L sizes) for fixed-class
detection and Grounding DINO (original, Apache 2.0), OWLv2 or Florence-2 for open-vocabulary ADL objects;
SAM 3 now also does text-prompted detection plus video tracking in one model but needs CUDA and uses Meta's
custom SAM License. Ultralytics YOLO (v8/11/26) is the most convenient but AGPL-3.0 covers trained weights too.

### Cited Findings
- Ultralytics YOLO26 released 14 Jan 2026 in five sizes (Nano to XL), AGPL-3.0 **[verified, vendor page]** — [Roboflow YOLO26 licence page](https://roboflow.com/model-licenses/yolo26); [BusinessWire release](https://www.businesswire.com/news/home/20260114168538/en)
- Ultralytics states an Enterprise License is required to use YOLO without open-sourcing the whole project, including internal business tools; weights you fine-tune remain AGPL-3.0 **[verified]** — [Ultralytics licence page](https://www.ultralytics.com/license); [Roboflow YOLO26 licence page](https://roboflow.com/model-licenses/yolo26)
- RF-DETR (Roboflow, first release 20 Mar 2025; paper arXiv Nov 2025, ICLR 2026): the `rfdetr` package is Apache 2.0; Nano/Small/Medium/Large detection weights and all segmentation sizes are Apache 2.0, but Atto/Femto/Pico/XL/2XL detection sizes are under Roboflow's Platform Model License 1.0 (needs a Roboflow plan). Vendor claims first real-time model above 60 mAP on COCO **[verified, vendor page; older mirrors say whole family is Apache — conflicting]** — [Roboflow RF-DETR licence page](https://roboflow.com/model-licenses/rf-detr); [RF-DETR blog](https://roboflow.com/blog/rf-detr)
- YOLO-World (Tencent AI Lab) is GPL-3.0; deployment without GPL restrictions requires a commercial licence (Roboflow sublicenses) **[verified, secondary]** — [Roboflow YOLO-World page](https://playground.roboflow.com/models/tencent%20ai%20lab/yolo-world); [YOLO-World paper](https://arxiv.org/html/2401.17270v3)
- Grounding DINO (original, IDEA Research, Mar 2023) is Apache 2.0; this does not cover the Grounding DINO 1.5/1.6 Pro models **[verified, secondary]** — [Roboflow Grounding DINO vs YOLO-World](https://playground.roboflow.com/models/compare/grounding-dino-vs-yolo-world)
- Grounding DINO 1.5 / 1.6 Pro: weights not released, available via IDEA's cloud API **[prior knowledge, re-verify]** — [IDEA-Research/Grounding-DINO-1.5-API](https://github.com/IDEA-Research/Grounding-DINO-1.5-API)
- Florence-2 (Microsoft, 0.23B/0.77B): MIT licence, does captioning, OD, phrase grounding; runs on CPU/MPS via transformers **[prior knowledge, re-verify; one secondary source groups it with MIT models]** — [HF microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large); [Roboflow OV detection task page](https://playground.roboflow.com/models/task/open-vocabulary-object-detection)
- OWL-ViT / OWLv2 (Google): Apache 2.0 code (scenic) and weights, available in HF transformers **[prior knowledge, re-verify — search did not confirm]** — [google-research/scenic OWL-ViT](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit)
- RT-DETR / RT-DETRv2 (Baidu, lyuwenyu repo): Apache 2.0; also in HF transformers **[prior knowledge, re-verify]** — [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR)
- MediaPipe Object Detector (EfficientDet-Lite, COCO 80 classes, Apache 2.0, CPU, runs on Mac) **[prior knowledge, re-verify]** — [MediaPipe object detector guide](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector)
- Hand-object contact detectors: 100DOH (CVPR 2020) original code is a PyTorch Faster R-CNN at `ddshan/hand_object_detector`; Hands23 (NeurIPS 2023, Cheng, Shan, Hassen, Higgins, Fouhey) is the official Detectron2 implementation trained on ~257K images vs 100K for 100DOH and adds second-object (tool -> object) annotations **[verified]** — [ddshan/hand_object_detector](https://github.com/ddshan/hand_object_detector); [hands23_detector](https://github.com/EvaCheng-cty/hands23_detector); [Hands23 project](https://fouheylab.eecs.umich.edu/~dandans/projects/hands23/)
- HOI-DETR (arXiv 2606.17384, 2026) is a newer model trained on Hands23 that reports improvements over prior work **[verified, abstract-level]** — [arXiv 2606.17384](https://arxiv.org/html/2606.17384)
- The 100DOH detector outputs hand box, side, contact state (none/self/other-person/portable/non-portable object) and the in-contact object box **[from paper]** — [Shan et al. CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Shan_Understanding_Human_Hands_in_Contact_at_Internet_Scale_CVPR_2020_paper.pdf)

### Inferences
- Plug-in: run a detector per frame on the same RGB the pipeline already feeds to MediaPipe; emit `(t, class, box, score)`. Hands23 / 100DOH is the most directly useful for this project because it already pairs each hand with its contacted object, which can be matched to MediaPipe's left/right hand by box overlap with the hand landmarks.
- Licence risk ranking for a project that may become commercial: AGPL (Ultralytics) and GPL (YOLO-World) are the ones to avoid in shipped code; Apache/MIT options (RF-DETR N–L, Grounding DINO original, OWLv2, Florence-2, RT-DETR, MediaPipe) cover the need.
- On a Mac, Florence-2, OWLv2 and Grounding DINO (via HF transformers) can run on CPU/MPS for offline batch annotation; RF-DETR and Ultralytics also run on CPU/MPS but are fastest with CUDA.

### Gaps
- Hands23 / 100DOH code licences were not checked in this session; both depend on Detectron2 / old Faster R-CNN code (100DOH needs old PyTorch/CUDA builds). Maintenance status of both repos not verified.
- ContactHands (NeurIPS 2020) not checked.
- No direct benchmark found on ADL-specific objects (cups, phones, utensils) comparing the open-vocabulary detectors.

## 2. Segmentation and tracking

### Takeaway
SAM 3 (Nov 2025; SAM 3.1 "Object Multiplex" 27 Mar 2026) gives text-prompted ("cup") detection,
segmentation and video tracking in one model, but it requires a CUDA GPU, Python 3.12+, gated weights and is
under the custom SAM License. SAM 2 (Apache 2.0) plus Grounding DINO ("Grounded-SAM 2") or Cutie remain the
licence-cleaner, Mac-friendlier route.

### Cited Findings
- SAM 3 official repo `facebookresearch/sam3`: detects, segments and tracks objects from text (short noun phrase) or visual prompts; video predictor takes a text prompt on a frame; cost scales linearly with the number of tracked objects **[verified]** — [SAM 3 paper arXiv 2511.16719](https://arxiv.org/pdf/2511.16719); [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
- SAM 3 licence is the "SAM License" (custom, not Apache/MIT); checkpoints gated on Hugging Face; requirements Python >= 3.12, PyTorch >= 2.7, CUDA GPU with CUDA >= 12.6; Mac/MPS not mentioned **[verified]** — [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
- SAM 3.1 Object Multiplex released 27 Mar 2026: shared-memory joint multi-object tracking, "significantly faster" **[verified]** — [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
- Roboflow's reading of the SAM License: royalty-free and allows commercial use, requires passing on the licence and crediting in publications, bars military/weapons use, and Meta can change terms; Roboflow contrasts this with SAM and SAM 2 being Apache 2.0 **[verified, secondary interpretation]** — [Roboflow SAM 3 licence page](https://roboflow.com/model-licenses/segment-anything-3)
- SAM 3 paper's model card says the model was primarily developed for research use cases **[verified, secondary summary of paper]** — [SAM 3 paper](https://arxiv.org/pdf/2511.16719)
- SAM 2 / SAM 2.1: Apache 2.0, image + video memory-based mask propagation from point/box prompts; Grounded-SAM-2 (IDEA) combines Grounding DINO / Florence-2 with SAM 2 for text-prompted video tracking **[prior knowledge, re-verify]** — [facebookresearch/sam2](https://github.com/facebookresearch/sam2); [IDEA-Research/Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2)
- Cutie (CVPR 2024, successor to XMem by the same author): MIT licence, semi-supervised video object segmentation from a first-frame mask; XMem is superseded by Cutie **[prior knowledge, re-verify]** — [hkchengrex/Cutie](https://github.com/hkchengrex/Cutie); [hkchengrex/XMem](https://github.com/hkchengrex/XMem)
- ByteTrack: MIT, box-level multi-object tracking by association; also reimplemented in Roboflow `supervision` (MIT) **[prior knowledge, re-verify]** — [ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack); [roboflow/supervision](https://github.com/roboflow/supervision)

### Inferences
- Plug-in: per clip, prompt once (text or Hands23 contact box) on a key frame, propagate masks through the clip, and store a per-frame object mask + mask centroid aligned with the landmark time series. Masks are also the required input for the 3D tools in sections 3–5 (SAM 3D Objects, FoundationPose, HOLD-style methods).
- The SAM 3 CUDA requirement and the Python 3.12 floor clash with the project's Python >= 3.9 support target; run SAM 3 as a separate offline preprocessing environment on the GPU box and cache outputs, rather than importing it into `kinetic_augment`.
- For a Mac laptop, SAM 2.1 small/tiny + Cutie are the practical choice.

### Gaps
- Exact SAM License text was not read in this session; commercial terms are reported only through Roboflow's summary.
- No source found on whether SAM 3 runs (slowly) on CPU/MPS.

## 3. Monocular depth and 3D lifting

### Takeaway
Use a metric monocular depth model only where real depth is missing (ETRI-Activity3D already has depth).
Licence varies by checkpoint within families: Depth Anything 3 metric/mono Large and Base/Small are Apache 2.0
but DA3-Large/Giant any-view are CC BY-NC 4.0; Depth Pro is under an Apple licence whose research-only status
is disputed between sources.

### Cited Findings
- Depth Anything 3 (ByteDance Seed, arXiv 2511.10647, Nov 2025): DA3METRIC-LARGE and DA3MONO-LARGE listed Apache 2.0; DA3-BASE and DA3-SMALL Apache 2.0; DA3-LARGE, DA3-GIANT and nested GIANT-LARGE are CC BY-NC 4.0 **[verified via README table snippet and model cards; partly from mirrors]** — [DA3 README](https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/main/README.md); [DA3 paper](https://arxiv.org/pdf/2511.10647v1); [PyPI depth-anything-3](https://pypi.org/project/depth-anything-3/)
- Depth Pro (Apple, arXiv 2410.02073): metric depth with absolute scale without camera intrinsics; sample code and weights under the repo LICENSE; Apple's HF card lists "Apple-ASCL" while a mirror reads it as research-use only — sources disagree **[verified, conflicting]** — [apple/ml-depth-pro](https://github.com/apple/ml-depth-pro); [Apple research page](https://machinelearning.apple.com/research/depth-pro); [HF DepthPro-hf card](https://huggingface.co/apple/DepthPro-hf/raw/main/README.md); [HF mirror](https://huggingface.co/fastforks/depth-pro)
- MoGe-2 (Microsoft, arXiv 2507.02546): monocular geometry with metric scale and sharp details; compares against UniDepthV2 and Depth Pro **[verified]** — [MoGe-2 paper](https://arxiv.org/pdf/2507.02546)
- Depth Anything V2: Small is Apache 2.0, Base/Large/Giant CC BY-NC 4.0 **[prior knowledge, re-verify]** — [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)
- UniDepth / UniDepthV2: CC BY-NC 4.0 **[prior knowledge, re-verify — search found no licence]** — [lpiccinelli-eth/UniDepth](https://github.com/lpiccinelli-eth/UniDepth)
- Metric3D v2: BSD-2-Clause **[prior knowledge, re-verify]** — [YvanYin/Metric3D](https://github.com/YvanYin/Metric3D)
- ZoeDepth: MIT, but largely superseded and not actively maintained **[prior knowledge, re-verify]** — [isl-org/ZoeDepth](https://github.com/isl-org/ZoeDepth)
- MoGe (v1/v2): MIT code **[prior knowledge, re-verify]** — [microsoft/MoGe](https://github.com/microsoft/MoGe)

### Inferences
- Plug-in: sample metric depth at the object mask (median depth) and at MediaPipe wrist/fingertip pixels to get object-to-hand depth offset; this directly targets the project's known depth-gap problem (memory note O16) for hand-to-object proximity, but monocular depth on small hand-held objects under occlusion is likely to be noisy.
- For ETRI-Activity3D, use its sensor depth and skip monocular depth entirely.
- Video consistency matters for a time-series classifier; per-frame depth flickers. DA3's multi-view / video-consistent modes may help, but that is unverified (see gaps).

### Gaps
- No primary benchmark found comparing DA3 / Depth Pro / MoGe-2 / UniDepthV2 on close-range hand-object scenes.
- Video-consistent depth support in DA3 is reported only by third-party tools (ComfyUI nodes), not confirmed in the official repo.

## 4. 6DoF object pose and CAD sources

### Takeaway
FoundationPose (NVIDIA, CVPR 2024) is still the reference for model-based and model-free (reference-image)
6D pose tracking, but needs RGB-D, CUDA, and its NVIDIA Source Code License is generally non-commercial; the
NGC TensorRT release is under a separate Model EULA. For RGB-only ADL video, pose from 6D trackers will be
weak; generating a mesh (section 6) and fitting it jointly with the hand (section 5) is the more realistic path.

### Cited Findings
- FoundationPose: code and data under NVIDIA Source Code License (© 2024); supports a "model-free few-shot version" using reference views after training a Neural Object Field (`bundlesdf/run_nerf.py`); needs CUDA toolkit and matching PyTorch CUDA build; newest dated repo items are BOP leaderboard 2024/03 and CVPR 2024 Highlight **[verified]** — [NVlabs/FoundationPose](https://github.com/NVlabs/FoundationPose); [paper arXiv 2312.08344](https://arxiv.org/pdf/2312.08344)
- Community weight mirrors tag FoundationPose weights CC BY-NC 4.0 / non-commercial; NVIDIA's NGC page instead references a Model EULA with commercial-application language and TensorRT-only use — conflicting **[verified, conflicting]** — [HF gpue/foundationpose-weights](https://huggingface.co/gpue/foundationpose-weights/blob/main/README.md); [NGC FoundationPose](https://catalog.ngc.nvidia.com/orgs/nvidia/isaac/models/foundationpose)
- FoundationPose model-free mode uses about 16 reference images **[verified, secondary summary of paper]** — [FoundationPose paper](https://arxiv.org/pdf/2312.08344)
- MegaPose (RGB or RGB-D, CAD-based novel-object pose, happypose / cosypose code, Apache 2.0) and GigaPose (CVPR 2024, RGB, CAD-based, MIT) **[prior knowledge, re-verify]** — [megapose6d](https://github.com/megapose6d/megapose6d); [agimus-project/happypose](https://github.com/agimus-project/happypose); [nv-nguyen/gigapose](https://github.com/nv-nguyen/gigapose)
- CAD sources: YCB object set (used by DexYCB/HO-3D), OakInk object meshes, Objaverse / Objaverse-XL (per-object licences, mostly CC variants) **[prior knowledge, re-verify]** — [YCB benchmarks](https://www.ycbbenchmarks.com/); [OakInk](https://github.com/oakink/OakInk); [Objaverse](https://objaverse.allenai.org/)

### Inferences
- Plug-in (RGB-D datasets like ETRI-Activity3D): mask (section 2) + depth + mesh (YCB/OakInk/generated) -> FoundationPose per-frame pose -> express object pose in the SMPL-X body frame via the fitted wrist transform.
- For RGB-only clips, MegaPose / GigaPose can run without depth but scale/translation along the camera ray will be ambiguous, the same failure mode as the landmark depth gap.

### Gaps
- MegaPose / GigaPose maintenance status and exact licences not re-verified.
- No search done on newer (2025–2026) model-free RGB-only 6D trackers; this may be the most out-of-date part of these notes.

## 5. Joint hand-object and human-object 3D reconstruction from RGB

### Takeaway
HOLD (MIT, MANO, single and two-hand) is the most usable open video method with MANO output; HORT
(ICCV 2025) and EasyHOI (CVPR 2025) are newer single-image hand-held object reconstructors whose code
status was not confirmed. For full-body human-object interaction, the MPI line (CHORE -> VisTracker -> HDM ->
InterTrack) outputs SMPL + object, but InterTrack's code release could not be confirmed.

### Cited Findings
- HOLD (CVPR 2024, Fan et al.): category-agnostic joint hand + unknown-object reconstruction from a monocular video; repo MIT; supports a two-hand setting with ARCTIC instructions (`docs/arctic.md`), though "Support arctic for two-hand + rigid object setting" is an open TODO; last dated news 4 Jul 2025 (ICCV competition) **[verified]** — [zc-alexfan/hold](https://github.com/zc-alexfan/hold); [HOLD paper](https://ar5iv.labs.arxiv.org/html/2311.18448)
- HORT (Chen, Potamias, Chen, Schmid; Inria/Imperial; ICCV 2025): coarse-to-fine transformer, sparse point cloud then dense refinement with pixel-aligned features; DINOv2 encoder; trained on ObMan and DexYCB; code repo and licence not found in search **[verified for method; code unknown]** — [HORT arXiv 2503.21313](https://arxiv.org/html/2503.21313); [project page](https://zerchen.github.io/projects/hort.html); [ICCV 2025 paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Chen_HORT_Monocular_Hand-held_Objects_Reconstruction_with_Transformers_ICCV_2025_paper.pdf)
- EasyHOI (CVPR 2025): single-image hand-object reconstruction combining off-the-shelf large models with a three-stage prior-guided optimiser; code link not confirmed **[verified for method]** — [EasyHOI arXiv 2411.14280](https://arxiv.org/html/2411.14280v4); [project page](https://lym29.github.io/EasyHOI-page)
- MagicHOI (arXiv 2508.05506, 2025): short monocular clips, novel-view-synthesis diffusion prior to recover occluded object regions; no code link found **[verified]** — [MagicHOI](https://arxiv.org/html/2508.05506v1)
- 2026 MANO-based video works: ForeHOI (feed-forward, code listed at github.com/Tao-11-chen/ForeHOI), AGILE (simulation-ready hand-object sequences), CHOIR (4D hand-object motion + shape + contact), C2Dex (contact-consistent reconstruction, initialised from Dyn-HaMR MANO) — code only confirmed for ForeHOI **[verified, abstract-level]** — [ForeHOI 2602.06226](https://www.arxiv.org/pdf/2602.06226); [AGILE 2602.04672](https://arxiv.org/html/2602.04672v4); [CHOIR 2605.20992](https://arxiv.org/html/2605.20992v2); [C2Dex 2608.07045](https://arxiv.org/pdf/2608.07045)
- InterTrack (Xie, Lenssen, Pons-Moll, arXiv 2408.13953): template-free human-object tracking from monocular video, starts from HDM per-frame reconstructions, uses CorrAE to predict SMPL vertices; beats VisTracker and HDM on BEHAVE and InterCap; paper says code "will be publicly released", project page shows no repo **[verified]** — [InterTrack arXiv](https://arxiv.org/html/2408.13953v1); [project page](https://virtualhumans.mpi-inf.mpg.de/InterTrack)
- VisTracker (CVPR 2023): template-based SMPL + object tracking from a single RGB camera; code and pretrained models on project page **[verified]** — [VisTracker paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Xie_Visibility_Aware_Human-Object_Interaction_Tracking_From_Single_RGB_Camera_CVPR_2023_paper.pdf); [project](https://virtualhumans.mpi-inf.mpg.de/VisTracker)
- MCC-HO (Meta / Wu et al. 2024, hand-object from single image using MCC + retrieval) and PHOSA (ECCV 2020, SMPL + object from a single image, Meta) — **[prior knowledge, re-verify; not found in search]** — [facebookresearch/phosa](https://github.com/facebookresearch/phosa)

### Inferences
- Output compatibility: HOLD, HORT, EasyHOI, MagicHOI, ForeHOI, C2Dex are MANO-based (hand), which maps to SMPL-X's MANO hands already used by the project's `hand_*` modules. VisTracker / HDM / InterTrack / PHOSA output SMPL (not SMPL-X) plus an object; conversion to SMPL-X is needed (the standard smplx transfer tool).
- HOLD is per-sequence optimisation (slow, GPU) and is best for building a small library of hand-object templates and grasp relations, not for processing a whole dataset.
- For augmentation, the useful product is a per-clip object mesh + per-frame pose in the wrist frame; HOLD gives exactly this; single-image methods (HORT, EasyHOI) give a mesh for one frame that must then be tracked (section 4).

### Gaps
- HORT, EasyHOI, MCC-HO, MagicHOI code availability and licences unconfirmed.
- No runtime numbers found for HOLD.
- ARCTIC baselines (ArcticNet, InterField) not checked in this session.
- SMPL/SMPL-X/MANO themselves are non-commercial research licences (MPI) — not re-verified here but relevant to any downstream licence question.

## 6. Image-to-3D object mesh generators (object templates)

### Takeaway
SAM 3D Objects (Meta, 19 Nov 2025) is the most relevant new option: single image + mask -> textured mesh
with layout, under the custom SAM License with gated weights. TRELLIS.2 (Microsoft, MIT, 4B params) is the
cleanest-licensed high-quality generator; Hunyuan3D 2.1's Tencent licence excludes the EU, UK and South Korea.

### Cited Findings
- SAM 3D Objects released 19 Nov 2025 with SAM 3D Body; checkpoints and code under the SAM License; HF model page gated **[verified]** — [Meta AI SAM 3D blog](https://ai.meta.com/blog/sam-3d/); [HF facebook/sam-3d-objects](https://huggingface.co/facebook/sam-3d-objects); [Meta newsroom](https://about.fb.com/news/2025/11/new-sam-models-detect-objects-create-3d-reconstructions/amp/); [Roboflow SAM 3D blog](https://blog.roboflow.com/sam-3d/)
- TRELLIS.2 (Microsoft, 4B parameters, O-Voxel sparse structure encoding geometry and appearance, handles open/non-manifold surfaces), MIT licence **[verified, model card]** — [HF microsoft/trellis.2-4b](https://huggingface.co/microsoft/trellis.2-4b)
- Hunyuan3D 2.1 (Tencent, arXiv 2506.15442): shape model Hunyuan3D-DiT + texture Hunyuan3D-Paint with PBR; licence "other" (Tencent community) with EU disallowed flag; territory reported as worldwide excluding EU, UK and South Korea **[verified for model card; territory from secondary]** — [HF tencent/Hunyuan3D-2.1](https://huggingface.co/tencent/Hunyuan3D-2.1); [Hunyuan3D 2.1 paper](https://arxiv.org/html/2506.15442v1); [secondary comparison](https://trellis2.app/blog/trellis-2-vs-hunyuan-3d)
- VRAM: TRELLIS.2 reported min 24 GB+, Hunyuan3D 2.1 full pipeline ~29 GB — secondary, unverified **[secondary]** — [trellis2.app comparison](https://trellis2.app/blog/trellis-2-vs-hunyuan-3d)
- TripoSR (Stability/Tripo, MIT, fast feed-forward) and InstantMesh (TencentARC, Apache 2.0) are older (2024) lighter options **[prior knowledge, re-verify]** — [VAST-AI-Research/TripoSR](https://github.com/VAST-AI-Research/TripoSR); [TencentARC/InstantMesh](https://github.com/TencentARC/InstantMesh)

### Inferences
- Plug-in: crop the in-hand object from a clear frame (mask from section 2), generate a mesh offline on the GPU box, then rescale it to metric using a known category size or depth. Generated meshes have arbitrary scale/canonical frame, so scale must come from depth or priors.
- For augmentation (e.g. swapping a cup for a bottle, or rendering an object back into the hand region as landmark occluders), a small curated library from YCB/OakInk plus a few generated meshes is likely sufficient; per-clip generation is unnecessary.

### Gaps
- SAM 3D Objects output format (mesh vs Gaussian splat, whether it outputs pose in camera frame) and compute needs not verified in this session.
- SAM 3D Body: believed to output Meta's MHR body model rather than SMPL-X **[prior knowledge, unverified]**; this matters if anyone proposes it as a replacement for the SMPL-X fit.

## 7. All-in-one toolkits and what practitioners favour (2025–2026)

### Takeaway
Roboflow `supervision` (MIT) is the light glue layer for detections/tracks/annotations; Detectron2 and
MMDetection/MMAction2 are effectively in maintenance mode. Practitioner momentum in 2025–2026 is toward
RF-DETR / YOLO26 for real-time detection and SAM 3 (+ SAM 3D) for promptable segmentation/3D.

### Cited Findings
- Roboflow positions RF-DETR as an Apache-licensed alternative to AGPL YOLO26 **[verified, vendor]** — [Roboflow YOLO26 licence page](https://roboflow.com/model-licenses/yolo26)
- Roboflow's open-vocabulary task listing groups SAM 3, Florence-2 and YOLO-World as open-weight self-hostable models under Custom, MIT and AGPL/GPL licences **[verified, vendor]** — [Roboflow OV detection](https://playground.roboflow.com/models/task/open-vocabulary-object-detection)
- `supervision` (MIT), Detectron2 (Apache 2.0), MMDetection / MMAction2 (Apache 2.0, OpenMMLab; low release activity since 2024) **[prior knowledge, re-verify]** — [roboflow/supervision](https://github.com/roboflow/supervision); [facebookresearch/detectron2](https://github.com/facebookresearch/detectron2); [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection); [open-mmlab/mmaction2](https://github.com/open-mmlab/mmaction2)

### Inferences
- Suggested minimal stack for this project (research use, Mac + GPU box): Hands23 (contact + object box) or Grounding DINO/OWLv2 -> SAM 2.1 or SAM 3 masks propagated through the clip -> depth (sensor for ETRI, DA3 metric otherwise) -> object centroid/extent relative to MediaPipe wrist -> optional mesh (YCB/OakInk or TRELLIS.2) + HOLD/FoundationPose for full 6D on a subset. Run everything as an offline caching step outside `kinetic_augment`, with outputs saved alongside the landmark cache, so the package's Python >= 3.9 and dependency rules are not affected.
- Since the classifier consumes raw MediaPipe landmarks, the cheapest high-value object signal is 2D (box/mask + contact state per hand), which needs no 3D at all; 3D is only needed for augmentations that move the hand and must move the object consistently.

### Gaps
- Did not run the `last30days` skill or social-media sentiment search; "practitioner favourites" is based on vendor pages and release activity, not community surveys.
- Maintenance status (last commit dates) for Detectron2, MMDetection, MMAction2, Cutie, ByteTrack not verified this session.
