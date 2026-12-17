# Skeleton HAR augmentations (ADL emphasis): near-exhaustive catalogue

Status tags used on every catalogue line:
- **[PA]** published with ablation (a number isolates its effect)
- **[PN]** published, no isolated ablation found in this session
- **[SD]** speculative / derived (no paper found; proposed for KineticAugment)

"ADL risk" on each line is the researcher's label-safety judgement for ETRI-Activity3D / Toyota Smarthome style
classes; it is an inference, not a cited result, unless a source is given. Session date 2026-12-01. ~15 tool calls;
items marked "(not re-verified this session)" rely on a known arXiv ID that was not fetched.

## Geometric (spatial) augmentations

### Takeaway
The standard geometric set is small (rotation, scale, shear, flip, Gaussian noise, translation, axis projection/mask,
joint/part drop), and isolated ablations show small, dataset-dependent effects: rotation/translation/noise help on
NTU-60, while shear, scaling, projection and joint cropping often hurt (Xin et al. 2024; STARS 2024). Toolboxes
(PYSKL) ship only rotation, scale, Gaussian noise plus flip/part-drop.

### Cited Findings
Catalogue:
- **Random 3D rotation** — rotate whole sequence about x/y/z. PYSKL `RandomRot(theta=0.3)` draws 3 angles in
  [-0.3, 0.3] rad (1 angle for 2D) — [PYSKL pose_related.py](https://raw.githubusercontent.com/kennymckormick/pyskl/main/pyskl/datasets/pipelines/pose_related.py);
  community NTU configs (ProtoGCN, ACLNet) use `RandomRot(theta=0.2)` after `PreNormalize3D` — [ProtoGCN config](https://huggingface.co/firework8/ProtoGCN/blob/main/ntu60_xview/k_2/k_2.py), [ACLNet config](https://huggingface.co/firework8/ACLNet/commit/2cf7a09ae7e76d18ba80c95e01a0d19fef1e4182).
  AimCLR "Rotate": one main axis with angle in [0, π/6], other two in [0, π/180] — [AimCLR, AAAI 2022](https://ar5iv.labs.arxiv.org/html/2112.03590).
  Xin et al. 2024: y-axis rotation 5°–20°, improved NTU-60 and Exergame, mostly negative on MSR Action3D — [Xin et al., Electronics 2024](https://www.mdpi.com/2079-9292/13/4/747).
  STARS (SSL, NTU-60 xsub KNN): rotation 84.8 vs no-aug 84.5 — [STARS 2024](https://arxiv.org/pdf/2407.10935).
  Generative-aug paper baseline: rotation 79.17 vs no-aug 75.69 (+3.48) on HumanAct12 (100% data, Table VIII) — [Dong et al. 2026](https://arxiv.org/html/2604.14933). **[PA]**
  ADL risk: low for vertical-axis (yaw) rotation; high for large pitch/roll because gravity direction separates lying/fall/sit classes.
- **Learned view adaptation (VA-LSTM / VA-CNN)** — subnetwork learns per-sequence rotation+translation to a canonical
  view (a learned, input-dependent rotation) — [VA-LSTM, ICCV 2017](https://arxiv.org/abs/1703.08274); [VA-CNN, TPAMI 2019](https://arxiv.org/abs/1804.07453) (not re-verified this session). **[PA in original papers, numbers not fetched]**
- **Random scale** — per-channel multiply by 1 ± s; PYSKL `RandomScale(scale=0.2)` — [PYSKL](https://raw.githubusercontent.com/kennymckormick/pyskl/main/pyskl/datasets/pipelines/pose_related.py).
  Xin et al. range [0.8, 2.0]; "clear negative impact" on MSR Action3D for all 3 models — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747).
  Scaling +3.48 on HumanAct12 — [Dong et al. 2026](https://arxiv.org/html/2604.14933). **[PA]**
  ADL risk: low if isotropic; anisotropic vertical scale changes sit/stand height cues (medium).
- **Shear** — 3×3 matrix, unit diagonal, six off-diagonal factors ~U[-0.5, 0.5] (β=0.5); one of only two "normal"
  augmentations in SkeletonCLR/CrosSCLR/AimCLR — [AimCLR](https://ar5iv.labs.arxiv.org/html/2112.03590).
  STARS KNN: shear 83.2 vs none 84.5 (hurts) — [STARS](https://arxiv.org/pdf/2407.10935).
  BYOL-style skeleton SSL: "No shear" row 78.0 CS / 81.1 CV (full-model number not visible in snippet) — [Moliner et al. 2022](https://arxiv.org/pdf/2202.02232).
  Xin et al.: shearing mostly negative on MSR Action3D — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747).
  Used as a spatial baseline in cross-dataset ablation (Table 18) — [Recover-and-resample, NeurIPS 2024](https://arxiv.org/html/2410.23641). **[PA]**
  ADL risk: medium; ±0.5 shear tilts the torso, can mimic leaning/falling.
- **Spatial flip (left/right mirror, torso fixed)** — swap left and right sub-skeletons, p=0.5 — [AimCLR](https://ar5iv.labs.arxiv.org/html/2112.03590).
  STARS KNN: flip 85.0 (best single aug) vs none 84.5 — [STARS](https://arxiv.org/pdf/2407.10935).
  PYSKL-derived configs place a Flip step after RandomRot — [ProtoGCN config](https://huggingface.co/firework8/ProtoGCN/blob/main/ntu60_xview/k_2/k_2.py). **[PA]**
  ADL risk: low (no handedness-defined classes in NTU/ETRI); breaks only side-specific labels (e.g. "kick with left leg" if present).
- **Translation** — shift Δ∈[−0.2, 0.2] on x and z; improved NTU-60 and Exergame — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747). **[PA]**
  ADL risk: low; matters only for un-centred inputs (KineticAugment's MediaPipe-normalised output does not centre).
- **Gaussian joint noise / joint jitter** — N(0, 0.01) on coordinates (AimCLR; Xin et al.); PYSKL
  `RandomGaussianNoise(sigma=0.01, base='frame'|'video', shared=False)` scales noise by skeleton size — [PYSKL](https://raw.githubusercontent.com/kennymckormick/pyskl/main/pyskl/datasets/pipelines/pose_related.py).
  Xin et al.: Gaussian noise "improved recognition for all three models on all datasets" — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747).
  HumanAct12: +2.78 — [Dong et al. 2026](https://arxiv.org/html/2604.14933).
  Joint jitter beat no augmentation in Skeleton-Contrastive SSL — [Thoker et al., ACM MM 2021](https://arxiv.org/pdf/2108.03656).
  Translational Gaussian noise (Guo et al. 2022) used as a spatial baseline — [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PA]** ADL risk: very low.
- **Pose augmentation (Thoker)** — spatial pose perturbation used in Skeleton-Contrastive; individually better than no aug — [Thoker et al. 2021](https://arxiv.org/pdf/2108.03656). **[PA, per-aug numbers not retrieved]**
- **Axis mask / projection** — zero one randomly chosen coordinate axis for all joints (p=0.5 in AimCLR) — [AimCLR](https://ar5iv.labs.arxiv.org/html/2112.03590);
  "Projection" was the worst augmentation on NTU-60 in Xin et al. — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747). **[PA]**
  ADL risk: medium-high for supervised training (destroys depth or height); acceptable as an SSL view.
- **Channel mask** — listed among seven augmentations (rotation, shear, joint mask, channel mask, ...) for asymmetric SSL — [Sensors 2022](https://doi.org/10.3390/s22228989). **[PN numbers]**
- **Joint "cropping" (random joint subset zeroed)** — mostly negative on MSR Action3D — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747). **[PA]**
- **Joint mask / Part drop** — PYSKL-derived configs include `Part_Drop` after rotation — [ACLNet config](https://huggingface.co/firework8/ACLNet/commit/2cf7a09ae7e76d18ba80c95e01a0d19fef1e4182); joint mask in asymmetric SSL — [Sensors 2022](https://doi.org/10.3390/s22228989). **[PN]**
- **Bone scaling (body proportion change, TransMoMo-style)** — used as a spatial baseline in cross-dataset ablation (Yang et al. 2020) — [Recover-and-resample, Table 18](https://arxiv.org/html/2410.23641). **[PA, numbers not extracted]**
  ADL risk: low. (Project memory notes MediaPipe inter-signer proportion spread is ~2–5%, so likely low value.)
- **Body-part occlusion (persistent and short-term)** — remove joint sets matching body parts; sub-graph removal (Yang et al.); Angelini et al. tested persistent vs short-term occlusion — [Mathe et al., Sensors 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11858887/).
  Occluded NTU-60/120 and Toyota Smarthome benchmarks (random and realistic occlusions) — [Peng et al. 2022](https://arxiv.org/pdf/2202.11423v2); occlusion benchmark for SSL — [Chen et al. 2023](https://arxiv.org/pdf/2309.12029). **[PA in Mathe; numbers not verified]**
- **Pose-estimator-realistic noise ("Skelbumentation")** — augmentations mimicking per-frame estimator errors: jitter, random spurious keypoints, sudden left/right body-part swaps; reported gains on UAV-Human and JHMDB — [Cormier et al., WACVW 2024](https://openaccess.thecvf.com/content/WACV2024W/RWS/papers/Cormier_Enhancing_Skeleton-Based_Action_Recognition_in_Real-World_Scenarios_Through_Realistic_Data_WACVW_2024_paper.pdf) (PDF returned 403; details from search snippet). **[PA, numbers not retrieved]**
- **Motion retargeting across bodies for view/body invariance (ViA)** — retarget motion to other skeletons to learn view-invariant representations — [ViA 2022](https://arxiv.org/pdf/2209.00065). **[PN here]**
- **Geometric baseline set in a 2024 study** (12 augs: Gaussian noise, joint cropping, translation, rotation, scaling, shearing, projection, Gaussian blur, time reversing, time interpolation, time shifting/scaling, time warping) — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747).

### Inferences
- Effects of individual geometric augs on supervised NTU are on the order of ±1 point; large gains appear only in
  low-data regimes (HumanAct12: +2.8 to +3.5) — so for ETRI (112k samples) expect small returns from classic geometry.
- For ADL, gravity-preserving transforms (yaw-only rotation, isotropic scale, mirror, noise) are safer than shear,
  pitch/roll rotation and axis masking, which corrupt the vertical axis that separates sit/lie/fall/stand.
- [SD] **Camera-height / elevation augmentation**: ETRI/ElderSim cameras are robot-height and surveillance-height
  (1.5 m and 2.2 m corners per ElderSim), so pitch rotation constrained to plausible camera elevations (rather than
  random pitch) is the ADL-safe variant.
- [SD] **Perspective re-projection**: for 2D MediaPipe output, render the SMPL-X body through random intrinsics
  (focal length, principal point) and camera distance; includes foreshortening that affine 2D rotation cannot.
- [SD] **Frame-boundary truncation**: drop joints falling outside a virtual image box (person walking out of frame),
  more realistic than random joint drop.
- [SD] **Depth-sensor noise** (Kinect v2 style, depth-dependent σ, self-occlusion flicker) for 3D ETRI skeletons.
- [SD] **Low-confidence keypoint zeroing**: emulate MediaPipe/PYSKL `PreNormalize2D(threshold=0.01)` dropping points.
- [SD] **Gaussian spatial blur across adjacent joints** (graph-Laplacian smoothing) as a spatial analogue of temporal blur.

### Gaps
- No single paper isolates rotation vs shear vs scale vs jitter in supervised NTU→ETRI; Xin et al.'s numeric tables
  are images and were not read. Cormier WACVW 2024 per-op numbers could not be fetched (403).

## Temporal augmentations

### Takeaway
Temporal crop/resample (CropPad, CropResize, uniform sampling) is the most robust temporal family and helps
cross-dataset transfer by 1–3 points; reversal, interpolation and warping hurt on NTU-60 (Xin et al.), and reversal is
a direct label flip for paired ADL classes.

### Cited Findings
- **CropPad (temporal crop with symmetric padding)** — pad T/γ frames (γ=6), random crop back to T — [AimCLR](https://ar5iv.labs.arxiv.org/html/2112.03590).
  Cross-dataset avg 55.4 vs ERM 54.4 — [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PA]** ADL risk: low (keep crop ≥ ~70% to retain action phase).
- **CropResize** — random crop then resize to fixed length; 56.0 avg vs ERM 54.4 (N→E 57.5 vs 54.9) — [Recover-and-resample](https://arxiv.org/html/2410.23641); from [Thoker et al. 2021](https://arxiv.org/pdf/2108.03656). **[PA]**
- **Uniform sampling (segment-random frame)** — split into n equal segments, take one random frame per segment (PYSKL/MMAction2 `UniformSampleFrames`) — [CSDN excerpt](https://blog.csdn.net/chengxuyuanxiaok/article/details/135598715); [PYSKL paper](https://arxiv.org/pdf/2205.09443).
  Cross-dataset avg 55.7 vs ERM 54.4; NTU-60 in-domain 89.4 vs 88.7 — [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PA]**
- **Resampling length ratio** — crop ratio r∈[0.7,1.0] best (60.1) vs [0.5,1.0] (59.4) vs [0.3,1.0] (58.2) — [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PA]**
- **Multi-clip test-time aggregation** — test pipelines use `num_clips=10` — [ProtoGCN km config](https://huggingface.co/firework8/ProtoGCN/blame/main/ntu120_xset/km/km.py); multiple-crop testing avg 56.1 (N→P 76.5!) but EA→N 40.8 < ERM 42.4 — [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PA]**
- **Temporal flip / reversal** — reverse frame order, p=0.5 in AimCLR's extreme set — [AimCLR](https://ar5iv.labs.arxiv.org/html/2112.03590);
  "Time reversing" produced "significant drops" on NTU-60 but helped MSR Action3D and Exergame — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747). **[PA]**
  ADL risk: HIGH. NTU-60 contains reverse pairs (sit down/stand up, put on/take off jacket, shoe, glasses, hat; pick up/drop) — [NTU RGB+D, CVPR 2016](https://arxiv.org/abs/1604.02808) (class list not re-verified this session). Only safe for cyclic/symmetric classes (e.g. walking, brushing teeth, waving) or with a label-swap map.
- **Time interpolation (upsample by γ)** — significant drop on NTU-60; negative with LSTM on Exergame — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747). **[PA]**
- **Time shifting / speed scaling t∈[2,12]** — effective on NTU-60 and Exergame — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747). **[PA]**
- **Time warping (per-segment random time scale)** — dropped NTU-60; helped MSR Action3D, Exergame — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747). **[PA]**
- **Temporal Gaussian blur** — σ∈[0.1,2], 15-frame kernel, p=0.5 (AimCLR) — [AimCLR](https://ar5iv.labs.arxiv.org/html/2112.03590); σ=1.0, effective on NTU-60 and Exergame — [Xin et al. 2024](https://www.mdpi.com/2079-9292/13/4/747). **[PA]**
- **Learned smooth linear temporal transforms + boundary-pose extrapolation ("recover and resample")** — learn k-means
  clusters (Ntr=20) of temporal warps and Nbkg=10 boundary-pose clusters, extrapolate the clip with a pose-conditioned
  prior (Beta α=0.1 for extension length), then CropResize; aug ratio 0.75 per batch. Avg 60.1 vs ERM 54.4 (+5.7),
  N→E 58.4 vs 54.9, EA→P 57.8 vs 49.7; NTU-60 in-domain 89.5 vs 88.7 — [Recover-and-resample, NeurIPS 2024](https://arxiv.org/html/2410.23641). **[PA]**
  Removing boundary poses ("none") was the weakest Nbkg setting (58.8) — same source.
- **TSN-style segment aggregation** — 54.0 avg, below ERM — [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PA, negative]**
- **Rate-invariant priors** (Veeraraghavan 2009) cited as the root of speed augmentation — [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PN]**
- **Elderly move slower** than adults in ETRI-Activity3D, motivating elderly-specific data — [ETRI-Activity3D 2020](https://arxiv.org/pdf/2003.01920); ElderSim exposes "three motion-duration types" as a generation knob — [ElderSim](https://arxiv.org/html/2010.14742.pdf). **[PN]**

### Inferences
- The recover-and-resample result implies that NTU→ETRI failure is substantially temporal (incomplete actions and
  different pacing), so speed/extent augmentation is likely more valuable for ETRI than geometric augmentation.
- [SD] **Age-slowdown speed**: speed factor drawn asymmetrically toward slower (e.g. 0.7–1.0×) for adult→elderly transfer.
- [SD] **Non-uniform phase-specific slowing**: slow only the transition phases (sit-to-stand), not holds.
- [SD] **Pause / hesitation insertion**: insert holds of 0.2–1 s at phase boundaries (elderly hesitation).
- [SD] **Frame drop / stutter** (variable frame rate, estimator dropouts), **frame duplication**, **temporal shift
  with idle padding** (action starts late in window), **loop/repeat** for cyclic classes only.
- [SD] **Reversal with label-swap map** (sit down↔stand up) as a class-pair-aware augmentation.

### Gaps
- No isolated reversal ablation on ETRI found; ETRI's 55-class list was not re-checked for reverse pairs.

## Mixing augmentations (CutMix/Mixup/part mixing/actor swap/long-tail)

### Takeaway
Skeleton mixing exists in four forms: sequence Mixup (weak, ~+1 avg cross-dataset), body-part CutMix in space and
time (SkeleMix, ST-Mix), upper/lower-body swap with multi-label targets (Ta-CNN SkeletonMix), and cross-domain bone
exchange (Skeleton-CutMix, >3% on NTU↔ETRI cross-age/cross-dataset). Long-tail variants weight parts by Shapley value.

### Cited Findings
- **Mixup (sequence-level)** — cross-dataset avg 55.4 vs ERM 54.4; N→E 55.0 vs 54.9 (~0) — [Recover-and-resample](https://arxiv.org/html/2410.23641).
  SFN (Meng et al. 2019) combined Mixup with VAE augmentation — same source (citation). **[PA]** ADL risk: soft labels; low.
- **SkeleMix / SkeleMixCLR** — five parts (two arms/hands, two legs, trunk); crop chosen parts over a time window and
  paste into another sequence; may be applied repeatedly for hard contrastive samples — [SkeleMix 2022](https://arxiv.org/pdf/2207.03065); [code](https://github.com/czhaneva/skelemixclr). **[PA in paper, numbers not fetched]**
- **ST-Mix (Shap-Mix)** — per-sample random choice of Mixup or CutMix over the same five parts plus temporal mixing;
  Shapley-value-guided part selection for long-tailed recognition — [Shap-Mix 2024](https://arxiv.org/pdf/2407.12312). **[PA in paper, numbers not fetched]**
- **SkeletonMix (Ta-CNN)** — upper body of one actor + lower body of another, trained as multi-label sample — [Ta-CNN, AAAI 2022](https://arxiv.org/pdf/2112.04178). **[PN here]**
  ADL risk: high for posture-defined classes (sitting vs standing lower body); useful only with multi-label/soft targets.
- **Skeleton-CutMix (cross-domain bone exchange)** — swap bones between source and target skeletons with class-specific
  bone sampling (important bones exchanged more); NTU-60 and ETRI-Activity3D, cross-dataset and cross-age;
  average gain "over 3%" — [Liu et al., IEEE TIP 2023](https://pure.psu.edu/en/publications/skeleton-cutmix-mixing-up-skeleton-with-probabilistic-bone-exchan/). **[PA]**
- **Positive-Negative Mixer + Attack-Augmentation** — feature-level mixing of hard positives/negatives — [Att-Aug 2023](https://arxiv.org/html/2304.04023). **[PA in paper]**

### Inferences
- [SD] **Actor swap in two-person clips** (swap person order / channels), **drop second actor**, **inter-person distance
  scaling**, **compose two single-person clips into an interaction** (only for non-contact interactions).
- [SD] **Elder↔adult style transfer via part exchange** — Skeleton-CutMix's cross-age gain suggests age style lives
  partly in specific bones; KineticAugment can do this in SMPL-X pose space rather than coordinate space.
- [SD] **Class-balanced oversampling with stronger aug on tail classes** (ETRI classes are balanced by design; Toyota
  Smarthome is long-tailed).

### Gaps
- SkeleMix and Shap-Mix ablation numbers not retrieved. No CutMix baseline appears in the NTU→ETRI benchmark.

## Contrastive / self-supervised view-generating augmentation sets

### Takeaway
SkeletonCLR and CrosSCLR use only shear + temporal crop; AimCLR adds spatial flip, rotate, axis mask, temporal flip,
Gaussian noise and Gaussian blur, and showed extreme augs alone hurt (−3.7 xsub) but help when combined with
distribution-divergence regularisation (+2.4 xsub). Masked-modelling methods replace augmentation with masking,
where tube masking beats random joint masking by 3.6 points.

### Cited Findings
- **SkeletonCLR / CrosSCLR "normal" set** — shear (β=0.5) + crop (γ=6) only — [AimCLR](https://ar5iv.labs.arxiv.org/html/2112.03590); CrosSCLR original: [Li et al., CVPR 2021](https://arxiv.org/abs/2104.14466) (not re-verified this session).
- **AimCLR extreme set** — shear, spatial flip (p=.5), rotate ([0,π/6] main axis), axis mask (p=.5), crop, temporal flip
  (p=.5), Gaussian noise N(0,0.01), Gaussian blur (σ∈[0.1,2], 15-frame kernel, p=.5). NTU-60 linear eval:
  normal 75.0/79.8; extreme only 71.3/77.8; normal+extreme (D3M) 77.4/82.5; +EADM 78.2/82.8; +NNM 78.9/83.8 (xsub/xview) — [AimCLR, AAAI 2022](https://ar5iv.labs.arxiv.org/html/2112.03590). No per-augmentation removal study — same source. **[PA]**
- **Energy-based attention-guided drop (EADM)** — drop salient features of the augmented view; +0.8 xsub — [AimCLR](https://ar5iv.labs.arxiv.org/html/2112.03590). **[PA]**
- **AimCLR-v2** explores robustness to different extreme augmentations — [AimCLR-v2 repo](https://github.com/Levigty/AimCLR-v2). **[PN here]**
- **HiCLR growing augmentations** — hierarchically increasing augmentation strength with consistency across levels — [HiCLR, AAAI 2023](https://arxiv.org/pdf/2211.13466); cross-dataset avg 56.3 vs ERM 54.4 — [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PA]**
- **ST-Cubism** (spatio-temporal shuffling pretext) cross-dataset avg 57.1, N→E 59.1 (best on N→E of all methods incl. recover-and-resample 58.4) — [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PA]**
- **Skeleton-MAE masking** avg 56.4 — [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PA]**
- **Random vs tube masking** — tube masking +3.6 (xsub) / +2.1 (xview) over random on NTU-60 — [Skeleton2vec 2024](https://arxiv.org/pdf/2401.00921);
  plain random masking best among spacetime-agnostic options, 90% ratio best — [MacDiff 2024](https://arxiv.org/html/2409.10473.pdf). **[PA]**
- **Motion-aware masking (MAMP)** — mask by inter-frame joint displacement; beats random masking — as summarised in [MacDiff/related search results](https://arxiv.org/html/2409.10473.pdf); MAMP original [ICCV 2023](https://arxiv.org/abs/2308.07092) (not re-verified). **[PA]**
- **Contiguous joint masking** — independent joint masking lets models cheat by spatial interpolation; contiguous selection proposed — [Decoder-free masked modelling 2026](https://arxiv.org/html/2603.10648v2). **[PA claimed]**
- **Adaptive masked reconstruction** (CVPR 2026) — [Sun et al.](https://arxiv.org/html/2606.11450). **[PN here]**
- **ActCLR actionlets** — contrastive-loss gradients locate action regions; motion-adaptive augmentation applied to
  non-actionlet regions — [summary](https://arxiv.org/html/2606.11450); original [CVPR 2023](https://arxiv.org/abs/2303.10904) (not re-verified). **[PA in paper]**
- **Joint jitter, pose augmentation, temporal crop-resize** each beat no augmentation — [Skeleton-Contrastive 2021](https://arxiv.org/pdf/2108.03656). **[PA]**
- **Asymmetric augmentation** — seven augs incl. rotation, shear, joint mask, channel mask; ablated on NTU-60 — [Sensors 2022](https://doi.org/10.3390/s22228989). **[PA, numbers not retrieved]**
- **STARS KNN per-aug** — none 84.5, rotation 84.8, shear 83.2, flip 85.0 (NTU-60 xsub) — [STARS 2024](https://arxiv.org/pdf/2407.10935). **[PA]**
- **Skeleton cloud colorization** (self-supervised; skeleton as point cloud with colour by time/joint) — [2023](https://arxiv.org/pdf/2304.08799). **[PN]**

### Inferences
- "Stronger views" help SSL only when the objective tolerates identity drift; for a supervised ADL classifier the
  analogous lesson is to use strong augs with soft/consistency losses, not plain cross-entropy.
- Tube (persistent-in-time) masking matches real occlusion (furniture hides legs for seconds) better than random joint masking.

### Gaps
- PSTL, CMD, SkeAttnCLR, CrosSCLR per-augmentation ablations not retrieved (no fetch made); their op lists are believed
  to reuse shear+crop plus masking, unverified.

## Learned / adversarial / generative augmentation

### Takeaway
Adversarial skeleton perturbation (ADA) gives ~+0.3 avg cross-dataset; learned temporal transforms give +5.7; diffusion
generation gives +4.4 to +7 on small datasets. No AutoAugment-style policy search for skeletons was found.

### Cited Findings
- **ADA (adversarial skeleton perturbation, Wang et al. 2021)** — avg 54.7 vs ERM 54.4 — [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PA, near-null]**
- **Attack-Augmentation (Att-Aug)** — attack-style perturbation inside contrastive learning — [2023](https://arxiv.org/html/2304.04023). **[PA in paper]**
- **Imperceptible quality-preserving adversarial attack** (usable for adversarial training) — [2026](https://arxiv.org/pdf/2606.13022). **[PN as augmentation]**
- **X-invariant contrastive augmentation** (semi-supervised) — [ResearchGate](https://www.researchgate.net/publication/360881666_X-Invariant_Contrastive_Augmentation_and_Representation_Learning_for_Semi-Supervised_Skeleton-Based_Action_Recognition). **[PN here]**
- **Label-conditioned diffusion (MDM-based) + Generative Refinement Module** — 5× synthetic per real subset; STGCN++
  HumanAct12 78.77→83.19 (+4.42); vs Gaussian noise +2.78, scaling/rotation +3.48 — [Dong et al., arXiv Apr 2026](https://arxiv.org/html/2604.14933). **[PA]**
- **Older generative methods cited**: LSTM-autoencoder ST augmentation (Tu 2018), Sample Fusion Network (Meng 2019), IMaGAN (Shen 2021), ACTOR CVAE (Petrovich 2021), synthetic fall data (Park 2024) — [Dong et al. 2026](https://arxiv.org/html/2604.14933); [Recover-and-resample](https://arxiv.org/html/2410.23641). **[PN here]**
- **Synthetic simulator data (ElderSim / KIST SynADL)** — see ADL section. **[PA]**
- **No AutoAugment-style skeleton policy search found**; nearest is image-domain RL policy search — [place recognition 2022](https://arxiv.org/pdf/2205.03871).

### Inferences
- [SD] **RandAugment-style skeleton policy** (N ops, magnitude M over the catalogue) is an open, cheap experiment.
- [SD] **Feature-space augmentation** (noise/mixing of GCN embeddings) and **class-conditional generation for rare
  ETRI/Smarthome classes** are untested on ADL.

### Gaps
- No skeleton AutoAugment/learned-policy paper found in this session's searches.

## Elderly / ADL-specific augmentation

### Takeaway
The only published elderly-specific augmentation evidence is synthetic elderly MoCap (ElderSim: +2.8 to +3.7 on NTU→ETRI,
+0.1 to +1.1 cross-age) and cross-age bone exchange (Skeleton-CutMix, >3%). Tremor, stoop, reduced ROM, assistive
devices and wheelchair variants have no published skeleton augmentation found.

### Cited Findings
- ETRI-Activity3D: Kinect v2, 25 joints, 55 classes (52 elderly ADL + 3 HRI gestures), 112,620 samples; elderly act slower — [ETRI-Activity3D](https://arxiv.org/pdf/2003.01920). Shift-GCN 88.6% — [ESE-FN 2021](https://arxiv.org/pdf/2112.10992).
- **ElderSim synthetic elderly data** — 15 characters (13 elderly, mean age 69.92), elderly MoCap retargeted, 28
  viewpoints (20 robot + 8 surveillance at 1.5/2.2 m), 5 lighting, 4 houses, 3 motion-duration types; KIST SynADL 462k videos, 55 classes — [ElderSim](https://arxiv.org/html/2010.14742.pdf).
  Gains: cross-age E→Y ST-GCN 77.52→78.12, Y→E 79.32→80.38; NTU→ETRI ST-GCN 46.92→49.76, VA-CNN 43.00→46.32; NTU→ETRI-elderly VA-CNN 41.30→45.00 (+3.70) — same source. **[PA]**
  Secondary summaries report conflicting Glimpse (RGB) gains (13% vs 2.41%) — [ResearchGate summary](https://www.researchgate.net/publication/348498843_ElderSim_A_Synthetic_Data_Generation_Platform_for_Human_Action_Recognition_in_Eldercare_Applications); not used.
  ElderSim lists automated body-shape transformation and motion-style transfer as future work — per [search summary](https://lacuna.tiptreesystems.com/work/eldersim-a-synthetic-data-generation-platform-for-human-action-recognition-in/wrk_265f15daf30328e55ac8d4c542f2155a).
- **Cross-age bone exchange** — Skeleton-CutMix on ETRI cross-age — [TIP 2023](https://pure.psu.edu/en/publications/skeleton-cutmix-mixing-up-skeleton-with-probabilistic-bone-exchan/). **[PA]**
- **Occlusion/partial visibility** — body-part removal augmentation — [Mathe 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11858887/); occluded Toyota Smarthome benchmark — [Peng 2022](https://arxiv.org/pdf/2202.11423v2).
- Toyota Smarthome: 31 daily-living classes, 16,115 videos — [UNIK 2021](https://arxiv.org/pdf/2107.08580).

### Inferences (all [SD] unless noted)
- **Tremor injection**: low-amplitude oscillation on wrist/hand (and head) joints; parameters should come from clinical
  literature (frequency band not sourced here). Risk: low for ADL labels.
- **Stooped posture / kyphosis**: add forward spine/neck flexion in SMPL-X pose; risk medium (may mimic "bend over").
- **Reduced range of motion**: clamp shoulder/hip/knee angle amplitude to 60–90% around the rest pose; risk medium for
  reach/overhead classes.
- **Slower, shorter-step gait**: time stretch plus stride shortening via hip flexion scaling.
- **Assistive device**: cane hand fixed near hip height moving with gait; walker = both hands fixed forward;
  wheelchair = locked hip/knee ~90°, pelvis translation without gait. Label risk high for locomotion classes.
- **Sitting↔standing variants** of upper-body actions (eat, drink, phone, read): replace lower body with seated
  pose; risk low for upper-body classes, high for posture classes.
- **Fall synthesis / pre-fall instability**: generative or physics-based; must not leak into non-fall classes.
- **Multi-person ADL**: actor channel swap, second-person dropout, distractor person insertion.
- **Kinect-specific**: joint flicker, left-right label swap of legs (ETRI 3D), tracking ID switches.

### Gaps
- No paper found on tremor, kyphosis, ROM-reduction or assistive-device skeleton augmentation.

## Cross-dataset / domain adaptation augmentation (NTU→ETRI, synthetic→real)

### Takeaway
On the 18-class NTU/ETRI/PKU benchmark, ERM averages 54.4; standard augs add 1–1.6 (CropResize 56.0, uniform
sampling 55.7); SSL pretraining adds up to 2.7 (ST-Cubism 57.1); learned recover-and-resample adds 5.7 (60.1).
Synthetic elderly data adds ~3 points NTU→ETRI.

### Cited Findings
- Recover-and-resample table (balanced acc., N→E / N→P / EA→N / EA→P / avg): ERM 54.9/70.5/42.4/49.7/54.4; CCSA
  56.0/72.2/43.6/51.7/55.9; ADA 55.2/69.2/43.8/50.7/54.7; ST-Cubism 59.1/71.7/45.4/52.4/57.1; Skeleton-MAE 56.1/72.7/44.5/52.4/56.4;
  HiCLR 54.0/70.6/46.7/53.8/56.3; Uniform 56.7/69.4/45.3/51.3/55.7; Mixup 55.0/69.9/44.5/52.2/55.4; CropPad 56.8/70.1/44.0/50.9/55.4;
  CropResize 57.5/70.3/45.5/50.6/56.0; TSN 54.3/68.6/43.0/50.0/54.0; multi-crop test 54.4/76.5/40.8/52.6/56.1;
  OTAM+kNN 54.2/72.7/42.9/50.8/55.2; Ours 58.4/75.8/48.4/57.8/60.1 (σ 0.6 over 10 seeds vs ERM 0.8); random 3D rotation applied to all — [NeurIPS 2024](https://arxiv.org/html/2410.23641). **[PA]**
- ElderSim synthetic→real NTU→ETRI +2.8 to +3.7 — [ElderSim](https://arxiv.org/html/2010.14742.pdf). **[PA]**
- Skeleton-CutMix supervised DA NTU↔ETRI >3% — [TIP 2023](https://pure.psu.edu/en/publications/skeleton-cutmix-mixing-up-skeleton-with-probabilistic-bone-exchan/). **[PA]**
- UNIK pretraining on Posetics transfers to Smarthome/NTU — [UNIK](https://arxiv.org/pdf/2107.08580); heterogeneous-skeleton universal recognition — [2026](https://arxiv.org/pdf/2604.17013). **[PN as augmentation]**

### Inferences
- For KineticAugment's ETRI target, highest expected value: temporal extent/speed augmentation and elderly style
  transfer in SMPL-X space, then viewpoint (camera height) re-projection; classic shear/axis-mask lowest.
- [SD] **Skeleton-format conversion augmentation** (Kinect-25 ↔ MediaPipe-33 joint-set dropout/remap) for cross-format transfer.

### Gaps
- No Toyota Smarthome cross-dataset augmentation benchmark found; no NTU→ETRI CutMix or rotation-only ablation.
