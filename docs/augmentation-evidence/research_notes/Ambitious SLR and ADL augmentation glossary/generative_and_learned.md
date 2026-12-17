# Generative, learned and training-procedure-level augmentation for pose-sequence classification (SLR + ADL)

Scope note: research date 2026-12-01. Recognition-gain numbers below come only from pages fetched or
search-summarised in this session (marked "fetched" or "search summary"). Method papers listed without a gain
number are cited from their well-known arXiv IDs as pointers to code and mechanism; their IDs were not
re-fetched this session (see Gaps in each section). "Cost" is a rough engineering judgement, not a sourced
figure, and is labelled as an inference.

## 1. Motion generative models as augmenters (diffusion, VAE, GAN, flow matching, conditional rare-class generation, inbetweening, style transfer, editing, partial-body editing)

### Takeaway
Class-conditioned or text-conditioned motion generators measurably help skeleton action recognition, with
the biggest gains in low-data and few-shot regimes (+23 pts few-shot on NTU-120 subsets; +1 to +8 pts on
HumanAct12 / NTU-VIBE), and the gains shrink or turn slightly negative as real data grows. The only fetched
sign-specific evidence (HandCraft, 2025) shows +0.7 to +9 pts from a lightweight label-conditioned
MediaPipe-pose generator used for pretraining. Every working pipeline adds some form of quality gate
(refinement / rejection / motion filter), which maps directly onto KineticAugment's generate-check-fix loop.

### Cited Findings

**Evidence of recognition gains (fetched or search-summarised)**
- **Generative Data Augmentation for Skeleton Action Recognition** (Dong, Li, Adeyemi-Ejeye, Gilbert; arXiv
  2026). Mechanism: label-conditioned Transformer diffusion (MDM-style x0 prediction, no classifier-free
  guidance) + sampling-time dropout for diversity + a Generative Refinement Module (GRM) that renoises and
  discards samples whose distance to a reference exceeds threshold tau. Uses 5x synthetic per real.
  HumanAct12, STGCN++ 100% real: 78.47 -> 83.19; at 75% real: 73.89 -> 81.11 (beats 100% real alone).
  NTU-VIBE 10% real, BlockGCN: 75.05 -> 84.43. One negative: BlockGCN at 15% NTU-VIBE 86.70 -> 86.05
  (authors suggest overfitting to synthetic). Dropout 0.2 best; 0.5 raised diversity but lost fine detail;
  dropout alone lowered accuracy (81.98 -> 80.77) until GRM was added (83.19). Beat Gaussian-noise /
  scaling / rotation baselines. Code released. Paper has an internal inconsistency (81.54 vs 83.19 for the
  same setting) — [arXiv 2604.14933 (fetched)](https://arxiv.org/html/2604.14933v1);
  [code](https://github.com/dx199771/Generative-Data-Augmentation-for-Skeleton-Action-Recognition)
- **KineMIC: Kinetic Mining in Context** (Cazzola, Alboody; arXiv Dec 2025). Mechanism: adapt a HumanML3D
  pretrained MDM to NTU action labels via a frozen teacher + LoRA student, CLIP retrieval of top-250
  HumanML3D captions as "soft positives", and a contrastive kinematic-mining window. Few-shot: 10 real
  samples/class, 3 NTU-120 actions, 30 real + 1152 synthetic. ST-GCN top-1: real only 63.1%; pretrained MDM
  from plain text prompts 83.9%; MDM from scratch 73.9%; MDM+LoRA 75.5%; KineMIC 86.2% (+23.1 pts).
  Comparators: Fukushi et al. 86.4%, Kinetic-GAN 81.7%, ACTOR 73.6%. Adding teacher-distillation loss
  dropped to 83.78%. ~2-3 h on a T4, ~0.9M trainable params. Notes text similarity is not kinematic
  similarity ("punch" vs "kick"). No code link found on the page —
  [arXiv 2512.11654 (fetched)](https://arxiv.org/html/2512.11654)
- **Off-the-shelf text-to-motion alone is already a strong augmenter in few-shot**: plain pretrained MDM with
  text prompts gave 83.9% vs 63.1% real-only in the KineMIC setting (+20.8 pts) —
  [arXiv 2512.11654 (fetched)](https://arxiv.org/html/2512.11654)
- **Few-Shot Generative Model for Skeleton-Based Human Action Synthesis Using Cross-Domain Adversarial
  Learning** (Fukushi et al., WACV 2024): augmented data improved recognition accuracy by 28% with an ST-GCN
  classifier (search summary) —
  [WACV 2024 PDF](https://openaccess.thecvf.com/content/WACV2024/papers/Fukushi_Few-Shot_Generative_Model_for_Skeleton-Based_Human_Action_Synthesis_Using_Cross-Domain_WACV_2024_paper.pdf)
- **Spatial-temporal Transformer-guided Diffusion data augmentation for skeleton action recognition**
  (arXiv 2023): reports performance peaks at ~40% synthetic data added (search summary) —
  [arXiv 2302.13434](https://arxiv.org/html/2302.13434)
- **HandCraft: Dynamic Sign Generation for Synthetic Data Augmentation** (Rios et al., arXiv Aug 2025, SLR).
  Mechanism: CMLPe, a siMLPe-based MLP generator conditioned on sign label via adaptive LayerNorm, DCT
  preprocessing, forward + reversed generators stitched; MediaPipe poses reduced to 60 landmarks; synthetic
  data used for pretraining (~10% of iterations) then real fine-tune. LSFB Transformer-SL 53.8 -> 55.0;
  Mamba-SL 53.2 -> 54.5; INCLUDE Mamba-SL 81.9 -> 85.0, Transformer-SL 86.4 -> 87.1; DiSPLaY Mamba-SL
  88.3 -> 97.3, Transformer-SL 92.8 -> 95.5. Synthetic + classic augmentation was complementary for
  Transformer-SL but slightly hurt Mamba-SL (54.5 -> 54.1). Table/text inconsistency (54.1 vs 55.0). Code
  released — [arXiv 2508.14345 (fetched)](https://arxiv.org/html/2508.14345);
  [code](https://github.com/okason97/HandCraft)
- **Sign Language Production as data augmentation for Sign Language Translation** (arXiv 2025): generates
  synthetic skeleton sequences, then renders photorealistic signers with SignGAN and SignSplat for appearance
  diversity (search summary; translation not isolated recognition) —
  [arXiv 2506.09643](https://arxiv.org/html/2506.09643)
- **IMUGPT** (Leng, Kwon, Ploetz; ISWC 2023): LLM-written activity descriptions -> T2M-GPT motion ->
  virtual IMU for HAR — [arXiv 2305.03187](https://arxiv.org/abs/2305.03187);
  [code](https://github.com/ZikangLeng/IMUGPT). **IMUGPT 2.0** (2024) adds a motion filter that removes
  irrelevant generated sequences and diversity metrics that cut generation effort by >=50% —
  [arXiv 2402.01049](https://arxiv.org/pdf/2402.01049)
- **Scaling HAR: comparative evaluation of synthetic generation vs augmentation** (Leng, Iyer, Ploetz, 2025;
  ADL-relevant). Text-to-motion (IMUGPT: GPT-4o -> T2M-GPT -> IMUSim) vs video-lifted motion (IMUTube:
  Kinetics-400 -> ViTPose -> MixSTE -> IMUSim) vs classical aug. PAMAP2 full data, DeepConvLSTM+SA macro-F1
  71.42 -> 90.29 with both (+26.4%); classical aug 62.34 (-12.7%). 10% data PAMAP2: 28.72 -> 91.08. But
  text-only IMUGPT hurt UTD-MHAD BiLSTM 78.57 -> 60.09 (-23.5%), and IMUTube hurt HAD-AW 89.49 -> 81.19.
  Video-lifted motion = more accurate; text-generated = more semantic diversity; combination best. Cost:
  ~10 s per 10 s data (IMUGPT) vs ~5 min (IMUTube) on an A6000 —
  [arXiv 2506.07612 (fetched)](https://arxiv.org/html/2506.07612v1)
- **Marrying Text-to-Motion Generation with Skeleton-Based Action Recognition** (arXiv 2026): couples
  recogniser and diffusion generator so the recogniser steers generation; reports Top-1 gains from extra
  modalities (search summary, not augmentation-isolated) — [arXiv 2604.17090](https://arxiv.org/html/2604.17090v1)
- **Imaginative GAN** (2021): unsupervised GAN skeleton augmenter for hand gesture + action recognition,
  designed to need little hyperparameter tuning — [arXiv 2105.13061](https://arxiv.org/pdf/2105.13061)
- **Kinetic-GAN** (Degardin et al., WACV 2022): GAN + graph conv generating up to 120 NTU actions; reported
  generation metrics (FID/MMD), no recognition-augmentation result found; as an augmenter in KineMIC's
  comparison it reached 81.7% vs 63.1% real only —
  [arXiv 2110.11191](https://arxiv.org/abs/2110.11191); [arXiv 2512.11654](https://arxiv.org/html/2512.11654)
- **Generator quality metrics from the 2026 skeleton GDA paper (HumanAct12)**: FID ours 1.33, T2M-GPT 2.04,
  MDM-orig 11.31; KID best for T2M-GPT — useful as reference that MDM-orig label-conditioned output is
  noticeably worse than tuned models — [arXiv 2604.14933](https://arxiv.org/html/2604.14933v1)

**Generator catalogue (mechanism + code pointers; IDs from prior knowledge, not re-fetched this session)**
- Diffusion, text/action-conditioned: **MDM** (Tevet et al., ICLR 2023; x0-prediction transformer, supports
  inpainting/inbetweening/partial-body editing at inference) — [arXiv 2209.14916](https://arxiv.org/abs/2209.14916);
  **MotionDiffuse** (2022; body-part-independent control) — [arXiv 2208.15001](https://arxiv.org/abs/2208.15001);
  **MLD** latent diffusion (CVPR 2023) — [arXiv 2212.04048](https://arxiv.org/abs/2212.04048);
  **MotionLCM** latent consistency, few-step real-time (2024) — [arXiv 2404.19759](https://arxiv.org/abs/2404.19759)
- Discrete-token / autoregressive: **T2M-GPT** (CVPR 2023; VQ-VAE + GPT) — [arXiv 2301.06052](https://arxiv.org/abs/2301.06052);
  **MoMask** (CVPR 2024; residual VQ + masked transformer) — [arXiv 2312.00063](https://arxiv.org/abs/2312.00063);
  **MotionGPT** (NeurIPS 2023; motion as language) — [arXiv 2306.14795](https://arxiv.org/abs/2306.14795)
- Large motion models: **LMM: Large Motion Model** (ECCV 2024; multi-task, multi-dataset) —
  [arXiv 2404.01284](https://arxiv.org/abs/2404.01284); whole-body (hands+face) training corpus **Motion-X**
  (NeurIPS 2023) — [arXiv 2307.00818](https://arxiv.org/abs/2307.00818)
- VAEs, action-conditioned: **ACTOR** (ICCV 2021; transformer VAE, class-conditioned, SMPL) —
  [arXiv 2104.05670](https://arxiv.org/abs/2104.05670); **Action2Motion** (ACM MM 2020) —
  [arXiv 2007.15240](https://arxiv.org/abs/2007.15240); **TEMOS** (ECCV 2022; text-conditioned VAE) —
  [arXiv 2204.14109](https://arxiv.org/abs/2204.14109)
- Flow matching: **Motion Flow Matching for Human Motion Synthesis and Editing** (2023) —
  [arXiv 2312.08895](https://arxiv.org/abs/2312.08895)
- Inbetweening: **Robust Motion In-betweening** (Harvey et al., SIGGRAPH 2020) —
  [arXiv 2102.04942](https://arxiv.org/abs/2102.04942); **CondMDI** flexible diffusion inbetweening
  (SIGGRAPH 2024) — [arXiv 2405.11126](https://arxiv.org/abs/2405.11126)
- Editing: **FineMoGen** (NeurIPS 2023; fine-grained spatio-temporal part editing) —
  [arXiv 2312.15004](https://arxiv.org/abs/2312.15004); **MotionFix** (SIGGRAPH Asia 2024; text-driven
  edit of a source motion) — [arXiv 2408.00712](https://arxiv.org/abs/2408.00712); **CoMo** (ECCV 2024;
  pose-code controllable editing) — [arXiv 2403.19435](https://arxiv.org/abs/2403.19435)
- Partial-body composition / editing: **PriorMDM** (2023; DiffusionBlending for per-part control, motion
  composition) — [arXiv 2303.01418](https://arxiv.org/abs/2303.01418); **SINC** (ICCV 2023; spatial
  composition of simultaneous actions by body part) — [arXiv 2304.10417](https://arxiv.org/abs/2304.10417)
- Style transfer: **Unpaired Motion Style Transfer from Video to Animation** (Aberman et al., SIGGRAPH 2020) —
  [arXiv 2005.05751](https://arxiv.org/abs/2005.05751); **SMooDi** stylized motion diffusion (ECCV 2024) —
  [arXiv 2407.12783](https://arxiv.org/abs/2407.12783)
- Sign-specific production (generator candidates, not yet shown as recognition augmenters): **Neural Sign
  Actors** (CVPR 2024; text-to-3D SMPL-X sign diffusion) — [arXiv 2312.02702](https://arxiv.org/pdf/2312.02702);
  **SignAvatars** (ECCV 2024; 70K SMPL-X sign clips, 153 signers) — [arXiv 2310.20436](https://arxiv.org/html/2310.20436v3);
  **Sign-IDD** (2024; iconicity-disentangled diffusion) — [arXiv 2412.13609](https://arxiv.org/pdf/2412.13609)

### Inferences
- Glossary entries this suggests (each = distinct augmentation): (a) class-conditioned diffusion oversampling
  of rare classes; (b) off-the-shelf text-to-motion with LLM-written class paraphrases (IMUGPT recipe, ADL
  only — no text-to-sign model is good enough for lexical signs); (c) few-shot LoRA adaptation of a large
  T2M prior to target labels (KineMIC); (d) label-conditioned lightweight MLP generator for SLR pretraining
  (HandCraft); (e) diffusion inpainting of only the hands / only the non-dominant arm / only the legs with the
  rest frozen (MDM/PriorMDM editing) — for SLR, regenerate legs/torso and keep hands fixed for nuisance
  diversity; for ADL, regenerate hands while preserving object-contact phases; (f) inbetweening to
  synthesise missing/occluded frames or vary transition speed; (g) style transfer (age, fatigue, emotion) on
  body while freezing articulators; (h) text-driven edit of an existing clip (MotionFix) as a "near-copy"
  augmenter with controlled semantic distance.
- Sampling diversity vs fidelity is a tunable knob that must be validated downstream: more diversity
  (dropout 0.5) lost fine detail and hurt accuracy, which for SLR (fine finger detail) argues for low
  diversity on hands and higher diversity elsewhere.
- Cost (judgement): label-conditioned MLP generator (HandCraft) — low; MDM/T2M fine-tune — medium (hours on
  one GPU); LMM-scale pretraining — high. All existing T2M models operate on SMPL/HumanML3D 22-joint
  bodies without fingers, so for SLR the KineticAugment SMPL-X fit is the bridge but the generator itself
  must cover MANO hands (Motion-X-trained or sign-specific).
- Risks: label drift (text similarity != kinematic similarity; for signs a small handshape change flips the
  gloss); mode collapse toward the training mean (T2M models are trained on broad HumanML3D motions, KineMIC
  notes a kinematic gap to short atomic actions); "synthetic look" shortcuts (generator jitter/smoothness
  signatures the classifier can exploit) — the 2026 paper's BlockGCN drop is consistent with overfitting
  to synthetic.

### Gaps
- No fetched evidence of a text-to-motion or diffusion model improving isolated sign recognition on WLASL,
  ASL Citizen, or similar large ASL benchmarks; HandCraft covers LSFB/INCLUDE/DiSPLaY only.
- I could not verify any 2025-2026 "large motion model" (beyond LMM 2024) with released code that covers
  fingers + face for sign; searched only indirectly.
- No direct study found of style transfer (age/emotion/gender) or MotionFix/CoMo-style editing used as a
  recognition augmenter; their augmentation value is untested in the literature I found.
- No flow-matching motion generator found evaluated as a recognition augmenter.
- arXiv IDs in the "Generator catalogue" bullets were cited from prior knowledge and not re-fetched this
  session; the report writer should spot-check before publication.

## 2. Interpolation / latent-space augmentation (latent mixup, manifold mixup, feature-space aug, SMOTE-like oversampling, prototype synthesis)

### Takeaway
Mixing-based augmentation for skeletons has moved from random input-space mixing to part-aware and
saliency-guided mixing targeted at tail classes (Shap-Mix, IJCAI 2024; rebalanced partial mixup); generic
latent/manifold mixup and feature-space SMOTE are well established in vision but I found no skeleton-specific
evaluation of feature-space SMOTE.

### Cited Findings
- **Shap-Mix** (IJCAI 2024): Shapley-value saliency guides which body parts to mix for long-tailed skeleton
  recognition; notes random mixing (CutMix-style) treats classes equally and causes semantic confusion that
  hurts tail classes — [arXiv 2407.12312](https://arxiv.org/abs/2407.12312v1);
  [IJCAI](https://www.ijcai.org/proceedings/2024/187)
- **Balanced Representation Learning for Long-tailed Skeleton Action Recognition** (Liu et al., 2023):
  rebalanced partial (body-part) mixup with separate sample-space and label-space mixing factors, label
  space up-weights minority classes, plus temporal reverse perception —
  [arXiv 2308.14024](https://arxiv.org/html/2308.14024v2)
- **Attack-Augmentation Mixing-Contrastive skeletal representation learning** (2023): mixes adversarially
  attacked and augmented skeletons in contrastive self-supervision —
  [arXiv 2304.04023](https://arxiv.org/html/2304.04023)
- Generic methods (IDs from prior knowledge, not re-fetched): **mixup** (Zhang et al., ICLR 2018) —
  [arXiv 1710.09412](https://arxiv.org/abs/1710.09412); **Manifold Mixup** (Verma et al., ICML 2019; mix
  hidden states) — [arXiv 1806.05236](https://arxiv.org/abs/1806.05236); **CutMix** (ICCV 2019) —
  [arXiv 1905.04899](https://arxiv.org/abs/1905.04899); **Dataset augmentation in feature space**
  (DeVries & Taylor, 2017; extrapolation/interpolation/noise in learned latent space, including for
  sequences) — [arXiv 1702.05538](https://arxiv.org/abs/1702.05538)
- Shap-Mix's bibliography cites Chu et al. "Feature space augmentation for long-tailed data" (ECCV 2020) and
  Borderline-SMOTE (2005) as related work (search summary, contents not retrieved) —
  [arXiv 2407.12312](https://arxiv.org/pdf/2407.12312)

### Inferences
- Glossary entries: input-space mixup of time-aligned landmark sequences; body-part CutMix (swap arms/legs
  between same-class clips, hands kept intact for SLR); saliency-guided part mixing (Shap-Mix); manifold
  mixup in the classifier's hidden layers; latent mixup inside a motion VAE / VQ / diffusion latent then
  decode (decoded result can be checked by the plausibility checker — a natural fit for the project's loop);
  SMOTE in pose-embedding space for rare classes; prototype + noise synthesis (sample around class centroid
  in latent space); SMPL-X-parameter-space interpolation between two signers' renditions of the same sign
  (shape/pose interpolation is anatomically valid by construction, unlike raw landmark interpolation).
- Risk: for SLR, mixing two different signs creates ambiguous handshapes; soft labels mitigate label drift
  but the sample may be no real sign. Same-class-only interpolation is the safer default.
- Cost: input/feature mixup is negligible; latent mixup requires a trained motion autoencoder.

### Gaps
- No quantitative skeleton results for Shap-Mix or rebalanced partial mixup were fetched (only mechanism).
- No paper found applying feature-space SMOTE or latent-space mixup in a motion generator to sign or ADL
  recognition.

## 3. Learned augmentation policies (AutoAugment/RandAugment/TrivialAugment, population-based, adversarial, meta-learned, teacher-guided, strength curricula)

### Takeaway
Learned-policy augmentation is mature for images but has barely been ported to skeletons; the skeleton
literature instead uses adversarial perturbation for domain generalisation (NeurIPS 2024) and adversarial
views in contrastive learning. A skeleton-specific AutoAugment/RandAugment search over the project's
anatomical operators is an open, cheap-to-try gap.

### Cited Findings
- **Adversarial AutoAugment** (ICLR 2020): policy network acts as adversary maximising target-network
  training loss and is updated online during training (vs AutoAugment's fixed policy) —
  [arXiv 1912.11188](https://arxiv.org/html/1912.11188); [OpenReview](https://openreview.net/pdf?id=ByxdUySKvS)
- **Recovering Complete Actions for Cross-dataset Skeleton Action Recognition** (NeurIPS 2024): recover-and-
  resample learnable temporal augmentation; adapts adversarial data augmentation (ADA) to skeleton
  perturbation and states general DG adversarial methods are ill-suited to skeletons —
  [arXiv 2410.23641](https://arxiv.org/html/2410.23641);
  [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/a78f142aec481e68c75276756e0a0d91-Paper-Conference.pdf)
- **Imaginative GAN** uses recognition models to score augmentation outputs, a form of learned/automatic
  skeleton augmentation — [arXiv 2105.13061](https://arxiv.org/html/2105.13061.pdf)
- **Quality-preserving imperceptible adversarial attack on skeleton HAR** (2026): shows skeleton classifiers
  are vulnerable to small, plausibility-preserving perturbations (a source of worst-case augmentation) —
  [arXiv 2606.13022](https://arxiv.org/pdf/2606.13022)
- Image-domain policy methods (IDs from prior knowledge, not re-fetched): **AutoAugment** (RL policy search,
  CVPR 2019) — [arXiv 1805.09501](https://arxiv.org/abs/1805.09501); **Fast AutoAugment** (density
  matching) — [arXiv 1905.00397](https://arxiv.org/abs/1905.00397); **Population Based Augmentation**
  (PBA, ICML 2019; schedule of magnitudes learned via PBT) — [arXiv 1905.05393](https://arxiv.org/abs/1905.05393);
  **RandAugment** (2 hyperparameters: N ops, magnitude M) — [arXiv 1909.13719](https://arxiv.org/abs/1909.13719);
  **TrivialAugment** (one random op, random magnitude, tuning-free) — [arXiv 2103.10158](https://arxiv.org/abs/2103.10158);
  **DADA** differentiable policy search — [arXiv 2003.03780](https://arxiv.org/abs/2003.03780);
  **AdvProp** (adversarial examples with auxiliary BatchNorm improve clean accuracy) —
  [arXiv 1911.09665](https://arxiv.org/abs/1911.09665); **AugMax** (adversarial composition of
  augmentations) — [arXiv 2110.13771](https://arxiv.org/abs/2110.13771); **TeachAugment** (teacher-guided
  adversarial augmentation kept "recognisable" by a teacher, CVPR 2022) —
  [arXiv 2202.12513](https://arxiv.org/abs/2202.12513); **TANDA** (learned composition of domain-specific
  transformations with a GAN-style generator) — [arXiv 1709.01643](https://arxiv.org/abs/1709.01643)

### Inferences
- Glossary entries: RandAugment/TrivialAugment over the existing Tier-1 + week-4 anatomical operators (mirror,
  view, duration, arm joints, scale, finger/face edits) — trivial to implement since operators already exist
  and have documented ranges; PBA-style magnitude schedules per operator; adversarial SMPL-X-parameter
  perturbation (PGD in joint-angle space, clipped to the plausibility limits in
  `configs/generation_limits_v2.yaml`) — anatomically constrained worst-case augmentation; AdvProp-style
  auxiliary BN for adversarial/synthetic batches (also a way to keep synthetic statistics from polluting
  real BN statistics); TeachAugment-style "adversarial but still classifiable by a teacher" as a label-drift
  guard; strength curriculum (easy -> hard magnitudes).
- Risk: adversarial perturbation in joint space can leave the label manifold for SLR (small finger changes
  are phonemic); TeachAugment-style teacher check or the project checker is needed. Cost: RandAugment
  negligible; AutoAugment/PBA search medium (many training runs); adversarial training ~2-3x training cost
  (judgement).

### Gaps
- No skeleton or sign paper found that runs AutoAugment / RandAugment / TrivialAugment policy search over
  skeleton operators with reported deltas.
- No fetched numbers for the NeurIPS 2024 recover-and-resample method.
- No meta-learned or curriculum augmentation evidence specific to skeletons was found.

## 4. Video-generation-based augmentation (human animation / pose transfer, then re-extract landmarks)

### Takeaway
Rendering new people performing a motion is now done with 3D Gaussian avatars, diffusion pose-to-video and
splatting, and helps RGB action recognition and sign translation; I found no study that re-extracts
MediaPipe/skeleton landmarks from generated video and shows a gain for a pose-based classifier. For a
landmark-input classifier the main value would be realistic landmark-estimator noise and signer appearance
effects, which KineticAugment cannot produce by editing SMPL-X directly.

### Cited Findings
- **Synthetic Human Action Video Data Generation with Pose Transfer** (Bohacek et al., CVPR 2025 SynData4CV
  workshop): pose transfer with controllable 3D Gaussian avatars; evaluated on Toyota Smarthome (ADL) and NTU
  RGB+D; reports improved action recognition across two video classifiers (no numbers on the repo page);
  releases RANDOM People avatar/identity dataset; notes synthetic video often has "uncanny" features that
  reduce training value — [GitHub (fetched)](https://github.com/maty-bohacek/synthetic-action-pose-transfer);
  [OpenReview PDF](https://openreview.net/pdf?id=KTXL0idiky)
- **4A: animation-based augmentation for action recognition from discontinuous video** (2024): 2D pose from
  real RGB -> game-engine animation to create smoother, more varied training videos —
  [arXiv 2404.06741](https://arxiv.org/html/2404.06741)
- **SignNet-1M** (2026): sign dataset augmentation via 3D Gaussian Splatting for novel views and diffusion
  edits of background and signer identity while keeping motion/labels; meaning preservation checked with
  native ASL signers (search summary) — [arXiv 2606.24361](https://arxiv.org/pdf/2606.24361)
- **SLP as data augmentation for SLT** (2025): skeleton generation -> SignGAN / SignSplat photorealistic
  signers — [arXiv 2506.09643](https://arxiv.org/html/2506.09643)
- **DiffSign** (2024): pose-conditioned diffusion rendering of 3D-avatar signers with zero-shot appearance
  transfer — [arXiv 2412.03878](https://arxiv.org/pdf/2412.03878); **SignDiff** (2023): pose-to-video
  diffusion for ASL — [arXiv 2308.16082](https://arxiv.org/html/2308.16082v2)
- **IMUTube-style video lifting** gave more accurate motion than text-to-motion for HAR, and combining the
  two was best (see Section 1) — [arXiv 2506.07612](https://arxiv.org/html/2506.07612v1)
- Human animation models (IDs from prior knowledge, not re-fetched): **Animate Anyone** (2023) —
  [arXiv 2311.17117](https://arxiv.org/abs/2311.17117); **Champ** (SMPL-guided, 2024) —
  [arXiv 2403.14781](https://arxiv.org/abs/2403.14781); **MimicMotion** (2024) —
  [arXiv 2406.19680](https://arxiv.org/abs/2406.19680)

### Inferences
- Glossary entries: (a) "render-and-re-extract": SMPL-X edit -> Champ/MimicMotion/3DGS avatar video -> run
  MediaPipe again, to inject realistic detector failure modes (hand dropouts, depth errors, jitter) and
  appearance/clothing/skin-tone/background effects on landmarks; (b) background / signer-identity diffusion
  edits of real video then re-extraction (SignNet-1M recipe); (c) novel-view synthesis by splatting then
  re-extraction (complements KineticAugment's geometric view augmentation with realistic estimator
  behaviour at off-angles).
- Risk: generated hands are the weakest part of current human-animation video (judgement; not sourced
  here), so re-extracted finger landmarks may corrupt sign identity; quality gating against the source
  SMPL-X is mandatory. Cost: high (GPU minutes per clip).

### Gaps
- No 2024-2026 study found that measures a pose/landmark-based classifier trained on landmarks re-extracted
  from diffusion-generated video. This is a genuine open question.
- Exact accuracy numbers for the CVPR-W 2025 pose-transfer paper were not retrieved.

## 5. Training-time tricks that act like augmentation (consistency, TTA, distillation, label smoothing, invariance vs augmentation, domain randomisation, sim-to-real, quality gating, synthetic-to-real scheduling)

### Takeaway
Quality gating of synthetic motion is already standard in the working pipelines (GRM rejection threshold,
IMUGPT 2.0 motion filter), and synthetic pretraining then real fine-tuning (HandCraft) is a simple,
evidence-backed schedule. Cross-modal and high-to-low-quality skeleton distillation and multi-skeleton
ensembles are documented; most other tricks rest on image-domain evidence.

### Cited Findings
- **Quality gating**: GRM discards generated skeletons whose l2 distance to reference exceeds tau; removing
  GRM while keeping diversity dropout cost ~2.4 pts on HumanAct12 —
  [arXiv 2604.14933](https://arxiv.org/html/2604.14933v1). IMUGPT 2.0 motion filter removes irrelevant
  generated motion — [arXiv 2402.01049](https://arxiv.org/pdf/2402.01049)
- **Synthetic-to-real schedule**: HandCraft pretrains on synthetic for ~10% of iterations then fine-tunes on
  real — [arXiv 2508.14345](https://arxiv.org/html/2508.14345). Ratios used elsewhere: 5x synthetic per real
  ([arXiv 2604.14933](https://arxiv.org/html/2604.14933v1)); peak at ~40% synthetic added
  ([arXiv 2302.13434](https://arxiv.org/html/2302.13434)); 1152 synthetic vs 30 real in few-shot
  ([arXiv 2512.11654](https://arxiv.org/html/2512.11654))
- **Distillation**: cross-modal knowledge distillation for action recognition (train modality != test
  modality) — [arXiv 1910.04641](https://arxiv.org/pdf/1910.04641); part-level contrastive distillation
  from high-quality to low-quality skeletons (2024) — [arXiv 2404.18206](https://arxiv.org/html/2404.18206v1)
- **Ensembling over skeleton formats/views**: MS-CLR extracts several skeleton formats from RGB and reports
  SOTA from a multi-skeleton ensemble — [arXiv 2508.14889](https://arxiv.org/html/2508.14889v1); a 2026
  paper treats skeleton recognition as multi-view, triangulating 3D skeletons for cleaner input —
  [arXiv 2602.23231](https://arxiv.org/pdf/2602.23231v2); BYOL-based view-invariant skeleton learning uses
  cross-camera views as positive pairs plus distillation — [arXiv 2202.02232](https://arxiv.org/pdf/2202.02232)
- Generic procedures (IDs from prior knowledge, not re-fetched): consistency regularisation **UDA** —
  [arXiv 1904.12848](https://arxiv.org/abs/1904.12848), **FixMatch** — [arXiv 2001.07685](https://arxiv.org/abs/2001.07685),
  **AugMix** (Jensen-Shannon consistency across augmented views) — [arXiv 1912.02781](https://arxiv.org/abs/1912.02781);
  **Noisy Student** self-training with augmentation — [arXiv 1911.04252](https://arxiv.org/abs/1911.04252);
  **label smoothing** — [arXiv 1512.00567](https://arxiv.org/abs/1512.00567) and
  "When does label smoothing help?" — [arXiv 1906.02629](https://arxiv.org/abs/1906.02629);
  **test-time augmentation aggregation** — [arXiv 2011.11156](https://arxiv.org/abs/2011.11156);
  **domain randomisation** — [arXiv 1703.06907](https://arxiv.org/abs/1703.06907); synthetic-human
  sim-to-real datasets **SURREAL** — [arXiv 1701.01370](https://arxiv.org/abs/1701.01370), **BEDLAM** —
  [arXiv 2306.16940](https://arxiv.org/abs/2306.16940); equivariant architectures as an alternative to
  augmentation, e.g. **E(n)-equivariant GNNs** — [arXiv 2102.09844](https://arxiv.org/abs/2102.09844)

### Inferences
- Glossary entries: plausibility-checker gating (already built) + classifier-confidence gating (keep only
  synthetic samples a real-trained teacher assigns to the intended class above a threshold; reject or
  re-label otherwise); synthetic-pretrain -> real-finetune; synthetic ratio annealing (high early, low late);
  separate BN / domain token for synthetic batches; consistency loss between a real clip and its SMPL-X-
  edited twin (cheap with the round trip because pairs are free); TTA over mirror/view/speed edits at
  inference (mirror only where handedness is label-invariant); distillation from an RGB or high-quality-
  3D-pose teacher into the MediaPipe-landmark student; label smoothing proportional to augmentation
  strength (soft labels for strong edits); domain randomisation over landmark-detector noise models
  (dropout of hand landmarks, depth jitter) as a sim-to-real bridge; equivariance-by-design (canonicalise
  rotation) only if the classifier is allowed to change — note AGENTS.md says the downstream classifier
  reads raw, uncentred MediaPipe landmarks, so augmentation rather than invariance is the practical route.
- Risk: classifier-confidence gating keeps only "easy" synthetic samples and can erase the diversity that
  makes synthetic data useful (judgement); gate with the plausibility checker on physics and a looser
  classifier threshold on semantics.

### Gaps
- No skeleton- or sign-specific evidence found for TTA, label smoothing, or consistency regularisation
  deltas; none for RGB-to-MediaPipe-landmark distillation specifically in SLR.
- No study found comparing classifier-gated vs physics-gated synthetic motion for recognition.

## 6. Evidence on when synthetic motion data helps vs hurts (dataset size, diversity vs fidelity)

### Takeaway
Consistent pattern across skeleton, sign and IMU-HAR studies: synthetic motion helps most when real data is
scarce or classes are rare, gains shrink at full data, and it can hurt by 1-24% when the generator's motion
distribution mismatches the target (text-to-motion on some HAR datasets) or when the classifier overfits
synthetic samples. Fidelity of fine motion matters more than raw diversity.

### Cited Findings
- Low data -> large gains: KineMIC +23.1 pts at 10 samples/class (63.1 -> 86.2) —
  [arXiv 2512.11654](https://arxiv.org/html/2512.11654); Fukushi et al. +28% few-shot —
  [WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Fukushi_Few-Shot_Generative_Model_for_Skeleton-Based_Human_Action_Synthesis_Using_Cross-Domain_WACV_2024_paper.pdf);
  HAR average gain ~29% at full data vs ~117% at 10% data —
  [arXiv 2506.07612](https://arxiv.org/html/2506.07612v1)
- Full/near-full data -> smaller, still positive gains: HumanAct12 100% real +1.1 to +4.7 pts across four
  GCNs — [arXiv 2604.14933](https://arxiv.org/html/2604.14933v1); HandCraft +0.7 to +9 pts on three sign
  datasets — [arXiv 2508.14345](https://arxiv.org/html/2508.14345)
- Hurts: text-generated motion lowered UTD-MHAD BiLSTM F1 78.57 -> 60.09; video-lifted motion lowered
  HAD-AW 89.49 -> 81.19 — [arXiv 2506.07612](https://arxiv.org/html/2506.07612v1); BlockGCN 86.70 -> 86.05
  attributed to synthetic overfitting — [arXiv 2604.14933](https://arxiv.org/html/2604.14933v1); synthetic +
  classic aug slightly hurt Mamba-SL — [arXiv 2508.14345](https://arxiv.org/html/2508.14345)
- Diversity vs fidelity: higher sampling dropout increased diversity but lost fine detail and reduced
  accuracy unless refined/filtered — [arXiv 2604.14933](https://arxiv.org/html/2604.14933v1); video-lifted
  motion = accuracy, text-generated = semantic diversity, combination best —
  [arXiv 2506.07612](https://arxiv.org/html/2506.07612v1); more synthetic beyond ~40% did not help —
  [arXiv 2302.13434](https://arxiv.org/html/2302.13434)
- Domain gap of T2M priors: semantic gap (free text vs discrete labels) and kinematic gap (long broad
  HumanML3D motions vs short atomic NTU actions) — [arXiv 2512.11654](https://arxiv.org/html/2512.11654)
- Annotation quality: noisy SMPL-X labels propagate errors into both generated and recognised signing
  motion (search summary) — [arXiv 2605.05367](https://arxiv.org/pdf/2605.05367)

### Inferences
- For KineticAugment: prioritise generative augmentation for rare sign glosses and rare ADL classes, not as
  a blanket multiplier; cap synthetic share (evidence points to 0.4x-5x real depending on regime) and
  ablate; keep hand/finger fidelity high and spend diversity budget on body, timing, view and nuisance
  joints; combine physically-grounded edits (round trip) with generator samples, mirroring the IMUTube +
  IMUGPT complementarity.
- Recursive training on generated data risks drift/collapse if the generator is retrained on its own
  output; keep generator training on real data only (judgement, no motion-specific source found).

### Gaps
- No study found on synthetic-motion scaling curves for isolated SLR at WLASL/ASL-Citizen scale.
- No study found isolating "synthetic look" shortcut learning in skeleton classifiers (e.g. a domain
  classifier separating real vs generated skeletons) — would be a useful diagnostic for the project's
  checker.
