# SLR pose/skeleton (and transferable RGB) augmentations: ambitious glossary notes

Compiled 2026-12-01. These notes extend `docs/augmentation-evidence/slr_augmentation.md` (2026-10-11), which already covers SPOTER, OpenHands, ASL Citizen, SignBERT(+), WLASL, SAM-SLR, NLA-SLR, Laines et al. TSSI, VAC, Spoken2Sign, NGT200, HandCraft, AimCLR, AS-CAL and STARS. Items from that file are cited here by their original URLs and marked "(prior note)"; everything else was read in this session.

**Evidence tags used on every item**
- **[ABL]**: published with an ablation.
- **[PUB]**: published, no ablation.
- **[COMP]**: competition or practitioner trick (Kaggle, GitHub).

**Label-safety tags**
- **SAFE**: preserves the sign at the stated ranges.
- **CAUTION**: can change phonology at large ranges.
- **RISKY**: known or plausible to change the gloss.

**Pipeline column (where it would live in KineticAugment)**
- "SMPL-X": a body-model edit.
- "LM": landmark-space, after readback.
- "TRAIN": a training-loop or label-mixing trick, not a data edit.

---

## Q1. Geometric / spatial augmentations (rotation, shear, perspective, scale, translation, flip, hand-arm rotation, jitter, bone length, keypoint/hand/face/frame dropout)

### Takeaway
Small 2D affine augmentations (rotation ≤13–30°, shear ≤0.15–0.2, scale 0.7–1.3, shift ≤0.15) plus mirror-with-L/R-swap, part dropout (finger, hand, face, pose) and spatial masking are the near-universal core. Kaggle winners stack them aggressively. Peer-reviewed ablations show single-augmentation gains of only about 1–2 pp (SPOTER, WLASL100).

Some augmentations are neutral or harmful in some settings:
- Whole-frame rotation and wrist rotation *hurt* pose-based SLT trained on large data (YouTubeASL → How2Sign).
- Flip *hurt* RGB WLASL by 1.3%.

### Cited Findings

**Global 2D affine (rotation, scale, shear, shift)**
- **Spatial affine, fingerspelling 1st place (Henkel, Kaggle ASL Fingerspelling 2023)** [COMP]. LM, CAUTION.
  - `cfg_1`: `SpatialAffine(scale=(0.8,1.2), shear=(-0.15,0.15), shift=(-0.1,0.1), degree=(-30,30), p=0.75)`.
  - `cfg_2` is stronger: scale (0.7,1.3), shear (−0.2,0.2), shift (−0.15,0.15), ±30°, p=0.75. Applied after normalisation.
  - Source: [configs/cfg_1.py, cfg_2.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution).
  - No ablation numbers are published in the README, which says only that the most important augmentations were "CutMix, FingerDropout and TimeStretch, DecoderInput Masking" ([README](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).
- **SpatialAffineCone (time-varying affine)** [COMP]. LM, SAFE.
  - Splits the sequence into `num_windows` (default 6–7) chunks.
  - Linearly interpolates scale, shear, shift and rotation from one random affine to another across the clip, so the "camera" drifts smoothly over time.
  - Defined in [configs/augmentations.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution). It is not enabled in the final cfg_1/cfg_2.
  - An obscure but directly reusable idea: simulates camera or handheld motion.
- **Random affine, GISLR 2nd place (Toporov/Forrat/Zhao, Kaggle 2023)** [COMP]. LM.
  - Random affine (after a public notebook by hengck23).
  - The CNN variant applies **shift-scale-rotate separately to the hand, lip and body-pose parts**: per-part affine.
  - Source: [ffs333/2nd_place_GISLR](https://github.com/ffs333/2nd_place_GISLR).
  - Probabilities were tuned with Optuna in about 0.1–0.5. No per-augmentation ablation.
- **Per-part affine (hands, lips and body independently)** [COMP]. CAUTION: changing the hand position relative to the face changes the location parameter. Source: [ffs333/2nd_place_GISLR](https://github.com/ffs333/2nd_place_GISLR).
- **SPOTER (prior note)** [ABL].
  - Augmentations: rotation ±13° about the frame centre, squeeze 0–15% per side, perspective 0–10% (code), arm-joint rotation p=0.3 per joint ±4°, Gaussian noise σ=1e-3.
  - WLASL100: +2.27 (rotation), +1.88 (squeeze), +1.50 (perspective), +2.27 (arm), +3.82 all; noise +0.39.
  - Source: [SPOTER WACVW 2022](https://openaccess.thecvf.com/content/WACV2022W/HADCV/papers/Bohacek_Sign_Pose-Based_Transformer_for_Word-Level_Sign_Language_Recognition_WACVW_2022_paper.pdf).
- **Pose-based SLT ablation (Železný, Straka, Javorek, Valach, Hrúz, Gruber, arXiv 2507.01532, 2025)** [ABL].
  - Ranges at heavy / medium / light (light = 0.5× heavy):

    | Augmentation | Heavy range | Heavy p |
    |---|---|---|
    | Rotate | ±6° | 1.0 |
    | Shear x and y | ±6° | 0.75 |
    | Perspective | ±0.15 | 0.5 |
    | Arm rotation (shoulder / elbow / wrist) | ±10° each | 0.75 |
    | Noise | σ 1.5 (px) | 0.75 |

  - BLEU-4 on How2Sign after YouTubeASL training, no-aug baseline 2.17:

    | Single augmentation | BLEU-4 | Verdict |
    |---|---|---|
    | Rotate | 1.61 | hurt |
    | Shear | 2.20 | ≈ neutral |
    | Perspective | 2.17 | ≈ neutral |
    | Shoulder rotation | 2.17 | ≈ neutral |
    | Elbow rotation | 2.28 | helped |
    | Wrist rotation | 2.20 | ≈ neutral, but BLEU-1 fell 17.47 → 16.05 |
    | Noise | 2.41 | helped |

  - Protocols: medium 2.46; heavy 2.29; light 1.71.
  - Final kept set: shear, elbow rotation, noise.
  - Source: [arXiv 2507.01532](https://arxiv.org/html/2507.01532v1).
  - Lesson: with a big dataset, global rotation can hurt. Elbow-only rotation is the safest arm perturbation.
- **MediaPipe hand-keypoint study** [PUB?]. Random rotation −13°..13° plus Gaussian noise ([ACL Anthology 2024.signlang-1.36](https://aclanthology.org/2024.signlang-1.36.pdf); search snippet only, not opened).
- **MSKA (multi-stream keypoint attention, arXiv 2405.05672)** [PUB]. Keypoint scaling, translation and rotation on HRNet coordinates, using a 2D rotation matrix about the origin ([arXiv 2405.05672](https://arxiv.org/pdf/2405.05672), per search snippet; the PDF text could not be extracted in this session).
- **SL-GCN / SAM-SLR (prior note)** [ABL].
  - Augmentations: mirror p=0.5 with L/R swap, shift ±10 px of 512, random 100-frame window. The ST-GCN `random_move` (±10°, scale 0.9–1.1) is present but disabled.
  - Removing all keypoint augmentation: −4.86 pp on AUTSL val.
  - Source: [arXiv 2103.08833](https://arxiv.org/abs/2103.08833).
- **OpenHands (prior note)** [PUB]. Shear N(0, 0.1–0.2), rotation N(0, 0.1–0.2 rad), scale std 0.2 (off), RandomMove ±2.5 (off) ([ACL 2022](https://aclanthology.org/2022.acl-long.150.pdf)).
- **Spoken2Sign (prior note)** [ABL]. 3D global-orientation rotation U[−20°, 20°] of the fitted SMPL-X, then project. WLASL +1.46, MSASL +1.29 ([arXiv 2401.04730](https://arxiv.org/abs/2401.04730)).

**Finger / hand articulation**
- **Finger tree rotate (GISLR 2nd place)** [COMP]. SMPL-X/MANO, CAUTION.
  - Randomly selected root→child joint pairs in each finger are rotated by a small random angle. Angle not published.
  - Source: [ffs333/2nd_place_GISLR](https://github.com/ffs333/2nd_place_GISLR).
  - This is the landmark-space analogue of MANO finger-joint perturbation. Large angles change handshape, a phonological parameter.
- **Arm-joint chain rotation** [ABL]. SPOTER ±4° p=0.3 (prior note); SLT study ±7.5° medium, elbow best ([arXiv 2507.01532](https://arxiv.org/html/2507.01532v1)). SMPL-X, CAUTION: the shoulder and wrist move the hand location and orientation.

**Mirror / flip**
- **Mirror with L/R landmark swap** [COMP]. LM/SMPL-X, CAUTION.
  - Fingerspelling 1st place: `flip_aug=0.5`, negating x and permuting landmark ids via a `symmetry.csv` correspondence table ([ds_1.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).
  - GISLR 2nd place: flip about `x_max` (CNN) or about the first landmark's x (transformer) ([repo](https://github.com/ffs333/2nd_place_GISLR)).
- **Class-conditional flip** [ABL]. SberDevices "Training Strategies for ISLR" (Kvanchiani et al., arXiv 2412.11553, 2024/25).
  - Horizontal flip p=0.5 **skipped for listed non-mirror-safe labels (ids 739, 635, 148, 636)**.
  - Adding flip **lowered WLASL accuracy by 1.3%** but raised AUTSL by 0.11%. They therefore excluded flip on WLASL.
  - Source: [arXiv 2412.11553v2](https://arxiv.org/html/2412.11553v2).
  - This is the only published case I found of flip *hurting* SLR. It is RGB (MViTv2), but the label-safety lesson transfers.
- **Flip in contrastive SLR pretraining** [PUB]. Zhao, Zhou, Hu, Wang, Li (arXiv 2406.10501, 2024) use random flip "to simulate left/right-handed signers" as a view augmentation ([arXiv 2406.10501](https://arxiv.org/html/2406.10501v1)).

**Part / keypoint dropout (simulating detector failure)**
- **FingersDrop on temporal windows (fingerspelling 1st place cfg_2)** [COMP]. LM, SAFE as an occlusion model.
  - Recipe: `OnWindows(FingersDrop(n_fingers=(2,6), mask_value=0, p=1.), window_size=(0.25,0.5), num_windows=(2,3), p=0.75)`.
  - Effect: zeroes 2–6 whole fingers but only inside 2–3 windows each covering 25–50% of the clip.
  - Named by the authors as one of the most important augmentations.
  - Source: [cfg_2.py / README](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution).
- **PoseDrop / FaceDrop / HandDrop (fingerspelling 1st place cfg_2)** [COMP]. LM, SAFE.
  - Nested OneOf, p=1.0 for the outer choice:
    - inner OneOf (p=0.5) of PoseDrop2 (p=0.7) and FaceDrop (p=0.5);
    - HandDrop2 at p=0.05.
  - Drops the whole pose, face or hand stream to 0 ([cfg_2.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).
- **SpatialMask (fingerspelling 1st place)** [COMP]. LM. `SpatialMask(size=(0.05,0.1), mode='relative', mask_value=0, p=0.5)` zeroes landmarks in a random spatial box covering 5–10% of the extent. Variants: `SpatialMaskV2`, `SpatialMaskFix` ([augmentations.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).
- **SpatialNoise ±0.01 (uniform)** [COMP]. Present but commented out in cfg_2 ([cfg_2.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).
- **"Time masking" along the points axis (GISLR 2nd place CNN)** [COMP]. `torchaudio TimeMasking(18)` applied to the landmark axis, so it masks up to 18 consecutive landmark channels: keypoint-group dropout ([repo](https://github.com/ffs333/2nd_place_GISLR)).
- **Joint mask in SLR contrastive pretraining** [PUB]. Rotation, scale, joint mask and flip, combined at random, with the same parameters for hand and trunk sub-sequences within a view ([arXiv 2406.10501](https://arxiv.org/html/2406.10501v1)).

**Missing-keypoint interpolation (a pre-processing "anti-augmentation")** [ABL]
- Linear interpolation of gaps ≤2 frames: BLEU-4 2.17 → 2.43 on How2Sign.
- Gaps ≤3 frames: 2.33.
- Source: [arXiv 2507.01532](https://arxiv.org/html/2507.01532v1).
- Relevant because KineticAugment's SMPL-X fit fills gaps implicitly.

**Normalisation dominates augmentation** [ABL]
- SignSpace normalisation: BLEU-4 0.73 → 2.17 ([arXiv 2507.01532](https://arxiv.org/html/2507.01532v1)).
- SPOTER normalisation: +14 pp (prior note).
- The project classifier does *no* shoulder centring, so global translation and scale augmentations matter more for it than for these normalised pipelines (inference, below).

**RGB-only spatial augmentations that transfer as "detector-noise" analogues** [ABL] (Kvanchiani et al. 2024/25, MViTv2-S on SlovoExt, full pipeline 87.31 top-1; [arXiv 2412.11553v2](https://arxiv.org/html/2412.11553v2))
- Color jitter (brightness 0.1, contrast 0.005, hue 0.05; p=0.5).
- Salt-and-pepper noise 0.001–0.005 (p=0.5).
- Sharpness 0.5–2 (p=0.35).
- Random erasing, area 0.02–0.33 (p=0.25).
- JPEG quality 80–100 (p=0.15).
- Downscale 0.4–0.8 (p=0.15).
- Ablations:
  - Removing all image augmentations: −4.06.
  - Removing the basic image augmentations: −1.89.
  - Sequential application beat RandAugment (−0.52) and UniformAugment (−0.56).
- For pose pipelines, these map onto *running MediaPipe on degraded video* (blur, compression, downscale): they change landmark jitter and drop-out statistics realistically. Pipeline: video → LM.

### Inferences
- The project classifier reads raw, unnormalised MediaPipe coordinates. Translation, scale and rotation augmentations that normalised pipelines (OpenHands, SPOTER) call unnecessary therefore probably *do* matter here.
- The Kaggle stack (shift ±0.1–0.15, scale 0.7–1.3, ±30°) is the most aggressive published practitioner range for MediaPipe input.
- The SLT ablation shows rotation can hurt at scale, so ranges should be swept, not copied.
- KineticAugment can do principled versions of several landmark hacks:
  - finger-tree rotate → MANO finger-joint angles inside joint limits;
  - arm-chain rotate → SMPL-X elbow (safest per the SLT ablation);
  - affine-cone → smooth camera trajectory in 3D;
  - per-part affine → hand-shape-preserving relocation (CAUTION: location is phonemic).
- Part dropout (fingers in windows, hand, face, pose) is cheap, label-safe and championed by the fingerspelling winner. Implement it in LM space as "set to NaN/0 like MediaPipe misses".

### Gaps
- Angle range of GISLR 2nd-place "finger tree rotate" is not published in the README.
- No per-augmentation ablation exists for any Kaggle solution I could read. The Kaggle discussion pages (e.g. 406684 GISLR 1st, 434485 Fingerspelling 1st, the Fingerspelling 3rd "17-layer squeezeformer") render only titles to the fetch tool.
- The GISLR 1st-place full augmentation list (Hoyeol Sohn) is only in the prior note: flip_lr, resample 0.5–1.5, temporal crop, 20–40% temporal mask, affine. **To verify:** late dropout, AWP and other regularisers, which I recall but did not verify this session.
- MSKA's exact augmentation ranges: the PDF text could not be extracted.
- Bone-length / body-shape augmentation still has no SLR ablation (consistent with the project memory note that body-shape augmentation was scrapped).

---

## Q2. Temporal augmentations (speed/resample, time warp, crop, interpolation, reversal, shuffle, repetition, hold extension)

### Takeaway
Global resampling (rate 0.3–2.0) is ubiquitous and, in the one clean pose ablation, the strongest single augmentation (−15.65 pp when removed, WLASL100; prior note). Practitioners add:
- *local* time warping (DynamicResample);
- time shift;
- multi-mask temporal dropout;
- boundary shift.

RGB ablations show each temporal augmentation is individually worth only about 0.3–0.7 pp on a large dataset. No source ablates reversal, segment shuffle, repetition-count change or hold extension for SLR.

### Cited Findings
- **Resample / TimeStretch (fingerspelling 1st place)** [COMP]. LM, SAFE within the natural signing-rate range.
  - `Resample(sample_rate=(0.5,1.5), p=0.8)` in cfg_1; `(0.3,2.0), p=0.8` in cfg_2.
  - Named as one of the most important augmentations.
  - Source: [repo](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution).
- **DynamicResample: piecewise / local time warp** [COMP]. LM, SAFE at small rates.
  - Splits the clip into 20–30 chunks.
  - Each chunk is resampled by its own rate in U(0.9, 1.1), then the chunks are concatenated. This is non-uniform tempo jitter.
  - `p=0.25` in cfg_2 ([augmentations.py / cfg_2.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).
- **TimeShift** [COMP]. `TimeShift(p=0.5)` shifts the sequence in time (padding offset) ([cfg_2.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).
- **TemporalMask, multi-scale (fingerspelling 1st place)** [COMP]. LM, SAFE.
  - OneOf (p=0.5) of:
    - one mask covering 20–40% of frames;
    - 2–3 masks of 10–20%;
    - 4–5 masks of 5–10%.
  - All zero-filled after normalisation ([cfg_2.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).
- **TemporalCut** [COMP]. *Removes* 1–2 random segments of 20–40% length, so the sequence gets shorter: a frame deletion, not a mask. **TemporalFill** is a sibling. Both are defined but not in the final configs ([augmentations.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)). RISKY for isolated signs: it can cut a movement phase or one part of a compound.
- **TemporalCrop** [COMP]. Defined and commented out in cfg_2 ([cfg_2.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).
- **Random interpolation (GISLR 2nd place)** [COMP]. Slight scaling and shifting of the time axis by interpolation ([repo](https://github.com/ffs333/2nd_place_GISLR)).
- **Frequency masking along time (GISLR 2nd place CNN)** [COMP]. `torchaudio FrequencyMasking(80)` applied to the *time* axis of the 160×80 "landmark image", which masks up to 80 consecutive frames ([repo](https://github.com/ffs333/2nd_place_GISLR)).
- **Kvanchiani et al. video-level augmentations** [ABL] (MViTv2-S, SlovoExt, 87.31 full; [arXiv 2412.11553v2](https://arxiv.org/html/2412.11553v2)):

  | Augmentation | Setting | p | Top-1 when removed |
  |---|---|---|---|
  | Speed Up | keep every 2nd frame | 0.25 | −0.32 |
  | Slow Down | repeat each frame 2× | 0.25 | −0.66 (largest temporal) |
  | Random Drop | drop 10% of frames, restore length | 0.5 | −0.30 |
  | Random Add | add 30% frames (duplicates), restore length | 0.25 | −0.35 |
  | Random Boundary Shift | start/end ±5 frames; [−5, 0] on WLASL and AUTSL so the sign is never truncated | 1.0 | −0.31 |
  | All video augmentations | | | −0.54 |

  - Random Boundary Shift is SAFE when only expanding.
- **Window shift around pseudo-segmented signs** [ABL]. EMNLP 2024 online CSLR (Zuo et al., arXiv 2401.05336).
  - For each sign segmented by a CTC model, generate `t_e − t_b + 1` window-shifted (W=16) instances.
  - Reported WER reduction of 24.7% vs training only on the pseudo ground truths (search snippet: [arXiv 2401.05336](https://arxiv.org/abs/2401.05336)).
  - A boundary-jitter augmentation for signs cut from continuous data.
- **Prior-note temporal items**:
  - Laines et al. speed resample to the 25th–75th percentile length: −15.65 pp when removed ([arXiv 2304.05403](https://arxiv.org/abs/2304.05403)).
  - ASL Citizen *rejects* random temporal crop because it can reduce a compound to a single root sign ([arXiv 2304.05934](https://arxiv.org/abs/2304.05934)).
  - VAC random temporal scaling −1.1 WER on PHOENIX ([arXiv 2104.02330](https://arxiv.org/abs/2104.02330)).
  - AS-CAL temporal reversal, from action recognition, not SLR ([arXiv 2008.00188](https://arxiv.org/abs/2008.00188)).
- **Temporal crop + resample to 64 frames for contrastive views** [PUB]. Crop from [αT, T], bilinear resample to T′=64 ([arXiv 2406.10501](https://arxiv.org/html/2406.10501v1)).

### Inferences
- Duration / tempo augmentation should be split into:
  - global rate, with a broad range (0.5–1.5 safe; 0.3–2.0 used by the winner);
  - local tempo jitter (DynamicResample, ±10% per chunk);
  - boundary padding / extension, which is safe;
  - deletion (TemporalCut), which is RISKY for isolated signs.
- Kvanchiani's "Slow Down = repeat frames" being the most useful temporal augmentation hints that **hold extension / frame duplication** is beneficial. This is suggestive only: −0.66 pp, RGB.
- Reversal, segment shuffle and repetition-count changes have no SLR evidence. They also change movement direction or the number of movement cycles, which can be lexical (e.g. noun/verb pairs differ in repetition). Keep them as RISKY glossary entries only.

### Gaps
- No SLR ablation of reversal, segment shuffle, repetition-count change or hold extension found.
- DynamicResample, TimeShift and TemporalCut have no reported ablation.
- Exact parameters of GISLR 2nd-place "random interpolation" are not published.

---

## Q3. Mixing / regularisation augmentations (mixup, CutMix on skeletons, sign-level mixing, part swap, label smoothing)

### Takeaway
Several sequence-level mixing schemes are in use:
- **Outer CutMix**: splice two sequences at the same relative cut point and concatenate their labels (fingerspelling winner).
- **Same-class part replacement**: GISLR 2nd place.
- **Mixup/CutMix**: helps RGB transformers (+1.23 pp combined, SlovoExt); mixup worked only for CNNs in GISLR 2nd place.
- **Intra- and inter-modality (text) mixup**: +2.64 pp on WLASL (NLA-SLR).

Strong label smoothing (0.5–0.7 search range) and class-weighted CE for confusable pairs are competition regularisers.

### Cited Findings
- **Outer CutMix (fingerspelling 1st place)** [COMP]. LM + label, SAFE for sequence-to-sequence tasks.
  - Pick a second sequence **from the same participant** (`participant_id` equal, different `sequence_id`).
  - Draw one cut fraction c ~ U(0,1), and cut both landmark sequences and both phrases at the same fraction.
  - Concatenate the tail of one with the head of the other (random order). p=0.5.
  - Listed as the most important augmentation.
  - Source: [ds_1.py / README](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution).
  - This is effectively **pseudo-continuous splicing** for fingerspelling.
- **Decoder input masking** [COMP]. 20% of decoder input tokens are masked (`decoder_mask_aug=0.2`), regularising the autoregressive decoder ([cfg_1.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)). Training-only, label side.
- **Replace augmentation (GISLR 2nd place)** [COMP]. LM, SAFE if the parts are swapped between same-gloss samples. Replaces random parts of a sample with the corresponding parts of another sample *of the same class*: a part-swap / within-class CutMix ([repo](https://github.com/ffs333/2nd_place_GISLR)).
- **Mixup (GISLR 2nd place)** [COMP]. Basic mixup works for the CNN (landmark image) but "not transformers" ([repo](https://github.com/ffs333/2nd_place_GISLR)).
- **CutMix α=0.8 + MixUp α=1 (Kvanchiani et al., RGB transformers)** [ABL]. Removing both: −1.23 on SlovoExt ([arXiv 2412.11553v2](https://arxiv.org/html/2412.11553v2)).
- **NLA-SLR (prior note)** [ABL].
  - Intra-modality mixup Beta(0.8, 0.8): +1.15.
  - Inter-modality mixup with gloss text embeddings: +1.25.
  - Language-aware label smoothing: +1.22.
  - Combined: +2.64, WLASL.
  - Source: [arXiv 2303.12080](https://arxiv.org/abs/2303.12080).
- **Competition regularisers (GISLR 2nd place)** [COMP]. TRAIN. Source: [repo](https://github.com/ffs333/2nd_place_GISLR).
  - Dropout searched 0.1–0.25.
  - Label smoothing searched **0.5–0.7** (very high).
  - Weighted CE that up-weights poorly predicted classes and semantically similar pairs (e.g. kitty/cat), with weight power 0.75–2.
  - Knowledge distillation from a 4-layer to a 3-layer transformer.
- **Fingerspelling 1st-place model dropouts** [COMP]. Attention dropout 0.2; encoder input/FF/attention/conv dropout 0.1 each ([cfg_1.py](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).

### Inferences
- Same-class part replacement maps naturally onto SMPL-X/MANO: swap the right-hand MANO pose sequence, or the face, between two instances of the same gloss (time-aligned). This is a principled "part swap between signers".
- Outer CutMix's same-participant constraint suggests that for splicing, keeping signer identity constant avoids an unnatural jump at the seam.

### Gaps
- No ablation found of skeleton CutMix or part-swap in peer-reviewed isolated SLR. "Mixup does not work for transformers" is an unquantified practitioner remark.

---

## Q4. Hand-specific augmentations in named SLR systems

### Takeaway
Hand-specific augmentation in published systems mostly takes the form of:
- **masking** (SignBERT/SignBERT+ joint, frame and clip masking; BEST masked hand/body pose);
- **finger dropout or finger-joint rotation** (Kaggle).

No named system I could verify perturbs MANO hand pose for supervised augmentation. Uni-Sign and MSKA use generic keypoint affine at most.

### Cited Findings
- **SignBERT / SignBERT+ (prior note)** [ABL].
  - Masked joint (zero or random spatial disturbance), masked frame and masked clip (2–8 frames).
  - Best mask ratio 40%.
  - +13 pp MSASL100 from pretraining.
  - Sources: [arXiv 2110.05382](https://arxiv.org/abs/2110.05382); [arXiv 2305.04868](https://arxiv.org/abs/2305.04868).
- **BEST (AAAI 2023)** [PUB]. BERT pretraining on frame-wise discretised pose pseudo-labels, masking hand and body pose streams and recovering them ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/25470/25242); search summary only).
- **SHuBERT (arXiv 2411.16765, ACL 2025)** [PUB]. Masked multi-stream cluster prediction over clustered hand, face and body-pose streams, about 1,000 h of ASL ([arXiv 2411.16765](https://arxiv.org/abs/2411.16765); search summary only).
- **Uni-Sign (arXiv 2501.15187)** [PUB]. RTMPose-x whole-body keypoints split into left hand, right hand, face and body sub-poses with separate encoders. The search snippets showed no hand-rotation augmentation ([arXiv 2501.15187](https://arxiv.org/pdf/2501.15187)).
- **Kaggle hand-specific augmentations** [COMP]:
  - FingersDrop 2–6 fingers in windows; HandDrop at p=0.05 ([fingerspelling 1st](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).
  - Finger tree rotate; per-part (hand) shift-scale-rotate ([GISLR 2nd](https://github.com/ffs333/2nd_place_GISLR)).
- **SPOTER hand normalisation** (each hand in its own bounding box) and **arm-chain rotation** (prior note).

### Inferences
- The glossary should include MANO-native hand augmentations: per-finger flexion jitter inside joint limits; thumb-only jitter; finger spread (abduction); wrist pronation/supination; hand-size β.
- Their closest precedents are "finger tree rotate" and "FingersDrop". Handshape contrast is the dimension pose models are most sensitive to (prior note: Yin et al. CogSci 2026), so ranges must be small.

### Gaps
- Not verified this session: Sign2GPT, MSKA (exact ranges), Uni-Sign (any augmentation at all), BEST augmentation details, OpenHands hand-specific augmentation. Sign2GPT was not searched due to budget.
- The GISLR 3rd–5th place write-ups could not be retrieved.

---

## Q5. Continuous SLR / fingerspelling / SLT augmentations (concatenation, splicing, background-sign insertion, transitions)

### Takeaway
Stitching isolated or segmented gloss clips into pseudo-sentences is now an established augmentation family. Variants:
- feature-level (SignBT);
- skeleton (Walsh 2025, PoseStitch-SLT);
- video with LLM-generated gloss sentences, +2.92 BLEU-4 on Phoenix-2014T;
- learned co-articulation inpainting (BRAID);
- the fingerspelling winner's same-signer Outer CutMix.

Crude, abrupt transitions with realistic gap budgets worked *better* than L2-smoothed boundaries in one study.

### Cited Findings
- **LLM-guided video stitching** [ABL]. Robotka, Rák, Al-Afandi, Horváth, Cserey, arXiv 2606.11925, 2026 ([arXiv 2606.11925](https://arxiv.org/html/2606.11925)).
  - Method:
    - Per-gloss clips are cut from Phoenix-2014T by CTC forced alignment.
    - gpt-5.4-mini generates 7k new gloss/German pairs.
    - One signer per sentence.
    - Inter-gloss gap frames are drawn from the real gap distribution (capped at the 95th percentile).
  - Results:
    - BLEU-4 21.38 → 24.30 (+2.92); +3.13 vs a compute-matched baseline.
    - Reusing the original sentences instead of new LLM sentences: 20.04 (below baseline).
    - **L2-smoothed clip selection hurt.**
    - Synthetic data in VLP pretraining collapsed BLEU-4 to about 11.
- **SignBT (Zhou et al. 2021)** [ABL, as cited]. Feature-level stitching with back-translated pseudo-glosses: +2.64 BLEU-4 Phoenix, +8.15 CSL-Daily (as cited in [arXiv 2606.11925](https://arxiv.org/html/2606.11925)).
- **Walsh et al. 2025** [ABL, as cited]. Skeleton stitching from DGS isolated signs, 11.32 → 13.68, plus SignGAN/SignSplat appearance rendering and in-corpus gloss permutation (cited in [arXiv 2606.11925](https://arxiv.org/html/2606.11925)).
- **PoseStitch-SLT (Joshi et al. 2025)** [PUB, as cited]. Gloss-free pose stitching from WLASL and CISLR isolated signs (cited in [arXiv 2606.11925](https://arxiv.org/html/2606.11925)).
- **BRAID (arXiv 2605.14705, 2026)** [PUB]. Composes isolated clips into continuous signing using a predicted duration plan plus co-articulatory inpainting at transitions (search snippet: [arXiv 2605.14705](https://arxiv.org/html/2605.14705)).
- **MHB (arXiv 2511.19907)** notes that prior work makes pseudo-continuous data by concatenating isolated sign videos ([arXiv 2511.19907](https://arxiv.org/pdf/2511.19907); snippet).
- **Online CSLR (Zuo et al., EMNLP 2024)** [ABL]. Segment continuous video into pseudo-isolated signs and augment them with window shifts: the reverse direction, continuous → isolated ([arXiv 2401.05336](https://arxiv.org/abs/2401.05336); snippet).
- **Outer CutMix** [COMP]. See Q3; fingerspelling sequence splicing ([repo](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)).
- **Text-side augmentation** [PUB, as cited]. Rule-based pseudo-glosses from text (Moryossef et al. 2021); GPT-4o text-to-gloss (Abdullah et al. 2025); cross-modality augmentation (Ye et al. 2023). All cited in [arXiv 2606.11925](https://arxiv.org/html/2606.11925).

### Inferences
- For an *isolated* classifier these transfer as:
  - **context padding**: prepend or append a fragment of another sign, or a rest/transition pose, then keep the original label;
  - **background-sign insertion** at the clip edges;
  - **realistic lead-in/lead-out**.
- These mimic loose segmentation in real-world clips. SMPL-X makes the transition synthesis possible (interpolate body pose between the end of one clip and the start of the next).

### Gaps
- No isolated-SLR ablation of "neighbouring-sign context padding" found.
- BRAID, PoseStitch and Walsh numbers are second-hand (cited by 2606.11925 or snippets).

---

## Q6. Self-supervised / contrastive SLR pretraining view sets

### Takeaway
- Masked modelling dominates SLR self-supervision: SignBERT(+), BEST, SHuBERT. Its "views" are joint, frame, clip or stream masks.
- The contrastive SLR method (Zhao et al. 2024) uses two views built from random combinations of rotation, scale, joint mask and flip, plus temporal crop and resample. The same parameters apply to hand and trunk within a view. It has no per-augmentation ablation.
- Pure geometric-invariance contrastive views did not learn sign semantics in OpenHands (prior note).

### Cited Findings
- **Zhao, Zhou, Hu, Wang, Li (arXiv 2406.10501, 2024)** [PUB]. Spatial: rotation, scale, joint mask and random flip, combined at random. Temporal: crop from [αT, T] and resample to 64. Parameter values not given; no augmentation ablation ([arXiv 2406.10501](https://arxiv.org/html/2406.10501v1)).
- **SignBERT+ masking** [ABL]. Ratio 40% and clip span ≤8 are best (prior note; [arXiv 2305.04868](https://arxiv.org/abs/2305.04868)).
- **BEST** [PUB]. Masked hand/body pose recovery over discretised pose tokens ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/25470/25242)).
- **SHuBERT** [PUB]. Masked multi-stream (hand, face, body) cluster prediction ([arXiv 2411.16765](https://arxiv.org/abs/2411.16765)).
- **OpenHands contrastive** [ABL-negative]. Shear, scale and rotation positive pairs gave no fine-tuning gain on INCLUDE (prior note; [arXiv 2110.05877](https://arxiv.org/abs/2110.05877)).
- **Action-recognition self-supervised sets SLR borrows** [ABL] (prior note):
  - AimCLR: shear ±0.5, crop, flip, rotation 30°, axis mask, noise, blur.
  - AS-CAL: channel mask collapses to 3.9%.
  - STARS: axis mask −3.3.
  - Sources: [arXiv 2112.03590](https://arxiv.org/abs/2112.03590), [arXiv 2008.00188](https://arxiv.org/abs/2008.00188), [arXiv 2407.10935](https://arxiv.org/abs/2407.10935).

### Inferences
- SLR self-supervision views add little beyond the supervised augmentation list. The novel "views" are *structured masks* (per stream, per finger, per clip). KineticAugment can generate these as realistic MediaPipe-style misses rather than zeros.

### Gaps
- No information found on MASA or SignCL view construction. MoGloss (arXiv 2611.25333) and "Scaling up Multimodal Pre-training" (arXiv 2408.08544) surfaced but were not read.

---

### Consolidated glossary list (distinct entries found this session, beyond the prior note)
Tags: [COMP] = Kaggle/practitioner, [ABL] = published with ablation, [PUB] = published without ablation.

**Spatial**
1. SpatialAffine with the strong MediaPipe range: ±30°, scale 0.7–1.3, shear ±0.2, shift ±0.15 [COMP]
2. SpatialAffineCone: time-varying affine drift [COMP]
3. Per-part shift-scale-rotate (hand, lips, body separately) [COMP]
4. Finger-tree rotate [COMP]
5. Elbow-only rotation, shown safest in SLT [ABL]
6. Shear in degrees ±4.5–6° [ABL]
7. Pixel Gaussian noise σ 1.5 px [ABL]
8. Class-conditional flip (skip non-mirror-safe glosses) [ABL]

**Dropout and masking**

9. FingersDrop in temporal windows [COMP]
10. HandDrop [COMP]
11. FaceDrop [COMP]
12. PoseDrop [COMP]
13. SpatialMask, a relative 5–10% box [COMP]
14. Landmark-axis "time masking" (keypoint-group drop) [COMP]

**Temporal**

15. Multi-scale TemporalMask: 1×20–40%, 2–3×10–20%, 4–5×5–10% [COMP]
16. DynamicResample, local tempo jitter [COMP]
17. TimeShift [COMP]
18. TemporalCut (segment deletion) [COMP, RISKY]
19. Global resample 0.3–2.0 [COMP]
20. Speed Up (every 2nd frame) [ABL]
21. Slow Down (frame repeat) [ABL]
22. Random Drop 10% [ABL]
23. Random Add 30% [ABL]
24. Random Boundary Shift, expand-only [ABL]
25. Pseudo-segment window shift [ABL]

**Mixing and regularisation**

26. Outer CutMix, same signer with label concatenation [COMP]
27. Same-class part replacement [COMP]
28. Mixup (CNN only) [COMP]
29. CutMix + MixUp on transformers [ABL]
30. Decoder input masking [COMP]
31. Very high label smoothing (0.5–0.7) [COMP]
32. Confusable-pair weighted CE [COMP]

**Continuous and stitching**

33. LLM-guided gloss-clip stitching with realistic gap budget [ABL]
34. Skeleton stitching [ABL, as cited]
35. Co-articulatory inpainted transitions [PUB]

**Detector-noise analogues (RGB degradation re-run through MediaPipe)**

36. Colour jitter
37. Salt-and-pepper noise
38. Sharpness change
39. Random erasing (occluder)
40. JPEG compression
41. Downscale

(36–41 are [ABL] in RGB.)

**Pre-processing**

42. Missing-keypoint gap interpolation ≤2 frames [ABL]
