# Mapping 351 augmentations for signing and daily living

This glossary lists **351 distinct augmentations in 20 families** that might raise accuracy for two classifiers: the sign language recognition (SLR) classifier that reads raw MediaPipe Holistic landmarks as a time series, and an activities-of-daily-living (ADL) classifier for ETRI-Activity3D's 55 elderly-care classes. The evidence is uneven, and most of the list is deliberately speculative. Measured gains cluster in six places. **Global speed resampling** is the strongest single pose augmentation (removing it cost 15.65 points on WLASL100 ([Laines 2023][laines])). **Structured dropout and masking** was named the most important augmentation by the Kaggle fingerspelling winner ([Henkel][henkel]) and matches how MediaPipe fails: hands go missing in 8–11% of frames against 0.005% for the body ([De Coster 2023][decoster]). **View coverage** lifted unseen-signer front-view accuracy from 0.14 to 0.43 with multi-view avatar data ([NGT200][ngt200]) and gave ElderSim's largest skeleton gain on ETRI (+2.96, cross-view) ([ElderSim][eldersim]). **Temporal crop, resampling and learned temporal transforms** add 1.6 to 5.7 points in NTU→ETRI-style cross-dataset tests ([Recover-and-resample][rnr]). **External data** works: synthetic elderly data on ETRI, and multilingual pose pretraining (+14–24 points for a low-resource sign language) ([Ingimundarson 2026][ingimundarson]). **Class-conditional motion generation** helps in low-data regimes (+4 to +23 points) and can hurt at full data ([Dong 2026][dong26]; [KineMIC][kinemic]). Almost every edit that uses the SMPL-X fit in a linguistically, clinically or physically meaningful way (forehead lowering, weak drop, tremor, stoop, contact locking, grasp swap, physics) has no recognition test at all. Those entries are kept, labelled speculative, and given the gate they need. **29 entries are already implemented in whole or part.** The anti-pattern list at the end matters as much as the glossary: rotation at scale, shoulder and wrist rotation, unconditional flipping, temporal crops on isolated signs, heavy noise, reversal and text-only generated motion have all measurably hurt someone.

## How to read the glossary

**What an entry is.** Each row is one augmentation: a change to the training data, the labels or the training procedure that might improve a classifier. True duplicates across the six research notes and the earlier reports were merged into one row, and practitioner variants of the same operation are cited as evidence for that row rather than listed again. Families were chosen by mechanism, not by evidence.

**Columns.** *ID* is stable (family letter plus number). *Dom* is the domain the entry is meant for: SLR, ADL or both. *What it does* and *Why it might help* are one line each. *Evidence* carries one label and the best number found. *Label risk and gate* says when the edit can change the class and what check or allow-list prevents it. *Pipeline mapping* says where it would live in KineticAugment. *Amb.* is ambition: low (a day or two on existing machinery), med (new component), high (new model, data or weeks of work), moon (research project with real risk of failure).

**Evidence labels.**

| Label | Meaning |
|---|---|
| **ABL** | Published with an ablation that isolates the effect. The task may differ (RGB, translation BLEU, 3D lifting MPJPE, IMU HAR); the cell says which. |
| **PUB** | Published (paper, dataset or linguistic study) with no isolated recognition effect, or with numbers this research pass could not retrieve. |
| **PRAC** | Practitioner trick: Kaggle solutions, toolbox defaults, public code. |
| **SPEC** | Speculative: our own reasoning, mechanistically plausible for a landmark classifier, no source applies it this way. |

"(summary)" means only an abstract or search summary was seen. "(not re-verified)" means a well-known arXiv ID was cited from memory by the notes and not opened in this pass. Single geometric augmentations on 100-class sign benchmarks sit inside run-to-run noise ([Woods & Rana 2023][woods]), so small ABL numbers below are hints, not rankings.

**Status tags.** **IMPL** marks an augmentation implemented in the repo, according to [Augmentation_Ranges.md](../../Augmentation_Ranges.md), [Week5_Face_Finger_Augmentations.md](../../Week5_Face_Finger_Augmentations.md) and the [augmentations index](../../../src/kinetic_augment/augmentations/index.md). **PART** marks a close variant, a disabled range or a component that exists. Generator entries in family Z are not tagged: the generate-check-fix loop exists, but which conditioning the shipped generator supports was not checked for this glossary.

**Pipeline mapping codes.** **SX**: an edit on the fitted SMPL-X body, MANO hands or face/jaw before readback. **LM**: landmark-space, after readback. **CAM**: virtual camera and projection. **TR**: training loop, loss or sampler. **GEN**: a generator, run through the generate-check-fix loop. **EXT**: external data, another estimator or a renderer. The downstream classifier does no shoulder centring or scaling, so CAM-level edits (translation, scale, aspect ratio) reach it directly, unlike in the normalised pipelines most papers use.

## What to try first

The two lists below rank by strength of evidence, cost and label safety for this project's classifier. Several build on implemented entries; those are named so the next step is a widening or a fix, not a rebuild.

### Sign language recognition: twelve entries

| Rank | Entries | Why first |
|---|---|---|
| 1 | D-05 windowed finger dropout, D-06 whole-stream drop | Named among the most important augmentations by the fingerspelling winner ([Henkel][henkel]); matches MediaPipe's subset-at-once failure ([De Coster 2023][decoster]); landmark-only, no meaning change. |
| 2 | D-02 bursty hand dropout, D-03 speed-conditioned dropout | Extend the implemented D-01. Dropout pattern moved accuracy by 40 points at equal rate ([SHARDeg][shardeg]); blur makes MediaPipe miss at least half the hands ([Pu 2023][pu23]). |
| 3 | D-09 multi-scale temporal masking | Used by both top Kaggle sign solutions ([Henkel][henkel]; [GISLR 2nd][gislr2]). |
| 4 | H-03, H-04, H-05 guarded, selection-aware finger noise | A fix, not a new idea: the implemented finger augmentations change the handshape signature in 8.2% and 11.2% of runs ([Week 5](../../Week5_Face_Finger_Augmentations.md)). |
| 5 | M-08 same-class part replacement | Top-placed GISLR practice ([GISLR 2nd][gislr2]); the SMPL-X fit makes it anatomically clean. |
| 6 | G-02 wide-yaw arm, G-06 perspective cameras | Multi-view training raised unseen-signer accuracy 0.14→0.43 ([NGT200][ngt200]); Deaf viewers lose nothing to 45° ([Watkins 2024][watkins24]). |
| 7 | G-10 strong 2D affine on the output, F-10 empirical framing | The classifier reads raw coordinates; normalisation (which it lacks) is worth 7 points on MediaPipe input ([De Coster 2023][decoster]). Keep rotation small (G-11). |
| 8 | R-04 phonology heads with R-03 phonology filter | Phonology heads added 3–9 points on WLASL ([Kezar 2023][kezar]) and make every hand edit checkable. |
| 9 | M-10, M-11 gloss-embedding mixup and language-aware smoothing | +2.64 combined on WLASL ([NLA-SLR][nlaslr]). |
| 10 | Z-07 small label-conditioned generator with R-05 pretrain-then-fine-tune | +0.7 to +9 points on three sign datasets ([HandCraft][handcraft]); mixing synthetic with real hurt where pretraining helped ([Walsh PDF][walshpdf]). |
| 11 | X-01 multilingual pretraining through the round trip | +14–24 points for a low-resource language ([Ingimundarson 2026][ingimundarson]); the SMPL-X round trip puts every language in one landmark distribution. |
| 12 | T-04 frame-duplication slow-down, T-06 expand-only boundary shift | Small but measured and label-safe ([Kvanchiani][kvanchiani]). |

### ADL recognition on ETRI-Activity3D: twelve entries

| Rank | Entries | Why first |
|---|---|---|
| 1 | T-07 crop-resize at ratio 0.7–1.0, T-09 uniform segment sampling | Best cheap cross-dataset gains; ratio 0.7–1.0 beat wider crops ([Recover-and-resample][rnr]). |
| 2 | T-11 recover-and-resample | +5.7 average cross-dataset, NTU→ETRI 54.9→58.4 ([Recover-and-resample][rnr]). |
| 3 | Z-01 ElderSim / KIST SynADL skeletons | The only synthetic set with ETRI's exact classes; +0.2 to +3.0 in-domain skeleton gains ([ElderSim][eldersim]). |
| 4 | G-04 robot-height and G-05 surveillance cameras | Cross-view was ElderSim's largest skeleton gain ([ElderSim][eldersim]); unseen-view +15 points in RGB ([SURREACT][surreact]). |
| 5 | M-07 Skeleton-CutMix cross-age bone exchange | Over 3% on NTU↔ETRI cross-age and cross-dataset ([Skeleton-CutMix][skcutmix]). |
| 6 | E-01 small Gaussian joint jitter | Helped every model on every dataset in one study ([Xin 2024][xin24]). |
| 7 | G-01 yaw and G-22 mirror (both IMPL) | Keep on for ADL; flip was the best single SSL augmentation ([STARS][stars]); yaw keeps gravity. |
| 8 | D-11 tube masking, D-12 empirical per-joint masking | Real occluders persist; tube masking beat random masking by 3.6 points ([Skeleton2vec][skeleton2vec]). |
| 9 | Z-05, Z-06 text-to-motion for rare classes, gated by R-01 | +20 to +23 points few-shot ([KineMIC][kinemic]); text-only motion also hurt one HAR dataset by 18 points ([Leng 2025][leng25]), so gate and cap it. |
| 10 | T-19 elderly-biased speed | Elderly subjects move slower in ETRI ([ETRI-Activity3D][etri]); nearly free. |
| 11 | O-01, O-02 contact-window and hand-to-face locks | No evidence of gain; they stop arm edits from turning "drink" into "wave near face" and unlock the rest of families K and A for ADL ([object report](Object%20handling%20for%20ADL%20augmentation.md)). |
| 12 | R-10 multi-clip test-time augmentation | +6 points on one transfer direction, −1.6 on another ([Recover-and-resample][rnr]); cheap to test. |


## The glossary

### G. Global geometry and camera (22 entries)

Rigid and camera-level edits cannot move a phonological parameter or break an object contact, because the whole scene moves together. Their ceiling is usefulness, not safety: single geometric augmentations buy about a point at most on sign benchmarks, and rotation has hurt at scale. For ADL the extra constraint is gravity: yaw is safe, body pitch and roll are not.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| G-01 | View yaw (**IMPL**) | both | Rotates the fitted scene about the vertical axis before projection (±25° in week-4 profiles). | A raw-coordinate classifier treats every camera angle as new data. | **ABL**: ±20° gave +1.46 WLASL, +1.29 MSASL ([Spoken2Sign][spoken2sign]); 0° vs 45° no accuracy loss for Deaf viewers ([Watkins 2024][watkins24]); yaw helped NTU-60 ([Xin 2024][xin24]). | Low; yaw keeps gravity. | CAM: `scene.view` | low |
| G-02 | Wide-yaw ablation arm | both | Extends yaw to ±45° (SLR) or a full circle (ADL) as a separate experiment arm. | Single-view 2D models lose over half their accuracy on ±25° views. | **ABL**: front-view top-1 0.14→0.43 with 3-view avatar data ([NGT200][ngt200]); unseen-view 53.6→69.0% in RGB ([SURREACT][surreact]). | Low to 45° for human viewers; gains may not show on frontal test sets. | CAM: widen `scene.view` | low |
| G-03 | Camera pitch (**IMPL**) | both | Tilts the virtual camera up or down (±6°). | Webcams, phones and robots sit above or below the subject. | **PUB**: "a few degrees"; no human pitch data ([tolerance report](Sign%20augmentation%20tolerance%20evidence.md)). | Low as a camera move (body pitch is G-19). | CAM: `scene.view` | low |
| G-04 | Robot-height camera sampling | ADL | Places the camera on a circle at 0.7–1.2 m with ~36° spacing, as in ElderSim's robot views. | ETRI was filmed from robot viewpoints; sampling the real rig beats generic rotation. | **ABL**: cross-view ST-GCN 77.88→80.84 with ElderSim data ([ElderSim][eldersim]). | Low. | CAM: new height/azimuth sampler | low |
| G-05 | Surveillance camera | ADL | Camera at 1.5–2.2 m in a room corner with steep downward tilt. | Home monitoring mounts cameras high; legs foreshorten. | **ABL** as part of the ElderSim mix ([ElderSim][eldersim]). | Low; check lying classes under steep views. | CAM | low |
| G-06 | Perspective cameras with random intrinsics | both | Re-projects 3D landmarks with sampled focal length and distance instead of weak perspective. | Near wide-angle phones enlarge near hands; 2D affine edits cannot foreshorten. | **SPEC**; a 2D perspective proxy gave +1.50 ([SPOTER][spoter]). | Low. | CAM: replace the weak-perspective camera | med |
| G-07 | 2D perspective warp | SLR | Random four-corner perspective on projected landmarks (0–10%). | Cheap proxy for G-06. | **ABL**: +1.50 WLASL100 ([SPOTER][spoter]); neutral in pose translation ([Železný 2025][zelezny]). | Low. | LM | low |
| G-08 | Whole-scene scale (**IMPL**) | both | Scales the scene 0.75–1.25 (camera distance). | Distance to camera varies; the classifier does not normalise scale. | **PRAC**: 0.8–1.2 ([GISLR 2nd][gislr2]), 0.7–1.3 ([Henkel][henkel]); within noise up to ±0.32 ([Woods & Rana][woods]); range 0.8–2.0 hurt MSR Action3D ([Xin 2024][xin24]). | Low if isotropic. | CAM: `scene.scale` | low |
| G-09 | Uncentre (**IMPL**) | both | Translates the subject in the frame (±0.125), hands kept in frame. | No shoulder centring in the classifier. | **PRAC**: ±0.1 ([GISLR 2nd][gislr2]); **ABL** translation helped NTU-60 ([Xin 2024][xin24]). | Low. | CAM: `scene.uncentre` | low |
| G-10 | Strong 2D affine | both | Kaggle range on projected output: rotation ±30°, scale 0.7–1.3, shear ±0.2, shift ±0.15, p 0.75. | Most aggressive published range for MediaPipe input. | **PRAC** ([Henkel][henkel]); no ablation published. | Rotation part has hurt at scale (G-11); sweep, do not copy. | LM | low |
| G-11 | In-plane rotation / camera roll (PART) | both | Rotates landmarks about the image centre. | Tilted phones and mounts. | **ABL**, mixed: +2.27 ([SPOTER][spoter]); no effect 1–32° ([Woods & Rana][woods]); worst single augmentation in pose translation, BLEU-4 2.17→1.61 ([Železný 2025][zelezny]). | Excluded from week-4 profiles; ADL roll changes apparent gravity. | LM: registry `extrinsic` rotation | low |
| G-12 | Small 2D shear | SLR | Shear of ±4.5–6° on projected output only. | Imitates perspective cheaply. | **ABL**: kept in the final pose-translation set (2.20 vs 2.17) ([Železný 2025][zelezny]); +4.6 on a 20-class task ([Algafri 2025][algafri]); hurt SSL KNN 83.2 vs 84.5 ([STARS][stars]). | Never in 3D (distorts bones). | LM | low |
| G-13 | Squeeze | SLR | Anisotropic horizontal scale, 0–15% per side. | Body-width and camera-aspect variation. | **ABL**: +1.88 WLASL100 ([SPOTER][spoter]). | Low. | LM | low |
| G-14 | Smooth camera drift | both | Interpolates between two random camera poses (or affines) across 6–7 windows of the clip. | Handheld and robot cameras move during a clip. | **PRAC**: `SpatialAffineCone`, defined but not enabled ([Henkel][henkel]). | Slow drift is safe; for ADL it can mimic locomotion. | CAM: per-frame camera track | med |
| G-15 | Handheld shake | SLR | Adds a 1–5 Hz global translation, rotation and scale track. | Phone signing. | **SPEC**. | Low. | CAM / LM | low |
| G-16 | Moving robot camera | ADL | The camera approaches or orbits the subject during the clip. | ETRI is a robot dataset and deployed robots move. | **SPEC**. | Medium: confounds root motion with walking classes. | CAM | med |
| G-17 | Lens distortion | both | Radial (barrel, pincushion, fisheye) distortion of projected x,y. | Wide-angle home cameras and phone front cameras. | **SPEC**; no landmark study found. | Low; strongest at frame edges. | CAM | low |
| G-18 | Rolling-shutter skew | SLR | Shifts x by row position times horizontal velocity. | Fast hands shear in phone video. | **SPEC**. | Low. | LM | med |
| G-19 | Body pitch and roll | ADL | Full 3D rotation of the body (PYSKL draws up to 0.3 rad per axis). | Standard HAR toolbox augmentation. | **ABL** (SSL KNN): rotation 84.8 vs 84.5 ([STARS][stars]); toolbox default ([PYSKL][pyskl]). | High: gravity separates lie, sit, fall and stand; keep tiny or use camera moves. | SX global orientation | low |
| G-20 | Learned view sampler | ADL | Trains a view-adaptation module and samples its learned rotations as augmentation instead of canonicalising. | The classifier is fixed to raw coordinates, so view priors must come through data. | **ABL** for the canonicaliser in the original papers (not re-verified) ([VA-LSTM][valstm]). | Low. | TR + CAM | high |
| G-21 | Device camera presets | SLR | Samples rigs: laptop webcam below the face, phone selfie at arm's length, tripod front view. | Real users sign to phones and laptops. | **SPEC**, informed by a one-handed selfie corpus ([Isharah-Selfie][isharah]). | Near cameras push hands to the frame edge. | CAM | med |
| G-22 | Mirror with left/right swap (**IMPL**) | both | Reflects the body, swaps MANO hands, mirrors the 478 face points and blendshapes, p 0.5. | Left-handed signers (~7%) and left-handed daily activity. | **ABL**, mixed: −1.3 WLASL in RGB ([Kvanchiani][kvanchiani]); −0.69 when removed from pose WLASL100 ([Laines 2023][laines]); best single SSL augmentation, 85.0 vs 84.5 ([STARS][stars]); flipped left-handers 76.0 vs 76.1 ([Shi 2023][shi23]). | SLR: per-sign blacklist (`configs/mirror_blacklist.yaml`: LEFT, RIGHT, HEART-type). ADL: relabel side-specific classes if any. | SX + LM: `scene.mirror` | low |

### F. Coordinate format and framing (11 entries)

These exist because the classifier reads normalised image coordinates and unnormalised pixel coordinates with no centring. Framing, aspect ratio and missing-value conventions change the input directly, and normalising them away (which this classifier does not do) is worth 7–15 points on MediaPipe input ([De Coster 2023][decoster]). Almost nothing here has been ablated.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| F-01 | Virtual crop and zoom | both | Chooses a sub-rectangle (or pads outward), renormalises, and marks joints outside [0,1]. | Every framing choice changes raw coordinates. | **SPEC**; cropping was the worst corruption for 3D lifting (MPJPE 118.08 vs 100.50) ([TAGN][tagn]). | Never crop the dominant hand away for long. | CAM + LM | low |
| F-02 | Aspect ratio and letterbox | both | Converts 16:9 to 4:3, 9:16 or 1:1, with or without bars. | x and y normalise differently, so a vertical phone video is an anisotropic scale. | **SPEC**. | Low. | LM | low |
| F-03 | Truncation | both | Crops at the waist or cuts hands off at the bottom edge; ADL: subject partly out of frame. | Hands leaving the frame are a real dropout source. | **PUB**: truncation is a training corruption in UPose3D ([UPose3D][upose3d]). | SLR: keep the sign core in frame. | CAM + LM | low |
| F-04 | Out-of-frame extrapolation | both | Keeps extrapolated or frozen coordinates with low visibility for off-screen joints instead of NaN. | MediaPipe Pose guesses off-screen joints rather than dropping them. | **SPEC**. | Low. | LM | low |
| F-05 | Selfie-mirror convention | both | Flips x as 1−x with or without swapping handedness labels. | MediaPipe assumes mirrored input for handedness; pipelines differ. | **PUB**: documented convention ([MediaPipe Hands docs][mpdocs]). | Not a semantic mirror; use only if deployment pipelines vary. | LM | low |
| F-06 | z rescale, offset and dropout | both | Multiplies relative z by a random factor, adds per-subset offsets, or zeroes z. | z is MediaPipe's weakest axis. | **ABL**-adjacent: MediaPipe 3D 45.26% vs 2D 45.70% ([De Coster 2023][decoster]); depth-enhanced tracking was spatially more accurate ([Amprimo 2023][amprimo]). | Low. | LM | low |
| F-07 | Denormalisation mismatch | both | Applies a random anisotropic scale to the unnormalised stream only. | Pipelines use wrong width or height. | **SPEC**. | Low. | LM | low |
| F-08 | Precision loss | both | Rounds to float16 or three decimals. | Storage formats truncate. | **SPEC**. | Low. | LM | low |
| F-09 | Stream-decoupled draws | both | Gives the normalised and unnormalised streams partly independent geometric draws. | Stops the classifier relying on their exact relation. | **SPEC**. | May remove a real cue; ablate. | LM | med |
| F-10 | Empirical framing prior | both | Samples translation and scale from the measured shoulder centre and width distribution of the target data. | Uniform ranges waste samples on framings that never occur. | **SPEC**; framing nuisance is worth 7–15 points when normalised away ([De Coster 2023][decoster]). | Low. | CAM: sampler for `scene.scale` and `scene.uncentre` | low |
| F-11 | Missing-value encoding mix (PART) | both | Trains on NaN, zero, last-value hold, linear and spline fill. | Removes dependence on one preprocessing choice. | **ABL**: imputation 47.08→48.15% ([De Coster 2023][decoster]); interpolation helps some models and hurts DeGCN under random drop ([SHARDeg][shardeg]). | Low. | LM: fill modes none/hold/interpolate in `timing.py` | low |

### B. Body proportion and shape (7 entries)

The project has already scrapped body-shape augmentation for SLR: between-signer proportion spread in its MediaPipe data (2.9–5.7%) sits at the noise floor ([Augmentation_Ranges.md](../../Augmentation_Ranges.md)). The family stays short. ADL has a better case, because elderly bodies and furniture-relative reach differ more.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| B-01 | Limb-length scaling (**IMPL**) | both | Scales arm bones ±7% and retargets wrists. | Between-person proportions. | **SPEC** for SLR (spread at noise floor) ([Ranges](../../Augmentation_Ranges.md)); bone scaling is a cross-dataset HAR baseline, numbers not extracted ([Recover-and-resample][rnr]). | Low with wrist retargeting. | SX: `body.limb_length_scaling` (opt-in) | low |
| B-02 | Body-shape bank retargeting | both | Re-poses the clip onto sampled SMPL-X betas (BEDLAM/AGORA-like, with an elderly prior for ADL) and re-solves contacts. | Covers stature and girth the training set lacks. | **PUB**: shape variation is part of SURREACT ([SURREACT][surreact]); BEDLAM's value is shown for pose estimation, not recognition ([BEDLAM][bedlam]). | Low if contacts re-solved. | SX betas + IK | med |
| B-03 | Torso breadth and length | both | Changes shoulder width and torso length while hands keep body-relative targets. | Without shoulder normalisation, shoulder width sets the scale hands are read against. | **SPEC**. | Low. | SX | low |
| B-04 | Hand proportions | both | Varies MANO finger length and palm width. | Hand size differs between people. | **SPEC**; measure the spread first ([Week 5](../../Week5_Face_Finger_Augmentations.md)). | May sit below noise. | SX MANO betas | low |
| B-05 | Head and face proportions | SLR | Varies face shape, head size and neck length. | Face-anchored locations are read against the face; identity is a shortcut. | **PUB** (summary): synthetic identities in SignNet-1M ([SignNet-1M][signnet]). | Keep hand-to-face contacts. | SX face shape | low |
| B-06 | Girth-driven rest pose | ADL | Raises rest arm abduction and hip width with body girth. | Larger bodies cannot rest arms flat at the sides. | **SPEC**. | Low. | SX | med |
| B-07 | Stature with fixed world targets | ADL | Changes stature but keeps reach targets (tables, shelves) at world heights. | A shorter person reaches the same counter with a different arm. | **SPEC**. | Low. | SX + IK + floor and table planes | med |

### K. Arm, torso and posture kinematics (13 entries)

Arm edits are where SLR meaning and ADL contacts are most at risk. The one clean ablation says the elbow is safe and the shoulder and wrist are not ([Železný 2025][zelezny]). For ADL, every entry here needs the contact locks in family O first.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| K-01 | Coupled arm-joint noise (**IMPL**) | both | Per-clip correlated rotations: shoulder and wrist σ 2.5° (cap 5°), elbow σ 4.75° (cap 9.5°). | Arm geometry varies between people. | **ABL**: arm rotation ±4° gave +2.27 WLASL100 ([SPOTER][spoter]); elbow helped (2.28 vs 2.17 BLEU-4), wrist lowered BLEU-1 ([Železný 2025][zelezny]). | SLR: shoulder and wrist move location and orientation, keep small. ADL: lock hands in contact (O-01). | SX: `body.joint_coupled_noise` | low |
| K-02 | SPOTER-style arm rotation (**IMPL**) | both | Independent per-joint rotation with p 0.3. | Literature form of K-01. | **ABL** as K-01 ([SPOTER][spoter]). | As K-01. | SX: `body.tier1_arm_joints` (off) | low |
| K-03 | Movement-size scaling (**IMPL**) | SLR | Scales hand paths about the sign centroid, 0.8–1.2. | Registers and signer style shrink or enlarge movement. | **PUB** linguistics: whisper reduces and shout enlarges movement ([Crasborn 2001][crasborn]). | Path-shape contrasts at the extremes. | SX: `body.movement_size` | low |
| K-04 | Location jitter (**IMPL**) | SLR | Per-clip hand-target offset σ 12.5 mm, cap 25 mm, re-solved by IK. | Signers' own repetitions spread 11–59 mm. | **PUB** production data ([Tyrone & Mauk 2010][tm10]). | Location minimal pairs; contact signs. | SX: `body.location_jitter` | low |
| K-05 | Low-pass location drift | SLR | Adds a slow (<1 Hz) wander on top of K-04's constant offset. | Real offsets are not constant across a clip. | **SPEC**. | As K-04, checked per frame. | SX + IK | low |
| K-06 | Elbow swivel | both | Rotates the arm plane about the shoulder–wrist axis with the hand's world pose fixed. | Moves only the elbow landmark, which varies a lot between people. | **SPEC**; the swivel parameter already exists in `arm_ik.py`. | Very low: the hand is untouched. | SX: arm IK swivel | low |
| K-07 | Torso lean | both | Constant per-clip forward or side lean, hand targets re-solved. | Posture style; slumped vs upright. | **SPEC**. | ADL bend-over and pick-up classes; SLR body lean can be prosodic. | SX spine + IK | low |
| K-08 | Torso twist | both | Constant pelvis-to-shoulder yaw offset. | People face the camera with shoulders or hips. | **SPEC**. | Low. | SX | low |
| K-09 | Shoulder elevation | both | Small constant collar raise or protraction. | Tension and posture style. | **SPEC**. | SLR shrugs can be non-manual signals; keep constant and small. | SX collar joints | low |
| K-10 | Lower-body pose noise | ADL | Varies stance width, knee bend and foot placement. | Leg landmarks are visible in ADL and vary by person. | **SPEC**. | Posture and locomotion classes. | SX legs | low |
| K-11 | Gait parameter jitter | ADL | Varies stride length, cadence and arm swing in walking segments. | Gait style varies with age and person. | **SPEC**. | Low for walking classes. | SX + timing | med |
| K-12 | Rest-pose variation | both | Changes where hands rest before and after the action (lap, sides, clasped). | Lead-in and lead-out frames differ by signer and recording protocol. | **SPEC**. | Edit boundary frames only. | SX + Q-06 transitions | low |
| K-13 | Spatial graph blur | ADL | Smooths coordinates across adjacent joints. | Spatial analogue of temporal blur; damps single-joint errors. | **SPEC**. | Erases finger detail; body joints only. | LM | low |


### H. Hands and fingers (13 entries)

Handshape is perceived categorically and is where Deaf viewers misperceive most, so hand edits need a guard more than a range. MediaPipe already errs by about 11° per finger joint (27° at the thumb MCP) ([PMC11858933][mperr]), so small per-joint noise adds little unless it is correlated over time. No source gives within-category finger spreads in degrees; every range here is a design inference.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| H-01 | Coupled finger flexion noise (**IMPL**) | both | One per-clip MCP/PIP offset per finger, neighbours correlated 0.5, DIP = 0.667 × PIP. | Same handshape, different hands. | **SPEC**: no published range; changes the handshape signature in 8.2% of runs ([Week 5](../../Week5_Face_Finger_Augmentations.md)). | Needs the signature guard (Week 5 fix F2). | SX: `fingers.joint_coupled_noise` | low |
| H-02 | Handshape-preserving jitter (**IMPL**) | SLR | Three-axis per-joint jitter with a class-threshold guard. | Within-category handshape spread. | **PRAC** precedent: "finger-tree rotate", angle unpublished ([GISLR 2nd][gislr2]); project: 11.2% signature change through a guard blind spot, 13% silent no-ops ([Week 5](../../Week5_Face_Finger_Augmentations.md)). | Add the clip-level signature check (fix F1). | SX: `fingers.handshape_jitter` | low |
| H-03 | Selection-aware, margin-capped finger noise | SLR | Non-selected fingers σ 10° (cap 20°), selected σ 3° (cap 6°), capped by distance to the nearest class boundary; ASL-LEX decides selection. | Puts noise where signers vary and keeps it off contrastive joints. | **SPEC** on production data: non-selected fingers and the thumb coarticulate, selected fingers resist ([de Meijer 2017][demeijer]; [Keane 2015][keane]); per-sign finger coding ([Sehyr 2021][sehyr]). | Target 0% signature change; redraw at half σ on rejection. | SX MANO + ASL-LEX join | med |
| H-04 | Thumb-class-aware jitter | SLR | Large thumb noise only for open, no-contact thumbs; small otherwise; guards thumb position against the index–pinky MCP line and palm plane. | The thumb moves most (12.4 mm tip shift today) and is checked least. | **SPEC**; thumb position and contact are coded contrasts ([Sehyr 2021][sehyr]). | A/S/E-type contrasts. | SX MANO CMC | med |
| H-05 | Hinge-correct PIP/DIP | both | Flexion-only PIP and DIP; DIP = 0.75 × PIP for index to ring, 0.57 × PIP for the pinky. | Removes impossible twist (up to 14.9° today). | **PUB** anatomy: in-vivo DIP/PIP ratios ([PeerJ 14051][dipratio]). | None. | SX MANO joint limits | low |
| H-06 | Spread jitter (PART) | SLR | MCP abduction noise, σ 4° where Spread is contrastive, 6° otherwise. | Spread coarticulates in natural signing. | **SPEC**; spread coarticulation in NGT ([de Meijer 2017][demeijer]). | V vs U-type contrasts. | SX: abduction axis of `handshape_jitter` | low |
| H-07 | Low-pass finger drift | both | Under 1 Hz within-clip finger wobble, up to half each finger's cap. | Handshapes are not frozen; coarticulation is systematic. | **SPEC**; coarticulation correlations of magnitude 0.48–0.86 ([Jerde 2003][jerde]). | Per-frame guard. | SX | low |
| H-08 | Palm-orientation jitter (PART) | SLR | Small pronation/supination and wrist flexion noise, at most ±4–5°. | Orientation varies slightly between signers. | **ABL** caution: wrist ±7.5° lowered BLEU-1 17.47→16.05 ([Železný 2025][zelezny]); fluent signers flip orientation in only 0.23–1.16% of imitations ([Shield & Meier 2018][shield18]). | TEMPORARY/TRAIN-type pairs; never flip. | SX wrist (inside K-01) | low |
| H-09 | Per-part hand affine | SLR | Shifts, scales and rotates only the hand landmarks. | Decouples hand detail from arm placement. | **PRAC** ([GISLR 2nd][gislr2]). | Hand-to-face location is phonemic; small shifts. | LM | low |
| H-10 | Relaxed-hand blend | both | Blends the MANO pose 10–20% toward a relaxed hand. | Learner laxness, tired or older hands. | **SPEC**; learner handshape errors are documented ([L2 review][l2tax], summary). | Class crossing; guard. | SX MANO | low |
| H-11 | Fingertip-path-preserving edit | SLR | Perturbs proximal finger joints and re-solves distal joints so fingertip paths stay fixed. | Viewers identify signs from fingertip motion; this varies the hand but keeps that cue. | **SPEC**; fingertip motion was necessary for identification in point-light studies ([Poizner 1981][poizner]). | Low by design. | SX finger IK | high |
| H-12 | Symmetric weak-hand copy | SLR | For symmetric two-handed signs, replaces the weak hand's finger pose with the mirrored dominant pose. | The weak hand is often tracked worse; both hands share handshape in symmetric signs. | **SPEC**; Battison's Symmetry Condition ([Napoli & Wu][napoli]). | ASL-LEX Sign Type symmetric or alternating only. | SX MANO | med |
| H-13 | Arthritic hand | both | Reduces finger range, adds slight ulnar drift, slows grasp opening. | Older residents and older signers. | **SPEC**; no clinical numbers sourced. | SLR handshape classes; ADL grasp classes. | SX MANO | med |

### N. Face, head and non-manuals (20 entries)

In a citation clip the mouth is lexical and carries almost all of the face's recognition value (adding the mouth raised DGS top-1 from 80.53 to 88.24) ([arXiv 2507.20884][dgsmouth]), while brows, eyes, blinks and head movement mark sentence-level grammar and are free to vary ([finger and face report](Finger%20and%20face%20augmentation%20evidence.md)). The implemented face augmentation is close to a no-op on the landmarks. No recognition study tests any non-manual overlay.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| N-01 | Expression jitter (**IMPL**) | SLR | Per-clip offsets on brow, eye and cheek blendshape scores, mapped to points by a per-clip ridge fit. | Signer style in the upper face. | Project: moves points 0.27–0.40 mm, below the clip's own 1.3 mm spread ([Week 5](../../Week5_Face_Finger_Augmentations.md)). | Mouth and jaw off. | SX/LM: `face.expression_jitter` | low |
| N-02 | Millimetre-scale upper-face edit | SLR | Pooled score-to-point map; brows ±2–3 mm, eyes and cheeks ±1.5–2 mm; symmetric offsets in logit space. | Makes the face edit register in landmarks. | **SPEC** anchored on brow peaks of +21% (yes/no) and −30% (wh) ([Weast 2008][weast]). | Exclusion list (HERE/NOT-HERE, affect lexemes). | LM face | low |
| N-03 | Yes/no brow-raise overlay | SLR | Raises the brows over a random sub-span. | Clips cut from sentences carry grammatical brows. | **SPEC**; [−wh] brow raise ([Wilbur & Patschke 1999][wilburpatschke]). | Low in citation clips. | LM face | low |
| N-04 | Wh-furrow overlay | SLR | Lowers and draws the brows together over a sub-span. | Same. | **SPEC** ([Weast 2008][weast]). | WH-signs habitually furrow; adding is safer than removing. | LM face | low |
| N-05 | Headshake overlay | SLR | Adds 2–4 Hz head yaw of 5–15° over a sub-span. | Negation is syntactic, not lexical. | **SPEC**; no negative sign requires a headshake ([Veinberg & Wilbur 1990][veinberg]). | Moves the face against the hands; gate head-located signs by hand-to-face distance; ablation arm only. | SX neck/head | med |
| N-06 | Headshake removal | SLR | Damps head-yaw oscillation on negative signs. | Same. | **SPEC** ([Veinberg & Wilbur 1990][veinberg]). | A domain shift: negative signs usually co-occur with it. | SX | med |
| N-07 | Head-nod overlay | SLR | Small head-pitch oscillation. | Affirmation and prosody. | **SPEC**. | As N-05. | SX | med |
| N-08 | Constant head-pose offset | both | Per-clip head yaw and pitch ±5° (±10° for signs not located on the head), roll ±3°. | Real between-person variation. | **SPEC** ([Week 5](../../Week5_Face_Finger_Augmentations.md) candidate). | Gate on `report.hand_face_cm_min`; ADL hand-to-mouth contacts. | SX neck/head | low |
| N-09 | Role-shift lean | SLR | Rotates spine and neck 5–15° in yaw or roll over a sub-span. | Narrative clips contain role shift. | **SPEC** (no source opened). | Low for citation forms. | SX | med |
| N-10 | Blink insertion and removal | SLR | Closes eyelid landmarks for 100–300 ms, or interpolates blinks out. | Blinks are optional prosodic boundary markers. | **SPEC** ([Wilbur 1994][wilbur94]); edit eyelid points, since the blink score is entangled with cheek motion ([arXiv 2601.08234][blinkent]). | Low. | LM face | low |
| N-11 | Gaze shift | SLR | Moves iris landmarks 5–10°, both eyes together. | Gaze varies between signers. | **SPEC**. | Directional verbs. | LM face | low |
| N-12 | Affective expression overlay | both | Low-weight smile, frown or surprise. | Affect is not perceived categorically by signers. | **SPEC** ([McCullough & Emmorey 2009][mccullough]). | Signs with lexical facial expression (UGLY). | LM face | low |
| N-13 | Lexical mouth protection (PART) | SLR | Freezes the mouth, or allows only sub-millimetre noise, on signs with mouth morphemes. | The mouth is lexical and the face's most useful channel. | **PUB**: NOT-YET (with TH) vs LATE ([How2Sign][how2sign]); mouth +7.7 top-1 ([arXiv 2507.20884][dgsmouth]). | This is the gate. | Mouth/jaw group off in every profile | low |
| N-14 | Mouth amplitude and timing (PART) | SLR | Scales mouth movement 0.8–1.2 about the clip's neutral and shifts it ±2 frames against the hands. | Mouth actions vary between signers. | **SPEC**; signer variation in mouth actions in a BSL corpus ([UCL corpus study][uclmouth]). | Ablation arm only; never across classes. | Range exists in the YAML, off | med |
| N-15 | Mouthing on/off | SLR | Generates viseme jaw sequences for the English word, or removes mouthing. | Mouthing accompanies 50–80% of manual signs in LSF. | **SPEC** ([PMC8185165][lsfmouth]). | Mouthing can disambiguate homophones; unsafe without sign-specific data. | GEN face | high |
| N-16 | Adverbial mouth-morpheme swap | SLR | Overlays MM, TH or CHA on verb clips. | Real verbs carry adverbial mouth morphemes. | **SPEC** ([Liddell 1980][liddell], content unverified). | Changes meaning beyond the gloss. | LM face | med |
| N-17 | Rate-linked non-manual shortening | SLR | Shortens brow and blink events when the clip is time-compressed. | Faster signing shortens non-manuals. | **SPEC** ([Wilbur 2009][wilbur09]). | Low. | LM + timing | low |
| N-18 | Upper-face transfer | SLR | Transfers brows, eyes and gaze from any clip at blend weight 0.3–1.0. | Removes signer-identity shortcuts in the face. | **PUB** precedent: face swapping with expression preserved improved Spanish ISLR ([Perea-Trigo 2024][perea]). | Upper face only; exclusion list. | LM face | med |
| N-19 | Jaw and chewing variation | ADL | Varies jaw amplitude and timing in eating and drinking windows. | Chewing and sipping are cues for eating classes when face landmarks exist. | **SPEC**. | The jaw is label-relevant here; small changes only. | SX jaw | med |
| N-20 | Head direction for attention classes | ADL | Small head yaw and pitch offsets in watching, reading and phone classes. | People look at screens and books from different angles. | **SPEC**. | High: head direction is part of some labels; keep small. | SX head | low |

### P. Sign phonology and sociolinguistic variation (29 entries)

This family is unique to KineticAugment: each entry models variation that linguists have documented in real signing, implemented as a gated SMPL-X edit. **No recognition paper tests any of them.** The phenomena are cited; the edits, magnitudes and gates are inferences. ASL-LEX 2.0 fields (major and minor location, sign type, selected fingers, thumb position, repeated movement) supply the per-sign permission masks ([Sehyr 2021][sehyr]), and the Sem-Lex phonology classifier can check the result ([Sem-Lex][semlex]).

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| P-01 | Directional forehead lowering | SLR | Lowers forehead-located hand targets 10–40 mm, downward only, stopping above the eye; re-solves IK. | The best-documented location variant in ASL. | **PUB**: ~2,900 tokens, 200+ signers ([Lucas 2002][lucas02]); long downward tails at the forehead only ([Russell 2011][russell11]); 10–40 mm with a low neighbour ([Tyrone & Mauk 2012][tm12]). | Block the higher member of location pairs (FATHER/MOTHER); gate on Major Location = head. | SX + IK + ASL-LEX | med |
| P-02 | Rate-coupled lowering | SLR | Couples P-01 to time compression, about 1.6–21.6 mm per 100 ms removed. | Faster tokens sit lower. | **PUB** production slopes ([Tyrone & Mauk 2010][tm10]). | As P-01. | SX + T-01 coupling | med |
| P-03 | Midline-directed lateral shift | SLR | Shifts the dominant hand toward the body midline by up to 40–50 mm, never outward. | Rate and context shifts are one-sided. | **PUB**: lateral rate shifts up to 139.7 mm, with no significant outward shifts ([Tyrone & Mauk 2012][tm12]). | Ipsilateral vs contralateral body locations. | SX + IK | low |
| P-04 | Front/back depth shift | SLR | Translates hand paths along the body's forward axis. | Such shifts "cannot create a different lexical item". | **PUB** ([Tyrone & Mauk 2012][tm12]). | Contact must survive. | SX + IK | low |
| P-05 | Coarticulatory onset/offset pull | SLR | Blends the first and last ~20% of the path toward a neighbour sign's location, taken from another clip's endpoint. | Location tracks the following sign (r² ≈ 0.78). | **PUB** ([Mauk & Tyrone 2012][mt12]); perceivers barely notice it ([Grosvald & Corina 2012][grosvald]). | Keep the core and holds fixed. | SX + IK; neighbours from family Q | med |
| P-06 | Undershoot | SLR | Shrinks each movement's excursion 0–25% and relaxes handshape slightly mid-sign. | Fast casual signing undershoots location and handshape. | **PUB** (Mauk 2003, via [Tyrone & Mauk 2012][tm12]). | Must not erase contrastive contact or handshape change. | SX | med |
| P-07 | 1-handshape thumb variant | SLR | For 1-handshape signs, samples thumb-extended or thumb-closed. | Three attested variants of the 1 handshape. | **PUB** ([Bayley 2002][bayley02]). | Gate on Thumb Position; never on L-type contrasts. | SX MANO | med |
| P-08 | Handshape assimilation at boundaries | SLR | Blends onset and offset handshape toward a neighbour sign's; middle 60% untouched. | Progressive and regressive assimilation is attested. | **PUB** ([Bayley 2002][bayley02]). | Never cross the selected-finger class in the core. | SX MANO | med |
| P-09 | Proximalization and distalization | SLR | Redistributes a movement's rotation along shoulder, elbow and wrist while keeping the hand's path. | Learners proximalize; registers trade joints. | **PUB** ([Crasborn 2001][crasborn]; Mirus 2001 via [L2 review][l2tax], summary). | Orientation contour can change if done naively. | SX + IK | high |
| P-10 | Stress emphasis | SLR | Raises the sign 2–5 cm and sharpens onset and offset velocity; no added repetition. | Stressed tokens are higher with sharper boundaries. | **PUB** ([Wilbur & Schick 1987][wilburschick]). | Adding path or repetition can make another sign. | SX + timing | med |
| P-11 | Contact softening | SLR | Turns contact into a 1–2 cm near-contact, or the reverse, where contact is not contrastive. | Contact varies; signers avoid touching the eyes. | **PUB** ([Russell 2011][russell11]); contact is coded ([Sehyr 2021][sehyr]). | Some pairs hinge on contact. | SX + IK | med |
| P-12 | Weak drop | SLR | Replaces the weak hand with a rest pose, or removes its landmarks. | Weak Drop is a productive post-lexical process. | **PUB** ([Becker 2022][becker22]). | Brentari's blocking conditions (alternating same handshape, continuous contact, type-3 signs); PURPLE/PARTY neutralise; iconic signs tolerate it more. | SX, or LM NaN | med |
| P-13 | Weak freeze | SLR | Holds the weak hand at its first-frame pose while the dominant hand moves. | An attested alternative to weak drop. | **PUB** (summary) ([Becker 2022][becker22]). | As P-12. | SX | med |
| P-14 | Weak lowering | SLR | Drops the weak-hand target partway toward the waist. | Variable weak-hand lowering up to omission. | **PUB** (summary; URL attribution unverified) ([Tamminga et al.][tamminga]). | Signs with the weak hand as base. | SX + IK | med |
| P-15 | Weak add, attested list only | SLR | Adds a mirrored weak hand for one-handed signs with documented two-handed variants (WANT, TIRED, DON'T-KNOW, TEACHER). | Black ASL and older signers use two-handed forms. | **PUB** (summary) ([McCaskill et al.][mccaskill]). | High outside the list. | SX | med |
| P-16 | Weak prop | SLR | Adds a static weak hand as a base under the dominant hand. | Modelled as a constrained adjustment. | **PUB** (abstract) ([Lepp 2026][lepp26]). | May imitate type-3 signs. | SX | high |
| P-17 | One-handed selfie register | SLR | Weak drop plus a phone-holding weak hand near the chest, viewed by a selfie camera (G-21). | Phone signing compresses two-handed signs into one hand. | **PUB** dataset: right hand only in 49.1% of frames, no hands in 31.6% ([Isharah-Selfie][isharah]); no transfer result. | Weak-drop gates. | SX + CAM | high |
| P-18 | Object-in-weak-hand register | SLR | Weak hand fixed in a grasp (cup, bag) with partly occluded fingers. | Signing while carrying things. | **SPEC**; no study found. | As P-17. | SX MANO grasp + O-16 | high |
| P-19 | Per-sign dominance reversal | SLR | Swaps the arms' roles while keeping head and torso unmirrored. | Right-handed signers reverse dominance for function. | **PUB** ([CORDIS NGT][cordis]). | Symmetric signs only. | SX | med |
| P-20 | Signing-space scale about the chest | SLR | Scales hand targets about the chest centroid: 1.1–1.4 (enlarged), 0.6–0.9 (compressed), clamped at reach. | Black ASL signers use a larger space; whispering a smaller one. | **PUB** ([McCaskill et al.][mccaskill], summary; [Crasborn 2001][crasborn]). | Body-anchored signs keep their anchor. | SX + IK | med |
| P-21 | Learner movement imprecision | SLR | Smooth noise on path curvature and direction, bounded within the movement class. | Movement is learners' most frequent error. | **PUB** (summary) ([RIT poster][ritl2]). | Arc vs straight class change. | SX | med |
| P-22 | Mirrorization error | SLR | Mirrors the hand path as if copied face-to-face. | A perception-driven learner error. | **PUB** taxonomy (summary) ([L2 review][l2tax]). | Reverses directional verbs. | SX | med |
| P-23 | Fast casual bundle | SLR | Jointly samples rate, lowering, undershoot and midline drift with correlated magnitudes. | They co-occur in fast signing; independent sampling makes impossible combinations. | **SPEC** from co-occurrence ([Tyrone & Mauk 2010][tm10]; [Wilbur 2009][wilbur09]). | Inherits P-01 and P-06 gates. | SX + timing | high |
| P-24 | Correlated signer-style latent | SLR | One per-clip style vector (age, region, register, fluency) sets several edit magnitudes at once, e.g. older signers get more two-handed forms and lowering. | Real style is correlated across parameters. | **SPEC**; age conditions two-handed forms and lowering ([McCaskill et al.][mccaskill]; [Lucas 2002][lucas02]). | As members. | TR sampler over SX edits | high |
| P-25 | Agreement-verb direction variation | SLR | Re-aims the path endpoints of directional verbs toward other loci. | Citation clips fix one direction; real use varies it. | **SPEC**. | Changes utterance meaning, not usually the dataset gloss; gate by a verb list. | SX + IK | high |
| P-26 | Fingerspelling coarticulation | SLR | Blends each letter's handshape toward its neighbours by measured correlations and varies letter durations. | Fingerspelling is heavily coarticulated. | **PUB** ([Jerde 2003][jerde]; [Keane 2015][keane]). | Letter identity at hold points. | SX MANO + timing | med |
| P-27 | Regional or generational variant | SLR | Adds the other lexical form of a gloss, collected or generated. | Same meaning, different sign. | **SPEC**; regional variation is documented ([Lucas 2002][lucas02]), no machine-readable variant list found. | Edits cannot create them. | EXT / GEN | moon |
| P-28 | Minimal-pair hard negatives | SLR | Pushes one ASL-LEX parameter across its category (FATHER moved to the chin) and uses the result as a contrastive negative or an "other" sample. | Teaches exactly the boundaries a classifier confuses. | **SPEC**; the nearest work mines visually confusable negatives ([SAN][san], summary). | Must never carry the original label. | SX + TR loss | high |
| P-29 | Minimal-pair relabelling | SLR | When P-28 lands on a real sign's phonology, labels it as that sign. | Synthetic positives for rare glosses. | **SPEC** ([Sehyr 2021][sehyr]). | Needs human verification. | SX + ASL-LEX | moon |


### T. Temporal and rhythm (23 entries)

Time is where the best-measured gains are, and where SLR and ADL diverge most. Uniform speed change is safe in both. Cropping is the best cheap ADL augmentation and a measured harm for isolated signs. Reversal is a label flip for ADL reverse pairs and changes movement direction in signs.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| T-01 | Uniform duration (**IMPL**) | both | Resamples the whole clip, 0.6–1.65× log-uniform, with slerp re-timing. | The same sign differs ~1.8× in duration between signers. | **ABL**: removing speed resampling cost 15.65 points on WLASL100 ([Laines 2023][laines]); the winner used 0.3–2.0 ([Henkel][henkel]); 0.5× hurt and 1.5× helped pretraining ([Walsh PDF][walshpdf]); speed scaling helped NTU-60 ([Xin 2024][xin24]). | Low inside 0.67–1.5×; human identification breaks at 2.5–3× ([Fischer 1999][fischer99]). | `timing.py` uniform warp | low |
| T-02 | Varied time warp (**IMPL**) | both | Piecewise speed with knot rates 0.7–1.43×. | Local tempo varies. | **PRAC**: ±10% per chunk ([Henkel][henkel]); **ABL**: time warping hurt NTU-60 ([Xin 2024][xin24]). | Breaks hold and transition structure; keep mild. | `timing.py` varied mode | low |
| T-03 | Segment time warp (**IMPL**) | both | Slows or speeds one window (20–60% of the clip) by 0.6–1.65×. | Hesitations and rushes. | **SPEC**; built as an ablation arm ([Ranges](../../Augmentation_Ranges.md)). | As T-02. | `timing.py` segment mode | low |
| T-04 | Frame-duplication slow-down, skip speed-up | both | Repeats each frame twice or keeps every second frame, with no interpolation. | Produces the stair-step timing of real variable-rate video. | **ABL** (RGB): removing slow-down cost 0.66, speed-up 0.32 on SlovoExt ([Kvanchiani][kvanchiani]). | Low. | LM | low |
| T-05 | Random frame drop or add, length restored (PART) | both | Drops 10% or duplicates 30% of frames at random, then restores length. | Irregular sampling. | **ABL** (RGB): −0.30 and −0.35 when removed ([Kvanchiani][kvanchiani]). | Low. | LM; gap-style dropping exists (E-20) | low |
| T-06 | Expand-only boundary shift | both | Extends start and end by 0–5 frames of real context or held pose. | Isolated clips are cut loosely in the wild. | **ABL** (RGB): −0.31 when removed, restricted to [−5, 0] so signs are never truncated ([Kvanchiani][kvanchiani]). | Never shrink. | LM / SX hold | low |
| T-07 | Temporal crop-resize | ADL | Crops 70–100% of the clip and resamples to fixed length. | Datasets start and end actions at different phases. | **ABL**: cross-dataset 56.0 vs ERM 54.4; crop ratio [0.7, 1.0] best (60.1 vs 58.2 at [0.3, 1.0]) ([Recover-and-resample][rnr]). | SLR harm: 32-frame trims −1.8 ([Woods & Rana][woods]); crops reduce compounds to one root ([ASL Citizen][aslcitizen]). ADL only. | LM | low |
| T-08 | CropPad | ADL | Pads T/6 frames on each side and crops back to T. | Mild temporal jitter. | **ABL**: 55.4 vs 54.4 ([Recover-and-resample][rnr]); SSL default ([AimCLR][aimclr]). | Low for ADL. | LM | low |
| T-09 | Uniform segment sampling | ADL | Splits the clip into n segments and takes one random frame from each. | A different frame subset every epoch. | **ABL**: 55.7 vs 54.4 cross-dataset; NTU-60 89.4 vs 88.7 ([Recover-and-resample][rnr]). | Low. | TR sampler | low |
| T-10 | Window time shift | both | Moves the action within a fixed-length input window. | Real windows catch actions early or late. | **PRAC**: TimeShift p 0.5 ([Henkel][henkel]); **ABL** time shifting helped NTU-60 ([Xin 2024][xin24]). | Low. | LM | low |
| T-11 | Recover-and-resample | ADL | Learns clusters of smooth temporal warps and boundary poses, extrapolates clips to complete actions, then crop-resizes. | NTU→ETRI failures are largely incomplete actions and pacing. | **ABL**: average 60.1 vs ERM 54.4; NTU→ETRI 58.4 vs 54.9 ([Recover-and-resample][rnr]). | Extrapolated poses must pass the checker. | GEN + TR | high |
| T-12 | Temporal reversal | ADL (cyclic only) | Plays the clip backwards. | Doubles cyclic and symmetric actions. | **ABL**: significant drops on NTU-60; gains on MSR Action3D and Exergame ([Xin 2024][xin24]). | High: sit down/stand up and put on/take off are reverse pairs ([NTU RGB+D][ntu], class list not re-verified); movement direction is lexical in signs. Cyclic-class allow-list only. | LM | low |
| T-13 | Reversal with label-swap map | ADL | Reverses a clip and relabels it as its pair class. | Free samples for paired classes. | **SPEC**. | Needs a verified ETRI pair list; gravity-driven phases look wrong reversed (Y-08). | LM + label map | med |
| T-14 | Temporal Gaussian blur | ADL | Smooths trajectories, σ 0.1–2 frames. | Damps estimator jitter. | **ABL**: σ 1 helped NTU-60 ([Xin 2024][xin24]); SSL extreme set ([AimCLR][aimclr]). | Blurs fast finger events; tiny σ for SLR. | LM | low |
| T-15 | Hold lengthening and shortening | SLR | Trims or extends near-static segments at sign start and end. | Faster signing shortens pauses. | **PUB** ([Wilbur 2009][wilbur09]). | Mid-sign holds can be aspectual; boundaries only. | SX timing | low |
| T-16 | Repetition-count change, gated | SLR | Removes or adds one movement cycle for signs coded Repeated Movement that already vary in the dataset. | Real tokens differ in repetition count. | **SPEC**. | Off by default: reduplication marks aspect and noun/verb pairs ([Rathmann summary][rathmann]). | SX timing + ASL-LEX | med |
| T-17 | Cycle loop or trim | ADL | Repeats or trims cycles of periodic actions (brushing, wiping, walking). | Cyclic action length varies freely. | **SPEC**. | Cyclic classes only. | LM / SX | low |
| T-18 | Telic-ending-preserving warp | SLR | Warps interior frames but keeps the last 15–20% velocity profile. | Telic verbs end with sharper deceleration. | **PUB** ([Malaia & Wilbur][malaia]). | Gate on verb class. | timing | med |
| T-19 | Elderly-biased speed | ADL | Draws speed factors skewed slow (around 0.7–1.0×) for adult-to-elderly transfer. | Elderly subjects move slower. | **PUB**: slower elderly motion in ETRI ([ETRI-Activity3D][etri]); ElderSim exposes three duration types ([ElderSim][eldersim]). | Low. | timing sampler | low |
| T-20 | Phase-specific slowing | ADL | Slows only transition phases (sit-to-stand, reach) and keeps static phases. | Age may slow transitions more than holds (hypothesis). | **SPEC**. | Low. | timing + phase detector | med |
| T-21 | Pause insertion | both | Inserts 0.2–1 s holds at phase boundaries (ADL) or between movement and hold (SLR). | Elderly hesitation; human-like pauses. | **SPEC**; pause placement drives avatar comprehension ([Huenerfauth 2009][huenerfauth]). | SLR mid-sign holds can be aspectual. | SX timing | low |
| T-22 | Hold-preserving warp | SLR | Speeds up movement frames only; holds stay proportional. | Rate changes durations, not structure. | **SPEC** ([Wilbur 2009][wilbur09]; [Al-Khazraji 2021][alkhazraji]). | Low. | timing + segmenter | med |
| T-23 | Boundary-weighted frame sampling | SLR | When downsampling, keeps frames at movement boundaries with higher probability. | Boundary frames beat every-m-th sampling for human viewers. | **PUB** perception ([Parish 1990][parish]). | Low. | TR sampler | med |

### Q. Sequence composition and splicing (13 entries)

Stitching is an established augmentation for continuous signing and translation, with measured gains there. For an isolated classifier it transfers as context padding and realistic lead-in and lead-out. Crude transitions with real gap budgets beat smoothed ones in one study ([Robotka 2026][robotka]).

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| Q-01 | Outer CutMix, same signer | SLR (fingerspelling, continuous) | Cuts two same-signer sequences at the same relative point and joins head and tail, concatenating label strings. | Teaches transitions between units. | **PRAC**: named the most important augmentation by the fingerspelling winner ([Henkel][henkel]). | Sequence labels only; isolated signs use Q-05. | LM | low |
| Q-02 | LLM-guided clip stitching | SLR (continuous, translation) | Cuts per-gloss clips by forced alignment, writes new gloss sentences with an LLM, stitches one signer per sentence with real gap lengths. | New sentence structure with real motion. | **ABL**: BLEU-4 21.38→24.30; reusing original sentences 20.04; smoothed clip selection hurt ([Robotka 2026][robotka]). | Translation evidence only. | SX clips + text generation | high |
| Q-03 | Skeleton stitching with filtered transitions | SLR | Interpolates transitions between isolated signs, low-pass filters, permutes up to 3 glosses, varies speed. | Pseudo-continuous pretraining from dictionaries. | **ABL**: BLEU-4 11.32→13.68, 14.71 with 1.5× speed ([Walsh 2025][walsh]); mixed with real it hurt (10.73) ([Walsh PDF][walshpdf]). | Pretrain, then fine-tune. | SX | med |
| Q-04 | Learned seam inpainting | SLR | Predicts durations and inpaints transitions with a learned model. | More natural seams. | **PUB** (summary) ([BRAID][braid]). | Generated transitions can drift. | GEN (Z-11) | high |
| Q-05 | Neighbour-sign context padding | SLR | Prepends or appends a 10–30% fragment of another sign; keeps the central label. | Real isolated clips include parts of neighbours. | **SPEC**. | The fragment must not contain a whole sign. | SX / LM | med |
| Q-06 | Synthetic lead-in and lead-out | both | Interpolates from a sampled rest pose into the first frame and back out at the end. | Recording protocols start and end differently. | **SPEC**. | Low. | SX interpolation | low |
| Q-07 | Pseudo-segment window shift | SLR | Cuts isolated tokens from continuous signing and adds every window-shifted copy. | Uses continuous data; jitters boundaries. | **ABL** (summary): WER reduced 24.7% against training on pseudo ground truth alone ([Zuo 2024][zuo24]). | Aligner boundary errors. | EXT + LM | med |
| Q-08 | ADL activity chaining | ADL | Joins two ADL clips (same subject where possible) and labels the central or longer one, or multi-labels. | Home video is continuous. | **SPEC**. | Label ambiguity at the seam. | SX + Q-06 | med |
| Q-09 | Idle-motion insertion | both | Inserts fidgeting, face touching or glasses adjusting before or after the action. | Distractor motion near the face is common in both domains. | **SPEC**. | SLR: face-touch idles resemble signs; keep them outside the core. | Motion library + SX | med |
| Q-10 | Same-class temporal splice | both | DTW-aligns two same-class clips and splices at a matching phase. | New combinations of real phases. | **PRAC**-adjacent: same-class "replace" ([GISLR 2nd][gislr2]). | Seam artefacts; run the checker. | SX + DTW | med |
| Q-11 | Simultaneous-action composition | ADL | Combines one clip's upper-body action with another's locomotion (drink while walking). | ADL activities overlap. | **PUB** generator (not re-verified) ([SINC][sinc]). | Multi-label or primary label. | GEN / SX part blend | high |
| Q-12 | Fingerspelled word synthesis | SLR | Builds words from isolated letter clips with coarticulated transitions (P-26). | Cheap fingerspelling vocabulary. | **SPEC**. | Transitions must be realistic. | SX | med |
| Q-13 | Interrupted action | ADL | Pauses an action, inserts a short different action, then resumes. | Real activities are interrupted. | **SPEC**. | Label ambiguity. | SX + Q-08 | high |

### M. Mixing and regularisation (22 entries)

Mixing is well studied for skeleton HAR, with part-aware and long-tail variants, and the cross-age bone exchange is one of the few augmentations evaluated on ETRI itself. For signs, mixing two different signs makes something that is no sign at all, so same-class mixing and label-side tricks are the safer forms.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| M-01 | Sequence mixup | both | Convex mix of two time-aligned clips with mixed labels. | Smoother decision boundaries. | **ABL**: 55.4 vs 54.4 cross-dataset, about zero on NTU→ETRI ([Recover-and-resample][rnr]); +1.15 WLASL ([NLA-SLR][nlaslr]); **PRAC**: worked for CNNs, not transformers ([GISLR 2nd][gislr2]). | Mixed signs are not real signs; soft labels. | LM + TR | low |
| M-02 | Temporal CutMix | both | Replaces a time span with another clip's, label weighted by span. | Regularises temporal attention. | **ABL** (RGB): removing CutMix and MixUp cost 1.23 ([Kvanchiani][kvanchiani]). | As M-01. | LM + TR | low |
| M-03 | Body-part CutMix in space and time | ADL | Pastes chosen parts (arms, legs, trunk) from another clip over a time window. | Part-level variety. | **ABL** in the papers, numbers not fetched ([SkeleMix][skelemix]; [Shap-Mix][shapmix]). | Posture classes; for SLR the hands carry the label. | LM / SX | med |
| M-04 | Saliency-guided part mixing | ADL | Picks parts to mix by Shapley-value saliency, favouring tail classes. | Random mixing confuses tail classes. | **ABL** in paper ([Shap-Mix][shapmix]). | As M-03. | LM + TR | med |
| M-05 | Rebalanced partial mixup | ADL | Separate sample-space and label-space mixing factors that up-weight minority classes. | Long tails. | **ABL** in paper ([Liu 2023][balancedlt]). | Low. | LM + TR | med |
| M-06 | Upper/lower-body swap | ADL | Upper body of one actor with the lower body of another, as a multi-label sample. | Decouples arm actions from posture. | **PUB** ([Ta-CNN][tacnn]). | High for posture-defined classes. | SX parts | med |
| M-07 | Skeleton-CutMix bone exchange | ADL | Swaps bones between source- and target-domain skeletons, sampling class-important bones more often. | Transfers age and dataset style. | **ABL**: over 3% average gain on NTU↔ETRI cross-dataset and cross-age ([Skeleton-CutMix][skcutmix]). | Low with class-aware sampling. | LM / SX | med |
| M-08 | Same-class part replacement | SLR | Replaces face, weak hand or body with the time-aligned part from another clip of the same gloss. | New combinations of real parts. | **PRAC** ([GISLR 2nd][gislr2]); **PUB** part mixing ([SKIM][skim]). | Never across classes for hands. | SX parts + DTW | low |
| M-09 | Same-class SMPL-X interpolation | both | Interpolates pose (and shape) between two time-aligned renditions of the same class. | Anatomically valid intermediates, unlike raw-landmark averaging. | **PUB**: motion interpolation between same-action performers is part of SURREACT ([SURREACT][surreact]). | Blends can cancel discriminative peaks. | SX + DTW | med |
| M-10 | Gloss-embedding mixup | SLR | Mixes visual features with gloss text embeddings. | Uses label semantics. | **ABL**: +1.25 WLASL ([NLA-SLR][nlaslr]). | Low. | TR | med |
| M-11 | Language-aware label smoothing | SLR | Smooths targets toward semantically or visually similar glosses. | Encodes confusability. | **ABL**: +1.22; +2.64 combined with M-01 and M-10 ([NLA-SLR][nlaslr]). | Low. | TR | low |
| M-12 | Very high label smoothing | SLR | Label smoothing of 0.5–0.7. | Strong regularisation for noisy isolated labels. | **PRAC** ([GISLR 2nd][gislr2]). | Low. | TR | low |
| M-13 | Confusable-pair weighted loss | both | Up-weights poorly predicted classes and similar pairs (kitty/cat). | Targets known confusions. | **PRAC** ([GISLR 2nd][gislr2]). | Low. | TR | low |
| M-14 | Manifold mixup | both | Mixes hidden states rather than inputs. | Avoids unrealistic mixed skeletons. | **PUB** vision (not re-verified) ([Manifold Mixup][manifold]). | Low. | TR | low |
| M-15 | Latent mixup through a motion autoencoder | both | Mixes in a VAE, VQ or diffusion latent, decodes, then checks plausibility. | Decoded mixes stay on the motion manifold. | **SPEC**. | Same class only for SLR. | GEN + checker | high |
| M-16 | Feature-space oversampling | both | Interpolates or extrapolates embeddings of rare-class samples. | Cheap density for tail classes. | **PUB** vision ([DeVries & Taylor][devries]). | Low. | TR | med |
| M-17 | Prototype-plus-noise synthesis | both | Samples around class centroids in an embedding or motion latent. | Few-shot classes. | **SPEC**. | Low fidelity. | TR / GEN | med |
| M-18 | Strength-proportional soft labels | both | Softens the target in proportion to augmentation magnitude. | Strong edits may be partly off-label. | **SPEC**. | Low. | TR | low |
| M-19 | Attack-augmentation mixing | ADL | Mixes attacked and augmented skeletons as hard positives and negatives in contrastive training. | Harder contrastive pairs. | **ABL** in paper ([Att-Aug][attaug]). | Low. | TR | med |
| M-20 | Cross-age joint-rotation exchange | ADL | Exchanges selected joint rotations between elderly and young clips in SMPL-X, then runs forward kinematics. | Age style lives partly in specific bones. | **SPEC**, from Skeleton-CutMix's cross-age gain ([Skeleton-CutMix][skcutmix]). | Low. | SX | med |
| M-21 | Description-guided nuisance randomisation (project proposal) | both | A per-class relevance spec (R-24) lists which channels define the class: dominant hand, weak-hand role, face and mouth role, head, torso, legs. Channels marked irrelevant are randomised strongly within joint limits and collision checks; relevant channels are frozen. | Breaks correlations between the label and incidental channels (resting weak hand, signer fidgets, mouthing, posture, the idle arm in ADL), so the model has to use the parameters that define the class. | **SPEC**, proposed by the project. Closest evidence: randomising a misleading object channel took accuracy under fake nodes from 58.7% to 95.8% ([ST-VGCN][stvgcn]); face transfer helped Spanish ISLR ([Perea-Trigo][perea]); domain randomisation ([Tobin et al.][domrand]). | An extreme irrelevant channel can produce another class: a free weak hand that mirrors the dominant hand reads as a two-handed sign; a waving idle arm in ADL reads as "wave". Gates: weak hand stays out of the signing space and never mirrors the dominant hand; face edits skip the mouth for signs with lexical mouthing; reject clips that R-03 or a spec matcher assigns to another class; apply with p about 0.3–0.5 so test-like resting channels still dominate; pair with R-08 consistency. | SX per-channel randomiser + per-class spec file + R-01 checker | high |
| M-22 | Cross-class irrelevant-channel swap | both | Realistic form of M-21: replaces only the channels the spec marks irrelevant with the time-aligned same channels from a clip of a different class. | Real nuisance motion instead of random motion, and an explicit break between channel and label; M-08 swaps only within a class. | **SPEC**; extends same-class part replacement ([GISLR 2nd][gislr2]). | As M-21; never touches a relevant channel; for ADL swap legs only between clips with the same posture (sitting, standing, lying) unless the spec marks legs irrelevant. | SX parts + DTW | med |

### D. Masking, dropout and occlusion (17 entries)

This is the cheapest high-value family. MediaPipe Holistic drops a whole subset at once (all 21 hand points), and hands go missing more than a thousand times as often as the body ([De Coster 2023][decoster]), so subset-level, bursty dropout matches the real failure better than per-joint OpenPose-style dropping. Persistent (tube) occlusion matches furniture in ADL scenes.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| D-01 | Hand-dropout runs (**IMPL**) | both | NaN runs of 1–10 frames on one hand, start rate 0–0.05. | MediaPipe misses hands far more than bodies. | **PUB**: hands missing in 8–11% of frames vs 0.005% for the body ([De Coster 2023][decoster]); project rate 0.039 run starts per hand-frame ([Ranges](../../Augmentation_Ranges.md)). | Never drop the dominant hand for a whole clip. | LM: `temporal.hand_dropout` | low |
| D-02 | Bursty Markov hand dropout | both | Two-state chain per hand with burst lengths fitted to project clips. | Pattern matters more than rate. | **ABL** (frames): at 90% dropout, uniform 55.3% vs single block 16.3% ([SHARDeg][shardeg]). | As D-01. | LM | low |
| D-03 | Speed-conditioned dropout | both | Drop probability rises with hand speed and acceleration. | Motion blur makes MediaPipe Hands miss at least half the hands. | **PUB** ([Pu 2023][pu23]). | As D-01. | LM | low |
| D-04 | Proximity-conditioned dropout | both | Higher drop probability when a hand is near the face or the other hand. | Occlusion and two-hand overlap are named hard cases. | **PUB**, qualitative ([MediaPipe Hands][mphands]). | Contact signs lose data where it matters; cap the rate. | LM | low |
| D-05 | Windowed finger dropout | SLR | Zeroes 2–6 whole fingers in 2–3 windows covering 25–50% of the clip. | Finger self-occlusion. | **PRAC**: named among the most important augmentations ([Henkel][henkel]). | Never drop a selected finger for more than ~20% of frames. | LM | low |
| D-06 | Whole-stream drop and face runs | SLR | OneOf: drop pose (p 0.7) or face (p 0.5), or rarely a whole hand (p 0.05); also NaN face runs. | Forces use of every stream; missing faces are normal input. | **PRAC** ([Henkel][henkel]); 5 of 19 project clips have under 30 face frames ([Week 5](../../Week5_Face_Finger_Augmentations.md)). | Keep the face during contact frames of head-located signs. | LM | low |
| D-07 | Spatial box mask | both | Zeroes landmarks inside a random box covering 5–10% of the extent. | Local occluders. | **PRAC** ([Henkel][henkel]). | Low. | LM | low |
| D-08 | Keypoint-group masking | both | Masks up to 18 consecutive landmark channels. | Structured part loss. | **PRAC**: "works exceptionally well" ([GISLR 2nd][gislr2]). | Low. | LM | low |
| D-09 | Multi-scale temporal masking | both | OneOf: one mask of 20–40%, 2–3 of 10–20%, or 4–5 of 5–10% of frames. | Robustness to missing spans. | **PRAC** ([Henkel][henkel]; [GISLR 2nd][gislr2]). | SLR: do not mask the whole movement core. | LM | low |
| D-10 | Persistent and short-term part occlusion | ADL | Removes joint groups (arm, leg) for the whole clip or short spans. | Furniture and self-occlusion. | **ABL** in papers, numbers not verified ([Mathe 2025][mathe25]; [Sensors 2025][sensors25occ]). | Leg-defined classes. | LM | low |
| D-11 | Tube masking | ADL | Masks the same joints across consecutive frames. | Real occluders persist for seconds. | **ABL** (SSL): +3.6 over random masking ([Skeleton2vec][skeleton2vec]). | Low. | LM | low |
| D-12 | Empirical per-joint masking | both | Drops each joint at its measured missing rate in the target data. | Matches the real failure distribution. | **ABL**-adjacent: adaptive spatial masking on occluded NTU ([Chen 2023][chen23]). | Low. | LM + measured rates | low |
| D-13 | Furniture occluder plane | ADL | Hides joints below a horizontal plane (table, bed) for spans of frames. | Tables hide lower bodies. | **SPEC**, on the part-drop evidence above. | Leg-defined classes. | LM + CAM | low |
| D-14 | Mesh-based self and object occlusion | both | Uses SMPL-X mesh depth from the virtual camera to drop or jitter landmarks hidden behind the body or an object proxy. | Physically consistent occlusion that random dropping cannot produce. | **SPEC**. | Low. | SX mesh + CAM | high |
| D-15 | Contiguous joint masking | both | Masks spatially contiguous joint sets. | Stops models interpolating from neighbours. | **ABL** claimed (SSL) ([arXiv 2603.10648][contigmask]). | Low. | LM | low |
| D-16 | Motion-aware masking | both | Masks joints with high frame-to-frame displacement. | Forces use of motion context. | **ABL** in the original paper (not re-verified) ([MAMP][mamp]). | Masks the most informative joints in signs; pretraining only. | LM | med |
| D-17 | Attention-guided feature drop | both | Drops the most salient features of an augmented view. | Prevents reliance on one cue. | **ABL**: +0.8 ([AimCLR][aimclr]). | Low. | TR | med |


### E. Pose-estimator and capture realism (30 entries)

The SMPL-X round trip produces clean landmarks; deployment produces MediaPipe's. This family puts the estimator back. The measured facts: hand landmark error is about 10–13% of palm size ([MediaPipe Hands][mphands]), joint angles are off by roughly 10–22°, z is the weakest axis, and estimator choice alone moves sign accuracy by about 10 points ([De Coster 2023][decoster]). There is no measured MediaPipe handedness-swap rate, burst-length distribution or jitter spectrum, so most recipes below need the project's own measurements first.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| E-01 | Gaussian joint jitter (PART) | both | Independent noise per landmark, scaled to subject size. | Estimator noise. | **ABL**: helped every model on every dataset ([Xin 2024][xin24]); +2.78 HumanAct12 ([Dong 2026][dong26]); σ 1.5 px helped pose translation (2.41 vs 2.17) ([Železný 2025][zelezny]); heavy noise cost 3.4 ([Woods & Rana][woods]). | Keep it small. | LM: registry `extrinsic` noise | low |
| E-02 | z-heavy jitter | both | Larger noise on z than on x,y. | z is MediaPipe's weakest axis. | **SPEC** ([Amprimo 2023][amprimo]). | Low. | LM | low |
| E-03 | Heavy-tailed jitter and spurious keypoints | both | Student-t noise or rare wild landmarks. | Occasional large errors. | **ABL** in paper, numbers not retrieved: realistic estimator errors including spurious keypoints ([Cormier 2024][cormier]). | Low. | LM | low |
| E-04 | Temporally correlated noise | both | AR(1) or 1/f noise per landmark; a shared slow drift per hand crop. | MediaPipe's next crop comes from the previous frame, so errors persist. | **SPEC** from the tracker design ([MediaPipe Hands][mphands]). | Low. | LM | low |
| E-05 | Sparse frame-joint noise | both | Noise on k% of frames and p% of joints, k at most 50%. | Partial robustness to unseen corruptions. | **ABL** (3D lifting): MPJPE 100.50→92.94 ([TAGN][tagn]). | k above 50% hurt. | LM | low |
| E-06 | Smoothing-filter artefacts | both | Applies One-Euro or EMA smoothing with random parameters (lag, over-smoothing), or adds high-frequency jitter back. | Deployment pipelines filter differently. | **SPEC** ([One-Euro][oneeuro]). | Low. | LM | low |
| E-07 | Refiner in the loop | both | Randomly applies SmoothNet, median or Savitzky-Golay filtering. | Handles refined and raw input alike. | **SPEC** ([SmoothNet][smoothnet]). | Low. | LM | low |
| E-08 | Re-detection lag | both | After a dropout, the hand returns a few frames late and noisier. | The palm detector reruns only after tracking is lost. | **SPEC** from the design ([MediaPipe Hands][mphands]). | Low. | LM | low |
| E-09 | Left/right hand swap bursts | both | Swaps the two hand arrays for a few frames; rarely for a whole clip. | Handedness errors happen. | **PUB**: realistic left/right swaps ([Cormier 2024][cormier]); swap rates benchmarked ([VERA-Hand][verahand]). | Low at short bursts. | LM | low |
| E-10 | Ghost duplicate hand | both | Both hand slots receive the same physical hand. | Hand-hand overlap failure, over 85% of frames for one model. | **PUB** ([VERA-Hand][verahand]). | Low at low rates. | LM | low |
| E-11 | Hand collapse toward the face | SLR | When a hand overlaps the face, shrinks or snaps its landmarks toward face points. | A known qualitative failure. | **SPEC**. | Face-contact signs. | LM | med |
| E-12 | Hand crumpling | both | Collapses fingertips toward the palm centre in occluded frames. | Self-occlusion failure. | **SPEC**. | Looks like a handshape change; brief only. | LM | low |
| E-13 | Face-mesh drift and lag | SLR | Slow rigid offset of the face mesh against the pose nose; delayed expression. | Face and pose models run separately. | **SPEC**. | Hand-to-face distances shift. | LM | low |
| E-14 | Visibility score perturbation | both | Jitters, quantises or zeroes confidence scores, decouples them from actual error, emulates thresholding. | Matters only if the classifier reads scores. | **SPEC**; toolboxes zero points below a confidence threshold ([PYSKL][pyskl]). | Low. | LM | low |
| E-15 | Multi-estimator training | both | Extracts the same clips with MediaPipe (legacy and Tasks API), RTMW, Sapiens and OpenPose, maps them to MediaPipe topology, and samples one per clip. | Estimator choice moves accuracy by ~10 points. | **PUB**: MediaPipe 45.70%, MMPose 36.00%, OpenPose 35.86% on one sign task ([De Coster 2023][decoster]); Sapiens and SDPose beat MediaPipe for translation ([O'Brien 2026][obrien]). No augmentation study. | Topology mapping errors. | EXT | high |
| E-16 | Within-clip estimator switch | both | Switches estimator mid-clip in bursts. | Fallback pipelines. | **SPEC**. | Low. | EXT + LM | high |
| E-17 | Learned estimator-noise model | both | Fits MediaPipe residuals against SMPL-X pseudo ground truth as a function of pose, speed and occlusion, then samples them. | Pose-dependent, realistic noise. | **SPEC**; the round trip already supplies the pseudo ground truth. | Low. | GEN on round-trip residuals | high |
| E-18 | Model-complexity swap | both | Matches jitter to MediaPipe Lite, Full or Heavy (or re-extracts with each). | Deployments use different variants. | **PUB**: hand error 11.83 / 10.05 / 9.82 ([MediaPipe Hands][mphands]). | Low. | EXT / LM | low |
| E-19 | Per-clip systematic bias | both | Constant per-clip offsets on selected joints or angles. | Keypoint definitions differ between estimators; BlazePose drifts between sessions. | **PUB** (summary) ([BlazePose knee study][blazeknee]). | Low. | LM | low |
| E-20 | Frame-rate reduction and frame dropping (**IMPL**) | both | Drops frames to 12–25 fps or at random with gaps up to 125 ms; fills with nothing, hold or interpolation. | Capture rates differ and frames get dropped. | **ABL**: dropout pattern effects ([SHARDeg][shardeg]); intelligibility saturates at 10 fps for viewers ([Tran 2015][tran15]). | Keep at least ~8–10 fps. | LM: `timing.py` frame dropping | low |
| E-21 | Frame-timing jitter | both | Non-uniform capture times, as in variable-frame-rate phone video. | Phones record at variable rates. | **SPEC**. | Low. | LM interpolation | low |
| E-22 | Motion-blur landmark model | both | In fast segments, pulls landmarks toward the blur midpoint, adds noise along the motion, raises dropout. | Blur is MediaPipe Hands' worst case. | **SPEC**, on the blur result of ([Pu 2023][pu23]). | Low. | LM | med |
| E-23 | Resolution and distance degradation | both | Scales jitter inversely with the subject's pixel height, quantises to a coarse grid, drops fingers below a pixel threshold. | Distant subjects and cheap webcams. | **ABL** (RGB): downscaling was part of an image-augmentation set worth 4.06 points ([Kvanchiani][kvanchiani]); **SPEC** for landmarks. | Low. | LM | low |
| E-24 | Compression artefacts | both | Block-correlated jitter and more hand dropout at low bitrate, or re-extraction after a compression sweep. | Stored and streamed video is compressed. | **PUB**: H.264 degrades keypoints and downstream recognition ([arXiv 2404.12183][h264]). | Low. | LM / EXT | med |
| E-25 | Low-light proxy | ADL | Raises dropout and jitter together. | Night-time monitoring. | **PUB**: strong underexposure made one hand model wrong over 50% of the time ([Pu 2023][pu23]). | Low. | LM | low |
| E-26 | Per-person reliability multipliers | both | Per-subject random dropout and jitter multipliers. | Proxy for skin tone, lighting and clothing effects on detection. | **SPEC**; demographic gaps exist in other estimators ([Sony AI][sonyai]). | Low. | LM | low |
| E-27 | Clothing effects | both | Offsets shoulder and hip landmarks (bulky clothes), hides wrists (sleeves) or knees (skirts). | Clothing changes landmark placement. | **SPEC**. | Low. | LM | low |
| E-28 | Render and re-extract | both | Renders the edited SMPL-X mesh or an avatar and reruns MediaPipe. | Real detector noise and dropouts for edited poses. | **PUB** route: NGT200 ran MediaPipe on avatar renders ([NGT200][ngt200]); no study measures the gain for a landmark classifier. | Rendered hands are the weakest part. | EXT renderer + MediaPipe | high |
| E-29 | Image degradation, then re-extraction | both | Colour jitter, noise, sharpness, erasing, JPEG and downscaling on raw video, then MediaPipe again. | Realistic landmark degradation from realistic images. | **ABL** (RGB): all image augmentation removed cost 4.06; sequential application beat RandAugment ([Kvanchiani][kvanchiani]). | Needs raw video. | EXT | med |
| E-30 | Kinect-style 3D noise | ADL | Depth-dependent noise, self-occlusion flicker, leg left/right swaps, tracking ID switches. | ETRI's native skeletons are Kinect v2. | **SPEC** ([ETRI-Activity3D][etri]). | Low. | LM (3D) | low |

### A. Ageing, clinical and assistive variation (15 entries)

ETRI-Activity3D is an elderly dataset, but the only elderly-specific augmentation evidence is synthetic elderly mocap (ElderSim) and cross-age bone exchange (M-07). Clinical generators show gains for gait and stroke classification, not for ADL classes. Tremor bands, kyphosis angles and range-of-motion limits by age were not sourced, so every magnitude here must come from clinical literature before use.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| A-01 | Bradykinesia profile | ADL | Lowers peak velocity and adds amplitude decrement over repeated movements. | Slowness in older adults is more than a uniform time stretch. | **SPEC**. | Low. | SX + timing | med |
| A-02 | Tremor injection | both | Low-amplitude oscillation on wrist, fingers or head with an amplitude envelope. | Older residents and signers. | **SPEC**; frequency band not sourced. | May mimic brushing or shaking motions. | SX / LM | low |
| A-03 | Stooped posture | ADL | Adds thoracic flexion and forward head; re-solves hand targets. | Kyphosis is common in older adults. | **SPEC**. | Low with contact locks. | SX + IK | med |
| A-04 | Reduced range of motion | ADL | Clamps shoulder elevation and hip flexion to 60–90% of the original excursion. | Older adults' joints move less. | **SPEC**. | Overhead-reach classes. | SX | med |
| A-05 | Hemiparesis | ADL | Slows and shrinks one side, moves tasks to the other hand, adds gait circumduction. | Stroke survivors. | **ABL** (wearables): conditional GAN data raised activity classification from ~63–66% to ~80% ([stroke GAN][strokegan]). | Medium. | SX | high |
| A-06 | Parkinsonian features | ADL | Shuffling steps, reduced arm swing, festination. | Residents with Parkinson's disease. | **ABL** (gait classification): F1 0.66→0.74 ([GAITGen][gaitgen]); gains in ([PGcGAN][pgcgan]). | Locomotion classes. | SX / GEN | high |
| A-07 | Severity interpolation | ADL | Blends normal and pathological versions of a clip at a random weight. | Continuous severity. | **PUB** ([Sensors 2022][pdblend]). | Low to medium. | SX | med |
| A-08 | Age style transfer | ADL | Transfers elderly style onto young-subject clips with a style-conditioned generator. | Elderly mocap is scarce. | **PUB** generators ([MotionPersona][motionpersona]; [AStF][astf]); young actors' "old style" looks over-controlled ([arXiv 2511.11713][oldmocap]). | Medium. | GEN | high |
| A-09 | Assistive-device posture | ADL | Locks a hand to a virtual cane handle, or both hands to a walker, and adds trunk lean. | Device users move differently. | **SPEC**. | Occupies a hand that some classes need. | SX + IK + O-01 | med |
| A-10 | Wheelchair variant | ADL | Fixes hips and knees near 90°, translates the pelvis without gait, adds wheel pushes. | Wheelchair users. | **SPEC**; no work found. | High for sit, stand and walk classes; fine for upper-body ADL. | SX | high |
| A-11 | Seated/standing posture swap | ADL | Replaces the lower body with a seated or standing pose for upper-body activities. | Eating, drinking, phoning and reading happen in both postures. | **SPEC**. | High for posture classes. | SX legs + root height | med |
| A-12 | Sit-to-stand strategy variation | ADL | Arm push-off from thighs or armrests, forward-momentum strategy, a failed first attempt. | Older adults use arm support. | **SPEC**. | Keeps the class but changes its dynamics. | SX + GEN | high |
| A-13 | Within-clip fatigue | ADL | Reduces speed and amplitude late in the clip. | Effort varies through a task. | **SPEC**. | Low. | SX + timing | med |
| A-14 | Postural sway | ADL | Low-frequency centre-of-mass sway while standing. | Balance differs with age. | **SPEC**. | Low. | SX root | low |
| A-15 | Elderly gait | ADL | Shorter stride, wider base, slower cadence. | A typical older-adult gait. | **SPEC**. | Walking classes. | SX | med |

### O. Objects, contact and hand-object interaction (21 entries)

The classifier never sees the object, so in this pipeline an object acts as a constraint: it fixes where the hand must be. That makes contact locks (O-01 to O-04) more valuable than any object model. Object identity confusions (read vs phone) cannot be fixed from landmarks; about 27% of PoseC3D's NTU-60 errors fall in five object-defined pairs ([PoseC3D][posec3d]). No published action classifier has been trained on hand-object generator output.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| O-01 | Contact-window lock with IK | ADL | Detects contact windows from hand kinematics and hand-to-face distance, holds the wrist fixed, and re-solves shoulder and elbow for any arm or body edit. | Makes families K, B and A usable for object classes. | **SPEC**; no published skeleton augmentation preserves contact ([object report](Object%20handling%20for%20ADL%20augmentation.md)). | Enabler; validate the detector against hand-contact flags ([Hands23][hands23]). | SX + `swing_ik` | med |
| O-02 | Hand-to-face distance lock | ADL | Keeps a small hand-to-mouth or hand-to-ear distance in eating, drinking, medicine, phone and tooth-brushing windows. | These contacts are visible in landmarks. | **SPEC**. | Enabler. | SX + IK | low |
| O-03 | Masked edits around the active hand | ADL | Edits legs, torso, head and the free arm only. | Object-safe by construction. | **PUB** precedent: interaction-preserving editing masks non-interacting parts ([InterAct][interact]). | Pick the active hand per class or by wrist speed. | SX | low |
| O-04 | Self-contact lock | SLR | Keeps hand-hand and hand-body contact distances in contact signs during any edit. | Contact is coded and often contrastive. | **SPEC** ([Sehyr 2021][sehyr]). | Enabler. | SX + IK | med |
| O-05 | Grasp re-synthesis | ADL | Replaces the MANO pose in contact windows with a generated grasp on a per-class proxy mesh. | Grasp detail with object realism. | **PUB** generators, no recognition evidence ([GRAB][grab]). | A wrong grasp type can change the class. | GEN + O-20 | high |
| O-06 | Grasp-type swap | ADL | Power vs precision grip, one vs two hands, same wrist path. | People hold the same cup differently. | **SPEC**. | Classes defined by grip (pill pinch). | GEN | high |
| O-07 | Object swap within a family | ADL | Cup to mug to glass, with a contact-preserving re-solve. | Object variety within a class. | **PUB** recipe ([InterAct][interact]); swapping objects without adapting motion is not generally valid ([HOI-Swap][hoiswap]). | Some ETRI and Toyota classes are split by object. | GEN + proxies | high |
| O-08 | Object size and weight | ADL | Scales the proxy, re-solves grasp aperture and arm, slows lifts of heavier objects. | Aperture and lift speed track size and weight. | **SPEC**. | Low to medium. | SX + proxies | med |
| O-09 | Object trajectory displacement | ADL | Shifts pick and place locations, re-solves the body, rejects penetration and jitter. | More reach targets per clip. | **PUB**: grew a hand-object dataset from 21.81 to 30.70 hours; no classifier result ([InterAct][interact]). | Low if contact holds. | SX + IK + checker | med |
| O-10 | Static grasp to motion | ADL | Animates static grasps into approach, grasp and release. | Adds missing approach phases. | **PUB** generator ([GEARS][gears]). | Low. | GEN | high |
| O-11 | Text-conditioned interaction generation | ADL | Generates whole-body object interaction clips for rare classes. | Rare classes. | **PUB** generators trained on large objects or standing captures ([CHOIS][chois], not re-verified). | Domain gap: in-domain synthetic beat out-of-domain by 27.91 AP in hand-object detection ([Leonardi 2023][leonardi]). | GEN + checker | moon |
| O-12 | Interaction forecasting continuation | ADL | Extends or alters the post-contact phase with a forecaster. | Varies what happens after contact. | **PUB** generator ([InterDiff][interdiff], not re-verified). | Medium. | GEN | high |
| O-13 | Approach-phase re-timing | ADL | Changes only the pre-contact reach path and timing; locks the contact segment. | The discriminative contact is untouched. | **SPEC**. | Low. | SX + IK | med |
| O-14 | Grip-aperture profile variation | ADL | Shifts the timing and peak of hand opening during the reach. | Pre-shaping differs between people. | **SPEC**. | Low. | SX MANO | med |
| O-15 | Bimanual role swap | ADL | Swaps active and support hands (pour with the left, hold with the right). | Handedness is not a class in ADL. | **SPEC**; bimanual structure in ([TACO][taco]). | Breaks per-hand object association. | SX | med |
| O-16 | Object-occluded fingers | both | Drops or jitters fingers hidden by a held object. | Held objects hide fingers. | **SPEC**. | Low. | LM / D-14 | med |
| O-17 | Object nodes with attach/detach | ADL | Adds detector box centre, class and confidence as extra rows; in contact, the object rides the wrist frame after edits. | Object identity cannot come from landmarks. | **ABL** as an input, not an augmentation: NTU-60 93.4→96.7, industrial set 83.3→91.4 ([ST-VGCN][stvgcn]). | Needs a classifier input change. | EXT detector + LM | high |
| O-18 | Fake object nodes | ADL | Injects 1–3 fake object nodes with random position, class and confidence. | Stops "book node means reading" shortcuts. | **ABL**: one fake node dropped accuracy to 58.7% without it, 95.8% with it ([ST-VGCN][stvgcn]). | Only with O-17. | LM | med |
| O-19 | Object-node jitter and dropout | ADL | Jitters box centres and drops object nodes. | Detector noise on objects. | **SPEC**. | Only with O-17. | LM | low |
| O-20 | Primitive object proxies | ADL | Per-class cylinder, box or capsule on the MANO palm for penetration checks, contact checks and size edits. | Geometric validation without meshes. | **SPEC**; contact optimisers allow ~2 mm interpenetration and fail on thin objects ([ContactOpt][contactopt]). | Unreliable for utensils. | SX + checker | high |
| O-21 | Object-counterfactual pairs | ADL | Pairs one motion with two object classes as contrastive negatives for the object channel. | Forces use of the object where pose is ambiguous. | **SPEC**. | Only with O-17. | TR | high |

### S. Scene, multi-person and environment (13 entries)

The scene is invisible to a landmark classifier. Its value is as a constraint that produces plausible posture variation: seat height changes hip and knee angles, shelf height changes arm elevation. Scene-aware motion datasets can supply height distributions, but none has been used to augment an activity classifier.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| S-01 | Seat-height swap | ADL | Changes the implied seat (chair, sofa, bed edge, toilet) and re-solves hips and knees with feet planted. | Furniture changes joint angles. | **SPEC**; scene datasets give priors ([HUMANISE][humanise]; [TRUMANS][trumans]). | Sit-down and stand-up dynamics change. | SX + IK + plane | med |
| S-02 | Support-surface height | ADL | Moves hand targets with table, counter or sink height; re-solves arms and trunk lean. | Kitchens differ. | **SPEC**; nearest recipe ([InterAct][interact]). | Low to medium. | SX + IK | med |
| S-03 | Reach-height variation | ADL | Retargets reach endpoints up (shelf) or down (floor), adding trunk flexion or tiptoe. | Same class, different storage heights. | **SPEC**; reaching data as prior ([TRUMANS][trumans]). | "Pick from floor" vs "take from shelf" may be distinct classes. | SX + IK | med |
| S-04 | Obstacle-induced path variation | ADL | Inserts a virtual obstacle on walking segments and re-plans the root path. | Home walking avoids furniture. | **PUB** generators ([SceneDiffuser][scenediffuser], not re-verified). | Low. | GEN | high |
| S-05 | Scene-conditioned regeneration | ADL | Regenerates the clip in a new scene from text and label. | Scene variety. | **PUB** generators ([HUMANISE][humanise]; [LINGO][lingo]). | High label drift. | GEN | moon |
| S-06 | Room placement (PART) | ADL | Moves root position and facing on the floor plane. | Position in the room varies. | **SPEC**; covered by the global scene operations. | Very low. | CAM / SX root | low |
| S-07 | Constrained-space posture | ADL | Limits elbow and shoulder abduction with an invisible wall plane. | Narrow bathrooms and kitchens. | **SPEC**. | Low. | SX + plane | med |
| S-08 | Second-person insertion | ADL | Adds another clip's skeleton at a plausible distance. | Carers and family appear in home video. | **PUB** for a different task: two-person interaction augmentation ([arXiv 2404.05490][twoperson]). | Wrong-person tracking may swap subjects. | LM multi-person | med |
| S-09 | Carer-assisted contact | ADL | Adds a carer's hand on the arm with a small displacement. | Assisted ADL. | **SPEC**. | Medium. | SX + GEN | high |
| S-10 | Two-person channel operations | ADL | Swaps person order, drops the second actor, scales inter-person distance. | Ordering bias in interaction classes. | **SPEC**. | Low. | LM | low |
| S-11 | Composed non-contact interaction | ADL | Combines two single-person clips into a non-contact interaction. | More interaction data. | **SPEC**. | Non-contact only. | SX | med |
| S-12 | Wrong-person tracking burst | both | Replaces the subject with a bystander's landmarks for a few frames. | Detectors switch people. | **SPEC**. | Low at short bursts. | LM | med |
| S-13 | Seated vs standing signer | SLR | Moves the signer's torso and lower body between seated and standing. | Webcam signers sit; dataset signers often stand. | **SPEC**. | Low for neutral-space signs. | SX | low |

### Y. Physics-based (9 entries)

Physics controllers and physics-guided diffusion are used to clean and expand motion data for animation, never yet to augment a classifier. In KineticAugment physics is most defensible as a checker inside the generate-check-fix loop, with a few diversity sources for ADL.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| Y-01 | Physics-tracking cleanup | both | Runs edited clips through a tracking controller and keeps the simulated result, or rejects on tracking failure. | Removes edits that only look plausible. | **PUB** (animation): physics tracking corrects generated motion ([PARC][parc]); the common controller has no fingers ([PHC repo][phcrepo]). | Re-attach hands afterwards. | GEN checker | high |
| Y-02 | Push and balance perturbation | ADL | Applies a simulated push mid-clip; the controller recovers. | Stumbles and recoveries. | **PUB** capability ([PHC][phc], not re-verified). | May create fall-like motion. | GEN | high |
| Y-03 | Carried-load posture | ADL | Adds virtual mass to the hands; counter-lean and slower lifts follow. | Carrying changes posture. | **SPEC**. | Low to medium. | GEN, or SX heuristic | med |
| Y-04 | Foot-contact projection | ADL | Removes foot sliding and floating after edits. | Edits break ground contact. | **PUB** ([PhysDiff][physdiff]). | None. | SX | low |
| Y-05 | Physics plausibility gate (PART) | both | Uses simulator tracking error, or kinematic limits, as an accept/reject score. | Filters implausible samples. | **SPEC**; the project's checker already rejects on plausibility limits ([generation_limits_v2.yaml](../../../configs/generation_limits_v2.yaml)). | None. | generate-check-fix checker | med |
| Y-06 | Physics-guided diffusion | both | Projects each denoising step through a simulator. | Physically plausible generated motion. | **PUB** ([PhysDiff][physdiff]; [SimDiff][simdiff]); plausibility trades off against motion quality. | Low. | GEN | high |
| Y-07 | Joint-limit and penetration checks | both | Enforces anatomical joint limits and rejects self-penetration. | Keeps edits on the human manifold. | **PUB** tools: SMPL-X sign data with limits ([SignAvatars][signavatars]); soft-tissue penetration allowance ([ContactOpt][contactopt]). | None. | checker | low |
| Y-08 | Dynamics-consistent re-timing | ADL | Keeps gravity-driven phases (sitting down, falling) within physically possible speeds when re-timing. | A uniformly slowed fall looks impossible. | **SPEC**. | Low. | timing + checker | med |
| Y-09 | Musculoskeletal simulation | ADL | Generates variation through a musculoskeletal model (weakness, stiffness). | Clinically grounded variation. | **PUB** (wearables): simulated post-stroke gait signals ([Sci Rep 2020][msksim]). | Medium. | EXT | moon |


### Z. Generative and synthetic data (24 entries)

Generated motion helps most when real data is scarce or classes are rare, shrinks or turns negative at full data, and hurts when the generator's motion distribution mismatches the target. Every working pipeline adds a quality gate, which is what the generate-check-fix loop provides. No text-to-sign or diffusion model has yet been shown to improve isolated sign recognition on a large ASL benchmark; the only sign evidence is a small label-conditioned generator and retargeted mocap.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| Z-01 | ElderSim / KIST SynADL skeletons | ADL | Adds synthetic elderly skeletons for ETRI's 55 classes (462k clips, 28 views), converted through the round trip. | Same classes, elderly mocap, many views. | **ABL** on ETRI: cross-view ST-GCN +2.96, cross-subject +0.68; NTU→ETRI +2.84 to +3.32 ([ElderSim][eldersim]). | Synthetic-style shortcuts; licence and availability not checked. | EXT + round trip | med |
| Z-02 | Re-render with new bodies and views | both | Fits bodies to real clips and re-renders with varied shape, clothing and view. | View coverage. | **ABL** (RGB): unseen-view 53.6→69.0% on NTU ([SURREACT][surreact]). | Low. | CAM + B-02 (+ E-28) | med |
| Z-03 | Pose transfer to new identities | both | Reenacts real motion with new avatars or diffusion-edited appearance, then re-extracts landmarks. | Appearance-driven detector variation. | **ABL** (RGB, small data): 16 Toyota Smarthome classes 20.46→51.15% ([arXiv 2506.09411][posetransfer]); identity edits in SignNet-1M (summary) ([SignNet-1M][signnet]). | Generated hands are weak. | EXT + E-28 | high |
| Z-04 | Label-conditioned diffusion with refinement | both | Trains a class-conditional motion diffusion model on the real set, samples 5× per real clip, renoises and rejects outliers. | Rare classes and small data. | **ABL**: HumanAct12 ~78.5→83.2; NTU-VIBE at 10% data 75.05→84.43; one negative at 15% (86.70→86.05) ([Dong 2026][dong26]). | Fidelity vs diversity; gate every sample. | GEN + checker | high |
| Z-05 | Text-to-motion with LLM paraphrases | ADL | Writes class descriptions with an LLM, generates with a pretrained text-to-motion model, filters for relevance. | Semantic diversity. | **ABL**: plain pretrained MDM 63.1→83.9% few-shot ([KineMIC][kinemic]); text-only motion lowered UTD-MHAD 78.57→60.09 ([Leng 2025][leng25]). | Object classes collapse to the same arm motion. | GEN + filter | high |
| Z-06 | Few-shot adaptation of a text-to-motion prior | ADL | Adapts a pretrained model to target labels with LoRA and contrastive kinematic mining. | Few-shot classes. | **ABL**: 63.1→86.2% at 10 samples per class ([KineMIC][kinemic]). | Text similarity is not kinematic similarity. | GEN | high |
| Z-07 | Small label-conditioned sign generator | SLR | Trains a label-conditioned MLP on MediaPipe pose; pretrain on its output, fine-tune on real. | Cheap synthetic signs. | **ABL**: +0.7 to +9 points on LSFB, INCLUDE and DiSPLaY ([HandCraft][handcraft]). | Combined with classic augmentation it slightly hurt one model. | GEN | med |
| Z-08 | GAN skeleton generators | both | Kinetic-GAN, Imaginative GAN or cross-domain few-shot GANs. | Older and cheap. | **ABL**: +28% few-shot (summary) ([Fukushi 2024][fukushi]); Kinetic-GAN 81.7% vs 63.1% real-only ([KineMIC][kinemic]). | Mode collapse. | GEN | med |
| Z-09 | Diffusion variation around a real clip | both | Noises a clip's SMPL-X sequence partway and denoises it, conditioned on its label. | Near-copies with controllable distance. | **SPEC**; diversity and fidelity are tunable ([Dong 2026][dong26]). | The noise level sets the risk. | GEN + checker | high |
| Z-10 | Part-body inpainting | both | Regenerates legs and torso while keeping the hands (SLR), or regenerates hands while keeping contacts (ADL). | Diversity only where it is safe. | **SPEC**; diffusion models support part editing ([PriorMDM][priormdm]). | Seams between parts. | GEN | high |
| Z-11 | Motion inbetweening | both | Synthesises missing or occluded frames, or changes transition speed. | Realistic gap filling. | **SPEC** ([CondMDI][condmdi]). | Hallucinated content. | GEN | high |
| Z-12 | Text-driven clip edit | both | Edits an existing clip by instruction ("more slowly", "with the left hand"). | Controlled semantic distance. | **SPEC** ([MotionFix][motionfix]). | Label preservation unknown. | GEN | high |
| Z-13 | Body style transfer | both | Transfers age, fatigue or emotion style with the articulators frozen. | Style variety without touching the hands. | **SPEC** ([Aberman 2020][aberman]; [SMooDi][smoodi]). | Low with hands frozen. | GEN | high |
| Z-14 | Retargeted mocap avatars | SLR | Retargets sign-lexicon mocap onto avatars, renders three views, extracts MediaPipe. | Extra "signers". | **ABL**: front-view 0.14→0.43 ([NGT200][ngt200]). | Lexicon mapping. | EXT + E-28 | med |
| Z-15 | Retrieve and refine | SLR | Retrieves a same-gloss clip from another signer and refines it with a learned residual. | Real motion, new signer. | **SPEC** for recognition ([SignRR][signrr], summary). | Low. | GEN | high |
| Z-16 | Gloss-conditioned sign diffusion | SLR | Generates SMPL-X sign sequences from gloss or text. | Unlimited samples. | **PUB** generator ([Neural Sign Actors][nsa]); a reimplementation collapsed (summary) ([arXiv 2606.01643][collapse]). | Generated signs may be wrong signs; R-03 filter required. | GEN + R-03 | moon |
| Z-17 | Sign token-model sampling | SLR | Samples several decodings per gloss from discrete sign-motion models. | Diversity from discrete models. | **PUB** generators, no recognition result ([semantic RVQ][rvq], summary). | As Z-16. | GEN | moon |
| Z-18 | Generated rare handshapes | SLR | Pretrains on generated handshapes for rare classes. | New pose diversity, not re-rendered poses, paid off. | **ABL**: handshape accuracy 80.62→85.34; a generator on the dataset's own poses gave 80.91; no help on HaGRID ([Rios 2025][rioshs]). | Low. | GEN | med |
| Z-19 | Text-retrieved mocap | ADL | Retrieves ADL-like segments by verb from labelled mocap and retargets them to many bodies. | Real labelled motion. | **SPEC**; mocap coverage of ADL is limited ([arXiv 2604.17971][amassbias]). | Medium. | EXT | med |
| Z-20 | Video-lifted web motion | ADL | Lifts 3D pose from web videos of matching activities and fits SMPL-X. | More motion-accurate than text-generated data. | **ABL** (IMU HAR): video-lifted plus text-generated best, PAMAP2 71.42→90.29; video-lifted alone hurt one dataset (89.49→81.19) ([Leng 2025][leng25]). | Web label noise. | EXT + round trip | high |
| Z-21 | Game-engine animation from 2D pose | ADL | Drives a game-engine character from real 2D pose for smoother, varied clips. | Discontinuous source video. | **PUB** ([4A][fourA]). | Low. | EXT | high |
| Z-22 | Phonology-conditioned sign generator | SLR | Generates a sign from an ASL-LEX phonology vector (handshape, location, movement), enabling unseen glosses. | Zero-shot vocabulary growth. | **SPEC**; phonology is learnable from pose ([Sem-Lex][semlex]). | Generated forms may not be real signs. | GEN | moon |
| Z-23 | Fall and near-fall synthesis | ADL | Generates falls with a generator or a physics controller. | Rare, important events. | **PUB** (synthetic fall data, as cited by [Dong 2026][dong26]). | Must not leak into non-fall classes. | GEN / Y-02 | high |
| Z-24 | Whole-body motion-model sampling | both | Samples nuisance body and face motion from a model trained on whole-body (hands and face) data. | Covers non-manual nuisance. | **SPEC** ([Motion-X][motionx], not re-verified). | Low with hands frozen. | GEN | high |

### L. Learned, adversarial and policy augmentation (14 entries)

Policy search is mature for images and has barely been ported to skeletons; no skeleton AutoAugment or RandAugment study with reported deltas was found. The project already has the operators and documented ranges, so a RandAugment over them is nearly free. Adversarial perturbation in joint space needs a label guard for signs.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| L-01 | RandAugment or TrivialAugment over existing operators | both | Samples N operators and one magnitude (or one random operator) from the catalogue. | Operators and ranges already exist. | **PUB** vision ([RandAugment][randaugment]; [TrivialAugment][trivialaugment]); no skeleton study. | Label-risky operators stay gated. | TR over profiles | low |
| L-02 | Policy search | both | Searches operator probabilities and magnitudes on a held-out signer or subject split. | Dataset-specific policies. | **PUB** vision ([AutoAugment][autoaugment]). | Overfits the validation split. | TR | high |
| L-03 | Population-based schedules | both | Learns per-operator magnitude schedules with population-based training. | Schedules matter. | **PUB** vision ([PBA][pba]). | Compute cost. | TR | high |
| L-04 | Adversarial policy | both | A policy network picks augmentations that maximise training loss, updated online. | Hard samples. | **PUB** vision ([Adversarial AutoAugment][advautoaug]). | Label drift without a guard. | TR | high |
| L-05 | Adversarial skeleton perturbation | ADL | Adversarial data augmentation on skeleton coordinates. | Domain generalisation. | **ABL**, near-null: 54.7 vs 54.4 cross-dataset ([Recover-and-resample][rnr]). | Low. | TR | med |
| L-06 | Anatomical gradient attack in joint-angle space | both | Gradient attack on SMPL-X joint angles, clipped to the plausibility limits. | Worst-case but anatomical edits. | **SPEC**; skeleton classifiers are vulnerable to small plausible perturbations ([arXiv 2606.13022][advattack]). | Finger angles are phonemic; check with R-03. | SX + TR | high |
| L-07 | Adversarial augmentation mixing | both | Adversarially weights mixtures of augmentations. | Robustness to compositions. | **PUB** vision ([AugMax][augmax]). | Low. | TR | high |
| L-08 | Teacher-guarded adversarial augmentation | both | Adversarial augmentation constrained so a teacher still classifies it correctly. | A label guard for L-04 and L-06. | **PUB** vision ([TeachAugment][teachaugment]). | Low. | TR | high |
| L-09 | Learned operator composition | both | A generator learns sequences of domain operators. | Realistic compositions. | **PUB** ([TANDA][tanda]). | Low. | TR | high |
| L-10 | Worst-of-k sampling | both | Draws k parameter sets and trains on the highest-loss one that passes the checker. | Cheap adversarial pressure. | **SPEC**. | The checker must pass. | TR + checker | med |
| L-11 | Actionlet-aware augmentation | ADL | Locates action-relevant joints by gradients and applies strong augmentation only elsewhere. | Protects discriminative regions. | **ABL** in the original paper (not re-verified) ([ActCLR][actclr]). | Low. | TR | high |
| L-12 | Recogniser-steered generation | both | Couples classifier and generator so recognition guides sampling. | Useful samples, not just plausible ones. | **PUB** (summary) ([arXiv 2604.17090][marrying]). | Feedback loops. | GEN + TR | moon |
| L-13 | Per-class learned strength | both | Learns augmentation magnitudes per class. | Signs differ in tolerance; one global range is wrong for many. | **SPEC**. | Low. | TR | high |
| L-14 | Held-out-signer meta-learning | both | Tunes augmentation by meta-gradient on held-out signers or subjects. | Targets signer independence directly. | **SPEC**. | Compute cost. | TR | moon |

### R. Training procedure and test time (24 entries)

These act like augmentation without editing a clip, or decide how edited and synthetic clips enter training. The two best-evidenced rules are to gate synthetic samples and to pretrain on them rather than mix them with real data.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| R-01 | Plausibility gating (PART) | both | Rejects or repairs every augmented or generated clip with the plausibility checker. | Bad samples cost accuracy. | **ABL**: removing the refinement and rejection module cost ~2.4 points ([Dong 2026][dong26]); a relevance filter cut generation effort by half ([IMUGPT 2.0][imugpt2]). | None. | generate-check-fix loop | low |
| R-02 | Teacher-confidence gating | both | Keeps synthetic samples a real-trained teacher assigns to the intended class above a loose threshold. | A semantic check the physics checker cannot make. | **SPEC**. | Removes the hard samples that make synthetic data useful; keep it loose. | TR | med |
| R-03 | Phonology-consistency filter | SLR | Rejects edits whose predicted ASL-LEX phonology differs from the source sign's. | An automatic label check for hand edits. | **SPEC**; phonology classifiers reach 0.81–0.92 per feature from pose ([Sem-Lex][semlex]). | A 19% flexion error rate limits sensitivity; add a geometric check. | TR + classifier | med |
| R-04 | Phonology auxiliary heads | SLR | Adds ASL-LEX feature heads beside the gloss head; edits that change phonology change the auxiliary labels. | Phonology supervision helps and makes edits checkable. | **ABL**: +3 to +9 top-1 on WLASL ([Kezar 2023][kezar]); +2 overall, +6 few-shot (summary) ([Sem-Lex][semlex]). | None. | TR | med |
| R-05 | Synthetic pretraining, real fine-tuning | both | Pretrains on heavily augmented or synthetic data, then fine-tunes on real data. | Mixing synthetic with real can hurt. | **ABL**: stitched pretraining 13.68 vs mixed 10.73 BLEU-4 ([Walsh PDF][walshpdf]); used by ([HandCraft][handcraft]). | None. | TR | low |
| R-06 | Capped, annealed synthetic share | both | Caps the synthetic share (0.4× to 5× real depending on regime) and anneals it down. | Gains shrink with more real data. | **PUB**: peak at ~40% synthetic ([Jiang 2023][jiang23]); 5× in ([Dong 2026][dong26]); per-class proportion control ([SynthDa][synthda]). | None. | TR | low |
| R-07 | Separate normalisation for synthetic batches | both | Separate batch-norm statistics or a domain token for synthetic and real batches. | Keeps synthetic statistics out of real ones. | **PUB** vision ([AdvProp][advprop]). | None. | TR | low |
| R-08 | Real-to-edited consistency loss | both | Penalises prediction differences between a clip and its SMPL-X-edited twin. | Pairs are free with the round trip. | **PUB** vision ([AugMix][augmix]; [UDA][uda]). | Label-safe edits only. | TR | med |
| R-09 | Semi-supervised pseudo-labelling | both | Pseudo-labels unlabelled sign or home video under strong augmentation. | Large unlabelled pools exist. | **PUB** vision ([FixMatch][fixmatch]; [Noisy Student][noisystudent]). | Confirmation bias. | TR | high |
| R-10 | Test-time augmentation | both | Averages predictions over mirror, view, speed or several clips. | Cheap robustness. | **ABL**: multi-crop testing raised the N→P transfer 70.5→76.5 but lowered EA→N 42.4→40.8 (the paper's NTU/ETRI/PKU benchmark) ([Recover-and-resample][rnr]). | Mirror only mirror-safe classes. | TR inference | low |
| R-11 | Cross-modal distillation | both | Distils an RGB or 3D teacher into the landmark student. | Teachers see objects and fingers better. | **PUB** ([cross-modal KD][crossmodalkd]; [part-level skeleton distillation][distillhq]). | None. | TR | high |
| R-12 | Multi-skeleton ensemble | both | Ensembles models trained on several skeleton formats or estimators. | Estimator diversity at inference. | **PUB** ([MS-CLR][msclr]). | Inference cost. | TR | med |
| R-13 | Masked-modelling pretraining | both | Pretrains by reconstructing masked joints, frames, clips or streams. | Strong representations from unlabelled pose. | **ABL**: +13 points on MSASL100 from pretraining, 40% mask best ([SignBERT+][signbertp]); tube masks +3.6 ([Skeleton2vec][skeleton2vec]); multi-stream masking ([SHuBERT][shubert]). | None. | TR | high |
| R-14 | Contrastive pretraining with weak and extreme views | both | Pairs weakly and strongly augmented views with a distribution-divergence term. | Uses strong augmentation without plain cross-entropy. | **ABL**: extreme views alone 71.3 vs 75.0; combined 78.9 ([AimCLR][aimclr]); geometric-only views gave no sign gain ([OpenHands SSL][openhandsssl]). | None. | TR | high |
| R-15 | Shuffle-pretext pretraining | ADL | Pretrains on predicting spatio-temporal shuffles. | Best NTU→ETRI result in one benchmark. | **ABL**: NTU→ETRI 59.1 vs ERM 54.9 ([Recover-and-resample][rnr]). | None. | TR | med |
| R-16 | Detector-noise domain randomisation | both | Randomises the whole noise model (dropout, jitter, swap, smoothing) per batch. | Bridges round-trip landmarks to deployed ones. | **PUB** general method ([domain randomisation][domrand]). | None. | TR + family E | med |
| R-17 | Repeated augmentation in a batch | both | Puts several augmented copies of one clip in the same batch. | Lower gradient variance across augmentations. | **SPEC**. | None. | TR | low |
| R-18 | Tail oversampling with stronger augmentation | both | Oversamples rare classes and augments them harder. | Long tails in rare glosses and some ADL sets. | **SPEC**. | Overfitting to augmented tails. | TR | low |
| R-19 | Consistent short-gap filling | both | Interpolates gaps of at most 2 frames the same way at training and test. | Removes trivial missingness noise. | **ABL**: BLEU-4 2.17→2.43 ([Železný 2025][zelezny]). | Longer gaps. | preprocessing | low |
| R-20 | Real/synthetic domain confusion | both | Trains the encoder so a discriminator cannot tell real from edited or synthetic clips. | Removes "synthetic look" shortcuts. | **SPEC**. | Can erase useful signal. | TR | high |
| R-21 | Augmentation annealing | both | Lowers augmentation strength in the final epochs. | Fits the clean distribution at the end. | **SPEC**. | None. | TR | low |
| R-22 | Decoder input masking | SLR (sequence output) | Masks 20% of decoder input tokens. | Regularises autoregressive decoders. | **PRAC** ([Henkel][henkel]). | None. | TR | low |
| R-23 | Strength curriculum | both | Grows augmentation strength over training with consistency across levels. | Hard augmentation hurts early. | **ABL**: 56.3 vs 54.4 cross-dataset ([Recover-and-resample][rnr]; [HiCLR][hiclr]). | None. | TR | med |
| R-24 | Class relevance specification | both | Writes, per class, which channels carry the class and which are free: from ASL-LEX 2.0 fields for signs (sign type, handshape, location, movement), from an LLM for ADL classes and missing signs, then checks each field against data (per-channel spread across signers, accuracy drop when a trained classifier loses that channel) and sends disagreements to human review. | M-21 and M-22 are only as safe as the spec, and LLM descriptions of ASL signs are unreliable. | **PUB** for the ASL-LEX fields; **SPEC** for the LLM plus data check. | A channel wrongly marked irrelevant teaches the model to ignore a cue it needs; the data check is the gate. | configs (per-class YAML) + TR analysis | med |

### X. Cross-dataset, cross-lingual and cross-format (11 entries)

Other datasets are the best-measured "augmentation" for low-resource sign recognition, and the SMPL-X round trip is a natural bridge: it maps any source (other sign languages, Kinect skeletons, web video) into one landmark distribution before training.

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| X-01 | Multilingual pretraining through the round trip | SLR | Fits other sign languages' landmarks through the same SMPL-X round trip and pretrains on all of them. | One landmark distribution, far more data. | **ABL**: ASL pretraining +14–24 points on Icelandic SL; multilingual training 1.41→28.86% on 849 classes ([Ingimundarson 2026][ingimundarson]). | None for labels. | EXT + round trip | high |
| X-02 | Per-language heads | SLR | One classification head per language over a shared encoder. | Low-resource targets gain most. | **PUB** (summary) ([Logos][logos]). | None. | TR | med |
| X-03 | Shared phonology heads across languages | SLR | Maps other languages' handshapes to ASL-LEX-like classes and shares auxiliary heads. | Phonological categories transfer. | **SPEC**. | Inventories differ. | TR | high |
| X-04 | Verified cognate positives | SLR | Uses other-language clips as positives only from a verified cognate list. | More examples of shared signs. | **SPEC**; no public cognate list found. | False friends. | EXT | high |
| X-05 | Cross-language look-alikes as negatives | SLR | Uses non-cognate look-alike signs as hard negatives or an "other" class. | Sharper boundaries. | **SPEC**. | Low as negatives. | TR | high |
| X-06 | Cross-community style transfer | SLR | Applies other communities' signing-space, rate and face-activity statistics to ASL clips. | Style diversity. | **SPEC**. | Low. | P-24 sampler | high |
| X-07 | Large pose-corpus pretraining | SLR | Pretrains on a multi-language pose corpus. | Scale. | **PUB** (summary) ([SignVerse-2M][signverse]). | None. | EXT | high |
| X-08 | Skeleton-format bridging | ADL | Converts Kinect-25 and MediaPipe-33 through SMPL-X and adds joint-set dropout to match formats. | ETRI ships Kinect skeletons; the classifier reads MediaPipe. | **SPEC**. | Mapping errors. | round trip | med |
| X-09 | Cross-dataset ADL pretraining | ADL | Pretrains on NTU-120, Toyota Smarthome or large pose corpora converted through the round trip, class-matched where possible. | NTU→ETRI is an established transfer protocol. | **PUB** ([UNIK][unik]); NTU→ETRI 25-class protocol ([ElderSim][eldersim]). | Class mismatch. | EXT | med |
| X-10 | SLR/ADL cross-domain negatives | both | Uses ADL hand-near-face motions (scratching, glasses, eating) as a "not a sign" class for SLR; pretrains ADL hand streams on sign data. | Each domain holds the other's distractors. | **SPEC**. | Some ADL motions resemble signs. | EXT + TR | high |
| X-11 | Gesture data for hand pretraining | both | Pretrains the hand encoder on gesture datasets. | More hand variety. | **SPEC**; generated data did not help on a large gesture set ([Rios 2025][rioshs]). | Domain gap. | EXT | med |


## Known anti-patterns

These are augmentations, or ways of using them, that measurably hurt in at least one published setting or in the project's own measurements. Most are not banned outright; they are why the glossary entries above carry gates, small ranges or domain restrictions. Settings differ (RGB, translation, SSL, HAR), so each harm is evidence about risk, not a universal law.

| Anti-pattern | What happened | Source | Glossary handling |
|---|---|---|---|
| In-plane rotation at scale | Worst single augmentation in pose-based translation (BLEU-4 2.17→1.61); no measurable effect from 1° to 32° on WLASL100 | [Železný 2025][zelezny]; [Woods & Rana][woods] | G-11 excluded from profiles; never roll |
| Shoulder and wrist rotation of ±7.5° | Lowered BLEU-1 (16.39 and 16.05 vs 17.47) while elbow rotation was neutral | [Železný 2025][zelezny] | K-01 keeps shoulder and wrist small, elbow larger |
| Unconditional horizontal flip on signs | −1.3 on WLASL (RGB); authors disabled it there and blacklisted side-specific signs elsewhere | [Kvanchiani][kvanchiani] | G-22 gated by a blacklist |
| Temporal crop on isolated signs | 32-frame trims and offsets cost 1.8 and 2.1 points; crops can reduce a compound to one root sign | [Woods & Rana][woods]; [ASL Citizen][aslcitizen] | T-07 ADL only; T-06 expand-only for SLR |
| Heavy keypoint noise | −3.4 at λ 0.512 on WLASL100; noise alone −1.6 on a 20-class task | [Woods & Rana][woods]; [Algafri 2025][algafri] | E-01 small σ only |
| Temporal reversal on mixed-direction classes | Significant drops on NTU-60, which contains reverse pairs | [Xin 2024][xin24] | T-12 cyclic allow-list; T-13 relabels |
| Time interpolation (upsampling) and time warping on NTU-60 | Significant drops, though they helped smaller datasets | [Xin 2024][xin24] | T-02 mild; no upsampling entry |
| Shear, scaling, projection and joint cropping in 3D HAR | Mostly negative on MSR Action3D; projection worst on NTU-60; shear lowered SSL KNN 84.5→83.2 | [Xin 2024][xin24]; [STARS][stars] | G-12 2D-only; axis masks left out of supervised training |
| Extreme augmentation with plain objectives | AimCLR's extreme set alone fell to 71.3 from 75.0; it helped only with a divergence term | [AimCLR][aimclr] | R-14 |
| Geometric-only contrastive views for signs | No fine-tuning gain on INCLUDE | [OpenHands SSL][openhandsssl] | R-13 masking preferred |
| Mixup on transformers | Worked for CNNs, not transformers (unquantified) | [GISLR 2nd][gislr2] | M-01 low priority |
| Segment aggregation and some TTA | TSN-style aggregation 54.0 vs ERM 54.4; multi-crop testing lowered one transfer direction 42.4→40.8 | [Recover-and-resample][rnr] | R-10 test per direction |
| Gap interpolation for every model | Interpolation lowered DeGCN under random dropout (42.7→38.3) | [SHARDeg][shardeg] | F-11 trains on several fill modes |
| Smoothed stitching and reused sentences | L2-smoothed clip selection hurt; reusing original sentences scored 20.04 vs baseline 21.38; synthetic data in VLP pretraining collapsed BLEU-4 to ~11 | [Robotka 2026][robotka] | Q-02 keeps crude transitions and new sentences |
| Mixing stitched synthetic data with real data | 10.73 BLEU-4 mixed vs 13.68 as pretraining | [Walsh PDF][walshpdf] | R-05 |
| Text-only or mismatched generated motion | Text-generated motion lowered UTD-MHAD F1 78.57→60.09; video-lifted motion lowered HAD-AW 89.49→81.19 | [Leng 2025][leng25] | Z-05, Z-20 gated and capped |
| Generated motion at near-full data | BlockGCN 86.70→86.05 at 15% data; high sampling diversity without refinement 81.98→80.77 | [Dong 2026][dong26] | Z-04 with R-01 |
| Synthetic clinical motion on some architectures | CNN fell 90.17→87.97 while a GRU gained | [arXiv 2606.06048][llmgait] | A-05 to A-08 evaluated per model |
| Synthetic plus classic augmentation on some models | Mamba-SL 54.5→54.1 | [HandCraft][handcraft] | Z-07 ablated with and without family G |
| Re-rendering poses the data already has | A generator trained on the dataset's own poses barely moved accuracy (80.91 vs 80.62) | [Rios 2025][rioshs] | Z-18 targets new diversity |
| Classifier that sees objects but not fake ones | One fake "book" node dropped accuracy to 58.7% | [ST-VGCN][stvgcn] | O-18 required with O-17 |
| Gloss-conditioned sign diffusion | A best-effort reimplementation collapsed (summary only) | [arXiv 2606.01643][collapse] | Z-16 moonshot with filter |
| Body-shape augmentation for SLR (project) | Between-signer proportion spread 2.9–5.7% sits at MediaPipe's noise floor | [Augmentation_Ranges.md](../../Augmentation_Ranges.md) | B-01 opt-in only |
| Per-clip ridge expression jitter (project) | Moves face points 0.27–0.40 mm, below the clip's own 1.3 mm spread | [Week 5](../../Week5_Face_Finger_Augmentations.md) | N-02 replaces it |
| Unguarded finger noise (project) | Changes the handshape signature in 8.2% of runs; the guarded version still 11.2% | [Week 5](../../Week5_Face_Finger_Augmentations.md) | H-03 to H-05 |

## Open gaps and measurement agenda

The literature cannot settle most of this glossary. The entries most specific to KineticAugment (families P, A, O, S, Y and most of H and N) have no recognition evidence at all, and several measured numbers come from tasks other than isolated classification. The agenda below lists what the project would have to measure itself, roughly in the order that unblocks the most entries.

1. **One-at-a-time ablations with seeds and per-class deltas.** Single augmentations at 100 classes sit inside seed noise ([Woods & Rana 2023][woods]), so every arm needs 3–5 seeds on a signer-independent, large-vocabulary split (ASL Citizen or WLASL2000) and on ETRI cross-subject and cross-view splits. Per-class deltas are what populate the mirror blacklist, the cyclic-class allow-list and the object-class split.
2. **MediaPipe failure statistics on project clips.** Hand-dropout burst lengths (for D-02), per-finger dropout rates (D-05), dropout against hand speed (D-03) and proximity (D-04), handedness-swap and ghost-hand rates (E-09, E-10), the jitter spectrum at rest (E-04), face-mesh drift against the pose nose (E-13) and z error against the SMPL-X fit (F-06, E-02). None of these is published for MediaPipe; the round trip supplies the pseudo ground truth (E-17).
3. **Natural spread in project data.** Location SDs per ASL-LEX minor location in a face-anchored frame, MANO joint-angle spread per handshape for selected and non-selected fingers, palm-normal spread per orientation class, path-length spread per gloss, and head-pose and brow spread on citation clips. These turn the design-inference ranges in H, N and P into fitted distributions.
4. **ETRI class audit.** Split the 55 classes into finger-resolution and object-identity groups, list reverse pairs (for T-12 and T-13), cyclic classes (T-17), posture-defined classes (gates for G-19, K-10, A-11) and any side-specific classes (G-22). Measure skeleton-only per-class accuracy first, since no such result was found for ETRI.
5. **Contact-window detector validation.** Families O, A and S depend on O-01. Validate kinematic contact detection against hand-contact detector flags ([Hands23][hands23]) or a small hand-labelled ETRI subset.
6. **Gate calibration.** Measure the phonology classifier's flip rate on unaugmented re-fits as the baseline augmented clips must not exceed (R-03), and the handshape-signature change rate of every hand edit (target 0%).
7. **Synthetic-look diagnostic.** Train a real-vs-edited and real-vs-generated discriminator on landmarks and report its AUC per edit and generator. No study measures shortcut learning on synthetic skeletons; this is the cheapest check on families Z, P and A.
8. **Render-and-re-extract pilot.** Compare projected joints with MediaPipe run on renders of the same edited SMPL-X (E-28), then train on each. No study has measured this for a landmark classifier.
9. **Clinical parameters before family A.** Tremor frequency bands, kyphosis angles, range-of-motion limits and gait changes by age need clinical sources; none were collected.
10. **Data access and licences.** KIST SynADL availability and licence (Z-01) were not checked. ASL-LEX is listed as CC BY 4.0 on its download page and CC BY-NC 4.0 in the footer ([finger and face report](Finger%20and%20face%20augmentation%20evidence.md)); resolve this before ASL-LEX-gated entries ship beyond research.
11. **Open evidence gaps the project could be first to fill.** No published recognition test exists for any phonological augmentation (family P), any hand-object generator (O-05 to O-12), any physics-based augmentation (family Y), any skeleton RandAugment or policy search (L-01 to L-03), or RGB-to-landmark distillation for signs (R-11). Each is a publishable negative or positive result.

## Sources

Every external source cited above, grouped by area. "(summary only)" marks sources seen only as an abstract or search summary; "(not re-verified)" marks well-known arXiv IDs cited from memory by the research notes and not opened in this pass.

### Project documents

- [Augmentation_Ranges.md](../../Augmentation_Ranges.md): proven vs used ranges of the week-4 augmentations
- [Week5_Face_Finger_Augmentations.md](../../Week5_Face_Finger_Augmentations.md): measured behaviour of the finger and face augmentations
- [augmentations/index.md](../../../src/kinetic_augment/augmentations/index.md): implemented augmentation modules
- [configs/generation_limits_v2.yaml](../../../configs/generation_limits_v2.yaml): plausibility limits used by the checker
- [Sign augmentation tolerance evidence](Sign%20augmentation%20tolerance%20evidence.md)
- [Finger and face augmentation evidence](Finger%20and%20face%20augmentation%20evidence.md)
- [Object handling for ADL augmentation](Object%20handling%20for%20ADL%20augmentation.md)

### Sign language recognition, production and datasets

- [Henkel et al., Kaggle ASL Fingerspelling 2023, 1st-place solution (code and configs)][henkel]
- [Toporov, Forrat and Zhao, Kaggle Isolated Sign Language Recognition 2023, 2nd-place solution][gislr2]
- [Boháček and Hrúz, Sign Pose-based Transformer (SPOTER), WACVW 2022][spoter]
- [Železný et al., augmentation and preprocessing ablation for pose-based sign language translation, arXiv 2507.01532, 2025][zelezny]
- [Zuo et al., Spoken2Sign (SMPL-X sign vocabulary; 3D rotation augmentation), arXiv 2401.04730][spoken2sign]
- [Kvanchiani et al., Training Strategies for Isolated Sign Language Recognition, arXiv 2412.11553][kvanchiani]
- [Laines et al., isolated sign recognition with pose transformers and augmentation ablation, arXiv 2304.05403][laines]
- [Desai et al., ASL Citizen, arXiv 2304.05934][aslcitizen]
- [Woods and Rana, augmentation sweep on corrected WLASL100 (2D keypoints), 2023][woods]
- [Algafri et al., semi-supervised sign recognition with normalisation and augmentation, arXiv 2504.16640][algafri]
- [Ranum et al., NGT200 multi-view isolated sign recognition with avatar data, arXiv 2409.15284][ngt200]
- [Watkins et al., viewing angle and BSL sign recognition by Deaf signers, 2024][watkins24]
- [Fischer, Delhorne and Reed, effects of rapid sign presentation on ASL identification, JSLHR 1999][fischer99]
- [Tran et al., intelligibility of mobile sign language video by frame rate, 2015][tran15]
- [Shi, fingerspelling recognition and left-handed signing in ChicagoFSWild, arXiv 2308.12419][shi23]
- [Zuo et al., Natural Language-Assisted Sign Language Recognition (NLA-SLR), arXiv 2303.12080][nlaslr]
- [Hu et al., SignBERT+, arXiv 2305.04868][signbertp]
- [SHuBERT, multi-stream masked pretraining for sign language, arXiv 2411.16765][shubert]
- [Selvaraj et al., OpenHands (pose-based SLR and self-supervised pretraining), arXiv 2110.05877][openhandsssl]
- [Robotka et al., LLM-guided video stitching for sign language translation, arXiv 2606.11925, 2026][robotka]
- [Walsh, Ivashechkin and Bowden, stitched sign data and appearance synthesis for translation, arXiv 2506.09643, 2025][walsh]
- [Walsh, Ivashechkin and Bowden, SLTAT 2025 paper (speed and mixing results)][walshpdf]
- [BRAID, composing isolated signs into continuous signing, arXiv 2605.14705 (summary only)][braid]
- [Zuo et al., online continuous sign recognition with pseudo-segment augmentation, arXiv 2401.05336 (summary only)][zuo24]
- [Rios et al., HandCraft: dynamic sign generation for synthetic data augmentation, arXiv 2508.14345][handcraft]
- [Rios et al., generated handshape data for handshape recognition, arXiv 2507.17008][rioshs]
- [Kezar, Thomason and Sehyr, phonological feature supervision for isolated sign recognition, EACL 2023][kezar]
- [Kezar et al., The Sem-Lex Benchmark, arXiv 2310.00196][semlex]
- [Sehyr et al., ASL-LEX 2.0, 2021][sehyr]
- [Isharah-Selfie, one-handed Saudi Sign Language dataset, arXiv 2610.33200, 2026][isharah]
- [Ingimundarson et al., cross-lingual transfer for Icelandic Sign Language recognition, arXiv 2609.25862, 2026][ingimundarson]
- [Logos, multilingual sign recognition with per-language heads, EMNLP 2025 (summary only)][logos]
- [SignVerse-2M pose corpus, arXiv 2605.01720 (summary only)][signverse]
- [SignNet-1M, avatar and diffusion-augmented sign dataset, arXiv 2606.24361 (summary only)][signnet]
- [Yu et al., SignAvatars (SMPL-X sign motion dataset), arXiv 2310.20436][signavatars]
- [Baltatzis et al., Neural Sign Actors, arXiv 2312.02702 (summary only)][nsa]
- [Conditional collapse in sign language production, arXiv 2606.01643 (summary only)][collapse]
- [Semantic residual VQ for sign production, arXiv 2611.06781 (summary only; cites T2S-GPT)][rvq]
- [SignRR, retrieve-and-refine sign production, arXiv 2608.28568 (summary only)][signrr]
- [Sign-Aware Hard Negative Mining, arXiv 2607.09263 (summary only)][san]
- [SKIM, skeleton-based isolated sign recognition with part mixing (summary only)][skim]
- [Perea-Trigo et al., face swapping for Spanish isolated sign recognition, 2024][perea]
- [Mouth and eye contribution to DGS sign recognition, arXiv 2507.20884][dgsmouth]
- [Duarte et al., How2Sign, arXiv 2008.08143][how2sign]

### Sign linguistics, perception and hand anatomy

- [Tyrone and Mauk, sign lowering and phonetic reduction in ASL (motion capture), 2010][tm10]
- [Tyrone and Mauk, rate and context effects on ASL sign location, 2012][tm12]
- [Mauk and Tyrone, location in ASL signs and coarticulation, 2012][mt12]
- [Russell, Wilkinson and Janzen, ASL sign lowering as undershoot, 2011 (draft)][russell11]
- [Lucas, Bayley, Rose and Wulf, location variation in ASL, Sign Language Studies 2002][lucas02]
- [Bayley, Lucas and Rose, phonological variation in the ASL 1 handshape, 2002][bayley02]
- [Crasborn, Phonetic implementation of phonological categories in Sign Language of the Netherlands, 2001 (dissertation notice)][crasborn]
- [Wilbur and Schick, linguistic stress in ASL, 1987][wilburschick]
- [Wilbur, effects of varying rate of signing on ASL, 2009][wilbur09]
- [Wilbur, eyeblinks and ASL phrase structure, 1994][wilbur94]
- [Wilbur and Patschke, syntactic correlates of brow raise in ASL, 1999][wilburpatschke]
- [Weast, questions in ASL: brow height measurements, 2008][weast]
- [Veinberg and Wilbur, negative headshake in ASL, 1990][veinberg]
- [Malaia and Wilbur, kinematics of telic and atelic verbs in ASL][malaia]
- [Becker, weak drop and iconicity in ASL two-handed signs, 2022][becker22]
- [Lepp, De Sisto and Shterionov, weak add, prop and drop, sign-lang@LREC 2026 (abstract)][lepp26]
- [Tamminga, Fisher and Hochgesang, weak-hand lowering pilot (summary only; URL attribution unverified)][tamminga]
- [McCaskill, Lucas, Bayley and Hill, The Hidden Treasure of Black ASL (course excerpt; summary only)][mccaskill]
- [CORDIS project "On the other hand": hand dominance in Corpus NGT][cordis]
- [Schlehofer and Tyler, L2 ASL learner error poster, RIT NTID 2016 (summary only)][ritl2]
- [L2 sign learner error taxonomy review, Sign Language & Linguistics 7.1 (summary only)][l2tax]
- [Grosvald and Corina, location-to-location coarticulation in ASL, 2012][grosvald]
- [Napoli and Wu, Battison's symmetry and dominance conditions][napoli]
- [Summary of Klima and Bellugi (1979) and Rathmann (2005) on ASL aspect][rathmann]
- [McCullough and Emmorey, categorical perception of linguistic vs affective facial expressions, 2009][mccullough]
- [Liddell, American Sign Language Syntax, 1980 (record; content unverified)][liddell]
- [Mouth actions across signers in a BSL corpus, UCL][uclmouth]
- [Mouthing frequency in French Sign Language][lsfmouth]
- [Jerde et al., coarticulation in fluent fingerspelling, 2003][jerde]
- [Keane, Brentari and Riggle, pinky extension coarticulation in ASL fingerspelling, 2015][keane]
- [de Meijer et al., coarticulation of thumb and spread in NGT B-handshape signs, 2017][demeijer]
- [Shield and Meier, palm orientation and movement errors in sign imitation, 2018][shield18]
- [Poizner, Bellugi and Lutes-Driscoll, point-light perception of ASL, 1981][poizner]
- [Huenerfauth, pause placement and comprehension of ASL animation, 2009][huenerfauth]
- [Al-Khazraji et al., timing preferences for sign avatars, 2021][alkhazraji]
- [Parish, Sperling and Landy, intelligent frame selection for ASL video, 1990][parish]
- [In-vivo DIP/PIP flexion ratios, PeerJ 14051][dipratio]

### Skeleton action recognition, ADL and clinical motion

- [PYSKL pose augmentation pipeline (RandomRot, RandomScale, RandomGaussianNoise)][pyskl]
- [Guo et al., AimCLR, AAAI 2022][aimclr]
- [Xin et al., systematic study of skeleton data augmentation, Electronics 2024][xin24]
- [STARS, self-supervised skeleton learning with per-augmentation KNN results, arXiv 2407.10935][stars]
- [Dong et al., Generative Data Augmentation for Skeleton Action Recognition, arXiv 2604.14933, 2026][dong26]
- [Zhang et al., View Adaptive RNN (VA-LSTM), ICCV 2017 (not re-verified)][valstm]
- [Recovering Complete Actions for Cross-dataset Skeleton Action Recognition (recover-and-resample), NeurIPS 2024][rnr]
- [SkeleMixCLR, arXiv 2207.03065][skelemix]
- [Shap-Mix, Shapley-guided mixing for long-tailed skeleton recognition, IJCAI 2024][shapmix]
- [Liu et al., Balanced Representation Learning for Long-tailed Skeleton Action Recognition, arXiv 2308.14024][balancedlt]
- [Ta-CNN (SkeletonMix), AAAI 2022][tacnn]
- [Liu et al., Skeleton-CutMix, IEEE TIP 2023][skcutmix]
- [Attack-Augmentation Mixing-Contrastive skeletal representation learning, arXiv 2304.04023][attaug]
- [HiCLR, hierarchical consistent contrastive learning, AAAI 2023][hiclr]
- [Skeleton2vec, arXiv 2401.00921][skeleton2vec]
- [Decoder-free masked modelling with contiguous joint masking, arXiv 2603.10648][contigmask]
- [Mao et al., MAMP motion-aware masked prediction, ICCV 2023 (not re-verified)][mamp]
- [Lin et al., ActCLR actionlet-dependent contrastive learning, CVPR 2023 (not re-verified)][actclr]
- [Mathe et al., occlusion-aware skeleton action recognition, Sensors 2025][mathe25]
- [Body-part removal for occlusion robustness, Sensors 25(4):1163, 2025][sensors25occ]
- [Chen et al., adaptive spatial masking and occluded NTU benchmarks, arXiv 2309.12029][chen23]
- [Cormier et al., realistic data augmentation for real-world skeleton action recognition, WACVW 2024][cormier]
- [Hwang et al., ElderSim synthetic data platform and KIST SynADL, IEEE Access 2021][eldersim]
- [Jang et al., ETRI-Activity3D, arXiv 2003.01920][etri]
- [Shahroudy et al., NTU RGB+D, CVPR 2016 (class list not re-verified)][ntu]
- [Varol et al., SURREACT synthetic humans for action recognition from unseen viewpoints, IJCV 2021][surreact]
- [Synthetic human action video generation with pose transfer, arXiv 2506.09411][posetransfer]
- [Cazzola and Alboody, KineMIC: Kinetic Mining in Context, arXiv 2512.11654][kinemic]
- [Leng, Iyer and Ploetz, synthetic generation vs augmentation for HAR, arXiv 2506.07612][leng25]
- [IMUGPT 2.0, arXiv 2402.01049][imugpt2]
- [Transformer-guided diffusion augmentation for skeleton action recognition, arXiv 2302.13434][jiang23]
- [Fukushi et al., few-shot generative model for skeleton action synthesis, WACV 2024 (summary only)][fukushi]
- [NVIDIA SynthDa synthetic data augmentation for action recognition (blog)][synthda]
- [4A: animation-based augmentation for action recognition, arXiv 2404.06741][fourA]
- [GAITGen, pathological gait generation, NeurIPS 2025][gaitgen]
- [LLM-conditioned pathological gait synthesis, arXiv 2606.06048][llmgait]
- [PGcGAN pathology-conditioned gait generation, arXiv 2603.14409][pgcgan]
- [Parkinsonian gait severity via normal/pathological blending, Sensors 22(12):4463, 2022][pdblend]
- [Conditional GANs for stroke-survivor reaching data, arXiv 2406.09451][strokegan]
- [Survey of older adults in motion-capture datasets, arXiv 2511.11713][oldmocap]
- [MotionPersona, arXiv 2506.00173][motionpersona]
- [AStF motion style transfer, arXiv 2511.04192][astf]
- [Two-person interaction augmentation with skeleton priors, arXiv 2404.05490][twoperson]
- [Yang et al., UNIK universal skeleton pretraining, arXiv 2107.08580][unik]
- [MS-CLR, multi-skeleton contrastive learning, arXiv 2508.14889][msclr]
- [Part-level contrastive distillation from high- to low-quality skeletons, arXiv 2404.18206][distillhq]
- [Bias in motion-capture datasets for action recognition, arXiv 2604.17971][amassbias]
- [Marrying text-to-motion generation with skeleton-based action recognition, arXiv 2604.17090 (summary only)][marrying]
- [Quality-preserving imperceptible adversarial attack on skeleton HAR, arXiv 2606.13022][advattack]

### Pose estimation and capture

- [MediaPipe Hands joint-angle error against marker motion capture (PMC11858933)][mperr]
- [Zhang et al., MediaPipe Hands, CVPRW 2020][mphands]
- [MediaPipe Hands documentation (handedness and mirrored input)][mpdocs]
- [De Coster et al., pose estimators and keypoint processing for sign recognition (VGT), arXiv 2306.17558][decoster]
- [Pu, Chong and Lim, metamorphic robustness testing of hand detectors, arXiv 2303.04566][pu23]
- [Benitez-Garcia and Takahashi, VERA-Hand estimator benchmark, arXiv 2610.32517][verahand]
- [Hoang et al., TAGN noise augmentation for robust 3D pose lifting, arXiv 2312.06797][tagn]
- [UPose3D, arXiv 2404.14634][upose3d]
- [Malzard et al., SHARDeg skeleton HAR degradation benchmark, arXiv 2505.18048][shardeg]
- [Casiez et al., One-Euro filter][oneeuro]
- [Zeng et al., SmoothNet, ECCV 2022][smoothnet]
- [O'Brien et al., eight pose estimators for sign language translation, arXiv 2604.24609, 2026][obrien]
- [Amprimo et al., depth-enhanced MediaPipe hand tracking (GMH-D), arXiv 2308.01088][amprimo]
- [BlazePose Heavy knee-angle validity and session drift, JMIR preprint 102399 (summary only)][blazeknee]
- [H.264 compression effects on keypoints and gait recognition, arXiv 2404.12183][h264]
- [Sony AI, limitations in fairness evaluations of human pose estimation][sonyai]
- [Blink blendshape entanglement in face tracking, arXiv 2601.08234][blinkent]

### Objects, scenes and physics

- [InterAct human-object interaction dataset and augmentation, arXiv 2509.09555][interact]
- [HOI-Swap, arXiv 2406.07754][hoiswap]
- [Taheri et al., GRAB and GrabNet, ECCV 2020][grab]
- [GEARS, arXiv 2404.01758][gears]
- [TACO bimanual tool-action-object dataset, arXiv 2401.08399][taco]
- [Li et al., CHOIS controllable human-object interaction synthesis, ECCV 2024 (not re-verified)][chois]
- [Xu et al., InterDiff, ICCV 2023 (not re-verified)][interdiff]
- [Leonardi et al., synthetic egocentric hand-object detection data, arXiv 2312.02672][leonardi]
- [Grady et al., ContactOpt, arXiv 2104.07267][contactopt]
- [Hands23 hand-object contact detector][hands23]
- [Wen et al., ST-VGCN with object nodes and Random Node Attack, arXiv 2501.05066][stvgcn]
- [Duan et al., PoseC3D (confusion analysis), arXiv 2104.13586][posec3d]
- [HUMANISE, NeurIPS 2022][humanise]
- [TRUMANS human-scene interaction dataset, CVPR 2024][trumans]
- [LINGO language-annotated motion in scenes, arXiv 2410.03187][lingo]
- [SceneDiffuser, CVPR 2023 (not re-verified)][scenediffuser]
- [Yuan et al., PhysDiff, ICCV 2023][physdiff]
- [PARC physics-based augmentation for character control, SIGGRAPH 2025][parc]
- [SimDiff simulator-constrained motion diffusion, arXiv 2509.20927][simdiff]
- [Luo et al., Perpetual Humanoid Control, ICCV 2023 (not re-verified)][phc]
- [PHC code repository][phcrepo]
- [Musculoskeletal simulation of post-stroke gait signals, Scientific Reports 2020][msksim]

### Generative models, mixing, augmentation policies and training methods

- [Black et al., BEDLAM, CVPR 2023][bedlam]
- [Shafir et al., PriorMDM (not re-verified)][priormdm]
- [Athanasiou et al., SINC spatial composition of actions, ICCV 2023 (not re-verified)][sinc]
- [Cohan et al., CondMDI flexible motion inbetweening, SIGGRAPH 2024 (not re-verified)][condmdi]
- [Athanasiou et al., MotionFix text-driven motion editing, SIGGRAPH Asia 2024 (not re-verified)][motionfix]
- [Aberman et al., unpaired motion style transfer, SIGGRAPH 2020 (not re-verified)][aberman]
- [Zhong et al., SMooDi stylized motion diffusion, ECCV 2024 (not re-verified)][smoodi]
- [Lin et al., Motion-X whole-body motion dataset, NeurIPS 2023 (not re-verified)][motionx]
- [Verma et al., Manifold Mixup, ICML 2019 (not re-verified)][manifold]
- [DeVries and Taylor, dataset augmentation in feature space, 2017 (not re-verified)][devries]
- [Cubuk et al., RandAugment (not re-verified)][randaugment]
- [Müller and Hutter, TrivialAugment (not re-verified)][trivialaugment]
- [Cubuk et al., AutoAugment, CVPR 2019 (not re-verified)][autoaugment]
- [Ho et al., Population Based Augmentation, ICML 2019 (not re-verified)][pba]
- [Zhang et al., Adversarial AutoAugment, ICLR 2020][advautoaug]
- [Wang et al., AugMax (not re-verified)][augmax]
- [Suzuki, TeachAugment, CVPR 2022 (not re-verified)][teachaugment]
- [Ratner et al., TANDA learned transformation composition (not re-verified)][tanda]
- [Xie et al., AdvProp (not re-verified)][advprop]
- [Hendrycks et al., AugMix (not re-verified)][augmix]
- [Xie et al., Unsupervised Data Augmentation (not re-verified)][uda]
- [Sohn et al., FixMatch (not re-verified)][fixmatch]
- [Xie et al., Noisy Student (not re-verified)][noisystudent]
- [Cross-modal knowledge distillation for action recognition, arXiv 1910.04641][crossmodalkd]
- [Tobin et al., domain randomization (not re-verified)][domrand]

<!-- Reference link definitions -->

[henkel]: <https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution>
[gislr2]: <https://github.com/ffs333/2nd_place_GISLR>
[spoter]: <https://openaccess.thecvf.com/content/WACV2022W/HADCV/papers/Bohacek_Sign_Pose-Based_Transformer_for_Word-Level_Sign_Language_Recognition_WACVW_2022_paper.pdf>
[zelezny]: <https://arxiv.org/html/2507.01532v1>
[spoken2sign]: <https://arxiv.org/abs/2401.04730>
[kvanchiani]: <https://arxiv.org/html/2412.11553v2>
[laines]: <https://arxiv.org/abs/2304.05403>
[aslcitizen]: <https://arxiv.org/abs/2304.05934>
[woods]: <https://pmc.ncbi.nlm.nih.gov/articles/PMC10672608>
[algafri]: <https://arxiv.org/abs/2504.16640>
[ngt200]: <https://arxiv.org/html/2409.15284v1>
[watkins24]: <https://pmc.ncbi.nlm.nih.gov/articles/PMC10781993/>
[fischer99]: <https://pubs.asha.org/doi/abs/10.1044/jslhr.4203.568>
[tran15]: <https://researchwith.stevens.edu/en/publications/evaluating-intelligibility-and-battery-drain-of-mobile-sign-langu/>
[shi23]: <https://arxiv.org/pdf/2308.12419>
[nlaslr]: <https://arxiv.org/abs/2303.12080>
[signbertp]: <https://arxiv.org/abs/2305.04868>
[shubert]: <https://arxiv.org/abs/2411.16765>
[openhandsssl]: <https://arxiv.org/abs/2110.05877>
[robotka]: <https://arxiv.org/html/2606.11925>
[walsh]: <https://arxiv.org/html/2506.09643>
[walshpdf]: <https://personalpages.surrey.ac.uk/r.bowden/publications/2025/Walsh_SLTAT2025pp.pdf>
[braid]: <https://arxiv.org/html/2605.14705>
[zuo24]: <https://arxiv.org/abs/2401.05336>
[handcraft]: <https://arxiv.org/html/2508.14345>
[rioshs]: <https://arxiv.org/html/2507.17008v1>
[kezar]: <https://aclanthology.org/2023.eacl-main.200>
[semlex]: <https://arxiv.org/html/2310.00196v1>
[sehyr]: <https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685>
[isharah]: <https://arxiv.org/html/2610.33200v1>
[ingimundarson]: <https://arxiv.org/abs/2609.25862>
[logos]: <https://arxiv.org/html/2505.10481v1>
[signverse]: <https://arxiv.org/pdf/2605.01720>
[signnet]: <https://arxiv.org/abs/2606.24361>
[signavatars]: <https://arxiv.org/html/2310.20436v3>
[nsa]: <https://arxiv.org/html/2312.02702.pdf>
[collapse]: <https://arxiv.org/pdf/2606.01643>
[rvq]: <https://arxiv.org/html/2611.06781v1>
[signrr]: <https://arxiv.org/pdf/2608.28568>
[san]: <https://arxiv.org/pdf/2607.09263>
[skim]: <https://www.researchgate.net/publication/378989556_SKIM_Skeleton-Based_Isolated_Sign_Language_Recognition_With_Part_Mixing>
[perea]: <https://link.springer.com/article/10.1007/s10209-024-01133-y>
[dgsmouth]: <https://arxiv.org/html/2507.20884v2>
[how2sign]: <https://arxiv.org/pdf/2008.08143>
[tm10]: <https://pmc.ncbi.nlm.nih.gov/articles/PMC2895670/>
[tm12]: <https://pmc.ncbi.nlm.nih.gov/articles/PMC4489421/>
[mt12]: <https://pmc.ncbi.nlm.nih.gov/articles/PMC4606891>
[russell11]: <https://home.cc.umanitoba.ca/~krussll/papers/Russell,%20Wilkinson,%20and%20Janzen%202011%20draft.pdf>
[lucas02]: <https://doi.org/10.1353/sls.2002.0020>
[bayley02]: <https://doi.org/10.1017/s0954394502141020>
[crasborn]: <https://dev.linguistlist.org/issues/16/2765/>
[wilburschick]: <https://doi.org/10.1177/002383098703000402>
[wilbur09]: <https://doi.org/10.1177/0023830909103174>
[wilbur94]: <https://cnlse.es/es/recursos/biblioteca/eyeblinks-and-asl-phrase-structure>
[wilburpatschke]: <https://doi.org/10.1075/sll.2.1.03wil>
[weast]: <https://mavmatrix.uta.edu/linguistics_tesol_dissertations/73>
[veinberg]: <https://doi.org/10.1353/sls.1990.0013>
[malaia]: <https://doi.org/10.1177/0023830911422201>
[becker22]: <https://par.nsf.gov/biblio/10401592/media/xml>
[lepp26]: <https://www.sign-lang.uni-hamburg.de/lrec/pub/26032.html>
[tamminga]: <https://par.nsf.gov//servlets/purl/10472381>
[mccaskill]: <https://linguistics.ucla.edu/people/zuraw/251_2020/McCaskill%20et%20al_KZ.pdf>
[cordis]: <https://cordis.europa.eu/project/id/210373/reporting/pl>
[ritl2]: <https://www.rit.edu/ntid/sites/rit.edu.ntid/files/pd/Symposium_2016/DSchlehofer_ITyler_poster.pdf>
[l2tax]: <https://www.jbe-platform.com/content/journals/10.1075/sll.7.1.04beg>
[grosvald]: <https://doi.org/10.1075/sll.15.1.04gro>
[napoli]: <https://doi.org/10.1075/sll.6.2.03nap>
[rathmann]: <https://linguisticsinamsterdam.nl/article/download/27873/28344/77142>
[mccullough]: <https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:PMC2681241>
[liddell]: <https://doi.org/10.1515/9783112418260>
[uclmouth]: <https://discovery.ucl.ac.uk/id/eprint/10153351/1/00238309221107002.pdf>
[lsfmouth]: <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8185165/>
[jerde]: <https://pmc.ncbi.nlm.nih.gov/articles/PMC6742053>
[keane]: <https://voices.uchicago.edu/lvc/?p=427>
[demeijer]: <https://doaj.org/article/68451f72ec534227bd6f584f15fb7006>
[shield18]: <https://www.frontiersin.org/articles/10.3389/fpsyg.2018.00811/full>
[poizner]: <https://scilit.com/publications/516cdb43d15a38c0a62ebf7b02c08d95>
[huenerfauth]: <https://api.crossref.org/works/10.1145%2F1530064.1530067>
[alkhazraji]: <https://researchwith.njit.edu/en/publications/at-a-different-pace-evaluating-whether-users-prefer-timing-parame/>
[parish]: <https://pubmed.ncbi.nlm.nih.gov/2142199>
[dipratio]: <https://peerj.com/articles/14051>
[mperr]: <https://pmc.ncbi.nlm.nih.gov/articles/PMC11858933/>
[pyskl]: <https://raw.githubusercontent.com/kennymckormick/pyskl/main/pyskl/datasets/pipelines/pose_related.py>
[aimclr]: <https://ar5iv.labs.arxiv.org/html/2112.03590>
[xin24]: <https://www.mdpi.com/2079-9292/13/4/747>
[stars]: <https://arxiv.org/pdf/2407.10935>
[dong26]: <https://arxiv.org/html/2604.14933v1>
[valstm]: <https://arxiv.org/abs/1703.08274>
[rnr]: <https://arxiv.org/html/2410.23641>
[skelemix]: <https://arxiv.org/pdf/2207.03065>
[shapmix]: <https://arxiv.org/abs/2407.12312v1>
[balancedlt]: <https://arxiv.org/html/2308.14024v2>
[tacnn]: <https://arxiv.org/pdf/2112.04178>
[skcutmix]: <https://pure.psu.edu/en/publications/skeleton-cutmix-mixing-up-skeleton-with-probabilistic-bone-exchan/>
[attaug]: <https://arxiv.org/html/2304.04023>
[hiclr]: <https://arxiv.org/pdf/2211.13466>
[skeleton2vec]: <https://arxiv.org/pdf/2401.00921>
[contigmask]: <https://arxiv.org/html/2603.10648v2>
[mamp]: <https://arxiv.org/abs/2308.07092>
[actclr]: <https://arxiv.org/abs/2303.10904>
[mathe25]: <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11858887/>
[sensors25occ]: <https://www.mdpi.com/1424-8220/25/4/1163>
[chen23]: <https://arxiv.org/html/2309.12029v3>
[cormier]: <https://openaccess.thecvf.com/content/WACV2024W/RWS/papers/Cormier_Enhancing_Skeleton-Based_Action_Recognition_in_Real-World_Scenarios_Through_Realistic_Data_WACVW_2024_paper.pdf>
[eldersim]: <https://ar5iv.labs.arxiv.org/html/2010.14742>
[etri]: <https://arxiv.org/pdf/2003.01920>
[ntu]: <https://arxiv.org/abs/1604.02808>
[surreact]: <https://arxiv.org/pdf/1912.04070>
[posetransfer]: <https://arxiv.org/html/2506.09411v1>
[kinemic]: <https://arxiv.org/html/2512.11654>
[leng25]: <https://arxiv.org/html/2506.07612v1>
[imugpt2]: <https://arxiv.org/pdf/2402.01049>
[jiang23]: <https://arxiv.org/html/2302.13434>
[fukushi]: <https://openaccess.thecvf.com/content/WACV2024/papers/Fukushi_Few-Shot_Generative_Model_for_Skeleton-Based_Human_Action_Synthesis_Using_Cross-Domain_WACV_2024_paper.pdf>
[synthda]: <https://developer.nvidia.com/blog/improving-synthetic-data-augmentation-and-human-action-recognition-with-synthda>
[fourA]: <https://arxiv.org/html/2404.06741>
[gaitgen]: <https://arxiv.org/html/2503.22397v2>
[llmgait]: <https://arxiv.org/html/2606.06048>
[pgcgan]: <https://arxiv.org/html/2603.14409>
[pdblend]: <https://mdpi.com/1424-8220/22/12/4463>
[strokegan]: <https://arxiv.org/abs/2406.09451v1>
[oldmocap]: <https://arxiv.org/html/2511.11713v1>
[motionpersona]: <https://arxiv.org/html/2506.00173v1>
[astf]: <https://arxiv.org/html/2511.04192v1>
[twoperson]: <https://arxiv.org/pdf/2404.05490>
[unik]: <https://arxiv.org/pdf/2107.08580>
[msclr]: <https://arxiv.org/html/2508.14889v1>
[distillhq]: <https://arxiv.org/html/2404.18206v1>
[amassbias]: <https://arxiv.org/pdf/2604.17971>
[marrying]: <https://arxiv.org/html/2604.17090v1>
[advattack]: <https://arxiv.org/pdf/2606.13022>
[mphands]: <https://ar5iv.labs.arxiv.org/html/2006.10214>
[mpdocs]: <https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/hands.md>
[decoster]: <https://ar5iv.labs.arxiv.org/html/2306.17558>
[pu23]: <https://arxiv.org/abs/2303.04566>
[verahand]: <https://arxiv.org/abs/2610.32517>
[tagn]: <https://ar5iv.labs.arxiv.org/html/2312.06797>
[upose3d]: <https://arxiv.org/pdf/2404.14634>
[shardeg]: <https://arxiv.org/html/2505.18048v2>
[oneeuro]: <https://cristal.univ-lille.fr/~casiez/1euro>
[smoothnet]: <https://arxiv.org/abs/2112.13715>
[obrien]: <https://arxiv.org/abs/2604.24609>
[amprimo]: <https://arxiv.org/abs/2308.01088>
[blazeknee]: <https://preprints.jmir.org/preprint/102399/submitted>
[h264]: <https://arxiv.org/html/2404.12183v1>
[sonyai]: <https://ai.sony/blog/Exposing-Limitations-in-Fairness-Evaluations-Human-Pose-Estimation>
[blinkent]: <https://arxiv.org/html/2601.08234v1>
[interact]: <https://arxiv.org/pdf/2509.09555>
[hoiswap]: <https://arxiv.org/html/2406.07754v2>
[grab]: <https://arxiv.org/pdf/2008.11200>
[gears]: <https://arxiv.org/pdf/2404.01758>
[taco]: <https://arxiv.org/html/2401.08399v2>
[chois]: <https://arxiv.org/abs/2312.03913>
[interdiff]: <https://arxiv.org/abs/2308.16905>
[leonardi]: <https://arxiv.org/abs/2312.02672v3>
[contactopt]: <https://arxiv.org/abs/2104.07267v1>
[hands23]: <https://github.com/EvaCheng-cty/hands23_detector>
[stvgcn]: <https://arxiv.org/html/2501.05066v1>
[posec3d]: <https://ar5iv.labs.arxiv.org/html/2104.13586>
[humanise]: <https://arxiv.org/pdf/2210.09729>
[trumans]: <https://arxiv.org/html/2403.08629v2>
[lingo]: <https://arxiv.org/html/2410.03187v2>
[scenediffuser]: <https://arxiv.org/abs/2301.06015>
[physdiff]: <https://ar5iv.labs.arxiv.org/html/2212.02500>
[parc]: <https://www2.cs.sfu.ca/~kkyin/papers/parc.pdf>
[simdiff]: <https://arxiv.org/pdf/2509.20927>
[phc]: <https://arxiv.org/abs/2305.06456>
[phcrepo]: <https://github.com/ZhengyiLuo/PHC>
[msksim]: <https://pmc.ncbi.nlm.nih.gov/articles/PMC7351784>
[bedlam]: <https://arxiv.org/pdf/2306.16940>
[priormdm]: <https://arxiv.org/abs/2303.01418>
[sinc]: <https://arxiv.org/abs/2304.10417>
[condmdi]: <https://arxiv.org/abs/2405.11126>
[motionfix]: <https://arxiv.org/abs/2408.00712>
[aberman]: <https://arxiv.org/abs/2005.05751>
[smoodi]: <https://arxiv.org/abs/2407.12783>
[motionx]: <https://arxiv.org/abs/2307.00818>
[manifold]: <https://arxiv.org/abs/1806.05236>
[devries]: <https://arxiv.org/abs/1702.05538>
[randaugment]: <https://arxiv.org/abs/1909.13719>
[trivialaugment]: <https://arxiv.org/abs/2103.10158>
[autoaugment]: <https://arxiv.org/abs/1805.09501>
[pba]: <https://arxiv.org/abs/1905.05393>
[advautoaug]: <https://arxiv.org/html/1912.11188>
[augmax]: <https://arxiv.org/abs/2110.13771>
[teachaugment]: <https://arxiv.org/abs/2202.12513>
[tanda]: <https://arxiv.org/abs/1709.01643>
[advprop]: <https://arxiv.org/abs/1911.09665>
[augmix]: <https://arxiv.org/abs/1912.02781>
[uda]: <https://arxiv.org/abs/1904.12848>
[fixmatch]: <https://arxiv.org/abs/2001.07685>
[noisystudent]: <https://arxiv.org/abs/1911.04252>
[crossmodalkd]: <https://arxiv.org/pdf/1910.04641>
[domrand]: <https://arxiv.org/abs/1703.06907>
