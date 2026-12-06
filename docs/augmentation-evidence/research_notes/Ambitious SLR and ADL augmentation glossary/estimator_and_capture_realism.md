# Estimator- and capture-realism augmentations (MediaPipe-format landmarks, SLR + ADL)

Research notes, 2026-12-01. Scope: augmentations that model how the pose estimator and the capture
pipeline fail, so a classifier reading raw MediaPipe Holistic landmarks (33 pose, 2x21 hand,
468/478 face; normalised x,y in [0,1], relative z, plus unnormalised coordinates) becomes robust to
them. Breadth over depth. Every number below has a source; synthesis recipes and proposed
magnitudes with no source are marked as inferences. Where a figure came from a search snippet or
abstract rather than the full paper, that is said.

## Measured MediaPipe Holistic / Hands / Pose error characteristics

### Takeaway
The MediaPipe papers report only normalised errors (hands: MSE about 10-13% of palm size; palm
detector AP 95.7%). Independent validation studies show joint-angle errors of roughly 8-22 degrees,
and the clearest sign-language number is hands missing in 8-11% of frames against 0.005% for the
body. Diagonal motion blur makes MediaPipe Hands miss at least 50% of hands. I found no measured
per-frame left/right swap rate and no MediaPipe z error in mm, so both are open gaps.

### Cited Findings

**MediaPipe Hands design and published accuracy (2020)**
- MediaPipe Hands is a two-stage pipeline: a palm detector that runs on the first frame and again only when tracking is lost, and a landmark model whose next-frame crop comes from the previous frame's landmarks. Re-detection fires when the hand-presence confidence drops below a threshold; the paper does not give the threshold value — [Zhang et al., MediaPipe Hands, CVPRW 2020](https://ar5iv.labs.arxiv.org/html/2006.10214)
- Palm detector average precision is 95.7% with a decoder and focal loss, against 86.22% with neither — [MediaPipe Hands 2020](https://ar5iv.labs.arxiv.org/html/2006.10214)
- Hand landmark MSE normalised by palm size: 16.1% when trained on real data only, 25.7% on synthetic only, 13.4% on both. Model variants: Light (1M params) 11.83, Full (1.98M) 10.05, Heavy (4.02M) 9.817 (the table does not state units) — [MediaPipe Hands 2020](https://ar5iv.labs.arxiv.org/html/2006.10214)
- The authors say training with large synthetic data gives "less visual jitter across frames". The detector has to cover about a 20x span of hand sizes. Occluded, self-occluded and two-hand cases such as handshakes are named as hard. Each hand gets 21 landmarks with x, y and relative depth, plus a binary handedness head whose accuracy is not reported — [MediaPipe Hands 2020](https://ar5iv.labs.arxiv.org/html/2006.10214)
- MediaPipe assumes a mirrored (selfie) input when it labels handedness. For a non-mirrored camera the application has to swap the labels itself — [MediaPipe Hands docs](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/hands.md)

**Independent validation vs mocap / reference systems**
- Hand joint angles vs Vicon (2025): MediaPipe mean RMSE 22.5 degrees and r = 0.45, against Leap Motion 2 at 14.8 degrees and r = 0.58. Errors were largest at the PIP joint (search-snippet level) — [Sensors 2025, PMC12473350](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12473350/)
- Another 2025 hand setup reports a MediaPipe-based angle RMSE of 10.9 degrees against 14.7 degrees for Leap Motion. The snippet did not show the reference system — [MDPI Sensors 25(4):1079](https://mdpi.com/1424-8220/25/4/1079)
- Clinical hand validation (2023): baseline MediaPipe Hand and a depth-enhanced variant (GMH-D, using an RGB-D camera) both showed "high temporal and spectral consistency" with the gold standard on opening-closing and finger tapping. GMH-D had better spatial accuracy for both slow and fast movements, which means plain MediaPipe depth is the weak axis. I did not get the mm figures; the PDF would not parse — [Amprimo et al. 2023, arXiv 2308.01088](https://arxiv.org/abs/2308.01088)
- 2D upper-limb tracing vs a touchscreen reference (2024): the true difference was between 0 and 0.30 normalised px — [JMIR Formative Res 2024, PMC11683656](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11683656/)
- BlazePose vs Qualisys (Lafayette et al., as cited secondarily): mean absolute angle error about 8.6 degrees overall, about 10 degrees for upper limbs and about 7 degrees for lower limbs — [cited in arXiv 2611.28027](https://arxiv.org/pdf/2611.28027)
- BlazePose Heavy knee angles (2026): reasonable validity for dynamic flexion tasks, but angle-dependent static bias, instability in single-leg stance, and drift between sessions (snippet-level) — [JMIR Rehab preprint 102399](https://preprints.jmir.org/preprint/102399/submitted)
- MediaPipe was more accurate for trunk and proximal joints and less accurate for distal joints than OpenCap in lifting against Vicon. Elbow angle errors were the largest in a sports comparison, partly because of occlusion (snippet-level) — [Springer Sports Eng 2024](https://link.springer.com/article/10.1007/s12283-024-00460-w); [Frontiers Sports 2025](https://www.frontiersin.org/articles/10.3389/fspor.2025.1712332/full)

**Missing hands and detection failures**
- Corpus VGT (Flemish SL) run through MediaPipe Holistic: left-hand keypoints missing in 11% of frames, right-hand in 8%, body in 0.005%. Holistic returns a whole subset (hand, body) or nothing, so a gap removes all 21 points at once — [De Coster et al. 2023, arXiv 2306.17558](https://ar5iv.labs.arxiv.org/html/2306.17558)
- Kaggle ISLR (Google, 2023) data stores missing landmarks as NaN, hands are often missing, and participants estimated up to about 10% of samples are garbage — [Hackster dataset analysis](https://hackster.io/AlbertaBeef/insightful-datasets-for-asl-recognition-f786b9)
- Metamorphic robustness testing (2023): under diagonal motion blur, MediaPipe Hands failed to find at least 50% of hands and BodyHands over 80%. Diagonal blur was MediaPipe's worst case, though it beat the OpenPose-based detectors. Occluding just four hand joints "largely degrades" all models (no number given) — [Pu, Chong, Lim 2023, arXiv 2303.04566](https://arxiv.org/abs/2303.04566)
- A 3D sign-production paper reports that single-frame estimators struggle with fast-moving fingers under severe motion blur (not MediaPipe-specific, snippet-level) — [MV-Sign, arXiv 2611.07811](https://arxiv.org/pdf/2611.07811)
- A 2026 Arabic SL preprint simulates MediaPipe hand dropouts at 10-40% removal. Its abstract says tracking briefly loses hands during fast movement or occlusion. This is simulated, not measured, and the page was bot-blocked so I could not read the results — [Preprints.org 202611.1266](https://www.preprints.org/manuscript/202611.1266)

**Handedness swap / hand-hand overlap**
- VERA-Hand (WACV 2027, 10,690 manually verified hands in third-person gesture videos, six estimators including MediaPipe Hands and RTMPose-hand) reports label-swap rates and finds cross-hand overlap in over 85% of frames for an unnamed recent foundation model. The paper says "no estimator dominates: rankings reorder sharply across dimensions". It describes RTMPose-hand's handedness as inferred rather than native and gives it a comparatively high swap rate. I could not get the per-estimator tables; the PDF is over 10 MB — [Benitez-Garcia & Takahashi 2026, arXiv 2610.32517](https://arxiv.org/abs/2610.32517)
- In a signer-handedness task (LREC 2026), some right-handed signers were labelled left-handed by every method tested (signer-level, not per frame) — [sign-lang@LREC 2026 poster 26004](https://www.sign-lang.uni-hamburg.de/lrec/pub/26004_poster.pdf)

**Face**
- The MediaPipe Face Mesh and Attention Mesh model cards evaluate six skin tones and 17 geographic subregions; skin-tone confidence gaps for Attention Mesh are under 1% (via the ml5 mirror of the model cards) — [Facemesh model card mirror](https://deploy-preview-58--ml5-next-gen.netlify.app/model-card/facemesh)

### Inferences
- Hands go missing (8-11%) about three orders of magnitude more often than the body (0.005%), so hand-subset dropout is the most important estimator-realism augmentation for SLR. Body dropout matters mainly for ADL, where people leave the frame or turn away.
- Holistic drops a whole subset at once, so dropout should be simulated per subset (all 21 hand points at once) rather than per joint. Per-joint dropout is OpenPose-style and would teach the wrong failure mode.
- Joint-angle errors of about 10-22 degrees on fingers (mostly at the PIP joint) are larger than many finger-angle augmentation ranges. A finger-jitter augmentation with an angle sigma of several degrees on PIP/DIP is within measured estimator noise and should be label-safe.
- Because z is the weak axis (GMH-D gain from real depth), z-specific noise and rescaling should be larger than x,y noise.

### Gaps
- No source found for MediaPipe z error in mm or the hand 3D error in mm; Amprimo 2023 has it but the PDF could not be parsed here. A search summary mentioned a review putting markerless finger-tracking error at about 10-40 mm (about 15 mm for all-finger movement), not MediaPipe-specific, but it gave no traceable URL, so it is unverified.
- No measured per-frame MediaPipe handedness swap rate; VERA-Hand tables are the best lead.
- No measured MediaPipe dropout rate as a function of hand speed or blur level. Only the blur-class result (at least 50% missed under diagonal blur) exists.
- No measured temporal jitter spectrum (PSD) for MediaPipe landmarks at rest.
- No quantitative study of hand landmarks collapsing or snapping to the face when the hand overlaps the face, or of face mesh drift. Only qualitative mentions.
- I did not get the BlazePose paper's PCK numbers or the Pose model card fairness table.

## Noise-model augmentations (jitter, dropout, swap, collapse, confidence, imputation artefacts)

### Takeaway
Simple parametric noise on 2D keypoints is the common practice and gives measurable but partial
robustness: TAGN recovers about a third of the gap to training on corrupted data. Frame-dropout
pattern matters far more than dropout rate: block dropout is much worse than uniform or random
dropout at the same rate. Imputation choice changes accuracy by about 1 point for MediaPipe, and
normalisation changes it by 7-15 points.

### Cited Findings
- TAGN (2023): zero-mean Gaussian noise added to 2D keypoints, sigma in {0.05, 0.1, 0.3}, on k% of frames and p% of joints (p = k = 20/30/50% on H36M). It is applied once, offline. Higher sigma helped; raising the joint ratio did little; temporal ratio k above about 50% hurt — [Hoang et al. 2023, arXiv 2312.06797](https://ar5iv.labs.arxiv.org/html/2312.06797)
- TAGN effect on VP3D (H36M-C, MPJPE): 100.50 when trained clean, 92.94 with TAGN, 77.92 when trained on corrupted data. A median-filter denoiser gave 97.65. Other lifters gained 2-7 mm. The worst corruption was cropping (118.08) and the mildest was motion blur (78.14) — [Hoang et al. 2023](https://ar5iv.labs.arxiv.org/html/2312.06797)
- UPose3D trains on ground-truth 2D keypoints corrupted by Gaussian noise at several scales, simulated occlusions, left-right flips and truncation (snippet-level) — [UPose3D, arXiv 2404.14634](https://arxiv.org/pdf/2404.14634)
- A neural-distance-field pose prior samples detection noise scaled to cover real detector errors (snippet-level) — [arXiv 2505.03445](https://arxiv.org/pdf/2505.03445)
- SHARDeg (2025, NTU-120, DeGCN baseline 87.2%): at 90% effective frame dropout, accuracy was 55.3% for uniform dropout, 42.7% for random and 16.3% for a single contiguous block. Accuracy can differ by more than 40 points at equal dropout depending on the pattern. MS-G3D fell to 8.3% at 3 fps — [Malzard et al. 2025, arXiv 2505.18048](https://arxiv.org/html/2505.18048v2)
- SHARDeg: linear interpolation of known-position missing frames lifted LogSigRNN from 20.3% to 62.4% (uniform 90%) and MS-G3D from 8.3% to 41.8%. It gave about 0.8 points to models that already resample, and lowered DeGCN under random dropout (42.7% to 38.3%) — [SHARDeg 2025](https://arxiv.org/html/2505.18048v2)
- Imputation for MediaPipe (2023): linear interpolation between detections, nearest-frame copy at the edges, zero-fill when a subset is missing for the whole clip. Accuracy went from 47.08% to 48.15% for MediaPipe 2D, with no change for OpenPose. Interpolation is less reliable over long gaps — [De Coster et al. 2023](https://ar5iv.labs.arxiv.org/html/2306.17558)
- Normalisation (chest centre / shoulder width; hand centred on the wrist and scaled by wrist to middle knuckle) raised accuracy from 40.01% to 47.08% for MediaPipe, 35.53% to 39.27% for OpenPose and 21.47% to 36.49% for MMPose — [De Coster et al. 2023](https://ar5iv.labs.arxiv.org/html/2306.17558)
- LIBRAS (2025): spline-based imputation of missing landmarks gave "substantial" accuracy gains (snippet-level, no number seen) — [arXiv 2510.24887](https://arxiv.org/html/2510.24887v3)
- 2nd place, Kaggle ISLR 2023: time and frequency masking (torchaudio-style) "works exceptionally well"; a "replace" augmentation swaps random parts with same-class samples; mixup helped CNNs but not transformers — [ffs333/2nd_place_GISLR](https://github.com/ffs333/2nd_place_GISLR)
- Self-supervised skeleton methods show clear performance decay on occluded NTU-60/120 skeletons — [arXiv 2309.12029](https://arxiv.org/html/2309.12029v2)
- Multi-stream GCNs for incomplete and noisy skeletons evaluate on synthetic jitter and occlusion variants of NTU (no numbers retrieved) — [Song et al., arXiv 2008.03791](https://arxiv.org/pdf/2008.03791)
- One-Euro filter: min_cutoff (Hz) sets jitter removal at low speed and beta raises the cutoff with speed to cut lag. The tuning rule is to raise beta if fast motion lags and lower fcmin if slow motion jitters — [Casiez 1-euro page](https://cristal.univ-lille.fr/~casiez/1euro). One user's MediaPipe pose example uses min_cutoff = 0.05 and beta = 80 at 30 fps (not an official default) — [gist](https://gist.github.com/igorbasko01/c51980df0ce9a516c8bcc4ff8e039eb7). A MediaPipe forum user describes its built-in smoothing as trading a little lag for less jitter — [MediaPipe group](https://groups.google.com/g/mediapipe/c/3Xkewnq4_gU)
- SmoothNet (ECCV 2022) is a temporal-only plug-and-play refiner for any estimator. It is measured by MPJPE and acceleration error (Accel); the authors argue jointly optimising spatial and temporal error under-reduces jitter — [Zeng et al., SmoothNet](https://arxiv.org/abs/2112.13715); [code](https://github.com/cure-lab/SmoothNet)

### Inferences
Proposed catalogue (synthesis recipes are proposals unless a source is attached):
1. **i.i.d. Gaussian jitter** per landmark, with separate sigma for x,y and z (z larger). Magnitude anchor: TAGN sigma 0.05-0.3 in their normalised units; for hands, about 10% of palm size from the MediaPipe Hands MSE.
2. **Heavy-tailed jitter** (Student-t or Laplace, or Gaussian plus rare outliers) to model occasional wild landmarks. No MediaPipe-specific tail measurement was found.
3. **Temporally correlated noise**: AR(1) or pink (1/f) noise per landmark, or one shared low-frequency offset per hand (models drift of the tracked crop, since MediaPipe crops come from the previous frame's landmarks).
4. **Sparse frame-joint noise (TAGN-style)**: corrupt k% of frames by p% of joints; keep k at or below 50%.
5. **Smoothing-filter artefacts**: run a One-Euro or EMA filter with random (min_cutoff, beta) to add lag at fast motion and over-smoothing. The inverse, un-smoothing by adding back high-frequency jitter, simulates a raw unfiltered estimator.
6. **Learned denoiser artefacts**: pass clips through SmoothNet or a median filter to mimic test-time refinement, so a classifier trained on raw data also handles refined input.
7. **Subset dropout (Bernoulli)**: drop the whole left or right hand, face or pose per frame, with rates anchored to 8-11% for hands.
8. **Bursty / Markov dropout**: a two-state (Gilbert-Elliott) chain per hand with a mean burst length of several frames. SHARDeg shows block gaps hurt far more than scattered gaps at the same rate, so bursts must be in the training distribution.
9. **Speed-conditioned dropout**: drop-probability rising with hand speed or acceleration (models motion-blur misses, at least 50% under strong diagonal blur).
10. **Proximity-conditioned dropout**: higher hand-drop probability when the hand is near the face or the other hand (MediaPipe Hands names occlusion and two-hand cases as hard).
11. **Re-detection lag**: after a dropout, the hand reappears one or more frames late, and the first frames after re-detection carry extra noise or a shifted crop (follows the palm-detector-on-loss design).
12. **Left/right hand swap**: swap the two 21-point hand arrays (and labels) for a burst of frames; also a whole-clip swap to cover the mirrored-input handedness convention.
13. **Duplicate-hand / ghost hand**: both hand slots get the same physical hand, the hand-hand overlap failure that VERA-Hand reports as over 85% for one model.
14. **Hand collapse to face**: when the hand overlaps the face, replace hand landmarks with a shrunken or implausible configuration, or snap them toward face points. No measured magnitude exists.
15. **Hand-landmark crumpling**: shrink inter-finger spread or collapse fingertips toward the palm centre for occluded or self-occluded hands.
16. **Face mesh drift / lag**: slow rigid offset or rotation of the face mesh relative to the pose nose, and delayed expression response.
17. **Pose out-of-frame guessing**: for joints outside [0,1], keep plausible but wrong coordinates (extrapolated toward the image edge, or a frozen last-seen position) and lower visibility. This is how BlazePose guesses rather than drops.
18. **Visibility/presence perturbation**: jitter, quantise or zero the per-landmark visibility and presence scores, and randomly mismatch them with actual error, if the classifier reads them.
19. **Imputation-style artefacts**: train on all fill conventions (NaN mask, zero-fill, last-value hold, linear and spline interpolation, nearest-edge copy) so the classifier does not depend on one preprocessing choice.
20. **Time/frequency masking** (Kaggle ISLR 2nd place): mask contiguous time spans or feature channels.
21. **Same-class segment replace** (Kaggle 2nd place): splice segments from another sample of the same class.

### Gaps
- No measured burst-length distribution for MediaPipe hand dropouts. The Markov transition probabilities must be fitted on the project's own clips (WLASL / ETRI ADL).
- No source quantifies MediaPipe's built-in smoothing parameters or lag in ms.
- No evidence was found comparing Gaussian, heavy-tailed and correlated jitter head-to-head for SLR or HAR.
- The hoyso48 first-place Kaggle ISLR augmentation recipe was not retrieved.

## Cross-estimator domain shift (multi-estimator training, estimator swap, learned noise, refiners)

### Takeaway
Estimator choice moves sign-recognition accuracy by about 10 points: MediaPipe 45.7% against
MMPose 36.0% and OpenPose 35.9% on VGT. Newer estimators (Sapiens, SDPose) now beat MediaPipe for
sign translation (BLEU about 11.5 vs about 10). Estimators that often omit hand keypoints score
lower. So estimator identity is a real domain shift, but I found no paper that measures
estimator-swap augmentation directly.

### Cited Findings
- VGT sign recognition (2023), test accuracy: MediaPipe 2D 45.70%, MediaPipe 3D 45.26%, MMPose 36.00%, OpenPose 35.86%. Speeds: MediaPipe 4.8 fps, MMPose 1.3 fps, OpenPose 1.1 fps. MediaPipe hand keypoints were typically more accurate — [De Coster et al. 2023](https://ar5iv.labs.arxiv.org/html/2306.17558)
- Adding a z channel from MediaPipe (3D vs 2D) did not help (45.26% vs 45.70%) — [De Coster et al. 2023](https://ar5iv.labs.arxiv.org/html/2306.17558)
- Eight estimators on sign translation (2026): MediaPipe Holistic, OpenPose, MMPose WholeBody, OpenPifPaf, AlphaPose, SDPose, Sapiens and SMPLest-X. SDPose and Sapiens scored BLEU about 11.5 against MediaPipe at about 10, with OpenPifPaf the weakest. Estimators that often omit hand keypoints get lower BLEU/BLEURT. Sapiens was correct in 15/15 tested occlusion cases and OpenPifPaf in 1/15 — [O'Brien et al. 2026, arXiv 2604.24609](https://arxiv.org/abs/2604.24609)
- MediaPipe and OpenPose remain the most common estimators in SLT pipelines, and several earlier works found MediaPipe better than OpenPose — [arXiv 2604.24609](https://arxiv.org/pdf/2604.24609)
- Moryossef et al. (CVPRW 2021) compared OpenPose and MediaPipe Holistic on AUTSL, including systems on both concatenated; Holistic regresses 3D while OpenPose classifies 2D heatmaps (numbers not retrieved) — [Moryossef et al. 2021](https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/papers/Moryossef_Evaluating_the_Immediate_Applicability_of_Pose_Estimation_for_Sign_Language_CVPRW_2021_paper.pdf)
- SPOTER on WLASL100 reached 78.29% with MediaPipe pose against 63.18% with Apple Vision pose (as reported in a search summary of Boháček et al.; not verified in the primary paper) — [via arXiv 2306.17558 context](https://arxiv.org/pdf/2306.17558)
- VERA-Hand (2026): six hand estimators spanning hand-specific, whole-body, reconstruction-based and foundation-model types; rankings reorder sharply across error dimensions — [arXiv 2610.32517](https://arxiv.org/abs/2610.32517)
- SmoothNet is temporal-only and so transfers across estimators and datasets — [SmoothNet](https://arxiv.org/abs/2112.13715)
- TAGN's authors argue that perturbing detected 2D poses is easier than modelling image-corruption errors, and that it improved robustness to unseen corruptions — [arXiv 2312.06797](https://ar5iv.labs.arxiv.org/html/2312.06797)

### Inferences
22. **Multi-estimator training**: extract the same clips with MediaPipe Holistic (and versions: legacy Holistic vs Tasks API Pose/Hand/Face landmarkers), RTMPose/RTMW, Sapiens and OpenPose. Map each to MediaPipe topology and sample an estimator per clip or per segment.
23. **Estimator-swap within a clip**: switch the source estimator mid-clip (bursts), modelling pipelines that fall back to a second estimator.
24. **Learned estimator-noise model**: fit residuals (MediaPipe minus a reference such as SMPL-X ground truth or RTMW) per joint as a function of pose, speed and occlusion. Sample from that (e.g. a conditional Gaussian or a small VAE). The KineticAugment SMPL-X round trip supplies pseudo ground truth.
25. **MediaPipe model-complexity swap**: Lite vs Full vs Heavy (hand MSE 11.83 vs 10.05 vs 9.817); scale jitter to match each.
26. **Topology/keypoint-mapping noise**: small systematic per-joint offsets (e.g. hip, shoulder and wrist definitions differ between COCO-WholeBody and BlazePose), constant per clip.
27. **Refiner-in-the-loop**: randomly apply SmoothNet or a median or Savitzky-Golay filter to training clips.

### Gaps
- No paper found that trains SLR or HAR on landmarks from several estimators and measures the cross-estimator generalisation gain.
- No published paired MediaPipe vs mocap noise model released as data.
- MediaPipe version-to-version drift (legacy Holistic vs the 2023+ Tasks API Holistic landmarker) is unquantified.

## Capture and camera effects (fps, dropped/duplicated frames, blur, resolution, compression, lens, shake, framing, lighting/skin tone)

### Takeaway
Frame-rate and frame-drop effects are well measured for skeleton HAR. SHARDeg finds uniform
subsampling the mildest and block dropout the harshest, with NTU-120 still at 55% at 3 fps
(uniform) for DeGCN. Blur and compression degrade detectors, with blur hitting hands hardest.
Fairness evidence exists only for MediaPipe face models (under 1% confidence gap) and for other
pose estimators; I found no MediaPipe Pose or Hands skin-tone audit.

### Cited Findings
- Frame rate: from 30 fps native, 15 / 10 / 5 / 3 fps (50 / 66.6 / 83.3 / 90% dropout). DeGCN keeps 55.3% at 3 fps uniform from an 87.2% baseline — [SHARDeg 2025](https://arxiv.org/html/2505.18048v2)
- Compression: H.264 compression degrades HRNet keypoints and downstream gait recognition; the paper proposes a two-stage artefact correction (snippet-level) — [arXiv 2404.12183](https://arxiv.org/html/2404.12183v1)
- A 2026 Pose2Sim study varies resolution (100/50/25%), frame rate, H.264 quantisation and camera count and measures the effect on 3D biomechanics angles. I could not parse the PDF, so I have no numbers — [CVBW 2026 paper 4](https://cvbw2026.github.io/assets/papers/4.pdf)
- 30 fps broadcast video produces partial-body blur during fast motion that limits keypoint estimators — [arXiv 2309.01010](https://arxiv.org/pdf/2309.01010)
- In ultra-low-bitrate video, temporal subsampling hurts a dense tracker far more than blur (snippet-level) — [arXiv 2605.02849](https://arxiv.org/pdf/2605.02849)
- MediaPipe and ViTPose accuracy drops with low-resolution or rotated frames (snippet-level) — [IJCI Zagazig](https://www.ijci.zu.edu.eg/index.php/ijci/article/download/132/108/304)
- Diagonal motion blur: MediaPipe Hands missed at least 50% of hands. Strong underexposure: over 50% wrong for NSRM Hand — [arXiv 2303.04566](https://arxiv.org/abs/2303.04566)
- Image corruptions in Human3.6M-C (guided and temporal patch erasing, Gaussian and impulse noise, cropping, motion blur): cropping was the most damaging for 3D lifting — [arXiv 2312.06797](https://ar5iv.labs.arxiv.org/html/2312.06797)
- Fairness: Sony AI found gender, age and skin-tone gaps for OpenPose, MoveNet and PoseNet on COCO, but the skin-tone direction depended on the sample and automatic demographic labelling added errors — [Sony AI blog](https://ai.sony/blog/Exposing-Limitations-in-Fairness-Evaluations-Human-Pose-Estimation); [AAAI-23 poster](https://r2hcai.github.io/AAAI-23/files/Posters/21.pdf). MediaPipe face models report under 1% skin-tone confidence gap — [model card mirror](https://deploy-preview-58--ml5-next-gen.netlify.app/model-card/facemesh). A TCD paper applies a failure-testing method (MET-POSE) to MediaPipe Holistic and notes that demographic bias evaluation is costly — [TCD MET-POSE](https://www.tara.tcd.ie/bitstreams/2c2a3265-62a2-4843-a9a0-15ba661fc645/download)
- The BlazePose Heavy knee study reports drift between sessions and angle-dependent bias, which a per-clip systematic offset would model (snippet-level) — [JMIR preprint 102399](https://preprints.jmir.org/preprint/102399/submitted)

### Inferences
28. **Frame-rate resampling**: resample to 12/15/24/25/30/50/60 fps (SLR datasets mix 25 and 30 fps; phones record 30 or 60).
29. **Dropped frames**: random single-frame drops, with timestamps either kept (gap) or collapsed (time compression).
30. **Duplicated / frozen frames**: repeat a frame 1-3 times (variable-frame-rate phone video, encoder stalls, the tracker holding its last output).
31. **Frame-timing jitter**: non-uniform sampling times interpolated from the clip (VFR phone capture).
32. **Rolling-shutter skew**: shift x by a term proportional to y times horizontal velocity (rows are captured at different times), so fast hands shear.
33. **Motion-blur landmark model**: for fast segments, pull landmarks toward the mid-point of the blur trajectory (temporal averaging), add noise along the motion direction, and raise dropout. Blur-trajectory averaging is a proposal with no measured magnitude.
34. **Resolution / downscale noise**: scale pixel-space jitter inversely with the person's pixel height; quantise coordinates to a coarse pixel grid (e.g. 320x240) before normalising.
35. **Compression-artefact noise**: blockwise-correlated low-frequency jitter plus more hand dropout at low bitrate. A better route is re-extracting landmarks from re-encoded video (CRF sweep) where raw video is available.
36. **Lens distortion**: apply radial distortion (k1 positive or negative, barrel or pincushion) to normalised x,y about the image centre; strongest at the frame edges.
37. **Focal length / perspective change**: re-project 3D (SMPL-X world) landmarks with a different focal length and camera distance (wide phone lens close up vs telephoto far away); changes the relative hand/face size and z.
38. **Camera shake / handheld phone**: add a low-frequency (about 1-5 Hz) global 2D translation, rotation and scale track, common to all landmarks.
39. **Slow camera pan/zoom drift**: a smooth global affine over the clip.
40. **Camera distance**: global scale of the normalised coordinates plus noise scaling inversely with size.
41. **Camera elevation / yaw** (geometric view change via SMPL-X re-projection; already in tier1 view).
42. **Exposure / low light**: more dropout and jitter, scaled together (underexposure caused over 50% wrong estimates for one hand model).
43. **Skin-tone / lighting fairness proxy**: per-signer random dropout-rate and jitter multipliers, so the model does not rely on perfect hands. A true fairness evaluation needs stratified test data.
44. **Session drift / systematic bias**: a constant per-clip offset of a few degrees on selected joint angles (BlazePose inter-session drift).

### Gaps
- No numeric relationship found between resolution (pixels of hand height) and MediaPipe landmark error.
- No rolling-shutter, lens-distortion or camera-shake study on landmark-based SLR or HAR.
- No MediaPipe Pose/Hands skin-tone or lighting audit with numbers; the Pose model card was not retrieved.
- Pose2Sim CVBW 2026 numbers (resolution, CRF, fps) were not extracted.

## Coordinate-format augmentations specific to normalised image coordinates

### Takeaway
The classifier reads raw normalised [0,1] coordinates without shoulder centring. Translation, crop,
zoom and aspect ratio therefore change the input directly, and normalisation evidence shows how
large these nuisance factors are (7-15 point accuracy swings when they are removed). Cropping was the
most damaging image corruption for pose lifting.

### Cited Findings
- Centring on the chest and scaling by shoulder width raised MediaPipe 2D accuracy from 40.01% to 47.08% and MMPose from 21.47% to 36.49%. A classifier without that normalisation must learn the invariance from data — [De Coster et al. 2023](https://ar5iv.labs.arxiv.org/html/2306.17558)
- Cropping corruption gave the worst 3D error (118.08 vs a 100.50 clean-trained baseline average) — [arXiv 2312.06797](https://ar5iv.labs.arxiv.org/html/2312.06797)
- UPose3D includes truncation (person cut off) among its 2D training corruptions — [arXiv 2404.14634](https://arxiv.org/pdf/2404.14634)
- MediaPipe Hands z is relative depth. The landmark model outputs x, y and relative depth per point — [MediaPipe Hands 2020](https://ar5iv.labs.arxiv.org/html/2006.10214)

### Inferences
45. **Virtual crop/zoom**: choose a sub-rectangle of the virtual image and renormalise x,y; also zoom out (padding). Must also update which joints fall outside [0,1] and apply out-of-frame behaviour (item 17).
46. **Aspect-ratio change / letterbox / pillarbox**: renormalise 16:9 to 4:3, 9:16 (vertical phone) or 1:1 with black bars. Normalised x and y scale differently, so this is an anisotropic scale on the normalised coordinates.
47. **Person translation in frame**: shift the signer off-centre, including partial exit.
48. **Partial framing / truncation**: crop at the waist (typical SLR) or cut the hands off at the bottom edge; hands leaving the frame then cause dropouts.
49. **Mirrored-input convention**: horizontal flip of normalised x (1 - x) without swapping handedness labels, or with them swapped, matching selfie vs rear-camera pipelines. This differs from the semantic mirror augmentation.
50. **z-scale rescaling and z-offset**: multiply relative z by a random factor and add a per-subset offset (MediaPipe z is relative and weakly measured). Also a z-dropout variant that zeroes z, since 2D vs 3D MediaPipe gave the same accuracy.
51. **Pixel-to-normalised mismatch**: inconsistent width/height used for denormalisation (a common bug in unnormalised-coordinate pipelines), i.e. random anisotropic scale on the unnormalised stream.
52. **Image rotation (camera roll)**: rotate about the image centre; MediaPipe/ViTPose accuracy drops on rotated frames (snippet-level source above).
53. **Coordinate quantisation / precision loss**: round to float16 or 3 decimals (storage formats such as Kaggle parquet).

### Gaps
- No study measures letterboxing or aspect-ratio change effects on MediaPipe landmark accuracy itself (does the detector behave differently on padded input?).
- No SLR paper isolates the effect of translation or zoom augmentation on unnormalised MediaPipe input.
