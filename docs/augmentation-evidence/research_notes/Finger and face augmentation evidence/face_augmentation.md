# Face and non-manual augmentation for landmark-based isolated ASL recognition

Scope: what in the face can be varied without changing an isolated (citation-form) ASL sign's label, how much faces vary
in real signing, what SLR systems do with the face, and ranges for a stronger face augmentation on MediaPipe Face Mesh
(478 points) plus 52 ARKit-style blendshape scores (0 to 1). The current augmentation (blendshape σ≈0.06, point moves
under 1 mm) is the baseline being challenged.

Note on evidence quality: about 17 tool calls were made. Several primary PDFs (Puupponen et al. 2015, Weast 2008 full
text, Wilbur 1994, the Kaggle 1st-place GISLR write-up) could not be read in full; those gaps are listed explicitly.
Items marked "(from memory, unverified)" were not confirmed by a fetched source in this session.

## 1. Which non-manual components are lexical, grammatical or idiosyncratic, and what can be varied in citation-form datasets?

### Takeaway
In isolated ASL citation signs, the label-relevant face signal is mostly the mouth (mouthings and a small set of
lexically required mouth gestures) and, for a few minimal pairs, facial configuration. Brow raise/furrow, head tilt and
headshake are sentence-level grammatical markers (questions, negation), and blinks, gaze and cheek tension are prosodic
or idiosyncratic. Those upper-face and head channels are the safest to vary strongly. The mouth should be varied only in
amplitude and timing, never swapped between signs.

### Cited Findings
- Mouth morphemes in ASL are "almost always used in combination with individual manual signs", with "severe
  restrictions on which mouth morphemes can be used with which signs"; some involve a sequence of mouth shapes that share
  timing slots with the manual sign — [Bickford & Fraychineaud, Mouth morphemes in ASL](https://www.dentonisd.org/cms/lib/TX21000245/Centricity/Domain/622/Mouth%20Morphemes%20Article.pdf)
- Adverbial mouth morpheme "th" (tongue between teeth) adds "carelessly/lazily" to a verb, so it modifies meaning rather
  than identifying the lexeme — [Wikipedia, ASL grammar](https://www.Wikipedia.org/wiki/Sign_space)
- ASL HERE and NOT-HERE share the manual sign and differ only in non-manual features (a case where the face is lexical)
  — [Wikipedia, Nonmanual feature](https://en.wikipedia.org/wiki/Nonmanual_feature)
- Mouthings (silent articulation of spoken words) are distinguished from mouth gestures; mouthing is sometimes not
  counted as a non-manual feature because it is borrowed from the spoken language — [Wikipedia, Nonmanual feature](https://en.wikipedia.org/wiki/Nonmanual_feature)
- Lexical mouth articulations are obligatory for the well-formedness of certain frozen signs, but have had little
  attention in the literature — [Napoli et al., Alignment mouth demonstrations (pre-copyedit)](https://www.swarthmore.edu/sites/default/files/assets/documents/donna-jo-napoli/Alignment%20Mouth%20Demonstrations%20in%20Sign%20Languages%20pre-copyediting.pdf)
- In French Sign Language, 50% to 80% of manual signs were produced with mouth actions, mouthing being the most frequent
  type, and mouthing has a lexical (disambiguating) function — [PMC8185165, LSF mouthing priming](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8185165/)
- A BSL corpus study found considerable variation between participants and a lack of homogeneity in mouth actions with
  particular signs (summary via search; original not opened) — [search result pointing to UCL discovery 10153351](https://discovery.ucl.ac.uk/id/eprint/10153351/1/00238309221107002.pdf)
- ASL yes/no questions are marked by raised brows and wh-questions by lowered brows over the whole sentence; these
  linguistic distinctions are kept despite emotional state — [Weast 2008 dissertation abstract](https://mavmatrix.uta.edu/linguistics_tesol_dissertations/73)
- In Kazakh-Russian SL, polar questions are marked by backward head tilt and brow raise on the question sign; statements
  are unmarked (sentence-level, not lexical) — [Kimmelman et al. 2024, arXiv 2403.10367](https://arxiv.org/abs/2403.10367)
- Wilbur (1994): ASL blinks occur at intonation-phrase ends as optional prosodic boundary markers; other blinks sit on
  lexical signs with lexical/emphatic roles; she contradicts Baker & Padden's (1978) claim about blink inhibition after
  conditionals — [CNLSE record of Wilbur 1994](https://cnlse.es/es/recursos/biblioteca/eyeblinks-and-asl-phrase-structure)
- In DGS, eye blinks mark prosodic boundaries but are not obligatory boundary markers — [Herrmann 2010, SLL 13(1)](https://benjamins.com/catalog/sll.13.1.02her)
- Faster signing reduces the number and duration of blinks and the duration of brow raises, i.e. these vary with
  signing rate, not with sign identity — [Wilbur, signing rate study, PMC2837852](https://pmc.ncbi.nlm.nih.gov/articles/PMC2837852)

### Inferences
- For citation-form clips (WLASL, ASL Citizen), there is no sentence, so brow raise/furrow, head tilt and headshake have
  no grammatical scope to change. Varying them is label-safe except for the few signs whose citation form includes a
  face (e.g. NOT-HERE, affective lexemes such as SAD, ANGRY, SURPRISE that signers usually produce with a matching
  expression). Inference, not measured.
- Blinks and gaze are prosodic/idiosyncratic and vary with rate: safe to insert, remove or retime.
- Mouth: since 50–80% of signs carry mouth actions (LSF figure; ASL proportion not found) and mouthings are lexical,
  replacing the mouth trajectory of one sign with another's (cross-class expression transfer) risks creating label
  noise. Amplitude scaling, temporal shift and dropout of the mouth are safer than substitution.
- Mouthing in ASL varies by signer (more in English-dominant or late signers); dropping or attenuating the mouth
  simulates a signer who does not mouth, which is a real population variation. Inference based on BSL variation finding.

### Gaps
- No source found giving the fraction of ASL-LEX / WLASL signs whose citation form requires a specific mouth gesture or
  facial expression. ASL-LEX 2.0 (2,723 signs) does not appear to code mouthing ([PMC7977685](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685)); checking the OSF CSVs would settle it.
- No ASL source found with blinks-per-minute during signing. The only blink rate figure found is Hall (1945), ~25/min
  in spoken conversation vs ~3/min reading, cited in [Signlang 2024.40](https://aclanthology.org/2024.signlang-1.40.pdf); not a signing measurement.

## 2. Measured variation of brows, eyes, gaze, head pose and mouth

### Takeaway
Hard numbers are scarce. Weast (2008) gives the one solid magnitude for brows: maximum brow height changes of +21%
(yes/no questions) and −30% (wh-questions) relative to neutral, across 6 native signers and >3,500 measurements. Head
movement mocap exists for FinSL (Puupponen et al. 2015) but its amplitude numbers were not retrievable here. MediaPipe's
brow estimate itself is biased by head pitch, so measured brow variance in landmarks is partly tracker artifact.

### Cited Findings
- Weast 2008: 6 native Deaf signers, yes/no questions, wh-questions and statements in neutral, happy, sad, surprise and
  angry states; >3,500 eyebrow measurements from 270 sentences. In neutral, brow maxima rise 21% for yes/no questions and
  lower 30% for wh-questions; emotional questions show variable percent changes — [Weast 2008, UTA](https://mavmatrix.uta.edu/linguistics_tesol_dissertations/73); published as Weast 2009, Sign Language & Linguistics 12(2):211–221 — [UTA IR record](https://uta-ir.tdl.org/uta-ir/handle/10106/986)
- Puupponen, Wainio, Burger & Jantunen 2015, "Head movements in Finnish Sign Language on the basis of Motion Capture
  data", SLL 18(1):41–89; data from an 8-camera Qualisys mocap at 120 Hz — [Puupponen 2019 dissertation record](https://jyx.jyu.fi/jyx/Record/jyx_123456789_63646); [Jantunen et al. LREC 2014 data paper](https://www.sign-lang.uni-hamburg.de/lrec/pub/14009.pdf)
- MediaPipe Holistic "does not perform well enough for linguistic analysis of eyebrow movement"; MPH brow distance is
  biased by head tilt; MPH beats OpenFace for upward pitch but is worse for downward pitch and worse for outer than inner
  brow points; with brows held raised during head movement MPH deviation was much higher than OpenFace in all but one
  condition — [Kimmelman et al. 2024, arXiv 2403.10367 (full text read)](https://arxiv.org/pdf/2403.10367)
- MPH reproduced the KRSL brow pattern (raise on wh-sign, whole-sentence raise on polar questions) but with diminished
  differences between sentence types and a strong inner vs outer brow discrepancy — [same](https://arxiv.org/pdf/2403.10367)
- Face keypoint jitter for MediaPipe on Phoenix-2014T reported as moderate (2.73, wide IQR; unit not confirmed from
  snippet) — [Evaluation of Pose Estimation Systems for SLT, arXiv 2604.24609](https://arxiv.org/pdf/2604.24609)
- Raw 3DMM/blendshape blink coefficients entangle eyelid closure with cheek movement; a 2026 paper derived blinks from
  MediaPipe landmarks (eye aspect) instead of blink blendshapes — [arXiv 2601.08234](https://arxiv.org/html/2601.08234v1)
- BlazeFace's speed optimisation came with +40% regression error and +47% jitter relative to MobileNetV2 (detector-level,
  not blendshape-level) — [arXiv 2601.08234](https://arxiv.org/pdf/2601.08234)
- MediaPipe Face Landmarker IMAGE mode resets temporal tracking on each call; VIDEO/LIVE_STREAM modes keep it (affects
  jitter) — [MediaPipe Face Landmarker docs](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?hl=fr)

### Inferences
- Converting Weast's percentages to mm requires a neutral brow-to-eye distance. Typical adult brow-to-upper-lid distance
  is roughly 10–20 mm (from memory, unverified), so +21% / −30% corresponds to about +2–4 mm / −3–6 mm at peak. A
  per-clip brow offset of ±2–3 mm (brows only) stays below a full grammatical question marker and is therefore a
  plausible "idiosyncratic" range. Treat as inference.
- Because MPH brow distance shifts with head pitch, a head-pitch augmentation will also perturb brow geometry. If the
  pipeline rotates the head rigidly, brow-to-eye distances stay constant, which is cleaner than real tracker output; a
  small correlated brow bias may make augmented data look more like real MPH output.
- Current <1 mm point noise is below the brow effect sizes above and likely below MPH's own frame-to-frame face jitter,
  so it probably adds almost nothing the model has not already seen. Inference.

### Gaps
- Head pitch/yaw/roll SD during signing (degrees) from Puupponen 2015: not retrieved (dissertation PDF exceeded fetch
  limit; the LREC 2014 PDF is a data description without amplitude figures).
- Gaze-shift frequency and amplitude during citation signing: no source found.
- Blink rate during ASL signing (Baker & Padden 1978; Wilbur 1994): full texts not accessed; no per-minute figure found.
- Per-blendshape MediaPipe noise (σ of e.g. browInnerUp, jawOpen under a static face): no published benchmark found;
  would need to be measured on the project's own clips (e.g. the round-trip clips) as a noise floor.

## 3. What SLR systems do with the face

### Takeaway
Face features help, and the mouth carries nearly all of the gain. In DGS isolated recognition, adding the mouth to body
raised accuracy by ~6–8 points while adding the eyes gave no significant gain. Kaggle GISLR winners kept lips (and in some
cases eyes/nose) and dropped the dense mesh; LIBRAS work found the full 468-point face hurts. Face-specific augmentation
in SLR is rare: face swapping (video) and part-wise affine on lips (landmarks) are the documented cases.

### Cited Findings
- DGS isolated signs (12 glosses, ≥500 instances each, Public DGS Corpus), CSN / MViT top-1: body only 80.53 / 84.03;
  body+eyes 82.77 / 82.91 (not significant); body+mouth 88.24 / 86.42; body+full face 87.26 / 86.98; mouth alone
  48.18 / 51.40; eyes alone 20.59 / 22.41. Authors: "the mouth is the most important facial feature"; saliency
  concentrates on the mouth — [arXiv 2507.20884](https://arxiv.org/html/2507.20884v2)
- Perea-Trigo et al. 2024: face swapping plus affine transforms augmented a Spanish ISLR dataset (CALSE-1000) and improved
  I3D accuracy; omitting the face at test time significantly decreased results — [Springer UAIS 2024](https://link.springer.com/article/10.1007/s10209-024-01133-y)
- Follow-up: face swapping preserved semantic clarity for anonymisation, while avatars hurt comprehension — [MDPI Electronics 14(12):2360](https://www.mdpi.com/2079-9292/14/12/2360)
- GISLR 2nd place: lips 18 points (CNN) or 40 points (transformer, with 190 random pairwise distances and 8 angles);
  pose subset of 20 points includes eyebrows and nose. Augmentations: random affine, per-part shift-scale-rotate applied
  separately to hand, lip and body pose (CNN), time interpolation, flip, finger tree rotate, mixup, "replace"
  augmentation swapping parts with other samples of the same class, FrequencyMasking(80)/TimeMasking(18); probabilities
  tuned with Optuna in 0.1–0.5+ — [ffs333/2nd_place_GISLR](https://github.com/ffs333/2nd_place_GISLR)
- LIBRAS: using all MediaPipe landmarks sharply lowered accuracy; 468 of 543 Holistic landmarks are face, adding
  redundancy and noise; subsets keeping lips beat the full set — [arXiv 2510.24887](https://arxiv.org/html/2510.24887v3)
- ASL Fingerspelling 1st place (Henkel) used 130 landmarks: 21 per hand plus 6 pose points per arm, described as
  Squeezeformer + Transformer decoder + augmentations (face/lips inclusion not confirmed) — [NVIDIA blog](https://blogs.nvidia.com/blog/2023/10/23/nvidia-life-kaggle-ai-contest-sign-language-recognition); [solution repo](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)
- MediaPipe Face Landmarker outputs 468 (478 with iris) 3D landmarks, 52 blendshape scores and a facial transformation
  matrix per frame — [MediaPipe Face Landmarker docs](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?hl=fr); [Frontiers in Neurorobotics 2025](https://www.frontiersin.org/articles/10.3389/fnbot.2025.1678984/full)

### Inferences
- GISLR 1st place (hoyso48) used lips, both eyes and nose landmarks with hands, and spatial augmentations (affine scale,
  shift, rotate, shear) plus temporal resampling and masking — (from memory, unverified; the Kaggle write-up page
  returned only its title).
- The "replace" augmentation (swap a body part with the same part from another clip of the same class) is the closest
  documented precedent for whole-expression transfer. Restricting donors to the same class keeps lexical mouthing intact,
  which matches the label-safety argument in section 1.
- Since eyes add ~0 accuracy and mouth adds most, strong augmentation on eyes/brows/gaze costs little and may reduce
  spurious signer-identity cues; the mouth deserves the gentler, class-conditional treatment.

### Gaps
- No found ablation on WLASL / ASL Citizen with MediaPipe face subsets; SignBERT+, Uni-Sign, NLA-SLR, CorrNet, SAM-SLR
  face handling and augmentation were not checked in this session.
- No SLR paper found that augments blendshape scores directly.

## 4. General facial landmark and expression augmentation methods; ranges for an ambitious, label-safe face augmentation

### Takeaway
No source gives validated blendshape offset ranges for SLR. The recommended design below is built from the evidence
above (mouth matters, upper face and head are grammatical/prosodic, MediaPipe brow output is pitch-biased) and is
flagged as inference. It replaces the uniform σ≈0.06 with per-region policies: strong on upper face, gaze, blinks and
head pose; class-conditional transfer and amplitude scaling on the mouth.

### Cited Findings
- Face swapping (identity change with expression preserved) is an effective SLR augmentation — [Perea-Trigo et al. 2024](https://link.springer.com/article/10.1007/s10209-024-01133-y)
- Same-class part replacement and per-part affine (lips separate from hands) were used in a top GISLR solution — [ffs333/2nd_place_GISLR](https://github.com/ffs333/2nd_place_GISLR)
- Blink blendshapes are entangled with cheek movement, so blink edits should act on eyelid landmarks/eye-aspect rather
  than only the eyeBlink score — [arXiv 2601.08234](https://arxiv.org/html/2601.08234v1)
- Facial landmark annotation noise is a recognised factor in face alignment training — [Blessing and curse of noise behind facial landmark annotations, arXiv 2007.15269](https://arxiv.org/pdf/2007.15269); 3D-aided augmentation (rendering the face under new pose/expression) is used for face understanding — [arXiv 2010.01246](https://arxiv.org/pdf/2010.01246)

### Inferences (proposed ranges; none validated by a source)
- Upper-face blendshapes (browInnerUp, browOuterUp_L/R, browDown_L/R): per-clip offset sampled from U(−0.25, +0.25),
  applied as a smooth envelope over the clip, clipped to [0,1]. Rationale: Weast's +21% / −30% peaks are full
  grammatical markers; citation signs carry no question scope, so a per-clip offset of this size mimics signer style.
  Move the brow landmarks consistently (about ±2–3 mm), so points and scores agree.
- Eye squint/wide (eyeSquint_*, eyeWide_*), cheekSquint_*, noseSneer_*: per-clip offset U(−0.2, +0.2).
- Blinks: insert 0–2 blinks per clip (about 100–300 ms each, eyeBlink ramp to 0.8–1.0 with matching eyelid landmark
  closure), or delete existing blinks by interpolation. Do not anchor them to sign onset/offset. Duration range is from
  general knowledge, unverified.
- Gaze (eyeLook{In,Out,Up,Down}_* and iris landmarks 468–477): per-clip offset of 0.1–0.3 in score space, or about 5–10°
  of iris rotation, with eyes moving together. Unverified range.
- Head pose: rigid rotation of the face mesh about the neck/head pivot, pitch and yaw ±10°, roll ±5°, constant or slow
  drift across the clip. Keep it consistent with the body model's head joint so face and pose landmarks agree.
  Puupponen-type mocap data would be needed to confirm these against natural SD.
- Mouth (jaw*, mouth*, tongueOut, cheekPuff): no cross-class substitution. Allowed: amplitude scale ×U(0.7, 1.3) about the
  clip's own neutral, temporal shift ±2–4 frames relative to the hands, and with p≈0.1–0.2 attenuate mouth activity to
  neutral (simulating a non-mouthing signer). Optional same-class mouth transfer from another clip of the same gloss.
- Whole-expression transfer (upper face only) from any clip, including other classes, with blend weight 0.3–1.0.
- Region dropout: zero or mask the eye/brow region with p≈0.1–0.2 (justified by the eyes' ~0 contribution); mask the mouth
  more rarely (p≈0.05) since the classifier needs it.
- Landmark noise: per-frame jitter should be set from a measured MediaPipe face noise floor on project clips, not the
  current <1 mm guess.
- Exclusion list: glosses whose citation form is defined by a facial expression (NOT-HERE type pairs, emotion lexemes)
  should receive only mild upper-face variation. Building that list needs a lexicon check.

### Gaps
- No published ranges for ARKit/MediaPipe blendshape perturbation as augmentation, nor for FLAME expression-parameter
  sampling in SLR, were found in this session.
- No measured MediaPipe Face Mesh jitter in mm for frontal signing video was found (the 2.73 figure above lacks a unit).
- The proposed ranges should be validated empirically: train with and without each policy and check that the
  per-class accuracy of face-dependent glosses does not drop.
