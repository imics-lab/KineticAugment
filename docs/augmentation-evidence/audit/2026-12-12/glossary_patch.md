# Glossary patch, audit 2026-12-12

Proposed changes to [the week-6 glossary](<../../reports/Ambitious SLR and ADL augmentation glossary.md>) from the 2026-12-12 audit. The glossary itself is not edited; a person applies what they accept. Summary and reasoning: [Glossary audit 2026-12-12](<Glossary audit 2026-12-12.md>).

Rules used: only changes a family reviewer listed as confident (or that the reviewer explicitly confirmed from the verifier's proposal) are here. Changes the reviewers flagged for a human, and verifier/reviewer disagreements, are in section 7 of the report, not here. 'Before' is the current cell from the glossary; 'After' is the proposed text, or an instruction when the reviewer gave an edit rather than a full cell. Where the After text says 'Verifier text', it is the verifier's `proposed_cell_text` from `verify/*.json`, which the family reviewer endorsed.

Each family section has two parts: (a) edits to existing rows, field by field; (b) new rows for the accepted new augmentations, with proposed IDs that continue the family's numbering. Merges, deletions and ID changes are not in this patch; they are human decisions.

## G. Global geometry and camera

### (a) Edits to existing entries

#### G-01: Evidence

- Before: **ABL**: ±20° gave +1.46 WLASL, +1.29 MSASL ([Spoken2Sign][spoken2sign]); 0° vs 45° no accuracy loss for Deaf viewers ([Watkins 2024][watkins24]); yaw helped NTU-60 ([Xin 2024][xin24]).
- After: **ABL**: ±20° 3D yaw gave +1.46 WLASL, +1.29 MSASL dev top-1 with NLA-SLR-Keypoint-64 ([Spoken2Sign][spoken2sign], Table 7); 0° vs 45° not significantly different for BSL signers and learners (95.3 vs 92.8%), 90° worse (89.8%) ([Watkins 2024][watkins24]); yaw about the up axis helped NTU-60 skeleton HAR in all three models ([Xin 2024][xin24], Table 2).
- Basis: review/G.md 4a

#### G-02: Evidence

- Before: **ABL**: front-view top-1 0.14→0.43 with 3-view avatar data ([NGT200][ngt200]); unseen-view 53.6→69.0% in RGB ([SURREACT][surreact]).
- After: **PUB**: adding 3-view avatar data raised front-view top-1 from .14 to .43 for a novel signer in pose-based NGT200 (front-only avatar data: .27) ([NGT200][ngt200], Table 6); NTU RGB unseen 90° view 53.6 to 69.0% ([SURREACT][surreact], Table 1). Neither isolates wide-yaw augmentation.
- Basis: label ABL->PUB; review/G.md 4a

#### G-03: Evidence

- Before: **PUB**: "a few degrees"; no human pitch data ([tolerance report](Sign%20augmentation%20tolerance%20evidence.md)).
- After: Remove "a few degrees" and the tolerance-report citation for a pitch value: the report says there is no pitch data and recommends ±5° (the code, `scene.py`, uses ±6°). Nearest evidence: [CV-MIM][cvmim] camera augmentation (elevation ±30°, with azimuth and roll) raised single-shot cross-view accuracy 90.75 to 91.75 (Penn Action) and 54.50 to 56.50 (NTU-RGB+D), Table 8; pitch not isolated. Label: see Needs a human decision (SPEC vs PUB).
- Basis: review/G.md 4a, 4b

#### G-04: What it does

- Before: Places the camera on a circle at 0.7–1.2 m with ~36° spacing, as in ElderSim's robot views.
- After: Samples cameras on a semicircle at 0.7 and 1.2 m height (ElderSim's layout: a semicircle with two heights, not a circle with a continuous range).
- Basis: review/G.md 4a

#### G-04: Evidence

- Before: **ABL**: cross-view ST-GCN 77.88→80.84 with ElderSim data ([ElderSim][eldersim]).
- After: **PUB**: cross-view ST-GCN 77.88 to 80.84 on ETRI when adding the whole ElderSim synthetic set, not the camera sampler alone ([ElderSim][eldersim], Table 4).
- Basis: label ABL->PUB

#### G-05: Evidence

- Before: **ABL** as part of the ElderSim mix ([ElderSim][eldersim]).
- After: **PUB** as part of the ElderSim mix only (eight corner cameras at 1.5 and 2.2 m); no arm isolates them ([ElderSim][eldersim]).
- Basis: label ABL->PUB

#### G-07: Evidence

- Before: **ABL**: +1.50 WLASL100 ([SPOTER][spoter]); neutral in pose translation ([Železný 2025][zelezny]).
- After: Add: SPOTER's perspective proportion is U[0,1) in its own plane parametrisation; "0-10%" is the project's range.
- Basis: review/G.md 4a

#### G-08: Evidence

- Before: **PRAC**: 0.8–1.2 ([GISLR 2nd][gislr2]), 0.7–1.3 ([Henkel][henkel]); within noise up to ±0.32 ([Woods & Rana][woods]); range 0.8–2.0 hurt MSR Action3D ([Xin 2024][xin24]).
- After: Replace the GISLR2 range with 0.8-1.3 (code default and dataset calls); keep 0.7-1.3 as Henkel cfg_2 (cfg_1 is 0.8-1.2). Add: Xin's scaling helped NTU-60 (CNN 46.54 to 60.23) and hurt MSR Action3D.
- Basis: review/G.md 4a

#### G-09: Evidence

- Before: **PRAC**: ±0.1 ([GISLR 2nd][gislr2]); **ABL** translation helped NTU-60 ([Xin 2024][xin24]).
- After: Add: Xin's translation hurt the MSR Action3D CNN by 5.7 points (helped NTU-60 in all three models).
- Basis: review/G.md 4a

#### G-10: Evidence

- Before: **PRAC** ([Henkel][henkel]); no ablation published.
- After: **PRAC** ([Henkel][henkel], cfg_2; cfg_1 uses the milder 0.8-1.2); no ablation published. Rotation cap is a design choice: no source gives a roll range.
- Basis: review/G.md 4a, 3a

#### G-14: Evidence

- Before: **PRAC**: `SpatialAffineCone`, defined but not enabled ([Henkel][henkel]).
- After: **SPEC**: the 1st-place repo defines `SpatialAffineCone` (two random affines over 6-7 windows) but no config enables it; no ablation ([Henkel][henkel]). Handheld camera motion exists in selfie signing ([Isharah-Selfie][isharah]).
- Basis: label PRAC->SPEC

#### G-19: Evidence

- Before: **ABL** (SSL KNN): rotation 84.8 vs 84.5 ([STARS][stars]); toolbox default ([PYSKL][pyskl]).
- After: **ABL** (3D HAR): ±0.3 rad rotation on all three axes adds 0.4 to 1.2 on NTU-120, with body pre-normalisation ([PYSKL paper][pyskl_paper], Table 3); noise-level in SSL (84.8 vs 84.5) ([STARS][stars]); `RandomRot` default θ = 0.3 but off in the ST-GCN++ NTU-120 config ([PYSKL][pyskl]). Do not cite Zuo 2024 here: it is the Spoken2Sign result already under G-01 (yaw, not pitch/roll).
- Basis: review/G.md 1b D1

#### G-20: Evidence

- Before: **ABL** for the canonicaliser in the original papers (not re-verified) ([VA-LSTM][valstm]).
- After: **SPEC** as an augmentation. The cited paper tests only the canonicaliser (VA-LSTM 79.4 vs 76.0 CS, 87.6 vs 82.3 CV, [VA-LSTM][valstm], Table 4); random-rotation view enrichment adds +0.4 to +1.3 on top of it in the journal version ([vanns](https://arxiv.org/abs/1804.07453), Table 2).
- Basis: label ABL->SPEC

#### G-22: Evidence

- Before: **ABL**, mixed: −1.3 WLASL in RGB ([Kvanchiani][kvanchiani]); −0.69 when removed from pose WLASL100 ([Laines 2023][laines]); best single SSL augmentation, 85.0 vs 84.5 ([STARS][stars]); flipped left-handers 76.0 vs 76.1 ([Shi 2023][shi23]).
- After: Verifier text: **ABL**, mixed: flipping every WLASL clip −1.3 in RGB (AUTSL +0.11) ([Kvanchiani][kvanchiani]); removing it from pose WLASL100 −0.69, within noise (5-fold CV) ([Laines 2023][laines]); best single SSL augmentation but only +0.5 (85.0 vs 84.5, NTU-60 XSub) ([STARS][stars]); flipping left-handers in fingerspelling RGB 76.0 vs 76.1, no difference ([Shi 2023][shi23], handedness analysis, not augmentation).
- Basis: reviewer checked all four numbers

#### Sources: Sources section

- After: Add keys: `[cvmim]: https://ar5iv.labs.arxiv.org/html/2012.01405`, `[pyskl_paper]: https://arxiv.org/abs/2205.09443`, `[vanns]: https://arxiv.org/abs/1804.07453`.
- Basis: review/G.md 4a

## F. Coordinate format and framing

### (a) Edits to existing entries

#### F-01: Evidence

- Before: **SPEC**; cropping was the worst corruption for 3D lifting (MPJPE 118.08 vs 100.50) ([TAGN][tagn]).
- After: **SPEC**; on H36M-C 3D lifting, horizontal crop gave MPJPE 118.08 mm, the worst of six corruptions and above the 100.50 mm average, for VideoPose3D (Table 1, [TAGN][tagn]); a lifting result, not recognition.
- Basis: review/F.md 4.1

#### F-02: What it does

- Before: Converts 16:9 to 4:3, 9:16 or 1:1, with or without bars.
- After: Add: crop and pad variants are F-01; the squash variant is F-07.
- Basis: review/F.md 4.6

#### F-05: Evidence

- Before: **PUB**: documented convention ([MediaPipe Hands docs][mpdocs]).
- After: Add: the legacy MediaPipe Hands doc and the current Tasks guide give opposite handedness conventions for unmirrored images. Replace the dead `[mpdocs]` master URL with https://github.com/google-ai-edge/mediapipe/blob/v0.10.9/docs/solutions/hands.md (legacy) and the Hand Landmarker guide for current behaviour.
- Basis: review/F.md 4.2

#### F-06: Evidence

- Before: **ABL**-adjacent: MediaPipe 3D 45.26% vs 2D 45.70% ([De Coster 2023][decoster]); depth-enhanced tracking was spatially more accurate ([Amprimo 2023][amprimo]).
- After: **PUB**: z scaling is used as an augmentation (CamDepth 0.7/1.3, TempDepth) in EnsAug (arXiv 2603.06661), isolated effect not read; MediaPipe 3D vs 2D input on Corpus VGT, PTN: test 45.26% vs 45.70%, validation 45.93% vs 48.15% (Table 2, [De Coster 2023][decoster]), i.e. no gain from z; z-axis zero-masking is AimCLR's Axis Mask (self-supervised); depth-enhanced tracking was spatially more accurate in clinical hand exercises (abstract only, [Amprimo 2023][amprimo]).
- Basis: label ABL-adjacent->PUB

#### F-08: Pipeline mapping

- Before: LM
- After: Folded into E-23 (structure change; see human decisions).
- Basis: review/F.md 4.7

#### F-09: Pipeline mapping

- Before: LM
- After: Folded into F-07 (structure change; see human decisions).
- Basis: review/F.md 4.7

#### F-10: Evidence

- Before: **SPEC**; framing nuisance is worth 7–15 points when normalised away ([De Coster 2023][decoster]).
- After: Verifier text: **SPEC**; removing normalisation (chest centring and shoulder-width scaling together) cost 7.1 points for MediaPipe 2D and 15.0 for MMPose, but 3.7 for OpenPose (validation, Table 3, [De Coster 2023][decoster]).
- Basis: review/F.md 4.4 (but see human decision on 7 vs 8 points)

#### F-11: Evidence

- Before: **ABL**: imputation 47.08→48.15% ([De Coster 2023][decoster]); interpolation helps some models and hurts DeGCN under random drop ([SHARDeg][shardeg]).
- After: Verifier text: **ABL** (imputation on/off, not a mix): 47.08 to 48.15% validation, PTN on Corpus VGT, within noise (Table 3, [De Coster 2023][decoster]); spline imputation +4 to +18 F1 on LIBRAS subsets (Table 1, arXiv 2510.24887); linear interpolation helped four of five HAR models but lowered DeGCN 42.7 to 38.3 at 90% frame dropout (Tables 5-6, [SHARDeg][shardeg]). **Reviewer addition:** Wording: "helped four of five HAR models"; DeGCN 42.7 to 38.3 at 90% frame dropout; "whole-frame random drop"; interpolation applied "inference-time or train-and-inference per the paper's two descriptions". Label **ABL** "(imputation on/off; the mix itself is untested)". PART tag: the repo's fill modes cover E-20 frame drops, not hand dropout.
- Basis: review/F.md 4.5

### (b) New rows (append to the family table)

**F-12** (proposed as F-new-3, `ideas/F.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| F-12 | Mid-clip reframing step | both | Inserts one abrupt change of scale (±5–20%) and translation (±0.05) at a random frame, held to the end of the clip. Optionally the noise level changes at the same frame. | Phones switch lenses when the user zooms. Edited web videos cut between a wide and a close shot. Users bump the phone, and auto-exposure can force a re-crop. G-14 is smooth and G-15 oscillates; neither produces a step. A step puts a one-frame velocity spike on every landmark at once, which a raw classifier could mistake for motion. | **SPEC**. | Low. All points jump together, so no articulator moves relative to the body. Gate: at most one step per clip; never inside the dominant hand's contact or hold frames, so that a sign's hold is not split. | CAM / LM: piecewise-constant camera track | low |

- Not a duplicate of: G-14 Smooth camera drift: a smooth interpolation, with no discontinuity. - G-15 Handheld shake: a 1–5 Hz oscillation that returns to centre. - Q-01 Outer CutMix, same signer: Q-01 cuts and joins two clips with different content. F-new-3 keeps one continuous motion and changes only the frame
- Reviewer: ACCEPT: no step-change framing entry exists; stays SPEC; test-time check first.

**F-13** (proposed as F-new-5, `ideas/F.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| F-13 | Test-time framing projection | both | At test time only: for a clip whose measured shoulder centre or width lies outside the central 95% of the training framing distribution, applies one per-clip similarity transform that moves it to the nearest in-range framing. Then classify as normal. No retraining. | The classifier cannot normalise, so out-of-range framings at test time are out of distribution. This applies the part of De Coster's normalisation that matters, only to the clips that need it, and keeps raw coordinates for the rest. It reuses F-10's measured prior. | **SPEC**. A test-time analogue of the normalisation ablation in [De Coster 2023](https://ar5iv.labs.arxiv.org/html/2306.17558) (Table 3). | None at the label level, since it is a rigid per-clip 2D similarity. Risk: projecting a clip whose framing is legitimately extreme could push hands out of frame. Gate: clamp the transform so all in-frame hand points stay in frame. | TR (test time) + LM | low |

- Not a duplicate of: R-10 Test-time augmentation: R-10 averages predictions over several augmented copies. F-new-5 applies one deterministic correction, and only to out-of-range clips. - F-10 Empirical framing prior: F-10 is a training-time sampler; F-new-5 is a test-time correction that reuses the same measured prior. - R-19 Consistent short-gap filling: R-19 is test-time preprocessing for gaps, not for framing
- Reviewer: ACCEPT with the SLR realism caveat, but it is an inference-time input correction: whether it belongs in the glossary is a human decision. The 95% threshold needs F-10's data check.

## B. Body proportion and shape

### (a) Edits to existing entries

#### B-01: Evidence

- Before: **SPEC** for SLR (spread at noise floor) ([Ranges](../../Augmentation_Ranges.md)); bone scaling is a cross-dataset HAR baseline, numbers not extracted ([Recover-and-resample][rnr]).
- After: **SPEC**; bone scaling 0.9-1.1 gave no gain on cross-dataset skeleton HAR (average 54.0 vs ERM 54.4, App. A4 Table 18; the authors say spatial edits may change hand semantics) ([Recover-and-resample][rnr]).
- Basis: review/B.md 4

#### B-01: Label risk and gate

- Before: Low with wrist retargeting.
- After: Add: reject a draw when `residual_m` exceeds 2-3 mm (threshold is the ideas agent's choice, not sourced).
- Basis: review/B.md 4

#### B-02: Evidence

- Before: **PUB**: shape variation is part of SURREACT ([SURREACT][surreact]); BEDLAM's value is shown for pose estimation, not recognition ([BEDLAM][bedlam]).
- After: Keep **PUB**. Add: SURREACT's 6-render row randomises clothing, shape and lighting together (Table 5, +2.0/+3.2/+1.0 points at 0/45/90°, RGB, authors call it marginal); the authors say shape is largely irrelevant to the action category (Sec. 3.1) and appearance matters less than motion (Sec. 4.2). Shape is not isolated.
- Basis: review/B.md 4

#### B-05: Evidence

- Before: **PUB** (summary): synthetic identities in SignNet-1M ([SignNet-1M][signnet]).
- After: **PUB**: SignNet-1M adds synthetic identities by cross-identity reenactment (Table 1 footnote, Sec. 3.3). Its Table 5 (Sec. 6.4) identity-editing row beats the scene-editing row on RGB sign translation (Phoenix14T BLEU-4 22.04 vs 12.53 trained; How2Sign 12.54 vs 9.26). Whole-body avatar re-rendering, not face proportions; no landmark test ([SignNet-1M][signnet]). Do not write "13.06 -> 22.04" as an improvement (those are zero-shot vs trained columns of one row).
- Basis: drop (summary)

## K. Arm, torso and posture kinematics

### (a) Edits to existing entries

#### K-01: Evidence

- Before: **ABL**: arm rotation ±4° gave +2.27 WLASL100 ([SPOTER][spoter]); elbow helped (2.28 vs 2.17 BLEU-4), wrist lowered BLEU-1 ([Železný 2025][zelezny]).
- After: **ABL**: arm rotation ±4° (p 0.3 per joint, WLASL100 single split, one run) +2.27 over normalisation-only, same as in-plane rotation ([SPOTER][spoter]); SLT How2Sign (±7.5°, best of 3 seeds): elbow +0.11 B-4, shoulder 0.00, wrist +0.03 B-4 but -1.4 B-1 ([Železný 2025][zelezny]). Coupled form untested.
- Basis: review/K.md 5.1

#### K-02: Evidence

- Before: **ABL** as K-01 ([SPOTER][spoter]).
- After: **ABL**: SPOTER Table 6, model F, 61.24 vs 58.97, one WLASL100 split, one run ([SPOTER][spoter]); equals the in-plane-rotation gain, so the arm-specific gain is not shown. (Drop "as K-01": Železný's per-joint form is not K-02's form.)
- Basis: review/K.md 5.2

#### K-03: Evidence

- Before: **PUB** linguistics: whisper reduces and shout enlarges movement ([Crasborn 2001][crasborn]).
- After: Verifier text: **PUB** linguistics: whispering vs shouting registers differ in movement size and in how categories are realised ([Crasborn 2001][crasborn]; abstract; no amplitude ratios given). **Reviewer addition:** Add "Sign Language of the Netherlands". Fix the link: https://linguistlist.org/issues/16/16-2765/ (or https://scholarlypublications.universiteitleiden.nl/handle/1887/12147). The 0.8-1.2 range is the project's own choice.
- Basis: review/K.md 5.3

#### K-04: Why it might help

- Before: Signers' own repetitions spread 11–59 mm.
- After: Replace "Signers' own repetitions spread 11-59 mm" with "vertical placement SD 10.8-59.3 mm across rates and contexts for the sign WONDER (6 ASL signers; Tyrone & Mauk 2010, Table 1)".
- Basis: review/K.md 5.4

#### K-04: Label risk and gate

- Before: Location minimal pairs; contact signs.
- After: Add: contact signs: shift along the body surface.
- Basis: review/K.md 5.4

#### K-05: Why it might help

- Before: Real offsets are not constant across a clip.
- After: Add: overlaps K-01 `drift_deg` (joint-angle drift); test that first. Keep SPEC.
- Basis: review/K.md 5.6

#### K-06: Evidence

- Before: **SPEC**; the swivel parameter already exists in `arm_ik.py`.
- After: Delete "the swivel parameter already exists in `arm_ik.py`"; replace with "no swivel parameter exists yet in `arm_ik.py`; `two_bone_ik` keeps the current swivel plane".
- Basis: review/K.md 5.5

#### K-07: What it does

- Before: Constant per-clip forward or side lean, hand targets re-solved.
- After: Add: pivot at the pelvis; hands in the torso frame unless an ADL contact lock holds them in world (shoulder-axis pitch moves no arm landmark, Finding 11).
- Basis: review/K.md 5.9

#### K-11: Pipeline mapping

- Before: SX + timing
- After: Add: merge with A-15 (and A-06 for arm swing).
- Basis: review/K.md 5.7

#### K-12: Pipeline mapping

- Before: SX + Q-06 transitions
- After: Add: merge with Q-06 as one rest-pose operator (replace or add).
- Basis: review/K.md 5.8

### (b) New rows (append to the family table)

**K-14** (proposed as K-new-4, `ideas/K.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| K-14 | Scapulohumeral-rhythm variation | both | Couples collar elevation and protraction to humeral elevation with a per-clip ratio (glenohumeral to scapular contribution sampled around the classic 2:1). Wrist targets stay fixed in the anchor frame and the elbow is re-solved. | In real video the shoulder landmarks rise and move forward when the arm is raised, by an amount that varies by person. The current fit has collars at zero, so the round trip renders that motion as whole-torso roll or not at all. This edit restores person-specific shoulder motion that raw-landmark models see at test time. | SPEC. Biomechanics: the 2:1 ratio traces to Inman et al. 1944. Reported ratios vary widely between people and across elevation increments (search summaries only; sources not opened). | Low. Gate: shoulder landmark shift ≤2 cm, both sides follow their own arm, no change when the arms are below 30° elevation. Checkable from collar angles. | SX collar + arm IK | med |

- Not a duplicate of: Closest entries and the difference: - K-09: a constant collar offset, not coupled to arm elevation. - E-27: clothing offsets of the shoulder landmarks, constant and not driven by the arm
- Reviewer: ACCEPT as an experiment, measure first (raw shoulder y against wrist height on 50 clips). The 2:1 Inman ratio is from unopened summaries: do not cite it.

**K-15** (proposed as K-new-6, `ideas/K.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| K-15 | Trunk-arm reach synergy variation | ADL | In reach phases, keeps the hand's world path and redistributes the reach between trunk flexion and arm extension, with a per-clip trunk share of 0.5-1.5× the original. The arm is re-solved by IK and contact windows are locked (O-01). | People differ in how much the trunk contributes to a reach. Older adults keep arm-trunk compensation but are more variable than young adults (Khanafer et al. 2019, Exp Brain Res; summary). Raw shoulder and hip landmarks change while the task geometry stays the same. | SPEC, with motor-control support: [Khanafer et al. 2019](https://link.springer.com/doi/10.1007/s00221-018-5412-2) (summary). | Classes defined by trunk motion (bend, pick up from the floor) are at risk. Gate: R-24 trunk-irrelevant classes, or trunk-angle change ≤10°; feet fixed (Y-04). | SX spine + arm IK + contact lock | med |

- Not a duplicate of: Closest entries and the difference: - K-07: a constant lean. - S-03: changes the reach endpoint. - A-03: a constant stoop
- Reviewer: ACCEPT, conditional on the whole-body fit (`feat/adl-full-body`). Khanafer 2019 supports the mechanism, not the 0.5-1.5× range.

## H. Hands and fingers

### (a) Edits to existing entries

#### H-03: Evidence

- Before: **SPEC** on production data: non-selected fingers and the thumb coarticulate, selected fingers resist ([de Meijer 2017][demeijer]; [Keane 2015][keane]); per-sign finger coding ([Sehyr 2021][sehyr]).
- After: **SPEC**; thumb state in NGT B handshapes is predicted by the neighbouring signs' thumb state and by finger spread, so not all fingers are specified in every sign ([Ormel et al. 2017][demeijer]); per-sign finger coding ([Sehyr 2021][sehyr]). Drop "selected fingers resist" or mark it as the project's inference.
- Basis: review/H.md 4a

#### H-03: Sources section

- After: `[keane]`: the URL is a 2013 UChicago talk abstract (fingerspelling, 4 signers) while the label says the 2015 Keane, Brentari and Riggle paper. Point to the 2015 chapter (DOI 10.1002/9781118555491.ch5) after opening it, or relabel "Keane 2013 talk abstract". Also used by P-26. `[demeijer]` is Ormel, Crasborn, Kootstra and De Meijer 2017: rename the key text.
- Basis: review/H.md 4a

#### H-05: Evidence

- Before: **PUB** anatomy: in-vivo DIP/PIP ratios ([PeerJ 14051][dipratio]).
- After: **PUB** anatomy: DIP = 0.77 (index), 0.75 (middle, ring), 0.57 (little) × PIP are glove-regression values from Mentzel 2011, compiled in Table 1 of [PeerJ 14051][dipratio]; the paper's own free-motion slopes are 0.52 (index, ring), 0.75 (middle), 0.80 (little), and the linear model fails when DIP stays passively extended. Related: joint-limit rectification of hand poses gave WLASL100 86.50% vs 84.05% without, one run, input rectification not augmentation ([Siformer][siformer], Table 5). Add a Siformer source line; reconcile with H-01's 0.667.
- Basis: review/H.md 4a

#### H-06: Evidence

- Before: **SPEC**; spread coarticulation in NGT ([de Meijer 2017][demeijer]).
- After: **SPEC**; finger spread predicts thumb position in NGT B handshapes ([Ormel et al. 2017][demeijer]); spread is coded at onset for selected fingers ([Sehyr 2021][sehyr]). Remove "spread coarticulation in NGT".
- Basis: review/H.md 4a

#### H-07: Evidence

- Before: **SPEC**; coarticulation correlations of magnitude 0.48–0.86 ([Jerde 2003][jerde]).
- After: **SPEC**; fluent fingerspelling shows both assimilation (for example little-finger MCP, r = +0.65 to +0.86) and dissimilation (for example index PIP, r = -0.48) in 4 interpreters; significance threshold |r| = 0.39 ([Jerde 2003][jerde]). Do not use "0.48-0.86" or "about 0.5 to 0.9".
- Basis: review/H.md 4a

#### H-08: Evidence

- Before: **ABL** caution: wrist ±7.5° lowered BLEU-1 17.47→16.05 ([Železný 2025][zelezny]); fluent signers flip orientation in only 0.23–1.16% of imitations ([Shield & Meier 2018][shield18]).
- After: **ABL** caution (translation, arm-chain wrist rotation about the wrist keypoint): wrist ±7.5° lowered BLEU-1 17.47 to 16.05 and BLEU-3 3.79 to 3.72, BLEU-4 flat (2.17 to 2.20), one run ([Železný 2025][zelezny], Table 3); fluent signers produced 1.16% (up-down) and 0.23% (in-out) palm-orientation errors on meaningless gestures, errors of any kind, not flips ([Shield & Meier 2018][shield18], Study 1).
- Basis: review/H.md 4a

#### H-08: Pipeline mapping

- Before: SX wrist (inside K-01)
- After: Add: duplicate of the wrist parameter in K-01.
- Basis: review/H.md 4a

#### H-10: Evidence

- Before: **SPEC**; learner handshape errors are documented ([L2 review][l2tax], summary).
- After: **SPEC**; documented handshape production errors in beginning adult L2 learners ([Rosen 2004][l2tax], abstract only; summary). Rename the key text from "L2 review" to "Rosen 2004".
- Basis: review/H.md 4a

#### H-11: Evidence

- Before: **SPEC**; fingertip motion was necessary for identification in point-light studies ([Poizner 1981][poizner]).
- After: **SPEC**; deaf signers needed fingertip movement to identify signs in point-light displays, a human-perception result, not a classifier test ([Poizner 1981][poizner], summary).
- Basis: review/H.md 4a

#### H-12: Evidence

- Before: **SPEC**; Battison's Symmetry Condition ([Napoli & Wu][napoli]).
- After: Add: symmetric signs show four transformations (reflection, rotation, translation, glide reflection), so a mirrored copy fits only reflection ([Napoli & Wu 2003][napoli], abstract). Gate: exclude alternating signs or copy with a phase lag.
- Basis: review/H.md 4a

### (b) New rows (append to the family table)

**H-14** (proposed as H-new-3, `ideas/H.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| H-14 | Same-handshape finger transplant | SLR | Replaces a clip's finger articulation (MANO finger pose, hold phase) with the time-normalised finger articulation from a clip of a *different* gloss with the same ASL-LEX handshape and the same project signature. Wrist and arm stay. | Gives real within-category handshape variation from other signers, instead of designed σ. Answers the "no source gives within-category spreads" gap from data. | **SPEC**. | Only single-handshape signs (no ASL-LEX second handshape). Same ASL-LEX handshape code, same signature, same selected fingers. Re-run the signature check after the transplant. | SX MANO + ASL-LEX join | med |

- Not a duplicate of: M-08 replaces parts with a clip of the *same gloss*. This idea uses a *different* gloss with the same handshape. - M-22 swaps only channels marked irrelevant. This idea swaps a relevant channel, justified by categorical identity. - P-08 blends toward a neighbour sign at the boundaries. This idea replaces the hold handshape
- Reviewer: ACCEPT: depends on an ASL-LEX to gloss join and its coverage.

**H-15** (proposed as H-new-4, `ideas/H.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| H-15 | Handshape-conditioned empirical noise | SLR | Fits a per-handshape covariance (or PCA) of MANO finger angles across signers in the training set, and samples per-clip offsets from it, shrunk toward H-03's σ when a handshape has few clips. | Replaces design-inferred ranges with measured ones. Correlations between joints come for free, and noise is large exactly where signers really differ. | **SPEC**. Measurement agenda item 3 asks for the measurement but no entry samples from it. | The same guard as H-03. Covariance is fitted within the class, so a draw at 1σ stays inside the observed spread. | SX MANO | med |

- Not a duplicate of: H-03 uses designed σ by finger role. This idea uses a covariance fitted per handshape. - H-01 uses one fixed coupling for every handshape. - Z-18 uses a generator for rare handshapes. This idea uses a parametric draw around real clips
- Reviewer: ACCEPT: needs MANO fits across the training set; 30% comparison against H-03's sigma is the stop rule.

**H-16** (proposed as H-new-5, `ideas/H.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| H-16 | Intra-hand contact lock | SLR | Detects thumb-tip-to-fingertip contact in the fit (O, F, 9, flat-O, baby-O) and keeps that distance fixed during any finger edit by re-solving the thumb (CMC/MCP/IP) with IK. | Finger noise that opens a pinch turns O into C. No current guard checks it. This makes H-01 to H-06 safe on contact handshapes. | **SPEC**. Thumb contact is coded in ASL-LEX ([sehyr]). | Gate *is* the lock: contact before means contact after (distance under a fitted threshold). | SX MANO thumb IK | med |

- Not a duplicate of: O-04 locks hand–hand and hand–body contact, not thumb–finger contact within one hand. - P-11 softens contact on purpose. This idea preserves it. - H-04 guards thumb position against the palm, not fingertip contact
- Reviewer: ACCEPT, file as an enabler (a constraint like O-04 and Y-07), not a training augmentation.

## N. Face, head and non-manuals

### (a) Edits to existing entries

#### N-04: What it does

- Before: Lowers and draws the brows together over a sub-span.
- After: Replace "draws the brows together" with "lowers the brows over a sub-span" ([Weast 2008][weast]: up to -30% in neutral wh-questions; the abstract focuses on lowering, not furrowing). Evidence remains SPEC.
- Basis: review/N.md 4a.1

#### N-10: Evidence

- Before: **SPEC** ([Wilbur 1994][wilbur94]); edit eyelid points, since the blink score is entangled with cheek motion ([arXiv 2601.08234][blinkent]).
- After: **SPEC** ([Wilbur 1994][wilbur94]); edit eyelid points. Delete the `[blinkent]` clause (arXiv 2601.08234 is about webcam blendshape regression and does not discuss blink-cheek entanglement); remove its Sources entry if nothing else uses it.
- Basis: review/N.md 4a.2

#### N-13: Evidence

- Before: **PUB**: NOT-YET (with TH) vs LATE ([How2Sign][how2sign]); mouth +7.7 top-1 ([arXiv 2507.20884][dgsmouth]).
- After: Replace "mouth +7.7 top-1" with: adding a mouth ROI raised top-1 from 80.5 to 88.2 for CSN but only 84.0 to 86.4 (not significant) for MViT; RGB, 12 DGS glosses, input ablation, Table 1 ([arXiv 2507.20884][dgsmouth]). Keep "(not re-read in full)" on the How2Sign NOT-YET/LATE clause.
- Basis: review/N.md 4a.3

#### N-14: Evidence

- Before: **SPEC**; signer variation in mouth actions in a BSL corpus ([UCL corpus study][uclmouth]).
- After: **SPEC**; BSL corpus shows between-signer variation in whether verbs are mouthed (region, gender, age), not in mouth amplitude or timing ([Proctor and Cormier 2022][uclmouth]) (abstract-level reading only).
- Basis: review/N.md 4a.4

#### N-15: Why it might help

- Before: Mouthing accompanies 50–80% of manual signs in LSF.
- After: Replace "in LSF" with "in Dutch, British and Swedish sign languages, per Crasborn et al. 2008 as cited in [PMC8185165][lsfmouth]; not an LSF figure". Evidence stays SPEC.
- Basis: review/N.md 4a.5

#### N-17: Evidence

- Before: **SPEC** ([Wilbur 2009][wilbur09]).
- After: **SPEC**; production study: brow raise 1.28 s slow vs 0.82 s fast, blink 0.24 vs 0.20 s (Tables 7 and 12, [Wilbur 2009][wilbur09]); no recognition test.
- Basis: review/N.md 4a.6

#### N-17: Pipeline mapping

- Before: LM + timing
- After: Add: face events are already resampled by T-01 (`resample_clip` interpolates `face_local`).
- Basis: review/N.md 4a.6

#### N-01: Pipeline mapping

- Before: SX/LM: `face.expression_jitter`
- After: Mark "retire or fold into N-18" (measured no-op, 0.27 to 0.40 mm against 1.3 mm).
- Basis: review/N.md 4a.7

#### N-07: Pipeline mapping

- Before: SX
- After: Mark as merged with N-05 ("head oscillation overlay, yaw or pitch").
- Basis: review/N.md 4a.7

#### N-20: Pipeline mapping

- Before: SX head
- After: Mark as the ADL arm of N-08 with attention classes as the restricted set.
- Basis: review/N.md 4a.7

#### N-08: Label risk and gate

- Before: Gate on `report.hand_face_cm_min`; ADL hand-to-mouth contacts.
- After: Add (also to N-05): `hand_face_cm_min` is a 3-D world distance and under-detects head-located contact because of the MediaPipe depth gap; use ASL-LEX Major Location plus the 2-D overlap flag.
- Basis: review/N.md 4a.8

#### N-19: Evidence

- Before: **SPEC**.
- After: Add: ETRI official sample: face detection 0% (mosaic and distance), so this entry has no input channel there.
- Basis: review/N.md 4a.9

### (b) New rows (append to the family table)

**N-21** (proposed as N-new-2, `ideas/N.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| N-21 | Pitch-coupled brow and eye readout bias | SLR | When head pitch changes, from N-08/N-07 or camera pitch G-03, moves the brow and upper-lid points along the head's vertical axis with MediaPipe's documented sign: pitch up lowers brow-to-eye distance, pitch down raises it. Larger for raised brows. Gain fitted on project clips. | The SMPL-X rigid rotation gives geometrically correct brows at every pitch, which real MediaPipe never outputs. This restores the tracker's coupling so head-pose edits stay in MediaPipe's distribution. | **PUB** for the tracker bias (direction and condition dependence, no per-degree figure) ([Kuznetsova & Kimmelman 2024](https://arxiv.org/html/2403.10367v2), §3.2, Tables 1–2). No augmentation use found. | Upper face only, so low risk. Same exclusion list as N-02. Gain capped at the fitted value. | LM face, coupled to SX head / CAM pitch | low |

- Not a duplicate of: N-08 and N-07 rotate the head rigidly and add no tracker bias. E-17 is a general learned noise model. This is one documented coupling that can ship before E-17 exists. N-02 is an independent brow offset
- Reviewer: ACCEPT: add the source's warning that MediaPipe's distortions are less linear than OpenFace's, so a linear gain may fit poorly.

**N-22** (proposed as N-new-4, `ideas/N.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| N-22 | Probe-derived face relevance list | SLR | Runs the test-time face probes (mouth freeze to neutral, mouth ±20% amplitude, upper-face transfer, head ±5°) per class on a trained classifier with held-out signers. Classes whose per-class accuracy drops beyond seed noise go on the face exclusion list used by N-02, N-12, N-14 and N-18. A person checks the list. | ASL-LEX does not code mouthing or lexical facial expressions, so the exclusion lists N-02, N-12 and N-13 depend on do not exist. This builds them from the data, at the classes where it matters for this classifier. | **SPEC.** The same idea as a class relevance spec (R-24), but measured instead of looked up. | Risk: the probe can flag signer-confound shortcuts as "face-relevant". Use held-out signers, and require that the flag survive 3 seeds. | TR (analysis) feeding LM gates | low |

- Not a duplicate of: R-24 writes the relevance spec from ASL-LEX fields, which cannot supply mouth or face relevance; this measures it. R-03 filters by predicted phonology, not by face reliance
- Reviewer: ACCEPT as a test procedure that produces exclusion lists for N-02, N-12, N-13, N-18; needs a trained classifier.

**N-23** (proposed as N-new-6, `ideas/N.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| N-23 | Neutral-face identity swap | SLR | Replaces the clip's neutral face (median face in head frame, scaled to face width) with another signer's neutral face from a bank of real MediaPipe faces, keeping the clip's own expression residuals and head motion. | 478 face points per frame encode signer identity. On datasets with few signers per gloss, identity is a shortcut. This is the landmark analogue of the face swapping the glossary cites for N-18. | **PUB precedent (summary):** face swapping, an identity change, in RGB ISLR ([Perea-Trigo 2024](https://link.springer.com/article/10.1007/s10209-024-01133-y), full text unreachable). No landmark version found. | Identity is not part of any sign, so the risk is low. Keep the source's mouth residuals unchanged, and match face width to the pose's ear distance so the face fits the body. | LM face (head frame) | low |

- Not a duplicate of: B-05 varies face shape through SMPL-X/FLAME parameters; this swaps in real MediaPipe neutral meshes, which carry the tracker's own per-face biases. N-18 changes expression and keeps identity, the opposite
- Reviewer: ACCEPT: label SPEC (the Perea-Trigo precedent is an unopened summary).

## P. Sign phonology and sociolinguistic variation

### (a) Edits to existing entries

#### P-01: Evidence

- Before: **PUB**: ~2,900 tokens, 200+ signers ([Lucas 2002][lucas02]); long downward tails at the forehead only ([Russell 2011][russell11]); 10–40 mm with a low neighbour ([Tyrone & Mauk 2012][tm12]).
- After: Add: Tyrone & Mauk 2012 Table 1: FATHER was higher in two low-environment cells, so one-sided lowering needs the pair gate.
- Basis: review/P.md 4

#### P-02: Evidence

- Before: **PUB** production slopes ([Tyrone & Mauk 2010][tm10]).
- After: Slopes are for the sign WONDER, x = utterance duration, 0.0158-0.2157 mm/ms (Table 1); add that hand height rose with rate in some cells of Tyrone & Mauk 2012.
- Basis: review/P.md 4

#### P-03: What it does

- Before: Shifts the dominant hand toward the body midline by up to 40–50 mm, never outward.
- After: Remove "never outward" and "one-sided".
- Basis: review/P.md 4

#### P-03: Evidence

- Before: **PUB**: lateral rate shifts up to 139.7 mm, with no significant outward shifts ([Tyrone & Mauk 2012][tm12]).
- After: Tyrone & Mauk 2012 Table 1: lateral shifts in the low environment go both ways (for example KNOW 42 mm right, FATHER 53 mm left). The 139.7 mm figure is a single-signer extreme (signer RD).
- Basis: review/P.md 1, 4; CONTRADICTED for "one-sided"

#### P-05: Evidence

- Before: **PUB** ([Mauk & Tyrone 2012][mt12]); perceivers barely notice it ([Grosvald & Corina 2012][grosvald]).
- After: State that r² = 0.78 is signer-pooled data for the sign KNOW against the following sign's height; the 20% window is the project's choice.
- Basis: review/P.md 4

#### P-08: Evidence

- Before: **PUB** ([Bayley 2002][bayley02]).
- After: Bayley 2002 covers the 1 handshape only.
- Basis: review/P.md 4

#### P-09: Evidence

- Before: **PUB** ([Crasborn 2001][crasborn]; Mirus 2001 via [L2 review][l2tax], summary).
- After: Replace the "L2 review" link: DOI 10.1075/sll.7.1.04beg is Rosen 2004, "Beginning L2 production errors in ASL lexical phonology", not a review citing Mirus. Drop "Mirus 2001" or source it directly (Mirus, Rathmann & Meier 2000, as cited by Neidle 2023).
- Basis: WRONG_SOURCE

#### P-12: Evidence

- Before: **PUB** ([Becker 2022][becker22]).
- After: Add: Becker 2022 is an acceptability-rating study.
- Basis: review/P.md 4

#### P-13: Evidence

- Before: **PUB** (summary) ([Becker 2022][becker22]).
- After: **SPEC** (no source found). Becker 2022 studies Weak Hand Drop only; remove it as the citation.
- Basis: label PUB->SPEC; NOT_IN_SOURCE

#### P-14: Evidence

- Before: **PUB** (summary; URL attribution unverified) ([Tamminga et al.][tamminga]).
- After: **PUB** (abstract): Tamminga et al., Penn Working Papers in Linguistics 25(2), art. 15, four Philadelphia ASL signers; weak-hand involvement frequency supported, weak-hand lowering as a path to one-handedness not supported. Link: https://repository.upenn.edu/pwpl/vol25/iss2/15 (replaces par.nsf.gov 10472381, which is Neidle 2023).
- Basis: WRONG_SOURCE

### (b) New rows (append to the family table)

**P-30** (proposed as P-new-1, `ideas/P.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| P-30 | Location-margin capped location noise | SLR | Per-clip 3D offset of the dominant hand's contact/target point whose budget, in each direction, is the distance to the nearest ASL-LEX minor-location boundary that some vocabulary gloss contrasts on (from `face_regions.py` on the head; body regions to be added), minus a margin; re-solves IK. | Replaces fixed isotropic K-04 and the one-off P-01/P-03/P-10 with one principled rule: large freedom where location is not contrastive, none where it is. It is the location analogue of H-03's margin-capped finger noise. | **SPEC**. Location variability is documented ([Lucas 2002][lucas02]; [Tyrone & Mauk 2012][tm12]); no recognition test. | Gate is the budget itself; checker recomputes the contact region per frame and rejects any change of region. | SX + IK + ASL-LEX + `face_regions.py` | med |

- Not a duplicate of: K-04 (fixed isotropic cap, blind to which direction is contrastive); P-01/P-03/P-10 (one region and one direction each, with no general budget rule); H-03 (same margin principle, for fingers)
- Reviewer: ACCEPT with revision: assign the contact region from the SMPL-X mesh (nearest surface point), not the projected fingertip (depth gap); "computable today" holds only for head signs; first test is K-04 vs P-new-1 at matched mean displacement.

**P-31** (proposed as P-new-3, `ideas/P.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| P-31 | Intra-sign articulator timing offset | SLR | Shifts one articulator's timeline against the others within a sign: the handshape-change instant against the wrist path (±10–15% of sign duration), the weak hand against the dominant in symmetric in-phase signs (0–60 ms lag), and the phase of alternating signs (150–210° instead of 180°). | Signers differ in how they align articulators; whole-clip warps (T-01 to T-03) move all articulators together and never desynchronise them. | **SPEC**. N-14 does the same for mouth against hands. | Start and end handshapes kept, so the handshape-signature guard must pass at both ends. Alternating vs in-phase class (ASL-LEX) must not flip: cap the phase change below 90°. | SX + timing (per-articulator warp) | med |

- Not a duplicate of: N-14 (mouth vs hands only); T-01 to T-03 (warp every articulator together); P-08 (changes handshape, not timing)
- Reviewer: ACCEPT.

**P-32** (proposed as P-new-6, `ideas/P.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| P-32 | Variant-aware sampling and auditing | SLR | Uses WLASL `variation_id` (150 multi-variant glosses; 39 in the WLASL100 subset if standard ordering) to balance variants within a gloss and to report per-variant accuracy; applies strong edits only to the majority variant. | Minority variants of a gloss are under-represented; held-out signers who use them are likely misrecognised. R-18 balances classes, not forms within a class. | **SPEC**; data field confirmed in `data/wlasl/WLASL_v0.3.json` this pass. | Labels unchanged. Risk: what `variation_id` marks has not been checked; verify on a sample of clips. | TR sampler | low |

- Not a duplicate of: R-18 (oversamples classes, not variants within a class); P-27 (collects new variants rather than using the labelled ones); L-13 (learns per-class strength without knowing about variants)
- Reviewer: ACCEPT as an audit only (sampler and metric, not an augmentation); first check what `variation_id` marks.

**P-33** (proposed as P-new-9, `ideas/P.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| P-33 | Repetition amplitude and period drift | SLR | For signs coded Repeated Movement, lets later cycles shrink in amplitude (to 0.7×) and change period (±15%) instead of copying cycle 1. | Cycles in real signing are not identical. T-16 changes the count, and whole-clip warps keep cycles identical in shape. | **SPEC**. A-01 models amplitude decrement for ADL clinical motion; this is the sign counterpart. | Cycle count unchanged (count peaks before and after). Do not apply to aspect-marked forms where cycle shape carries meaning. | SX + timing | low |

- Not a duplicate of: T-16 (changes the cycle count); T-17 (ADL loop or trim, cycles identical); A-01 (ADL clinical decrement, not gated for signs)
- Reviewer: ACCEPT: low expected value, cheap.

## T. Temporal and rhythm

### (a) Edits to existing entries

#### T-01: Evidence

- Before: **ABL**: removing speed resampling cost 15.65 points on WLASL100 ([Laines 2023][laines]); the winner used 0.3–2.0 ([Henkel][henkel]); 0.5× hurt and 1.5× helped pretraining ([Walsh PDF][walshpdf]); speed scaling helped NTU-60 ([Xin 2024][xin24]).
- After: Back "human identification breaks at 2.5-3×" with: human identification of isolated signs fell from 95% to 46% across 1-6× playback and broke down near 2.5-3× ([Fischer 1999][fischer99], abstract via Europe PMC; speed-up only). Keep the Laines caveat: the op is a resize to 48-74 frames.
- Basis: review/T.md 4

#### T-02: Evidence

- Before: **PRAC**: ±10% per chunk ([Henkel][henkel]); **ABL**: time warping hurt NTU-60 ([Xin 2024][xin24]).
- After: Verifier text: **PRAC**: +-10% per 20-30-frame chunk, p 0.25 ([Henkel][henkel], cfg_2); **ABL** (mixed): time warping hurt NTU-60 by 0.7-3.3 points but helped MSR Action3D and Exergame ([Xin 2024][xin24], Table 3).
- Basis: review/T.md 4

#### T-02: Label risk and gate

- Before: Breaks hold and transition structure; keep mild.
- After: Add: excluded for SLR by Grounding §5.
- Basis: review/T.md 4

#### T-04: Evidence

- Before: **ABL** (RGB): removing slow-down cost 0.66, speed-up 0.32 on SlovoExt ([Kvanchiani][kvanchiani]).
- After: Verifier text: **ABL** (RGB, within noise): removing 2x frame-duplication slow-down cost 0.66, 2x frame-skip speed-up 0.32 on SlovoExt, single run ([Kvanchiani][kvanchiani], Table 3).
- Basis: review/T.md 4

#### T-05: Evidence

- Before: **ABL** (RGB): −0.30 and −0.35 when removed ([Kvanchiani][kvanchiani]).
- After: Verifier text: **ABL** (RGB, within noise): -0.30 (drop 10%) and -0.35 (add 30%) when removed, single run ([Kvanchiani][kvanchiani], Table 3).
- Basis: review/T.md 4

#### T-06: What it does

- Before: Extends start and end by 0–5 frames of real context or held pose.
- After: Describe as the project's own expand-only variant, not Kvanchiani's setting.
- Basis: review/T.md 4

#### T-06: Evidence

- Before: **ABL** (RGB): −0.31 when removed, restricted to [−5, 0] so signs are never truncated ([Kvanchiani][kvanchiani]).
- After: **ABL** (RGB, within noise): removing the ±5-frame boundary shift cost 0.31 on SlovoExt, single run ([Kvanchiani][kvanchiani], Table 3). The authors restrict it to [-5, 0] on the pre-trimmed WLASL and AUTSL, where it can only move boundaries inward (Sec 5.2, Limitations); no source here tests extending past the sign. Pose, WLASL-alt: copying the first frame up to 32 frames gave test 0.7954 vs 0.7926, within noise; blank-frame offset up to 32 gave 0.7720 ([Woods & Rana][woods], Tables 15-16; both also drop end frames).
- Basis: CONTRADICTED for the glossary's reading

#### T-06: Label risk and gate

- Before: Never shrink.
- After: Never shrink (our rule). Kvanchiani's [-5, 0] on trimmed data shrinks the clip.
- Basis: review/T.md 4

#### T-07: Evidence

- Before: **ABL**: cross-dataset 56.0 vs ERM 54.4; crop ratio [0.7, 1.0] best (60.1 vs 58.2 at [0.3, 1.0]) ([Recover-and-resample][rnr]).
- After: **ABL**: crop-resize averaged 56.0 vs ERM 54.4 across cross-dataset settings, NTU→ETRI 57.5 vs 54.9, using a segment ratio of 0.7-1.0 that the authors found best ([Recover-and-resample][rnr], Table 1, Appendix baselines). In the full method, range [0.7, 1.0] beat [0.3, 1.0] (60.1 vs 58.2, Table 16). Keep the Woods and ASL Citizen warnings; write "start trims of up to 32 frames".
- Basis: review/T.md 4

#### T-08: Evidence

- Before: **ABL**: 55.4 vs 54.4 ([Recover-and-resample][rnr]); SSL default ([AimCLR][aimclr]).
- After: **ABL**: 55.4 vs ERM 54.4 (Table 1; ERM standard deviation 0.8, Table 19). Table 4 shows 55.7 for CropPad used as the recovery step plus resampling, a different condition.
- Basis: review/T.md 4

#### T-10: Evidence

- Before: **PRAC**: TimeShift p 0.5 ([Henkel][henkel]); **ABL** time shifting helped NTU-60 ([Xin 2024][xin24]).
- After: Verifier text: **PRAC**: TimeShift p 0.5, integer shift -10 to 9 frames (zero-padded start; negative shifts drop the start) ([Henkel][henkel], cfg_2). The 'time shifting' helping NTU-60 in [Xin 2024][xin24] is frame-spacing speed sampling, see T-01. **Reviewer addition:** Pose, WLASL-alt: copying the first frame up to 32 frames gave test 0.7954 vs 0.7926, within noise; blank-frame offset up to 32 gave 0.7720 ([Woods & Rana][woods], Tables 15-16).
- Basis: review/T.md 4

#### T-12: Label risk and gate

- Before: High: sit down/stand up and put on/take off are reverse pairs ([NTU RGB+D][ntu], class list not re-verified); movement direction is lexical in signs. Cyclic-class allow-list only.
- After: Replace "(class list not re-verified)" with the NTU-60 reverse-pair classes listed in [Xin 2024][xin24] Sec 4.3 (A8/A9, A14-A21).
- Basis: review/T.md 4

#### T-13: Evidence

- Before: **SPEC**.
- After: **ABL** (RGB): time reversal plus label transform changed Jester 94.89 to 94.95 and Something-Something 49.45 to 49.00 (equivariant classes 62.23 to 60.52); adding horizontal flip gave 50.27 on Something-Something ([Retro-Actions][retro], Table 6).
- Basis: review/T.md 4

#### T-14: Evidence

- Before: **ABL**: σ 1 helped NTU-60 ([Xin 2024][xin24]); SSL extreme set ([AimCLR][aimclr]).
- After: Verifier text: **ABL**: sigma 1.0 raised NTU-60 accuracy for CNN 46.5->48.8, CNNLSTM 54.6->61.4, LSTM 44.3->46.1, but not for fine-detail actions ([Xin 2024][xin24], Table 3); in the AimCLR extreme set (sigma 0.1-2, window 15), not isolated ([AimCLR][aimclr]).
- Basis: review/T.md 4

#### T-15: Evidence

- Before: **PUB** ([Wilbur 2009][wilbur09]).
- After: Verifier text: **PUB** (abstract): faster signing shortens sign durations and pauses ([Wilbur 2009][wilbur09]); hold-specific changes not shown.
- Basis: review/T.md 4

#### T-16: Evidence

- Before: **SPEC**.
- After: Verifier text: Off by default: reduplication can mark aspect and noun/verb pairs (classic ASL literature; the linked [van Boven 2018][rathmann] is an NGT aspect study, not a Rathmann summary; replace with Klima & Bellugi 1979 or Rathmann 2005 directly). **Reviewer addition:** The linked source is van Boven 2018 (NGT, THROUGH as aspect marker), not Rathmann; name a replacement before relinking (human decision).
- Basis: review/T.md 4

#### T-18: Evidence

- Before: **PUB** ([Malaia & Wilbur][malaia]).
- After: Verifier text: **PUB** (abstract): telic verbs show greater end-point deceleration than atelic ones in ASL motion capture ([Malaia & Wilbur][malaia]); the 15-20% window is our own setting.
- Basis: review/T.md 4

#### T-18: Name (status tag)

- Before: Telic-ending-preserving warp
- After: Mark **PART**: varied mode has `protect_end` 0.2; segment mode has none.
- Basis: review/T.md 4

#### T-19: Evidence

- Before: **PUB**: slower elderly motion in ETRI ([ETRI-Activity3D][etri]); ElderSim exposes three duration types ([ElderSim][eldersim]).
- After: Verifier text: **PUB** (premise only): elderly subjects act with longer durations and smaller motion differentials than young ones ([ETRI-Activity3D][etri]; restated in [ElderSim][eldersim] Sec 4.4.3); ElderSim's 'three duration types' are repetition counts, not speeds. The 0.7-1.0 range is our own (a secondary summary quotes 267 vs 189 frames, ratio about 0.71).
- Basis: review/T.md 4

#### T-21: Evidence

- Before: **SPEC**; pause placement drives avatar comprehension ([Huenerfauth 2009][huenerfauth]).
- After: Verifier text: **SPEC**; linguistically placed pauses plus varied durations improved signer comprehension of avatars ([Huenerfauth 2009][huenerfauth], abstract).
- Basis: review/T.md 4

### (b) New rows (append to the family table)

**T-24** (proposed as T-new-4, `ideas/T.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| T-24 | Inter-articulator phase lag | both | Delays or advances one articulator stream against the dominant hand by 1–3 frames (≤ 100 ms): the weak hand in two-handed signs, the head and torso against the hands, and, in ADL, the support hand in bimanual tasks. | Real signers and elderly people do not move both hands or hand and head in perfect sync. Clean SMPL-X edits keep their exact source timing, so the model never sees natural asynchrony. | **SPEC**. | SLR: alternating vs simultaneous movement is contrastive (a phase of half a cycle). Gate: lag less than 10% of the dominant hand's cycle period (from autocorrelation), and ASL-LEX sign type used to forbid it where hand contact timing defines the sign (O-04 contact frames must stay in contact). ADL: contact-window lock (O-01) overrides it. | SX timing per body part | low |

- Not a duplicate of: N-14 (mouth timing ±2 frames against the hands), which covers the mouth only; - E-13 (face-mesh lag), which is estimator lag, not body asynchrony; - E-16 (within-clip estimator switch), which changes the source, not timing. - *
- Reviewer: ACCEPT.

**T-25** (proposed as T-new-5, `ideas/T.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| T-25 | Stroke velocity-profile reshaping | both | Within each movement stroke (velocity minimum to minimum), changes the skew of the bell-shaped speed profile (peak earlier or later, about 0.4–0.6 of the stroke) while keeping the stroke's duration, path and endpoints. | Individuals differ in acceleration style: some accelerate sharply and coast, others the reverse. Uniform and knot warps move the whole curve, whereas this varies the within-stroke shape that a frame-level classifier sees as per-frame displacement. | **SPEC**. | SLR: the final stroke's deceleration is the telic cue (T-18). Gate: leave the last stroke unchanged, and keep the peak-velocity position of the other strokes within the range measured across signers of the same gloss. ADL: low. | SX timing + stroke segmenter | med |

- Not a duplicate of: T-18, which protects the last stroke, whereas this varies the others; - T-02, which uses knot rates across the clip, not per-stroke shape with fixed stroke duration; - P-10 (stress emphasis), which sharpens onset and offset as a linguistic marker. - *
- Reviewer: ACCEPT, low priority: the reshape must exceed MediaPipe's per-frame jitter in the output.

## Q. Sequence composition and splicing

### (a) Edits to existing entries

#### Q-01: Evidence

- Before: **PRAC**: named the most important augmentation by the fingerspelling winner ([Henkel][henkel]).
- After: Keep **PRAC**; add: the repository's `data/ds_1.py` implements `outer_cutmix` (same participant, one relative cut point for frames and phrase, probability 0.5 in `cfg_2.py`); no ablation reported.
- Basis: review/Q.md 4.6

#### Q-02: Evidence

- Before: **ABL**: BLEU-4 21.38→24.30; reusing original sentences 20.04; smoothed clip selection hurt ([Robotka 2026][robotka]).
- After: **ABL** (RGB translation, Phoenix-2014T, GFSLT-VLP, 3 seeds): BLEU-4 21.38 to 24.30; reusing original sentences 20.04; L2-smoothed clip selection 22.5-22.6 vs 23.56 for random (75 epochs, single seed) ([Robotka 2026][robotka]).
- Basis: review/Q.md 4.4

#### Q-03: Evidence

- Before: **ABL**: BLEU-4 11.32→13.68, 14.71 with 1.5× speed ([Walsh 2025][walsh]); mixed with real it hurt (10.73) ([Walsh PDF][walshpdf]).
- After: Change "mixed with real it hurt (10.73)" to "mixing with real data did not help (test 10.73 vs 11.32; dev 11.37 vs 11.13)"; add that 3-gloss permutation (13.89 vs 13.68) is marginal. Keep both keys; the arXiv HTML carries the same tables.
- Basis: review/Q.md 4.5

#### Q-04: Evidence

- Before: **PUB** (summary) ([BRAID][braid]).
- After: **PUB** (motion-fidelity metrics only: DTW-MPJPE 0.0653 gloss level vs 0.0670 without inpainting (Table 5); no recognition test) ([BRAID][braid]). Drop "(summary)".
- Basis: review/Q.md 4.2

#### Q-05: Evidence

- Before: **SPEC**.
- After: Add nearest evidence: Zuo 2024, continuous recognition with neighbouring context windows and a background class. No label change.
- Basis: review/Q.md 4.8

#### Q-06: Evidence

- Before: **SPEC**.
- After: Add nearest evidence: Woods & Rana offset tests (WLASL100, pose): first-frame copies neutral (79.54 vs 79.26, Table 15), blank-frame padding -2.06 at 32 frames (Table 16); both cut the tail, so not a clean lead-in test. No label change.
- Basis: review/Q.md 3a, 4.8

#### Q-07: Evidence

- Before: **ABL** (summary): WER reduced 24.7% against training on pseudo ground truth alone ([Zuo 2024][zuo24]).
- After: **ABL** (two-stream RGB + keypoint S3D, P-2014T online CSLR): sign augmentation lowered dev WER 49.1 to 24.4 points (48.4 to 24.4 test) against the pseudo-GT-plus-background model (Table 5) ([Zuo 2024][zuo24]). Drop "(summary)" and the "24.7%" wording.
- Basis: review/Q.md 4.1

#### Q-08: Evidence

- Before: **SPEC**.
- After: **PUB** for segmentation pretraining: DuoCLR Shuffle+Warp 85.2 vs Shuffle only 73.8 (Table 7, NTU→PKU-MMD, linear evaluation, action segmentation); not recognition.
- Basis: label SPEC->PUB

#### Q-10: Evidence

- Before: **PRAC**-adjacent: same-class "replace" ([GISLR 2nd][gislr2]).
- After: Keep PRAC-adjacent; state that the cited "replace" is a random same-class part swap with no ablation, and that DTW-aligned splicing is the project's adaptation.
- Basis: review/Q.md 4.7

#### Q-11: Evidence

- Before: **PUB** generator (not re-verified) ([SINC][sinc]).
- After: **PUB** generator (abstract: synthetic composed motions train a text-to-motion model; no recognition test) ([SINC][sinc]). Drop "(not re-verified)".
- Basis: review/Q.md 4.3

#### Q-12: Evidence

- Before: **SPEC**.
- After: Add OpenFS as the published generative form: CFSW 75.4 to 77.7, CFSWP 70.5 to 74.6, FSNeo 80.5 to 97.6 (Table 1); OOV 71.8 to 72.5, in-vocabulary 80.1 to 84.5 (Table 2). The concatenative version stays SPEC.
- Basis: review/Q.md 3a, 4.9

### (b) New rows (append to the family table)

**Q-14** (proposed as Q-new-4, `ideas/Q.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| Q-14 | Whole-token repetition with rest gap | SLR | Concatenates a clip with itself (or a same-signer second rendition) with a return to rest and ≥ 0.4 s gap between tokens; label unchanged. | Some recordings show a sign twice (demonstration practice); if test clips do, a model trained on single tokens sees an unfamiliar length and a second onset. Prevalence must be measured first. | **SPEC**. | Repetition is phonologically contrastive (noun-verb pairs, T-16). Gate: rest gap ≥ 0.4 s with wrists below the chest line, exclude Repeated-Movement-coded classes and noun-verb pairs; only if a count on 200 test clips finds repeated tokens. | SX | low |

- Not a duplicate of: T-16 (within-sign cycle count, phonological); T-17 (periodic ADL cycles); Q-10 (splices within one token)
- Reviewer: ACCEPT, conditional: count repeated tokens in 200 test clips; drop if under 2%.

**Q-15** (proposed as Q-new-7, `ideas/Q.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| Q-15 | Identity-harmonised cross-signer splice | both | Before splicing clip B onto clip A (Q-05, Q-10, Q-08), retargets B to A's SMPL-X betas, root placement, camera and framing (B-02 plus the CAM parameters fitted for A), so the seam carries no jump in proportions, position or scale. | Makes cross-signer splices possible without a seam shortcut, which is what signer-independent generalisation needs (WLASL rarely has two renditions of a gloss by one signer). DuoCLR found the rigid frame/scale alignment ("Warp") carried most of its gain (73.8 → 85.2, segmentation). | **SPEC** for recognition; alignment component **PUB** for segmentation pretraining ([DuoCLR](https://arxiv.org/html/2509.05543v1), Table 7). | Inherits the splice's gate; harmonisation itself is label-safe except for signs whose location is body-relative (retargeting must keep hand-to-body distances: O-04 lock). | SX + CAM | med |

- Not a duplicate of: B-02 (retargets a whole clip to new betas; no splicing); Q-10 (same-class splice with no identity handling); M-08 (same-class *spatial* part replacement, time-aligned, not a temporal splice)
- Reviewer: ACCEPT: SPEC for recognition (DuoCLR support is segmentation pretraining). Count same-signer renditions per gloss from `signer_id`/`variation_id` first.

## M. Mixing and regularisation

### (a) Edits to existing entries

#### M-01: Evidence

- Before: **ABL**: 55.4 vs 54.4 cross-dataset, about zero on NTU→ETRI ([Recover-and-resample][rnr]); +1.15 WLASL ([NLA-SLR][nlaslr]); **PRAC**: worked for CNNs, not transformers ([GISLR 2nd][gislr2]).
- After: Add: cross-dataset mixup gave 55.0 vs 54.9 for NTU→ETRI and 69.9 vs 70.5 for NTU→PKU (average 55.4 vs 54.4 driven by ETRI_A→NTU/PKU).
- Basis: review/M.md 4

#### M-02: Evidence

- Before: **ABL** (RGB): removing CutMix and MixUp cost 1.23 ([Kvanchiani][kvanchiani]).
- After: Replace "removing CutMix and MixUp cost 1.23" with "removing CutMix and MixUp cost 1.89 (85.42 vs 87.31; removing the basic image augmentation cost 1.23), image-level, not temporal ([Kvanchiani][kvanchiani] Table 3)". Keep "(RGB)"; the name should not imply the source uses temporal CutMix.
- Basis: review/M.md 4

#### M-03: Evidence

- Before: **ABL** in the papers, numbers not fetched ([SkeleMix][skelemix]; [Shap-Mix][shapmix]).
- After: Drop "numbers not fetched"; add: Shap-Mix ST-Mix 91.6 vs 89.9 baseline, NTU-60 xsub, supervised ([Shap-Mix][shapmix] Table 6); SkeleMix is self-supervised contrastive pretraining with linear evaluation.
- Basis: review/M.md 4

#### M-06: Evidence

- Before: **PUB** ([Ta-CNN][tacnn]).
- After: **ABL**: NTU-120 SkeletonMix (α = 1/16, λ 0.6) Ta-CNN joint 82.1 to 82.4 X-sub, HCN X-setup 75.1 to 78.2; at α = 1 it drops to 75.7; vanilla mixup 79.8 ([Ta-CNN][tacnn] Tables 3 to 5).
- Basis: label PUB->ABL

#### M-17: Evidence

- Before: **SPEC**.
- After: **PUB** (feature space, mixed): DeVries & Taylor noise arm hurt on AUSLAN (1.67 vs 1.53) and helped on Arabic Digits (1.10 vs 1.36). Do not cite 2202.11423.
- Basis: label SPEC->PUB

#### M-18: Evidence

- Before: **SPEC**.
- After: Add: Soft Augmentation (vision): ImageNet ResNet-50 top-1 error 22.62 to 21.66 (Table 2); ECE 3.17 for SA alone (2.78 is with RandAugment).
- Basis: review/M.md 4

#### M-21: Evidence

- Before: **SPEC**, proposed by the project. Closest evidence: randomising a misleading object channel took accuracy under fake nodes from 58.7% to 95.8% ([ST-VGCN][stvgcn]); face transfer helped Spanish ISLR ([Perea-Trigo][perea]); domain randomisation ([Tobin et al.][domrand]).
- After: Note: the 58.7 to 95.8 result is a fake-node attack on an object-node model without and with random-node training, clean accuracy 96.1 to 95.8; dataset inferred NTU-60 X-Sub. Add a cross-reference to L-11.
- Basis: review/M.md 4

### (b) New rows (append to the family table)

**M-23** (proposed as M-new-2, `ideas/M.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| M-23 | Relevance-weighted CutMix labels | both | Body-part CutMix between different classes, but the mixed target weights each source by the R-24 relevance of the channels it contributed, not by area or joint count. Pasting B's legs into an SLR clip keeps A's label at 1.0; pasting B's dominant hand gives mostly B. | Area-ratio labels (used by Shap-Mix and ST-Mix, Shap-Mix Sec. 3.1 and Algorithm 1) are wrong for signs: 5 leg joints from B can carry zero of B's class, and 21 hand joints carry nearly all of it. Correct labels make cross-class part mixing usable for SLR. | **SPEC**. | The label is only as good as R-24. Gate: use only classes whose spec passed R-24's channel-ablation check; when the relevance of the swapped channel is uncertain, fall back to the area ratio. | LM / SX parts + TR + R-24 | med |

- Not a duplicate of: M-03 and M-04 use area-ratio labels (Shap-Mix uses saliency only to choose parts). M-22 only ever swaps irrelevant channels and keeps the label hard. M-18 softens by augmentation magnitude, not by which channels were swapped
- Reviewer: ACCEPT: gate depends on R-24 (SPEC); falls back to the area ratio.

**M-24** (proposed as M-new-3, `ideas/M.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| M-24 | Single-parameter minimal-pair mixup | SLR | For an ASL-LEX minimal pair that differs in one parameter (location, for example), interpolates *only that parameter* in SMPL-X from A's value toward B's (hand target moved t of the way, IK re-solved), and gives the soft target (1−t)A + tB, or the hard label of the nearer side for t outside 0.4–0.6. | Real signers undershoot and drift in location (P-01, P-06), so test clips sit between minimal-pair prototypes. Training on a realistic continuum along the *contrastive* dimension sharpens the boundary where it matters. M-01's raw-landmark mixes change every parameter at once and produce non-signs. | **SPEC**. | The intermediate is genuinely ambiguous, so a soft label is honest. Gate: only pairs that ASL-LEX codes as differing in exactly one parameter; the other parameters are frozen and checked (handshape signature unchanged, movement path correlation > 0.9). | SX + IK + TR | med |

- Not a duplicate of: P-28 pushes a parameter fully across the category and uses the result as a hard negative. P-29 relabels the endpoint. M-01 and M-09 mix whole clips, not one parameter
- Reviewer: ACCEPT: depends on SMPL-X IK for hand targets; the 0.4-0.6 hard-label threshold is a tuning choice.

**M-25** (proposed as M-new-4, `ideas/M.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| M-25 | Real idle-motion overlay | both | Builds a bank of high-pass residual motion (joint-rotation deviations from the segment mean) from the *rest* segments of real clips (before and after signing, or ADL standing and sitting idles), and adds a random bank residual to the whole clip at gain 0.3–1.0, on all joints except the class-relevant ones. | The speech analogue is mixing real background noise at random SNR, which beats synthetic white noise. Real idle motion (sway, breathing, small fidgets, MediaPipe's rest jitter) has a spectrum and joint coupling that E-01 Gaussian noise and A-14 synthetic sway do not have. | **SPEC**; analogy to additive noise mixing in speech augmentation, not checked in this pass. | Low at these gains. Gate: R-24-relevant channels excluded; for SLR, hand residuals capped below the H-03 finger caps; the checker rejects joint-limit violations. | SX (rotation residuals) + motion bank | low |

- Not a duplicate of: Q-09 inserts idle actions in time (before and after), not as a superposed residual. E-04 adds synthetic correlated noise. A-14 adds synthetic sway. M-21 randomises whole channels strongly
- Reviewer: ACCEPT: speech-noise analogy unchecked and labelled so.

**M-26** (proposed as M-new-5, `ideas/M.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| M-26 | Round-trip identity mixing | both | Adds the *unedited* SMPL-X round-trip readback of each training clip as a same-label sample, and convex-mixes raw MediaPipe with its readback, λ ~ U(0,1), label unchanged. | Every SMPL-X augmentation passes through the round trip, which has systematic artefacts (depth gap, torso pitch from the nose-set root, finger smoothing). Without this, "has the round-trip signature" correlates perfectly with "is augmented", and the classifier can treat augmented clips as a separate domain, which dilutes the augmentation's effect on real test clips. Identity readbacks and mixes break that correlation at zero label risk. | **SPEC**. | None for the label (no edit). Gate: none beyond the round trip's own failure check. Frames where the fit failed fall back to raw. | SX round trip + LM mix | low |

- Not a duplicate of: R-07 and R-20 deal with the synthetic/real gap through normalisation or an adversary, not data. R-08 penalises prediction differences between a clip and its *edited* twin. M-01 mixes different clips
- Reviewer: ACCEPT: also the control arm for every SX ablation (see R-25).

**M-27** (proposed as M-new-6, `ideas/M.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| M-27 | Same-class ADL part replacement | ADL | Replaces the idle arm, head or legs of an ETRI clip with the DTW-aligned part from another clip of the *same* class by a different subject, age group or camera view (rotated into this clip's view in SMPL-X). | M-08 exists only for SLR. ETRI has 100 subjects (50 elderly) and many views per class, so same-class part donors are plentiful. This mixes real within-class style without any label risk, including the cross-age style that M-07 and M-20 exploit. | **PRAC** for signs ([GISLR 2nd][gislr2] same-class replace); **SPEC** for ADL. | Low: same class. Gate: never replace the active hand or arm in contact windows (O-03); legs only between same-posture clips. | SX parts + DTW | low |

- Not a duplicate of: M-08 is SLR and swaps face and weak hand. M-22 is cross-class. M-20 exchanges only selected joint rotations across age, and M-07 exchanges bones across domains
- Reviewer: ACCEPT.

**M-28** (proposed as CROSS-new-14, `ideas/CROSS.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| M-28 | Object-node-consistent part mixing | ADL | When a part-mixing operation transplants an arm or hand between clips (M-03, M-06, M-07, M-22, M-new-6, or O-new-9's splice), the O-17 object nodes attached to that hand in its contact windows, and its contact flags, move with it. The receiving clip's object node attached to the replaced hand is removed. Label weights follow M-new-2's relevance weighting. A transplanted hand whose source had an object in contact, but which arrives without one, is rejected. | O-17's own anti-pattern shows how heavily a skeleton-plus-object classifier leans on object nodes: one fake "book" node dropped accuracy to 58.7% ([ST-VGCN], `stvgcn`). Mixing operations that move hands but leave objects behind create hand-object pairings real data never has. They either train a shortcut or inject label noise into exactly the object-defined ETRI classes. | **SPEC**; the risk is evidenced by the ST-VGCN anti-pattern. | Gate: in contact windows, the object node lies within the hand-contact radius of the new wrist after transplant; object class and label weights are consistent with M-new-2. | LM/SX parts + O-17 object rows | low (once O-17 exists) |

- Not a duplicate of: O-18 (random fake nodes as a robustness augmentation); O-17 (object nodes themselves); M-new-2 (label weights, not object state)
- Reviewer: ACCEPT (low priority): conditional on O-17 existing; supported by the ST-VGCN failure mode (Table 7).

## D. Masking, dropout and occlusion

### (a) Edits to existing entries

#### D-01: Evidence

- Before: **PUB**: hands missing in 8–11% of frames vs 0.005% for the body ([De Coster 2023][decoster]); project rate 0.039 run starts per hand-frame ([Ranges](../../Augmentation_Ranges.md)).
- After: Wording: "per detected interior hand-frame".
- Basis: review/D.md 4

#### D-02: Evidence

- Before: **ABL** (frames): at 90% dropout, uniform 55.3% vs single block 16.3% ([SHARDeg][shardeg]).
- After: **PUB** (HAR, test time): at 90% frame dropout, DeGCN on NTU-120 X-Sub keeps 55.3% with uniform loss vs 16.3% with one contiguous block; trained on clean data, no training-side ablation ([SHARDeg][shardeg], Tables 3 and 7).
- Basis: label ABL->PUB

#### D-03: Evidence

- Before: **PUB** ([Pu 2023][pu23]).
- After: **SPEC**; mechanism: diagonal synthetic blur leaves MediaPipe Hands under 50% recall ([Pu 2023][pu23], abstract), no speed link tested.
- Basis: label PUB->SPEC

#### D-04: Evidence

- Before: **PUB**, qualitative ([MediaPipe Hands][mphands]).
- After: **SPEC**; the MediaPipe Hands paper describes occlusion as handled ([MediaPipe Hands][mphands], Sec 2.1 and 2.2); no hand-face failure rate.
- Basis: label PUB->SPEC

#### D-05: Evidence

- Before: **PRAC**: named among the most important augmentations ([Henkel][henkel]).
- After: Add: the config drops about 7 distinct fingers per draw in 2 windows of 25-50% each.
- Basis: review/D.md 4

#### D-06: Evidence

- Before: **PRAC** ([Henkel][henkel]); 5 of 19 project clips have under 30 face frames ([Week 5](../../Week5_Face_Finger_Augmentations.md)).
- After: Add: weights, not probabilities: about 26% pose, 19% face, 9% both hands, 45% none per sample.
- Basis: review/D.md 4

#### D-06: What it does

- Before: OneOf: drop pose (p 0.7) or face (p 0.5), or rarely a whole hand (p 0.05); also NaN face runs.
- After: The hand drop blanks both hands.
- Basis: review/D.md 4

#### D-07: Evidence

- Before: **PRAC** ([Henkel][henkel]).
- After: **PRAC**: listed in the winner's config; the released `SpatialMask.apply` returns its input unmasked.
- Basis: reviewer keeps PRAC (verifier proposed SPEC)

#### D-09: What it does

- Before: OneOf: one mask of 20–40%, 2–3 of 10–20%, or 4–5 of 5–10% of frames.
- After: One mask of 20-40%, two of 10-20% or four of 5-10% (not 2-3 / 4-5).
- Basis: review/D.md 4

#### D-10: Evidence

- Before: **ABL** in papers, numbers not verified ([Mathe 2025][mathe25]; [Sensors 2025][sensors25occ]).
- After: **PUB** for persistent arm drop on Kinect HAR (Mathe 2025: PKU-MMD cross-subject 0.81 to 0.88; leg drop hurt PKU single-view M 0.95 to 0.85 and cross-subject 0.88 to 0.75); short-term spans not tested there. Remove `[sensors25occ]` (same paper as `[mathe25]`).
- Basis: label ABL->PUB; WRONG_SOURCE

#### D-11: Evidence

- Before: **ABL** (SSL): +3.6 over random masking ([Skeleton2vec][skeleton2vec]).
- After: Add: "XSub; XView +2.1" and "linear eval, NTU-60".
- Basis: review/D.md 4

#### D-15: Evidence

- Before: **ABL** claimed (SSL) ([arXiv 2603.10648][contigmask]).
- After: **PUB**: anatomical-group tube masking on both views beats conventional masking by +3.5 X-Sub on NTU-60 SSL ([2603.10648], Table 6); spatial contiguity not isolated; the interpolation rationale is the authors' motivation, not measured.
- Basis: label ABL->PUB

#### D-16: Evidence

- Before: **ABL** in the original paper (not re-verified) ([MAMP][mamp]).
- After: Drop "(not re-verified)"; add "+1.2 NTU-60 and +1.3 NTU-120 X-Sub, linear eval (Table 8); +0.5 in Skeleton2vec Table 5; near noise".
- Basis: review/D.md 4

#### D-17: Evidence

- Before: **ABL**: +0.8 ([AimCLR][aimclr]).
- After: Add: "+0.8 xsub / +0.3 xview, within noise". Label ABL→PUB (verifier; not contested).
- Basis: label ABL->PUB

### (b) New rows (append to the family table)

**D-18** (proposed as D-new-2, `ideas/D.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| D-18 | Plausible-guess fill for masked pose joints | both | Whenever a D-family operator hides a pose joint, it replaces the coordinates with what MediaPipe emits for an unseen joint instead of NaN or zero: the last visible position drifting toward a prior pose (the SMPL-X fit's default leg pose, or a sampled seated or standing pose), with visibility drawn from the measured low-visibility distribution. | MediaPipe Pose almost never outputs NaN (0.16% of values here); occluded or off-screen joints keep guessed coordinates with visibility near 0 (median 0.00–0.02 for knees and ankles in project clips). Training on NaN pose prepares the model for an input it never sees. | **SPEC**; the output behaviour is project-measured (this file). | The guessed legs must not imply a different posture class (standing legs on a seated subject). Gate: the prior pose is chosen consistent with the hip height of the visible frames; reject if the filled hip-knee angle disagrees with the class's posture flag in R-24. | LM + SX prior | low |

- Not a duplicate of: F-04 does this for off-screen joints only, and at the frame edge, not for in-frame occlusion. E-14 perturbs visibility scores but never changes coordinates. E-12 covers hands, not pose
- Reviewer: ACCEPT (best D idea): also fixes the NaN problem for D-07, D-08, D-10 to D-13 on pose joints. Whether the classifier reads the visibility channel is a human decision.

**D-19** (proposed as D-new-4, `ideas/D.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| D-19 | Far-side occlusion for view augmentations | both | After a G-01, G-02 or G-04 view change, builds the torso's projected quadrilateral (shoulders and hips, inflated by arm width) and depth plane. A hand behind the torso plane and inside the quad is dropped whole; a pose joint there gets D-new-2 fill. | Wide-view augmentation currently produces perfect landmarks for hands a real camera at that angle could not see, so the model learns to rely on cues absent from real off-axis data. This is a cheap analytic proxy for D-14. | **SPEC**. | At wide yaw the dominant hand can vanish. Gate: reject draws hiding the dominant hand for more than 50% of the movement core. | CAM + LM | low |

- Not a duplicate of: D-14 uses the full SMPL-X mesh (high ambition) and also covers objects and the face; this is a torso-only proxy at low cost. D-07 places random boxes; here the occluder is the body itself, at the right place for the sampled view
- Reviewer: ACCEPT as a cheap proxy test; check the MediaPipe world-z sign convention and give a value for the arm-width inflation. Do not run without the G-02 arm.

## E. Pose-estimator and capture realism

### (a) Edits to existing entries

#### E-01: Evidence

- Before: **ABL**: helped every model on every dataset ([Xin 2024][xin24]); +2.78 HumanAct12 ([Dong 2026][dong26]); σ 1.5 px helped pose translation (2.41 vs 2.17) ([Železný 2025][zelezny]); heavy noise cost 3.4 ([Woods & Rana][woods]).
- After: Add: on WLASL-alt (OpenPose, 100 classes) noise up to 0.256 had no clear effect ([Woods & Rana][woods], Table 10); the Železný gain is best of three seeds and sigma units are not stated.
- Basis: review/E.md 4

#### E-03: Evidence

- Before: **ABL** in paper, numbers not retrieved: realistic estimator errors including spurious keypoints ([Cormier 2024][cormier]).
- After: Change **ABL** to **PUB**; keep "numbers not retrieved" (source unopened, 403).
- Basis: label ABL->PUB

#### E-05: Evidence

- Before: **ABL** (3D lifting): MPJPE 100.50→92.94 ([TAGN][tagn]).
- After: State the domain: **ABL** (3D lifting, Human3.6M-C, sigma 0.3, p = k = 50%): MPJPE 100.50 to 92.94; k above 50% hurt; joint ratio p did not matter.
- Basis: review/E.md 4

#### E-10: Evidence

- Before: **PUB** ([VERA-Hand][verahand]).
- After: Cross-hand overlap in over 85% of frames for one foundation model ([VERA-Hand]); not a measured duplicate-hand rate.
- Basis: review/E.md 4

#### E-18: Evidence

- Before: **PUB**: hand error 11.83 / 10.05 / 9.82 ([MediaPipe Hands][mphands]).
- After: Change **PUB** to **SPEC**; keep the MSE values and say "hand-landmark MSE, normalisation not stated".
- Basis: label PUB->SPEC

#### E-20: Evidence

- Before: **ABL**: dropout pattern effects ([SHARDeg][shardeg]); intelligibility saturates at 10 fps for viewers ([Tran 2015][tran15]).
- After: Change **ABL** to **PUB**; "test-time degradation on NTU-120, models trained clean".
- Basis: label ABL->PUB

#### E-22: Evidence

- Before: **SPEC**, on the blur result of ([Pu 2023][pu23]).
- After: Keep **SPEC**; "at least half of hands missed by MediaPipe Hands under diagonal blur (abstract only)"; remove "worst case". Do not cite KGS-GCN as prior art.
- Basis: review/E.md 4

#### E-23: Evidence

- Before: **ABL** (RGB): downscaling was part of an image-augmentation set worth 4.06 points ([Kvanchiani][kvanchiani]); **SPEC** for landmarks.
- After: Change **ABL** to **PUB**; "removing all image augmentations incl. CutMix/MixUp cost 4.06 top-1 on SlovoExt (RGB); basic image augmentations alone 1.23; downscale not ablated alone".
- Basis: label ABL->PUB

#### E-24: Evidence

- Before: **PUB**: H.264 degrades keypoints and downstream recognition ([arXiv 2404.12183][h264]).
- After: **PUB**: HRNet AP 0.935 to 0.783 at CRF 45; gait accuracy (normal walking) 48.2 to 32.3; fine-tuning restores AP but overall gait accuracy on clean video fell 42.35 to 40.35 ([arXiv 2404.12183], Table I).
- Basis: review/E.md 4

#### E-25: Evidence

- Before: **PUB**: strong underexposure made one hand model wrong over 50% of the time ([Pu 2023][pu23]).
- After: Name the model: NSRM hand model wrong on over half of strongly underexposed hands; MediaPipe not reported for this condition.
- Basis: review/E.md 4

#### E-26: Evidence

- Before: **SPEC**; demographic gaps exist in other estimators ([Sony AI][sonyai]).
- After: "one blog on other pose models warns that small-sample fairness evaluations are fragile" instead of "demographic gaps exist".
- Basis: review/E.md 4

#### E-28: Evidence

- Before: **PUB** route: NGT200 ran MediaPipe on avatar renders ([NGT200][ngt200]); no study measures the gain for a landmark classifier.
- After: Replace "no study measures the gain" with: NGT200 Table 6: adding MediaPipe landmarks from avatar renders raised SL-GCN top-1 on a held-out human signer (front .14 to .43); the avatar adds signer and views, and one avatar front view helps about as much as one human front view (.27 vs .28). Label stays PUB unless the human chooses ABL.
- Basis: review/E.md 4; label is a human decision

#### E-29: Evidence

- Before: **ABL** (RGB): all image augmentation removed cost 4.06; sequential application beat RandAugment ([Kvanchiani][kvanchiani]).
- After: Change **ABL** to **PUB**; same RGB-only wording as E-23, and "no landmark re-extraction in the source".
- Basis: label ABL->PUB

### (b) New rows (append to the family table)

**E-31** (proposed as E-new-2, `ideas/E.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| E-31 | Residual bank transplant | both | Builds a bank of residual windows (e.g. 32 frames) from many clips, tagged by source resolution, fps, signer and speed. It adds a sampled window to a clip's readback, from another signer or a lower-resolution source. | A non-parametric estimator-noise model: real spectrum, real tails, real cross-landmark correlation, no model to fit. Conditioning on source resolution gives E-23 and E-18-like shifts without re-extraction. It is also the only way to give generated (GEN) and ElderSim (Z-01) clips MediaPipe-like error, since they have no residual of their own. | **SPEC**. | A residual window from a clip with a different handshape carries handshape-correlated error. Gate: transplant body and face residuals freely; transplant hand residuals only from windows whose handshape signature matches (`handshape.py`), and reject if the target's signature changes. | LM (bank from round-trip cache) | med |

- Not a duplicate of: E-17: no fitted model; it samples real windows. - E-23 and E-18: it gets their shift from real low-resolution or other-setting residuals instead of a hand-set noise scale. - E-26: it transplants whole error patterns, not dropout and jitter multipliers
- Reviewer: ACCEPT, ordered behind E-new-1 (which is REVISE). Whether residuals may be re-injected on hands is a human decision.

**E-32** (proposed as E-new-4, `ideas/E.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| E-32 | Per-hand size drift and left/right size mismatch | both | Scales each hand block about its wrist by a slow per-hand random walk (range from the measured image-space drift), plus a constant left/right size ratio per clip. | MediaPipe's hand size drifts within a clip (half-span 0.61–1.55; five of nine tracks drift by more than 20%) and differs between hands (1.41 in one clip) (`V1_2_Findings.md` §4.2). MANO readback has a constant hand size, so the classifier never learns to ignore size. | **SPEC**. Measured in world landmarks; **the image-space drift is unmeasured** and must be measured first. | Hand size can carry handshape cues (spread, flexion read as span). Gate: scale only (no shape change), range from the image-space measurement, and handshape signature must not change. | LM (or SX: per-frame MANO global scale) | low |

- Not a duplicate of: H-09: a generic per-clip affine. This is a time-varying, scale-only drift about the wrist, per hand, with measured range. - B-04: anatomical proportion change. This is estimator scale error, uniform across the hand
- Reviewer: ACCEPT with its own gate: drop if measured image-space drift is under 5%. Overlaps B-new-1 (REVISE) and E-04; resolve together.

**E-33** (proposed as E-new-5, `ideas/E.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| E-33 | Foreshortening-dependent bone-length noise | both | Adds per-frame noise to each bone's length along the bone, with variance rising as the bone points toward the camera (low projected length against 3D length). | Monocular depth ambiguity makes bones pointing at the camera the least stable. That is a structured form of MediaPipe's 2–15% bone-length non-rigidity. It is the parametric stand-in for E-new-1 on clips with no residual (generated, ElderSim, rendered). | **SPEC**. | Moves the hand along the camera axis. Gate: cap the length change at the measured per-bone CV, and apply to the forearm and upper arm only when the hand-to-face check passes. | SX (bone scale before readback) or LM | low |

- Not a duplicate of: E-02: z noise per landmark, independent of pose. This is noise along the bone, scaled by camera-relative orientation. - B-01: constant limb scaling. This is per-frame, view-dependent
- Reviewer: ACCEPT conditional on the r > 0.3 foreshortening check; fallback for clips with no residual.

## A. Ageing, clinical and assistive variation

### (a) Edits to existing entries

#### A-03: Pipeline mapping

- Before: SX + IK
- After: Add cross-reference: duplicate of K-07 (age prior on K-07).
- Basis: review/A.md 4

#### A-05: Evidence

- Before: **ABL** (wearables): conditional GAN data raised activity classification from ~63–66% to ~80% ([stroke GAN][strokegan]).
- After: **PUB** (reaching-task classification, kinematics): cGAN data raised accuracy from 63.1% to 80.2% ([stroke GAN][strokegan]); not an edit-based hemiparesis test.
- Basis: label ABL->PUB

#### A-05: Label risk and gate

- Before: Medium.
- After: Medium. Deployment only; no ETRI target.
- Basis: review/A.md 4

#### A-06: Evidence

- Before: **ABL** (gait classification): F1 0.66→0.74 ([GAITGen][gaitgen]); gains in ([PGcGAN][pgcgan]).
- After: **ABL** (PD-gait severity classification): F1 0.66→0.74 with GAITGen synthetic data, Table 2 ([GAITGen][gaitgen]); PGcGAN gains are small and mixed (GRU +0.74, CNN +1.66, LSTM -0.40; Table 1) ([PGcGAN][pgcgan]).
- Basis: review/A.md 4

#### A-06: Label risk and gate

- Before: Locomotion classes.
- After: Locomotion classes. Deployment only; no ETRI target.
- Basis: review/A.md 4

#### A-07: Evidence

- Before: **PUB** ([Sensors 2022][pdblend]).
- After: **PUB** (feasibility only): linear normal/Parkinsonian gait blending; accuracy measured mostly on the synthetic set, no with/without baseline ([Sensors 2022][pdblend]).
- Basis: review/A.md 4

#### A-08: Evidence

- Before: **PUB** generators ([MotionPersona][motionpersona]; [AStF][astf]); young actors' "old style" looks over-controlled ([arXiv 2511.11713][oldmocap]).
- After: Verifier text: **PUB** generators exist ([MotionPersona][motionpersona], shape/text-conditioned, no elderly gait evaluated; [AStF][astf], style transfer on Xia/BFA, no age style) but no recognition test; young actors' 'old style' looks over-controlled ([arXiv 2511.11713][oldmocap], Sec. IV-C2).
- Basis: review/A.md 4 (drop the verifier's 385 vs 995 side note)

#### A-15: Pipeline mapping

- Before: SX
- After: Add cross-reference: age prior on K-11.
- Basis: review/A.md 4

### (b) New rows (append to the family table)

**A-16** (proposed as A-new-3, `ideas/A.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| A-16 | Support bracing | ADL | During standing upper-body actions, places the free hand on a virtual counter or table edge or on the thigh, or props the active arm's elbow on a table while seated. It uses O-03's free-arm edit with a contact target from S-02. | Older adults brace for balance. It moves the free wrist from the side to the front at counter height, which is a large change in raw coordinates that the classifier should learn to ignore. | **SPEC**; clinical support for arm push-off in sit-to-stand only (search summary). | Only when R-24 marks the free hand irrelevant. Exclude bimanual classes and any class whose definition involves a surface (wiping the table). Checker: free-hand target within 2 cm of the virtual surface for the whole window. | SX + IK + O-03 | med |

- Not a duplicate of: A-09: device-locked hands during locomotion. - A-12: arm push-off during sit-to-stand only. - O-03: edits the free arm without a support-contact target
- Reviewer: ACCEPT, revise: loosen the 2 cm gate (tighter than MediaPipe world-landmark noise) or check it on the SMPL-X target, not the read-back; needs the R-24 free-hand label, which does not exist yet.

**A-17** (proposed as A-new-4, `ideas/A.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| A-17 | En bloc turning | both | Redistributes head yaw onto the trunk and pelvis: lowers neck rotation by 30–70% and adds the difference to spine and pelvis yaw. The head's world orientation, and hence gaze direction, is unchanged. | Older adults turn the head and trunk together rather than head-first. In raw landmarks, the shoulder and hip lines rotate with the face instead of staying still. This affects "looking around", phone and TV-watching classes. | **PUB** (biomechanics, not augmentation): less head-on-trunk rotation in older adults during turns; findings vary by protocol (LJMU, Brunel and Sensors 2021 studies; search summary). | Head world pose locked, so attention classes keep their gaze direction. Exclude the neck-roll exercise class and SLR head-movement signs (N-05 list). The checker compares nose-direction yaw before and after (must be equal within 2°). | SX | low |

- Not a duplicate of: K-08: a constant torso twist, not coupled to head motion. - N-08: a head-pose offset that moves gaze; A-new-4 keeps gaze fixed. - G-01: a camera yaw that rotates everything
- Reviewer: ACCEPT: head world pose unchanged is a checkable gate. Evidence is search summaries only, so keep SPEC.

**A-18** (proposed as A-new-5, `ideas/A.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| A-18 | Age-stratified estimator-noise transfer | ADL | Fits MediaPipe failure statistics (pose jitter spectrum, hand-dropout bursts, visibility) separately on ETRI elderly and young clips, then applies the elderly noise model to young training clips. | Part of the cross-age gap may come from the estimator (clothing, posture, slower motion) rather than from motion. Pose trackers are rarely validated on older adults: OpenPose agreed least with mocap in an over-85 cohort (search summary). | **SPEC**; conditioning of E-17/E-26 on age group. | Label-safe: noise only. Gate the dropout rates to the measured elderly rates. | LM | low |

- Not a duplicate of: E-17: a noise model that is not conditioned on age. - E-26: random per-person multipliers, not fitted to a group. - D-12: per-joint missing rates of the target data overall, not by age
- Reviewer: ACCEPT: measure-first design. ETRI has few elderly subjects, so report per-subject spread; partial overlap with E-26.

## O. Objects, contact and hand-object interaction

### (a) Edits to existing entries

#### O-03: Evidence

- Before: **PUB** precedent: interaction-preserving editing masks non-interacting parts ([InterAct][interact]).
- After: **SPEC**; related precedent: InterAct (App B.4) regularises joints not involved in the interaction toward the original pose while re-solving the interacting ones; no recognition result ([InterAct][interact]).
- Basis: label PUB->SPEC

#### O-03: Label risk and gate

- Before: Pick the active hand per class or by wrist speed.
- After: Add: torso edits move the active hand; they need O-01.
- Basis: review/O.md 5.1

#### O-04: Evidence

- Before: **SPEC** ([Sehyr 2021][sehyr]).
- After: **SPEC**; contact is a coded phonological feature ([Sehyr 2021][sehyr]); no test of preserving it.
- Basis: review/O.md 5.2

#### O-04: Why it might help

- Before: Contact is coded and often contrastive.
- After: Drop or soften "and often contrastive": the source does not say contact is contrastive.
- Basis: review/O.md 5.2

#### O-07: Evidence

- Before: **PUB** recipe ([InterAct][interact]); swapping objects without adapting motion is not generally valid ([HOI-Swap][hoiswap]).
- After: **SPEC**; nearest precedents: InterAct shifts the object and re-solves the human, not a category swap ([InterAct][interact]); HOI-Swap swaps objects in RGB video and adapts the grasp, so motion must change with the object ([HOI-Swap][hoiswap]). No recognition result.
- Basis: label PUB->SPEC

#### O-10: Evidence

- Before: **PUB** generator ([GEARS][gears]).
- After: **PUB** generator: GEARS synthesises hand-object motion and uses static grasps to augment its own training data; no recognition result ([GEARS][gears]).
- Basis: review/O.md 5.4

#### O-10: What it does

- Before: Animates static grasps into approach, grasp and release.
- After: Do not claim GEARS animates static grasps into approach and release.
- Basis: review/O.md 5.4

#### O-11: Evidence

- Before: **PUB** generators trained on large objects or standing captures ([CHOIS][chois], not re-verified).
- After: Drop "(not re-verified)" for existence and type only; keep the training-data clause flagged as unconfirmed or remove it.
- Basis: review/O.md 5.6

#### O-12: Label risk and gate

- Before: Medium.
- After: Raise from medium to high (edits the class-defining post-contact phase with a model that does not know the label). "(not re-verified)" can go for existence and venue.
- Basis: review/O.md 5.5

#### O-17: Evidence

- Before: **ABL** as an input, not an augmentation: NTU-60 93.4→96.7, industrial set 83.3→91.4 ([ST-VGCN][stvgcn]).
- After: No change (93.4 to 96.7, 83.3 to 91.4 verified). Optional: object nodes from detector output on an object-annotated NTU variant.
- Basis: review/O.md 5.9

#### O-18: Evidence

- Before: **ABL**: one fake node dropped accuracy to 58.7% without it, 95.8% with it ([ST-VGCN][stvgcn]).
- After: **ABL** (robustness): with a fake 'Book' node at test time, accuracy 58.7% without Random Node Attack, 95.8% with; clean accuracy 96.1 against 95.8, no gain ([ST-VGCN][stvgcn], Table 7; dataset not named in the table).
- Basis: review/O.md 5.7

#### O-20: Evidence

- Before: **SPEC**; contact optimisers allow ~2 mm interpenetration and fail on thin objects ([ContactOpt][contactopt]).
- After: **SPEC**; the contact optimiser [ContactOpt][contactopt] tolerates 2 mm interpenetration (Sec 3.3) and struggles with multi-grasp shapes (Sec 4.2.2); it uses full meshes, not primitives. Remove "fail on thin objects" (not in the source).
- Basis: review/O.md 5.8

### (b) New rows (append to the family table)

**O-22** (proposed as O-new-1, `ideas/O.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| O-22 | Contact dwell-time variation | ADL | Lengthens or shortens the in-contact hold (hand at the mouth during a sip, hand resting on an object) by 0.7–1.5× with hold-frame resampling. Approach and retract segments are untouched, and contact flags are warped in step. | Sip, bite and hold durations vary widely between people and trials. Uniform speed (T-01) scales the approach too, and T-20 slows transitions while keeping static phases, so nothing varies the hold alone. | **SPEC**. | Low. Gate: only windows where the wrist is near-static (speed below the checker's hold threshold) and either within 10 cm of the pose mouth or inside an O-01 window. Exclude periodic in-contact motion (chewing, brushing), which T-17 or O-new-4 handles. Total length change within T-01's range. The checker verifies window speed and length. | LM/timing (`timing.py`) with a window mask | low |

- Not a duplicate of: T-15: holds at a sign's start and end (SLR), not a mid-action contact hold. - T-21: inserts new pauses at phase boundaries; this stretches an existing contact hold. - T-20: slows transitions and keeps static phases, which is the inverse
- Reviewer: ACCEPT: nearest op is T-21 (adjacent).

**O-23** (proposed as O-new-4, `ideas/O.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| O-23 | In-contact stroke amplitude and rate | ADL | For cyclic tool use in contact (wiping, brushing teeth, stirring, combing), scales the stroke excursion about its cycle centre (0.7–1.3) and its frequency (0.8–1.25). The contact anchor (mouth, surface from O-new-3, head) stays fixed. | Stroke size and tempo vary by person and age. T-17 changes cycle count, K-03 scales sign paths (SLR only), A-01 decays amplitude over repeats, and none varies the stroke itself under a contact constraint. | **SPEC**. | Low to medium (brushing teeth against brushing hair is a location change). Gate: allow-list of cyclic classes; anchor distance kept (checker); stroke endpoints stay in the same body-relative zone (mouth, head, table). | SX + IK, timing | med |

- Not a duplicate of: T-17: cycle count, not stroke size or tempo. - K-03: scales SLR sign paths with no contact anchor. - A-01: amplitude decrement across repeats
- Reviewer: ACCEPT.

**O-24** (proposed as O-new-8, `ideas/O.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| O-24 | Self-care body-contact anchor | ADL | For hand-to-body contact in self-care classes (dressing, washing the face, applying lotion, scratching), stores the contact as barycentric coordinates on the nearest SMPL-X surface triangle. After torso, shape or arm edits, it re-solves the arm so the hand stays at that surface point. | Here the "object" is the body, so a world lock (O-01) is wrong: the contact point moves with the torso. O-02 covers the face only and O-04 is SLR; both lock distances, not surface points. | **SPEC**. The nearest method is self-contact-preserving retargeting in graphics ([Villegas 2021][villegas], summary). | Low. Gate: hand-to-surface signed distance < 2 cm (extend `hand_face_geometry.py` to torso and limbs). Checker: post-edit distance to the anchor point ≤ 1 cm. Could share code with O-04 as one surface-anchor op. | SX + IK | med |

- Not a duplicate of: O-04: SLR, distance lock. - O-02: face only, distance lock. - O-01: world-fixed, which is wrong for body contact
- Reviewer: ACCEPT: the same code can serve O-04 (one surface-anchor op).

## S. Scene, multi-person and environment

### (a) Edits to existing entries

#### S-01: Evidence

- Before: **SPEC**; scene datasets give priors ([HUMANISE][humanise]; [TRUMANS][trumans]).
- After: Verifier text: **SPEC** for recognition; generation-side precedent: object-height retargeting with contact re-solve, ablated on motion generation ([TRUMANS][trumans], Sec 3.3, Table 2); scene datasets give priors ([HUMANISE][humanise]). **Reviewer addition:** Add: object-height retargeting with contact re-solve, ablated on motion generation, lower penetration with augmentation and equal contact (TRUMANS Fig 2 caption, Table 2). Note: HUMANISE counts are not on the abstract page (location "body", unconfirmed).
- Basis: review/S.md 4.4

#### S-01: Why it might help

- Before: Furniture changes joint angles.
- After: Add (also to S-02, S-03, S-07): ETRI-Activity3D was filmed in one apartment, so these cannot help within-dataset scoring except through body size; they are cross-home measures.
- Basis: review/S.md 4.5

#### S-04: Evidence

- Before: **PUB** generators ([SceneDiffuser][scenediffuser], not re-verified).
- After: **SPEC**: generator precedent for scene-aware path planning ([SceneDiffuser][scenediffuser]); no augmentation use found. Drop "not re-verified".
- Basis: label PUB->SPEC

#### S-05: Evidence

- Before: **PUB** generators ([HUMANISE][humanise]; [LINGO][lingo]).
- After: **SPEC** for recognition use; generators only, no recognition test ([HUMANISE][humanise]; [LINGO][lingo]).
- Basis: label PUB->SPEC

#### S-08: Evidence

- Before: **PUB** for a different task: two-person interaction augmentation ([arXiv 2404.05490][twoperson]).
- After: Replace "0.04 to 1.5 points" with "0.06 to 1.89 points (0.06 to 0.44 at 80/10/10, 1.26 to 1.89 at 50/20/30; no variance reported)" (Table 5, Sec 5.4 of arXiv 2404.05490). Keep "PUB for a different operation".
- Basis: review/S.md 4.1

#### S-13: Pipeline mapping

- Before: SX
- After: Add: near-duplicate of A-11.
- Basis: review/S.md 4.6

### (b) New rows (append to the family table)

**S-14** (proposed as S-new-4, `ideas/S.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| S-14 | Environment-contact lock | both | During any body edit (K-07, B-01, G-19, A-03, S-01), keeps environmental contacts fixed in world space: pelvis on the seat plane while seated, forearms or hands on the table plane when resting, feet on the floor. Contacts are detected from kinematics (static, low height variance) as in O-01. | Edits without this produce floating or sinking seated bodies and hands hovering over tables. Those are out-of-distribution inputs that a checker should reject and a classifier may learn as an "edited" cue. With the lock, several existing edits become label-safe on seated classes. | **SPEC**; the self-contact analogue is O-04, the object analogue O-01; foot contact is Y-04. | It is a constraint and lowers risk. **Gate:** re-solve must converge with contact error under 1 cm, otherwise reject the edit. | SX + IK + plane | low |

- Not a duplicate of: O-01 locks hand-object contact windows; this locks pelvis-seat, forearm-table and foot-floor contacts. - Y-04 removes foot sliding after edits; this covers seat and table contacts and applies during the IK solve. - O-04 locks hand-body contact in signs
- Reviewer: ACCEPT as an enabler, not an augmentation; needs a seat-plane and table-plane detector that does not exist. List under pipeline constraints like O-01.

## Y. Physics-based

### (a) Edits to existing entries

#### Y-01: Evidence

- Before: **PUB** (animation): physics tracking corrects generated motion ([PARC][parc]); the common controller has no fingers ([PHC repo][phcrepo]).
- After: **PUB** (animation): a tracking controller imitates generated clips to fix floating, sliding and bad contacts (PARC [parc], Table 1: high-jerk frames 10.7% to 2.7% across four PARC iterations); no recognition test. PHC has an SMPL-X humanoid but hands are frozen and finger support is a TODO ([PHC repo][phcrepo]).
- Basis: review/Y.md 4.3

#### Y-02: Evidence

- Before: **PUB** capability ([PHC][phc], not re-verified).
- After: **PUB** capability, **SPEC** as augmentation: PHC recovers from fallen and far-from-reference states, above 90% within 10 s (Table 4); no push-perturbation experiments ([PHC][phc]). Remove "(not re-verified)"; do not use "93-99% over 5-10 s".
- Basis: review/Y.md 4.1

#### Y-04: Evidence

- Before: **PUB** ([PhysDiff][physdiff]).
- After: **PUB** (generated motion): simulator projection cuts floating, sliding and penetration (PhysDiff Tables 1-3, physics error down 79-95%); not a standalone post-edit projection, no recognition test ([PhysDiff][physdiff]).
- Basis: review/Y.md 4.4

#### Y-05: Evidence

- Before: **SPEC**; the project's checker already rejects on plausibility limits ([generation_limits_v2.yaml](../../../configs/generation_limits_v2.yaml)).
- After: Add: the existing checker covers the upper body only (`BODY_JOINTS = (16, 17, 18, 19)`); SimDiff App. D (tracking-error threshold 7.0) is the nearest published accept/reject precedent.
- Basis: review/Y.md 4.7

#### Y-06: Evidence

- Before: **PUB** ([PhysDiff][physdiff]; [SimDiff][simdiff]); plausibility trades off against motion quality.
- After: Verifier text: **PUB** ([PhysDiff][physdiff]: simulator projection at the last 4 diffusion steps; Phys-Err down 78-94%, more steps trade FID for plausibility, Sec. 4.3; [SimDiff][simdiff]: conditions on gravity/wind instead of calling the simulator, with a plausibility/quality trade-off set by adapter scale, App. F). Generation metrics only.
- Basis: review/Y.md 4.5

#### Y-07: Evidence

- Before: **PUB** tools: SMPL-X sign data with limits ([SignAvatars][signavatars]); soft-tissue penetration allowance ([ContactOpt][contactopt]).
- After: Verifier text: **PUB** tools: SMPL-X sign data fitted with joint-angle and hand-biomechanics priors ([SignAvatars][signavatars], Sec. 3.2; removing the bio term worsens hand error, Table 3); 2 mm soft-tissue interpenetration allowance ([ContactOpt][contactopt], Sec. 3.3). No recognition ablation of the checks. **Reviewer addition:** Add: `constraints/collision/` has a PyBullet checker not wired into the week-4 chain.
- Basis: review/Y.md 4.6

#### Y-09: Evidence

- Before: **PUB** (wearables): simulated post-stroke gait signals ([Sci Rep 2020][msksim]).
- After: **SPEC** for recognition. Musculoskeletal simulation of post-stroke gait sensor signals exists ([Sci Rep 2020][msksim]; sensor-placement study, no recognition model). Related: physics-simulated IMU augmentation beat signal-transformation augmentation by 3.7 pp macro F1 on average (PPDA, arXiv 2508.13284; IMU HAR).
- Basis: label PUB->SPEC

#### Y (family intro): Prose outside the table

- After: Qualify "never yet to augment a classifier" with "for skeleton or video recognition"; add PPDA (IMU HAR) as the counter-example.
- Basis: review/Y.md 4.8 (wording is also listed as a human decision)

### (b) New rows (append to the family table)

**Y-10** (proposed as Y-new-1, `ideas/Y.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| Y-10 | Static-balance gate and repair | ADL | For standing frames, computes the SMPL-X centre of mass (mesh-volume weighted) and rejects or repairs edits that move its ground projection outside the feet's support polygon by more than the real clip's own maximum excursion; repair shifts the pelvis horizontally and re-solves the legs. | Torso lean (K-07), stoop (A-03), reach-height (S-03), counter-lean (Y-03) and body pitch (G-19) can produce people who would fall over; the classifier can learn "edited" from these, and a balance check lets those edits run at larger magnitudes safely. | **SPEC**; CoM-over-base-of-support is standard biomechanics, no augmentation source. | None as a gate. Gate itself: skip in sitting, lying and fall classes and when a hand is on a support (contact window). Checkable from SMPL-X mesh and foot joints. | SX + checker | low |

- Not a duplicate of: Y-05 (simulator tracking error or joint limits; no balance term); Y-07 (joint limits and penetration only); K-07 (the lean edit itself, which this would gate)
- Reviewer: ACCEPT: add A-14 to Not a duplicate of; needs the ETRI class list verified.

**Y-11** (proposed as Y-new-4, `ideas/Y.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| Y-11 | Gravity bound on vertical acceleration | both | Checker rule: on any edited or generated clip, the CoM (or pelvis for SLR) downward acceleration must not exceed g plus a margin calibrated on real clips, and unsupported descents in fall windows must not fall far below g. | Re-timing, interpolation, generator output and time-warp knots can create vertical accelerations no body can produce; this is a one-line, physically exact rule the current kinematic checker lacks (its acceleration limits are per-joint magnitudes calibrated on SLR data). | **SPEC**. | None; it is a gate. Exempt hand rows in SLR (hands are actuated). Fall classes get the two-sided rule. | checker | low |

- Not a duplicate of: Y-08 (a re-timing method; this is the checkable rule it needs); Y-05 (no gravity term); the existing per-joint `accel` limits in `generation_limits_v2.yaml` (magnitudes calibrated on data, not a physical bound on the CoM, and upper-body only)
- Reviewer: ACCEPT: calibrate the margin on real clips (smoothed real-clip flag rate near zero).

## Z. Generative and synthetic data

### (a) Edits to existing entries

#### Z-01: Evidence

- Before: **ABL** on ETRI: cross-view ST-GCN +2.96, cross-subject +0.68; NTU→ETRI +2.84 to +3.32 ([ElderSim][eldersim]).
- After: Replace "+2.84 to +3.32" with "ST-GCN +2.84, VA-CNN +3.32 (Table 6)"; add "VA-CNN cross-view +0.28, cross-subject +0.22 (Tables 3-4)".
- Basis: review/Z.md 4A

#### Z-04: What it does

- Before: Trains a class-conditional motion diffusion model on the real set, samples 5× per real clip, renoises and rejects outliers.
- After: Replace "renoises and rejects outliers" with "samples 5× per real clip and keeps samples whose feature distance to their source is at most τ".
- Basis: review/Z.md 4A

#### Z-04: Evidence

- Before: **ABL**: HumanAct12 ~78.5→83.2; NTU-VIBE at 10% data 75.05→84.43; one negative at 15% (86.70→86.05) ([Dong 2026][dong26]).
- After: Add: the paper's baselines differ across tables (78.47, 78.77, 75.69).
- Basis: review/Z.md 4A

#### Z-05: Evidence

- Before: **ABL**: plain pretrained MDM 63.1→83.9% few-shot ([KineMIC][kinemic]); text-only motion lowered UTD-MHAD 78.57→60.09 ([Leng 2025][leng25]).
- After: State: 3 NTU-120 classes, 10 samples per class; no LLM paraphrases in KineMIC.
- Basis: review/Z.md 4A

#### Z-06: Evidence

- Before: **ABL**: 63.1→86.2% at 10 samples per class ([KineMIC][kinemic]).
- After: Add: plain pretrained MDM 83.9; LoRA alone 75.5; KineMIC 86.2 is within noise of the plain prior (Tables 1-2, 3 classes).
- Basis: review/Z.md 4A, 1b

#### Z-08: Evidence

- Before: **ABL**: +28% few-shot (summary) ([Fukushi 2024][fukushi]); Kinetic-GAN 81.7% vs 63.1% real-only ([KineMIC][kinemic]).
- After: Add: Kinetic-GAN 81.7 is against a 58.4 baseline from Fukushi; KineMIC's own baseline is 63.1. Keep "(summary)".
- Basis: review/Z.md 4A

#### Z-10, Z-11, Z-12: Evidence

- After: Drop "(not re-verified)" where present (opened by the verifier).
- Basis: review/Z.md 4A

#### Z-14: Evidence

- Before: **ABL**: front-view 0.14→0.43 ([NGT200][ngt200]).
- After: Add: SL-GCN on MediaPipe pose, one real test signer; 0.14→0.43 is +3 avatar views (more data), +1 avatar front is 0.27.
- Basis: review/Z.md 4A

#### Z-16, Z-17: Evidence

- After: "(summary)" can be dropped where the verifier opened them.
- Basis: review/Z.md 4A

#### Z-18: Evidence

- Before: **ABL**: handshape accuracy 80.62→85.34; a generator on the dataset's own poses gave 80.91; no help on HaGRID ([Rios 2025][rioshs]).
- After: State: RGB handshape images; 85.34 is the label-conditioned ReACGAN, 80.91 the pose-conditioned SPADE.
- Basis: review/Z.md 4A

### (b) New rows (append to the family table)

**Z-25** (proposed as Z-new-1, `ideas/Z.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| Z-25 | Re-anchored chunk rollout | both | Runs the chunk generator over a real clip, resetting its 16-frame history to the real frames every K chunks (K=1 is teacher mode, K=∞ is free run), so K and the sampler noise set the distance from the source. | Graded near-copies whose drift is bounded by construction, covering within-subject repetition variability while keeping the global path; free run collapses toward rest and the class mean. | **SPEC**. Nearest published: MacDiff's partial noising ([arXiv 2409.10473][macdiff]). | Low at small K. Gate: wrist and fingertip DTW to the source below the gloss's cross-signer nearest-neighbour distance; R-02; checker v2. | GEN (`loop.py` teacher/free modes) | low |

- Not a duplicate of: Z-09: Z-09 noises the whole clip once and has no anchoring, so its distance is set by t alone. Z-11: Z-11 fills between fixed keyframes at both ends of a gap, while this resamples everything with periodic resets. O-12: O-12 forecasts the post-contact phase of ADL interactions and does not re-anchor
- Reviewer: ACCEPT: blocked until the denoiser retrain.

**Z-26** (proposed as Z-new-3, `ideas/Z.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| Z-26 | Novelty-band filter | both | Accepts a generated clip only if its distance to the nearest real same-class training clip lies between the 10th and 90th percentiles of real cross-signer nearest-neighbour distances. | Near-copies add nothing ([Rios 2025][rioshs]: own-pose generator 80.62→80.91); Dong's filter has only an upper bound. The project's samples are currently closer to training than held-out clips are. | **SPEC**. Nearest-neighbour novelty scoring for memorisation exists ([PhysioGAN, arXiv 2204.13597][physiogan], search summary); upper bound only in [Dong 2026][dong26] Eq. 5. | Adds none; the upper bound limits drift. Still needs R-02 and R-03. | GEN gate (extends R-01) | low |

- Not a duplicate of: R-01: R-01 tests physical plausibility only. R-02: R-02 tests whether the teacher agrees on the class, not novelty. Z-04: Dong's GRM is a one-sided upper bound to the source clip, not a band relative to the real spread
- Reviewer: ACCEPT: the Rios 2025 support is RGB handshape images, weak at most.

**Z-27** (proposed as Z-new-4, `ideas/Z.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| Z-27 | Density-ratio weighting of synthetic clips | both | Trains a real-vs-synthetic landmark discriminator D (open gap 7) and weights each synthetic clip's loss by a clipped, self-normalised D/(1−D). | Down-weights clips that are obviously synthetic, so the classifier learns less of the generator's look and the synthetic set's effective distribution moves toward real. | **PUB** (images, GANs): likelihood-free importance weighting lists data augmentation for classification as an application ([Grover 2019][lfiw], abstract only). | None added. Risk: D keys on trivial cues (no jitter, no dropout). Apply family E and D noise to synthetic clips before D; if AUC ≥ 0.99, fix the generator instead. | TR | low |

- Not a duplicate of: R-20: R-20 makes the encoder domain-invariant through an adversary and leaves the data weights unchanged. R-07: R-07 separates normalisation statistics and does not weight samples. R-06: R-06 sets one global share and does not weight per sample
- Reviewer: ACCEPT, low priority: discriminator AUC check first.

**Z-28** (proposed as Z-new-7, `ideas/Z.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| Z-28 | Low and randomised guidance scale | both | Samples synthetic clips with classifier-free guidance w drawn from a low range (about 0.5–2) instead of one high value, choosing the range on held-out signers. | High guidance gives prototypical samples the classifier already knows; low guidance adds diversity. | **ABL (images)**: ImageNet classifier trained on Stable Diffusion images, top-1 26.2→42.9 at guidance 7.5→2.0 ([Sariyildiz 2023][fakeit], Sec. 4.3, Table 1). | Lower w gives more off-class samples. Gate: R-02, R-03 and the Z-new-3 band. | GEN (the chunk model has a null gloss token) | low |

- Not a duplicate of: Z-04: Dong's diversity knob is sampling-time dropout inside the network (Table VI), not the strength of conditioning. Z-09: the Z-09 noise level sets distance to a source clip, while guidance sets typicality with no source. The project's sampler noise scale changes the noise, not how strongly the gloss conditions the sample
- Reviewer: ACCEPT: SPEC for this project's classifiers; ABL in images (Sariyildiz 2023, Table 1) as the source.

## L. Learned, adversarial and policy augmentation

### (a) Edits to existing entries

#### L-01: Evidence

- Before: **PUB** vision ([RandAugment][randaugment]; [TrivialAugment][trivialaugment]); no skeleton study.
- After: Append: RGB isolated SLR: RandAugment 86.79 vs sequential 87.31 top-1 (MViTv2-S, SlovoExt, Table 4; [Kvanchiani][kvanchiani]), within noise.
- Basis: review/L.md 4

#### L-03: Evidence

- Before: **PUB** vision ([PBA][pba]).
- After: **PUB** vision ([PBA][pba]); learns schedules with about 1000× less compute than AutoAugment (CIFAR-10/100, SVHN, 1.46% CIFAR-10 error); no skeleton study.
- Basis: review/L.md 4

#### L-04: Evidence

- Before: **PUB** vision ([Adversarial AutoAugment][advautoaug]).
- After: **ABL** vision ([Adversarial AutoAugment][advautoaug], Table 4, ImageNet ResNet-50 top-1 error: 23.69 baseline, 21.68 random policy, 20.60 adversarial); a skeleton-SLR generator-based adversarial augmentation reports +0.58% accuracy and +0.017 F-score against no augmentation (Nakamura and Jing, IEEE Access, DOI 10.1109/ACCESS.2024.3481254, abstract only; dataset not stated). Add the Nakamura source to Sources.
- Basis: label PUB->ABL

#### L-05: Evidence

- Before: **ABL**, near-null: 54.7 vs 54.4 cross-dataset ([Recover-and-resample][rnr]).
- After: **ABL**, within noise: adversarial baseline (ADA) 54.7 vs ERM 54.4 cross-dataset average (Table 1; per-setting -1.3 to +1.4) ([Recover-and-resample][rnr]).
- Basis: review/L.md 4

#### L-10: Evidence

- Before: **SPEC**.
- After: **PUB** vision: worst-of-k adversary and worst-of-10 training for translations and rotations ([Engstrom 2019][engstrom]); no skeleton study. New source key.
- Basis: label SPEC->PUB

#### L-11: Evidence

- Before: **ABL** in the original paper (not re-verified) ([ActCLR][actclr]).
- After: **ABL** in the original paper, for self-supervised pretraining on NTU-60 ([ActCLR][actclr], Table 7: Skeleton Mix on non-actionlet only 86.79 vs 83.05 full area, linear probe, xview); not tested for supervised recognition.
- Basis: review/L.md 4

#### L-11: What it does

- Before: Locates action-relevant joints by gradients and applies strong augmentation only elsewhere.
- After: Reword "by gradients" to "by a static-anchor contrast with gradient weighting".
- Basis: review/L.md 4

#### L-12: Evidence

- Before: **PUB** (summary) ([arXiv 2604.17090][marrying]).
- After: **PUB** ([arXiv 2604.17090][marrying]): recogniser gradient guides motion generation toward text alignment (HumanML3D R-Precision Top-1 0.502 to 0.519, FID 0.074 to 0.065); no train-on-generated recognition test; not sign.
- Basis: review/L.md 4

#### L-13: Evidence

- Before: **SPEC**.
- After: **PUB** vision: per-class augmentation-strength curriculum for long-tailed recognition ([CUDA][cuda]); no skeleton study. New source key.
- Basis: label SPEC->PUB

#### L-14: Evidence

- Before: **SPEC**.
- After: **PUB** vision: meta-learned augmentation on pseudo-target domains ([AugLearn][auglearn], PACS, Office-Home, Digits-DG); no skeleton study. New source key.
- Basis: label SPEC->PUB

### (b) New rows (append to the family table)

**L-15** (proposed as L-new-4, `ideas/L.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| L-15 | Adversarial bone-length training | ADL first | Chooses per-clip bone lengths (SMPL-X betas or limb scales within measured adult and elderly ranges) that maximise loss, re-solves contacts, trains on them. | Published as a skeleton attack whose adversarial training also raised clean accuracy on NTU and HDM05. | **PUB** (abstract only) skeleton HAR ([Tanaka 2022][tanaka]). | Lengths do not carry class in ADL; for SLR the project measured between-signer proportion spread at the MediaPipe noise floor, so SLR use is low-value. Keep lengths inside measured population ranges and re-lock contacts (O-01). | SX (B-01, B-02 machinery) + TR | med |

- Not a duplicate of: B-01 (random ±7% arm scaling); B-02 (samples body shapes from a bank, not adversarially); L-06 (joint angles, not lengths)
- Reviewer: ACCEPT: keep "PUB, abstract-only" (Tanaka 2109.05830) and "ADL first".

**L-16** (proposed as L-new-9, `ideas/L.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| L-16 | Learned invariance widths on differentiable operators | both | Parameterises the widths of the differentiable operators (scale, translation, yaw on landmarks, time warp, dropout rate) and learns them jointly with the classifier, with a term rewarding width, as in Augerino. | Learns how much invariance each nuisance needs with no search loop, in one training run; the raw-coordinate classifier lacks the normalisation that would hard-code it. | **PUB** vision ([Augerino][augerino]); no skeleton study. | Restrict to nuisance operators; learned widths can grow past realistic ranges, so clamp to the empirical framing prior (F-10). | TR (landmark/CAM ops) | med |

- Not a duplicate of: L-03 (population-based search over schedules, many runs); L-14 (meta-gradient on held-out signers, bilevel); G-20 (learns a view-adaptation module and samples its rotations; this learns operator widths with a width reward)
- Reviewer: ACCEPT: clamp learned widths to the F-10 prior.

## R. Training procedure and test time

### (a) Edits to existing entries

#### R-01: Evidence

- Before: **ABL**: removing the refinement and rejection module cost ~2.4 points ([Dong 2026][dong26]); a relevance filter cut generation effort by half ([IMUGPT 2.0][imugpt2]).
- After: Keep **ABL**. Replace the IMUGPT 2.0 clause with: the motion-relevance filter gave relative +4.3% and +4.1% macro-F1 on 2 of 5 IMU datasets and no effect on 3 ([IMUGPT 2.0][imugpt2]); the 50% saving is from a separate diversity stopping rule. Note the Dong gain is under one run std (HumanAct12, skeleton HAR).
- Basis: review/R.md 4

#### R-03: Evidence

- Before: **SPEC**; phonology classifiers reach 0.81–0.92 per feature from pose ([Sem-Lex][semlex]).
- After: **SPEC**; phonology classifiers reach 0.75-0.93 top-1 per feature from pose (mean 0.85; handshape 0.77, flexion 0.81, path 0.76) ([Sem-Lex][semlex]).
- Basis: review/R.md 4

#### R-03: Label risk and gate

- Before: A 19% flexion error rate limits sensitivity; add a geometric check.
- After: Fix: flexion (0.81) is one of several weak features; do not cite a "19% flexion error" without a source.
- Basis: review/R.md 4; review/M.md 5.7

#### R-04: Evidence

- Before: **ABL**: +3 to +9 top-1 on WLASL ([Kezar 2023][kezar]); +2 overall, +6 few-shot (summary) ([Sem-Lex][semlex]).
- After: **ABL**: +2.8 to +8.7 top-1 on WLASL2000 over four seeds ([Kezar 2023][kezar]); +2.0 overall and +6.0 on 4-example signs (+0.7 at 10) on Sem-Lex ([Sem-Lex][semlex]). Drop "(summary)".
- Basis: review/R.md 4

#### R-05: Evidence

- Before: **ABL**: stitched pretraining 13.68 vs mixed 10.73 BLEU-4 ([Walsh PDF][walshpdf]); used by ([HandCraft][handcraft]).
- After: Verifier text: **ABL**: pose SLR, pretrain on generated signs then fine-tune on real: DiSPLaY +9.0 / +2.7, INCLUDE +3.1 / +0.7, LSFB +1.3 / +1.2 (Mamba / Transformer) ([HandCraft][handcraft]); translation: stitched pretraining 13.68 vs mixed 10.73 BLEU-4 ([Walsh PDF][walshpdf]). **Reviewer addition:** No seeds reported.
- Basis: review/R.md 4

#### R-06: Evidence

- Before: **PUB**: peak at ~40% synthetic ([Jiang 2023][jiang23]); 5× in ([Dong 2026][dong26]); per-class proportion control ([SynthDa][synthda]).
- After: **ABL** for the cap only: add-on peaks at 40%, replacement at 20-30% (NTU-120, three recognisers) ([Jiang 2023][jiang23]); 5× is a chosen setting ([Dong 2026][dong26]). Annealing stays SPEC.
- Basis: label PUB->ABL

#### R-09: Evidence

- Before: **PUB** vision ([FixMatch][fixmatch]; [Noisy Student][noisystudent]).
- After: Add: pose-based WLASL-100: pseudo-labelling within about 1.5 points of supervised at every labelled share, mostly near chance below 25% labels, no seeds ([Algafri 2025][algafri], Table 1; arXiv 2504.16640 is the same source as `[algafri]`).
- Basis: review/R.md 4

#### R-12: Evidence

- Before: **PUB** ([MS-CLR][msclr]).
- After: **PUB** (NTU-60): contrastive pretraining over several skeleton formats of the same video with per-format linear heads averaged at test; ensemble 83.0 to 93.2 X-Sub in its component table ([MS-CLR][msclr]). Needs several estimators at inference.
- Basis: review/R.md 4

#### R-13: Evidence

- Before: **ABL**: +13 points on MSASL100 from pretraining, 40% mask best ([SignBERT+][signbertp]); tube masks +3.6 ([Skeleton2vec][skeleton2vec]); multi-stream masking ([SHuBERT][shubert]).
- After: **PUB**. Replace "+13 points on MSASL100" with: +6.7 top-1 on MS-ASL100 and +9.1 on MS-ASL1000 from pretraining, 40% mask best ([SignBERT+][signbertp]); the 12.9-point figure is the whole method over SignBERT on MS-ASL1000; masked pretraining gave 91.3 vs 91.2 on INCLUDE ([OpenHands SSL][openhandsssl], Table 5).
- Basis: label ABL->PUB

#### R-14: Evidence

- Before: **ABL**: extreme views alone 71.3 vs 75.0; combined 78.9 ([AimCLR][aimclr]); geometric-only views gave no sign gain ([OpenHands SSL][openhandsssl]).
- After: Extreme views alone 71.3 vs normal only 75.0; both 77.4; 78.9 with EADM and NNM (three-stream, NTU-60 xsub) ([AimCLR][aimclr]).
- Basis: review/R.md 4

#### R-15: Evidence

- Before: **ABL**: NTU→ETRI 59.1 vs ERM 54.9 ([Recover-and-resample][rnr]).
- After: **PUB**: ST-Cubism (whole-method jigsaw pretext) 59.1 vs ERM 54.9 on NTU→ETRI; ERM std 0.8 over 10 runs ([Recover-and-resample][rnr]).
- Basis: label ABL->PUB

#### R-16: Evidence

- Before: **PUB** general method ([domain randomisation][domrand]).
- After: **PUB** (general method, robot RGB); **SPEC** for detector-noise randomisation.
- Basis: label PUB->PUB/SPEC

#### R-17: Evidence

- Before: **SPEC**.
- After: **PUB** (vision): multiple augmentation samples per image lower test error (arXiv 2105.13343; 1901.09335).
- Basis: label SPEC->PUB

#### R-19: Evidence

- Before: **ABL**: BLEU-4 2.17→2.43 ([Železný 2025][zelezny]).
- After: **PUB**: BLEU-4 2.17 to 2.43, B-1 17.47 to 16.91, best of three seeds, translation ([Železný 2025][zelezny]).
- Basis: label ABL->PUB

#### R-21: Evidence

- Before: **SPEC**.
- After: **PRAC** (detection practice: augmentation switched off late in training).
- Basis: label SPEC->PRAC

#### R-23: Evidence

- Before: **ABL**: 56.3 vs 54.4 cross-dataset ([Recover-and-resample][rnr]; [HiCLR][hiclr]).
- After: **SPEC** for the schedule. HiCLR trains parallel branches of growing augmentation sets with a consistency loss (no schedule over epochs); [BA,NA,Mask] 56.7 alone vs 77.6 hierarchical on NTU-60; HiCLR averages 56.3 vs ERM 54.4 across the benchmark but 54.0 vs 54.9 on NTU→ETRI.
- Basis: label ABL->SPEC (verifier said PUB; reviewer resolved to SPEC)

### (b) New rows (append to the family table)

**R-25** (proposed as R-new-1, `ideas/R.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| R-25 | Round-trip-only control arm | both | Passes clips through the SMPL-X fit and readback **without** an edit, and trains on them at some probability. Every SX-augmentation ablation includes this arm as its control. | Every SX edit also applies the round trip, which smooths fingers and changes noise like a refiner (E-07). Without this arm, a gain or loss from an edit cannot be told apart from the round trip's own effect, and the model can learn "round-trip look" as a nuisance shared by all augmented copies. | **SPEC**. | None (no pose change beyond fit error). Gate: reject clips whose fit residual exceeds the checker's residual limit, as for any SX edit. | SX (identity) + TR | low |

- Not a duplicate of: E-07 refiner in the loop (it applies generic smoothing filters, not the SMPL-X fit and readback); E-28 render and re-extract (it reruns MediaPipe on a render, a different and costlier channel); R-20 (it removes the round-trip look adversarially; R-new-1 exposes and controls for it). - *
- Reviewer: ACCEPT: an experimental control rather than an augmentation; highest value per hour (protects every SX ablation).

**R-26** (proposed as R-new-3, `ideas/R.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| R-26 | Online small-loss rejection with per-operator audit | both | During training, drops each step's augmented copies whose loss falls in the top q% (q 5–10) **for their operator**, and logs per operator and per class how often each is dropped. | Catches label-changing draws that no static gate anticipated, at the moment they occur. The log turns training into a running label-safety audit: an operator dropped far more often for some classes is evidence for the mirror blacklist, cyclic allow-lists and R-24 marks. | **SPEC**. Nearest idea: small-loss sample selection for noisy labels (Co-teaching, Han et al. 2018; not opened in this pass). | It drops genuinely hard but valid samples, the same risk as R-02. Apply only after warm-up (about 20% of epochs); never drop unaugmented real clips; cap q. | TR | low |

- Not a duplicate of: L-10 worst-of-k (keeps the highest-loss draw that passes the checker, the opposite selection); L-04 adversarial policy (changes operator probabilities, keeps all samples); R-02 (offline, teacher-based, generated data only). - *
- Reviewer: ACCEPT the logging mode (q = 0) only; dropping top-q% loss samples (q > 0) stays REVISE (conflicts with R-02, L-04, L-10).

**R-27** (proposed as R-new-4, `ideas/R.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| R-27 | Plausibility-energy-weighted loss | both | Replaces R-01's accept/reject with a per-sample loss weight that decreases smoothly with the plausibility energy from `generation/plausibility.py` (or the checker's exceedance count). | The kinematic checker flags about 10% of held-out **real** frames, so a hard gate discards realistic hard samples. A soft weight keeps borderline samples at reduced weight and still suppresses clear failures. | **SPEC**. | None beyond R-01's. Hard-reject only above an energy that real clips almost never reach (for example, the 99.5th percentile on held-out real clips). | TR + generate-check-fix loop | low |

- Not a duplicate of: R-01 (binary gate); Y-05 physics plausibility gate (accept/reject by tracking error); M-18 (weights by augmentation magnitude, not by measured plausibility). - *
- Reviewer: ACCEPT: confirm the plausibility energy can be computed per clip before building (checker flags 10.05% of held-out real frames).

**R-28** (proposed as R-new-9, `ideas/R.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| R-28 | Worst-group training over signers or views | both | Groups training clips by signer (SLR) or by camera view and age group (ADL) and minimises the worst group's loss (group DRO), or up-weights groups by their running loss. | Average-loss training fits the common signers and framings. Held-out-signer accuracy is limited by atypical signers, such as unusual framing, left-handedness or elderly ETRI subjects. Group weighting targets them directly, and augmentation can be weighted toward the worst groups' styles. | **PUB** general method (group DRO, Sagawa et al. 2020; not opened in this pass). SPEC for pose. | Groups with only a few clips get noisy weights. Floor the group size, smooth the weights, and cap the up-weighting at about 3×. | TR (sampler + loss) | low |

- Not a duplicate of: L-14 held-out-signer meta-learning (tunes augmentation parameters, not sample weights); M-13 confusable-pair weighted loss (weights classes, not signers or views); R-18 (weights classes by frequency). - *
- Reviewer: ACCEPT: report worst-signer accuracy next to the average.

**R-29** (proposed as CROSS-new-7, `ideas/CROSS.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| R-29 | Shared test-time sensitivity atlas | both | One sweep, three seeds: every label-safe chain operator (and every candidate operator once implemented) at 3–5 magnitudes, applied to the held-out-signer (SLR) or cross-subject and cross-view (ETRI) test sets of trained models. It stores the per-class accuracy drop with CIs. Consumers: operator probabilities (L-new-1); face exclusion list (N-new-4); R-24's "accuracy drop when the channel is lost" check; magnitude caps (largest magnitude whose drop stays within noise on a defining channel); mirror-blacklist candidates (per-class drop under G-22); CROSS-new-10's axis choice. | At least four family agents proposed parts of this separately (L-new-1, N-new-4, R-24, most Part 1 "cheapest tests"). Run separately, they repeat the same evaluation with different checkpoints and baselines, and their results cannot be compared. One atlas costs only inference and becomes the shared prior for every later training ablation. | **SPEC**: evaluation design. | Test-time only, so no label risk. Interpretation caveat: on a free channel, a large drop suggests training with the edit will help; on a defining channel, a drop is the desired behaviour and sets a cap, not a target. The atlas must store which channels each operator touches, so the two are never mixed up. | TR: analysis script over the chain's operators; output table per model, operator, magnitude and class | low |

- Not a duplicate of: L-new-1 and N-new-4 (single consumers of the same measurement); open gap 1 (training ablations, which the atlas orders but does not replace)
- Reviewer: ACCEPT: consolidates L-new-1, N-new-4 and R-24's check; inference-only, no label risk.

**R-30** (proposed as CROSS-new-8, `ideas/CROSS.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| R-30 | Gate stack calibrated on real round-trip clips | both | Orders the proposed gates into one stack. Hard rejects come first: joint limits and penetration (Y-07); contact graph (CROSS-new-2); handshape signature (H-03, H-new-5); phonology consistency (R-03); seam gate (Q-new-6); balance (Y-new-1). Then multiplicative soft weights: density ratio (Z-new-4), plausibility energy (R-new-4), teacher posterior (R-02 with R-new-2), novelty band (Z-new-3). Each threshold is set so that **unedited round-trip real clips** (R-new-1) pass every hard gate at ≥ 98% and get a mean soft weight of 1.0. Logs per-gate rejection by operator, class and signer. | About twelve gates are proposed across R, Z, Q, Y, P and H, each with its own threshold. Stacked, their false rejects compound, and they bias the kept set toward prototypical clips. Teacher and novelty gates in particular drop atypical signers, which are exactly what augmentation should add. Open gap 6 calibrates only R-03 against unaugmented re-fits; this extends that rule to every gate and to the stack as a whole. | **SPEC**. Teacher filtering is PUB per R-02's sources. | This is itself the gate. Risk is over-rejection, which the calibration targets. | Generate-check-fix checker + TR weighting; calibration script over the R-new-1 cache | med |

- Not a duplicate of: R-01 (one checker); L-new-8 (holds the rejection rate on *augmented* clips at a target, without calibrating on real clips); R-new-3 (online loss-based rejection)
- Reviewer: ACCEPT (minor revise): say which weight normalisation wins over Z-new-4's self-normalised weights.

**R-31** (proposed as CROSS-new-13, `ideas/CROSS.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| R-31 | Round-trip-anchored consistency | both | Each training example enters the batch as three views: raw MediaPipe, its unedited round-trip readback (R-new-1), and an edited readback. The consistency term pairs **edited with round-trip twin**, which isolates the edit. A separate, weaker term pairs raw with round-trip twin, closing the round-trip gap; M-new-5's convex mixing is an alternative to this term. | R-08 pairs the raw clip with its edited twin, so its loss mixes two shifts: the edit, and the round trip itself. E.md reports that MediaPipe's own bones vary 2–15% in length within a clip while the round trip removes that error. Raw-to-edited consistency therefore also teaches invariance to round-trip artefacts, or lets "clean = augmented" become a feature. Anchoring on the round-trip twin separates the two and gives one knob for each. | **SPEC**; R-08 is PUB in the glossary. Prior-art search not done (budget). | None: no label change. | TR batch composer (R-17's repeated augmentation with fixed roles) + R-new-1 cache | low |

- Not a duplicate of: R-08 (raw↔edited only); R-new-1 (control arm, no loss); M-new-5 and X-new-2 (data mixing without a consistency loss)
- Reviewer: ACCEPT (minor revise): add A-new-6 to Not a duplicate of; prior-art check still open.

## X. Cross-dataset, cross-lingual and cross-format

### (a) Edits to existing entries

#### X-01: Evidence

- Before: **ABL**: ASL pretraining +14–24 points on Icelandic SL; multilingual training 1.41→28.86% on 849 classes ([Ingimundarson 2026][ingimundarson]).
- After: Add "frozen encoder" to the +14 to +24 range (unfrozen: +2.6 to +9.1, Table 6); keep 1.41→28.86 (Table 7) and state it is a different framework (OpenHands SL-GCN) from the SPOTER pretraining result, with tiny test sets and no round trip tested ([Ingimundarson 2026][ingimundarson]). Do not attach "137/849" to the 28.86 model.
- Basis: review/X.md 4

#### X-02: Evidence

- Before: **PUB** (summary) ([Logos][logos]).
- After: **PUB**: RGB (MViTv2-S) co-training with per-dataset heads raised WLASL from 60.88 (separate training) to 66.82 (Logos + AUTSL + WLASL co-training; Table 2); heads not isolated against a single-head baseline; no pose test ([Logos][logos]). Drop "(summary)".
- Basis: review/X.md 4

#### X-07: Evidence

- Before: **PUB** (summary) ([SignVerse-2M][signverse]).
- After: **SPEC** as a recognition claim; resource note: SignVerse-2M (about 2M DWPose clips, 55+ sign languages) is described in its abstract as supporting text-to-pose generation and rendering only; no recognition or pretraining result; DWPose, not MediaPipe. Drop "(summary)".
- Basis: label PUB->SPEC; NOT_IN_SOURCE

#### X-09: Evidence

- Before: **PUB** ([UNIK][unik]); NTU→ETRI 25-class protocol ([ElderSim][eldersim]).
- After: Replace "25-class" with "25 NTU classes merged into 23 ETRI classes (ElderSim's own split; NTU-only 46.9% ST-GCN, +2.8 with synthetic data added; no ETRI fine-tuning)"; state that UNIK pretrains on Posetics (Kinetics poses) and transfers to Smarthome, Penn Action and NTU-60/120, ETRI not tested. Use UNIK numbers only after someone checks them against the PDF.
- Basis: review/X.md 4

#### X-11: Evidence

- Before: **SPEC**; generated data did not help on a large gesture set ([Rios 2025][rioshs]).
- After: Keep **SPEC** for landmarks; add the RGB result: HaGRID-trained generator pretraining lifted RWTH handshapes 80.62→85.15 (Table 7); on HaGRID itself no generated-data variant beat real-only 91.08 (Table 5, Sec 5.2.1) ([Rios 2025][rioshs]). Removes the one-sided "did not help" wording.
- Basis: review/X.md 4 (label is a human decision)

### (b) New rows (append to the family table)

**X-12** (proposed as X-new-2, `ideas/X.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| X-12 | Round-trip signature balancing | both | Whenever external data is round-tripped, also round-trips a matched share of the target training clips (unedited) and trains on both raw and round-tripped target copies. At test, optionally round-trip the test clips too and report both. | The round trip leaves its own signature (smoothed hands, depth-gap errors, fitted proportions). If only foreign or converted clips carry it, the signature becomes a source-ID cue, and the model learns to down-weight round-tripped motion; if only training data carries it, there is a train/test gap. Balancing breaks the confound at near-zero cost. | **SPEC**. | None: unedited clips keep their labels. Gate: none needed beyond the existing round-trip quality checks. | round trip + TR (sampler) | low |

- Not a duplicate of: R-07: separate normalisation or a domain token for synthetic batches, which keeps the domains apart; this mixes the round-trip signature into both domains so it stops being a cue. - R-08: consistency between a clip and its *edited* twin; this uses unedited round-tripped copies and needs no loss
- Reviewer: ACCEPT: SPEC label is honest; cheap no-training test.

**X-13** (proposed as X-new-6, `ideas/X.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| X-13 | Partial-taxonomy bridge for ADL corpora | ADL | Trains ETRI together with NTU-120 and Toyota Smarthome using three output groups: a shared head for activities that a reviewed mapping says are the same across datasets, per-dataset heads for the rest, and a shared coarse head (posture: sitting, standing, lying; body region of the hands) that every dataset can supervise. | ETRI shares only part of its 55 classes with any public set. Class matching alone wastes the unmatched data; separate heads alone waste the matched supervision. A coarse posture and hand-region head lets all three datasets supervise the body features that ETRI's elderly sit, stand and lie classes depend on. | **SPEC**. Per-dataset heads with co-training are PUB in RGB sign recognition ([Logos]). | Low: no clip is relabelled to a fine class it was not given. Gate: the shared fine head uses only the person-reviewed mapping; coarse labels come from each dataset's class definitions, checked against the SMPL-X fit (hips height for sitting/lying). | EXT + TR | med |

- Not a duplicate of: X-09: class-matched pretraining; this trains jointly with shared, per-dataset and coarse heads and uses the unmatched classes. - X-02: per-language heads for signs; this adds the shared coarse head that is the point of the idea
- Reviewer: ACCEPT: per-dataset heads evidence is RGB sign recognition only.

## Cross-family and prose outside the tables

### (a) Edits to existing entries

#### What to try first (SLR row 7) and G-22: Prose outside the table

- After: "normalisation is worth 7 points on MediaPipe input": review/CROSS.md reads De Coster Table 3 as MediaPipe 2D 48.15 vs 40.01 = 8.1 points; review/F.md endorses the verifier's 7.1. Resolve before editing (see Needs a human decision).
- Basis: reviewers disagree

#### Anti-pattern row "Generated motion at near-full data": Known anti-patterns table

- After: Rename to "Generated motion at low data": Dong 2026's loss (BlockGCN 86.70→86.05) is at 15% real data; at 100% and 95% real data HumanAct12 gains for all four backbones (+1.1 to +5.6) (Tables II, III).
- Basis: review/CROSS.md 4

#### Anti-pattern row quoting 80.91 vs 80.62: Known anti-patterns table

- After: Add: ReACGAN pretraining in the same table reached 85.34 (Table 5) ([Rios 2025][rioshs]).
- Basis: review/X.md 4

#### What to try first (SLR row 12): Prose outside the table

- After: T-06 is not supported by Kvanchiani as an expand-only shift (the source shifts inward on trimmed WLASL/AUTSL; -0.31 within noise).
- Basis: review/T.md, review/Q.md
