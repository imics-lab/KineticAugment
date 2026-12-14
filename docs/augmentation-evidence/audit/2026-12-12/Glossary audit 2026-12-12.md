# Glossary audit 2026-12-12

Audit of the [week-6 augmentation glossary](<../../reports/Ambitious SLR and ADL augmentation glossary.md>) (351 entries, 20 families), run with the prompts in [`Glossary_Audit_Prompt.md`](../../Glossary_Audit_Prompt.md). For each entry the pass checked the cited sources, judged whether the augmentation improves recognition, critiqued the speculative entries and proposed new ones. Every result was then checked by an adversarial reviewer. This report keeps only results the reviewers confirmed. Where a verifier and a reviewer disagree and the reviewer did not settle it, the item is in section 7. The proposed glossary edits are in [`glossary_patch.md`](glossary_patch.md). The glossary itself has not been changed.

Inputs: `verify/` (30 shards: JSON and summary), `ideas/` (20 family files plus `CROSS.md`), `review/` (20 family reviews plus `CROSS.md`).

## 1. Summary

**Coverage.** All 351 entries were checked, in 30 verification shards. Families over 15 entries were split in two: D, E, G, M, N, O, P, R, T, Z. Every family has its verify, ideas and review files, and so does the cross-family pass (`ideas/CROSS.md`, `review/CROSS.md`). Gaps:
- `ledger.md` is listed in this folder's `index.md` but does not exist. The per-shard run status is therefore not recorded.
- The reviewers report that the verifier's Step C (the search for newer evidence) was not run for family A, shard T1 (T-01 to T-12) and family Q.
- The cross-family idea agent ran with no web-search budget left, so all of its ideas are labelled SPEC.
- Several reviewers could not extract text from large PDFs. Each review lists these under "Not done" or "What I could not check".

**Citation verdicts.** 353 citations in total.

| Verdict | Verifier | After review |
|---|---:|---:|
| SUPPORTED | 168 | 170 |
| PARTLY_SUPPORTED | 150 | 151 |
| UNREACHABLE | 24 | 19 |
| NOT_IN_SOURCE | 8 | 8 |
| WRONG_SOURCE | 3 | 3 |
| CONTRADICTED | 0 | 2 |

How the review changed the counts:
- Five UNREACHABLE citations were opened by reviewers. In H-03 and H-06, `demeijer` is Ormel et al. 2017 (now PARTLY). H-03's `keane` is a 2013 talk abstract (PARTLY). H-11's `poizner` was read from its abstract (SUPPORTED). T-01's `fischer99` was read through Europe PMC (SUPPORTED).
- Two PARTLY_SUPPORTED verdicts became CONTRADICTED. In T-06, Kvanchiani shifts boundaries inward only on trimmed WLASL and AUTSL, the opposite of the glossary's "expand-only" reading. In P-03, Tyrone & Mauk 2012 Table 1 shows lateral shifts in both directions, against the glossary's "one-sided, never outward".
- One upgrade, PARTLY to SUPPORTED, is left to a person: L-06. The citation supports the narrow claim only.
- Outside the entry tables, the anti-pattern row "Generated motion at near-full data" (Dong 2026) is contradicted by its own source. The loss it reports is at 15% real data.
- No reviewer found an invented number in the verification files. One number in an ideas file is probably derived rather than read: Q's "87.00", taken from the glossary's -0.31. One snippet-only number set is unconfirmed: MoGloss under X-07. Neither is used below.

**Evidence labels.** The verifiers proposed 39 changes to the main label (6 upgrades, 33 downgrades) and 8 qualifier-only changes. After review:
- **10 upgrades confirmed:**
  - to ABL: L-04 (vision), M-06, R-06 (the cap only);
  - SPEC to PUB, for vision or another task: L-10, L-13, L-14, M-17, Q-08, R-17;
  - SPEC to PRAC: R-21.
- **30 downgrades confirmed:**
  - ABL to PUB: A-05, D-02, D-10, D-15, D-17, E-03, E-20, E-23, E-29, F-06, G-02, G-04, G-05, R-13, R-15, R-19;
  - PUB to SPEC: D-03, D-04, E-18, O-03, O-07, P-13, S-04, S-05, X-07, Y-09;
  - other: G-14 PRAC to SPEC; G-20 ABL to SPEC; R-23 ABL to SPEC (no cited source tests a schedule); R-16 PUB split into PUB (method) and SPEC (detector noise).
- **Left to a person (section 7):** E-28, M-09, X-11, D-13 (upgrades the reviewers did not accept or could not check) and G-03, D-12, Z-23, N-18, T-03, Z-09.
- **Kept:** D-07 stays PRAC (the reviewer overrode the verifier's SPEC) and M-08 keeps "PRAC; PUB".

**works_verdict counts** (verifier): UNTESTED 243, WORKS_ELSEWHERE 58, WORKS 21, MIXED 17, WITHIN_NOISE 11, HURTS 1. The review leaves:
- **WORKS:** 11 confirmed (G-01, M-03, M-04, R-04, R-05, T-01, T-07, T-11, X-01, Z-07, Z-14). Two were not re-checked (M-05, M-07). Eight are contested (E-28, G-13, G-19, K-02, R-13, T-08, T-09, Z-01).
- **HURTS:** the only one, H-08, is contested. The reviewer reads it as MIXED: a translation result that does not test palm rotation.
- **Other contested verdicts:** G-08, F-11, N-13, N-18, O-17, O-18, Q-01, R-09.

Most of the glossary is untested for recognition. That is normal for SPEC entries, but it also holds for many PUB entries.

**Unreachable sources after review (19):**
- E-03 and E-09: `cormier`
- M-08: `skim`
- N-03: `wilburpatschke`
- N-05 and N-06: `veinberg`
- N-16: `liddell`
- P-15, P-20 and P-24: `mccaskill`
- P-20: `crasborn`
- P-21: `ritl2`
- P-22: `l2tax`
- P-23: `tm10`
- P-24 and P-27: `lucas02`
- Q-03: `walshpdf`. The Q reviewer read it with a crude PDF extractor and calls it "unread layout".
- T-16: `rathmann`. The link is in fact van Boven 2018.
- T-22: `alkhazraji`

**New ideas.** 156 proposed: 142 by the family agents and 14 cross-family. Reviewers accepted 55, asked for revision on 92 and rejected 9. The 55 accepted ideas give 53 proposed new rows; one becomes a variant of Y-04 and one belongs in the test plan.

**Patch.** [`glossary_patch.md`](glossary_patch.md) holds 213 field-level edits to existing entries and prose, and 53 new rows. The verifiers wrote 166 replacement Evidence cells. Only those that a reviewer checked and endorsed are in the patch. The rest remain in `verify/*.json` for a person to review.

## 2. Corrections

These entries had evidence that was wrong or overstated. Each line gives the corrected claim and where it is in the source. Exact replacement text is in the patch.

| Entry | What was wrong | Corrected claim and location |
|---|---|---|
| G-03 | "a few degrees" of pitch cited to the tolerance report | The report says there is no pitch data and recommends ±5°. The code uses ±6°. Nearest published evidence: CV-MIM Table 8 (elevation ±30° inside a camera augmentation, Penn Action 90.75→91.75, NTU 54.50→56.50, pitch not isolated). |
| G-02 | ".14→.43" read as a wide-yaw effect | NGT200 Table 6: the gain comes from adding avatar signer data in 3 views. One avatar front view gives .27. Watkins: 0° vs 45° not significant for BSL signers and learners, 90° worse. |
| G-04, G-05 | ABL for the camera sampler | ElderSim Table 4: ST-GCN cross-view 77.88→80.84 from the whole synthetic set, not the camera layout. G-04's layout is a semicircle at two heights, not a circle. |
| G-19 | Zuo 2024 cited as pitch/roll evidence | It is the Spoken2Sign yaw result already under G-01. Remaining evidence: PYSKL Table 3 (3-axis, NTU-120, pre-normalised, +0.4 to +1.2). |
| G-20 | ABL for a view augmentation | VA-LSTM Table 4 tests the canonicaliser, not an augmentation sampler. |
| G-14 | PRAC | `SpatialAffineCone` is defined but enabled in no config. |
| G-08 | GISLR2 range | 0.8-1.3 (code default). Henkel cfg_2 is 0.7-1.3 and cfg_1 is 0.8-1.2. |
| F-01 | "worst" corruption dropped by the verifier | TAGN Table 1: horizontal crop 118.08 mm MPJPE is the worst of six corruptions (a lifting result). |
| F-06 | ABL-adjacent | De Coster Table 2: MediaPipe 3D vs 2D gives test 45.26 vs 45.70. The z channel adds nothing. |
| F-05 | Dead docs link; handedness convention | The legacy Hands and current Tasks docs give opposite handedness conventions for unmirrored images. |
| B-05 | "13.06→22.04" read as a gain | These are the zero-shot and trained columns of one row in SignNet-1M Table 5. The real comparison: identity editing 22.04 vs scene editing 12.53 BLEU-4 (RGB translation). |
| B-01 | "numbers not extracted" | Recover-and-resample App. A4 Table 18: bone scaling 54.0 vs ERM 54.4, no gain. |
| K-02 | "ABL as K-01" | Only SPOTER Table 6 (61.24 vs 58.97, one split) applies. Železný's per-joint form is different. |
| K-04 | "spread 11-59 mm" | Vertical placement SD 10.8-59.3 mm for WONDER, 6 signers (Tyrone & Mauk 2010, Table 1). |
| K-06 | "swivel parameter already exists in `arm_ik.py`" | It does not. `two_bone_ik` keeps the current swivel plane. |
| H-03, H-06 | "selected fingers resist", "spread coarticulation in NGT" | Ormel et al. 2017 (abstract): thumb state is predicted by the neighbouring signs and by finger spread. Spread is a predictor, not shown to coarticulate. The `keane` link is a 2013 talk abstract, not the 2015 paper. |
| H-05 | DIP/PIP ratios | 0.77/0.75/0.57 are Mentzel 2011 glove regressions compiled in PeerJ 14051 Table 1. The paper's own slopes differ (0.52-0.80), and the linear model fails for a passively extended DIP. |
| H-07 | "0.48-0.86" coupling | Jerde 2003 shows assimilation (r +0.65 to +0.86) and dissimilation (r -0.48) in 4 interpreters. |
| H-08 | HURTS from Železný | Translation BLEU, one run: B-1 17.47→16.05, B-4 flat. It rotates the arm chain about the wrist keypoint, not the palm. |
| H-10, P-09 | "L2 review" | The DOI is Rosen 2004, "Beginning L2 production errors in ASL lexical phonology". It does not cite Mirus (WRONG_SOURCE for P-09). |
| N-04 | "draws the brows together" | Weast 2008: brow lowering (up to -30%), not furrowing. |
| N-10 | blink-cheek entanglement cited to `blinkent` | Not in the source (webcam blendshape regression). Delete the clause. |
| N-13 | "mouth +7.7" | arXiv 2507.20884 Table 1: CSN 80.5→88.2, MViT 84.0→86.4 (not significant). RGB, 12 DGS glosses. Input ablation, not augmentation. |
| N-14 | mouthing amplitude varies between signers | Proctor and Cormier 2022: variation is in whether verbs are mouthed, not amplitude or timing. |
| N-15 | "50-80% in LSF" | The figure is for Dutch, British and Swedish sign languages (Crasborn et al. 2008, as cited in PMC8185165). |
| P-03 | "never outward, one-sided" | CONTRADICTED. Tyrone & Mauk 2012 Table 1: lateral shifts go both ways (KNOW 42 mm right, FATHER 53 mm left). |
| P-13 | Becker 2022 cited for weak freeze | Not in the source. No source found, so SPEC. |
| P-14 | URL pointed to Neidle 2023 | Tamminga et al., PWPL 25(2) art. 15: weak-hand lowering was not supported as a path to one-handedness. |
| P-23 | Wilbur 2009 cited for lowering, undershoot and midline drift | The paper supports only rate-duration effects (NOT_IN_SOURCE). |
| T-06 | Kvanchiani cited for "expand-only, never shrink" | CONTRADICTED. Sec 5.2 and Limitations: [-5, 0] on trimmed WLASL/AUTSL moves boundaries inward only. Table 3: -0.31 when removed, RGB, within noise. |
| T-07 | crop range | Recover-and-resample Table 1: crop-resize 56.0 vs ERM 54.4, NTU→ETRI 57.5 vs 54.9. Table 16: [0.7, 1.0] beat [0.3, 1.0] (60.1 vs 58.2). |
| T-08 | "55.7 unexplained" | Table 1 gives 55.4 vs 54.4 (ERM std 0.8, Table 19). 55.7 in Table 4 is a different condition. |
| T-12 | NTU class list "not in source" | The reverse-pair classes are listed in Xin 2024 Sec 4.3 (A8/A9, A14-A21). |
| T-16 | "Rathmann" link | The PDF is van Boven 2018 (NGT). The reduplication claim is unchecked. |
| Q-07 | "24.7%", baseline | Zuo 2024 Table 5: dev WER 49.1→24.4 (48.4→24.4 test) against pseudo-GT plus background (pseudo-GT alone 62.9). |
| Q-03 | "mixed with real it hurt" | Walsh: mixing did not help (test 10.73 vs 11.32; dev 11.37 vs 11.13). |
| M-02 | "removing CutMix and MixUp cost 1.23" | Kvanchiani Table 3: 1.89 (85.42 vs 87.31). 1.23 is the basic image augmentations. |
| M-06 | PUB | Ta-CNN Tables 3-5: SkeletonMix α = 1/16 Ta-CNN 82.1→82.4, HCN 75.1→78.2; at α = 1 it drops to 75.7. |
| M-18 | ECE 2.78 for Soft Augmentation | 2.78 is SA plus RandAugment. SA alone is 3.17 (Table 7). |
| D-02 | ABL | SHARDeg Tables 3 and 7: test-time degradation of a clean-trained model (55.3% uniform vs 16.3% one block at 90% drop). No training ablation. |
| D-03, D-04 | PUB | Pu 2023 gives blur recall only, with no speed link. The MediaPipe Hands paper reports no hand-face failure rate. |
| D-07 | PRAC | Listed in the winner's config, but the released `SpatialMask.apply` returns its input unmasked. |
| D-09 | mask counts | One mask of 20-40%, two of 10-20% or four of 5-10%. |
| D-10 | two sources | `mathe25` and `sensors25occ` are one paper (WRONG_SOURCE). Leg drop hurt PKU single-view 0.95→0.85. |
| D-15 | ABL | arXiv 2603.10648 Table 6: +3.5 is STM on both views vs limited masking. Contiguity not isolated. |
| D (ideas) | "edge absence about 55% of hand-frames" | Re-run on the same 20 clips: 33% of hand-frames are never-detected slots. Among detected hands, lead 17.1%, trail 16.2%, interior 3.8%. |
| E-01 | — | Woods & Rana Table 10: noise up to 0.256 had no clear effect on WLASL-alt. |
| E-05 | domain unstated | 3D lifting on Human3.6M-C, MPJPE 100.50→92.94. |
| E-18, E-20, E-23, E-29 | ABL/PUB | No recognition test with landmark input. E-20 is test-time degradation; E-23 and E-29 are RGB bundles (4.06 with CutMix/MixUp). |
| E-24 | "with a loss on clean data" | AP does not drop on clean video (0.935→0.952). Overall gait accuracy falls 42.35→40.35. The 48.2→32.3 figure is the normal-walking scenario only. |
| E-28 | "no study measures the gain" | NGT200 Table 6 does: .14→.43, from added avatar signer and views. |
| E-22 | KGS-GCN as prior art | Not supported by its abstract. |
| A-05 | ABL, "activity classification" | Stroke GAN abstract: reaching-task classification 63.1→80.2% with cGAN data. Not a hemiparesis edit. |
| A-07 | — | Feasibility only; accuracy measured on the synthetic set. |
| O-03, O-07 | PUB | No recognition result. InterAct and HOI-Swap are precedents only. |
| O-10 | "GEARS animates static grasps" | GEARS synthesises hand-object motion and uses static grasps to augment its own training data. |
| O-18 | detail questioned by verifier | ST-VGCN Sec 3.3.5 confirms random position, class and confidence. Table 7: 58.7→95.8 under attack, clean 96.1→95.8. |
| O-20 | "fail on thin objects" | Not in ContactOpt. It allows 2 mm interpenetration (Sec 3.3) and struggles with multi-grasp shapes (Sec 4.2.2). |
| O (ideas) | SiMDex handedness claim; ageing-aperture claim; unnamed thesis | Unverified. Do not use. |
| S-08 | "0.04 to 1.5 points" | arXiv 2404.05490 Table 5: 0.06 to 1.89 (0.06-0.44 at 80/10/10, 1.26-1.89 at 50/20/30). |
| S-04, S-05 | PUB | Generators only; no recognition use. |
| S-01, S-02, S-03, S-07 | — | ETRI-Activity3D was filmed in one apartment. These entries can only help cross-home. |
| Y-02 | "93-99% over 5-10 s" | PHC Table 4: above 90% within 10 s. No push experiments. |
| Y-04 | "78-94%" | PhysDiff Tables 1-3: physics error down 79-95%. |
| Y-09 | PUB | No recognition model. PPDA is an IMU-HAR counter-example. |
| Y (ideas) | "stand-up 1.5-2.5 s" from PMC4293702 | Not in that source (a five-repetition strength test). |
| Z-01 | "+2.84 to +3.32" | ElderSim Table 6: ST-GCN +2.84, VA-CNN +3.32. VA-CNN cross-view is +0.28 and cross-subject +0.22 (Tables 3-4). |
| Z-04 | "renoises and rejects outliers" | Dong 2026 Eq. 5: samples 5× and keeps samples within feature distance τ of the source. |
| Z-06 | "+20 to +23 few-shot" | KineMIC Tables 1-2: plain pretrained MDM 83.9 against 86.2. The gain is mostly the prior (63.1→83.9), on 3 classes. |
| Z-14 | — | 0.14→0.43 is from +3 avatar views. One avatar front view gives 0.27. |
| L-04 | "no skeleton version" | Nakamura and Jing (IEEE Access, abstract): skeleton SLR adversarial augmentation +0.58, within noise. |
| L-05 | — | Recover-and-resample Table 1: ADA 54.7 vs ERM 54.4, per setting -1.3 to +1.4. |
| L-11 | "by gradients" | ActCLR uses a static-anchor contrast with gradient weighting. SSL only (Table 7). |
| R-01 | IMUGPT 2.0 clause | +4.3% and +4.1% relative macro-F1 on 2 of 5 IMU datasets, none on 3. The 50% saving is a separate stopping rule. |
| R-13 | "+13 points on MSASL100" | SignBERT+: +6.7 (MS-ASL100) and +9.1 (MS-ASL1000) from pretraining. OpenHands SSL Table 5: masked pretraining 91.3 vs 91.2 on INCLUDE. |
| R-23 | ABL curriculum | HiCLR's growing augmentation is a set of parallel branches, not a schedule over epochs. No source tests a schedule. |
| R-09 | "SSLR" called new evidence | arXiv 2504.16640 is the glossary's own `[algafri]`. Its Table 1 is near chance at low label shares, with no seeds. |
| R-03 | "19% flexion error" | Not in any source found. Sem-Lex gives flexion 0.81 top-1. |
| X-07 | PUB | SignVerse-2M is a DWPose corpus. It reports no recognition or pretraining result (NOT_IN_SOURCE). |
| X-01 | "+14 to +24" | Frozen-encoder column only (Ingimundarson Table 6). Unfrozen: +2.6 to +9.1. |
| X-02 | — | Logos Table 2: WLASL 60.88 (separate) → 66.82 (co-training). Heads not isolated. |
| X-09 | "25-class" | 25 NTU classes merged into 23 ETRI classes (ElderSim's split). UNIK numbers unconfirmed. |
| X-11 | "did not help" | Rios 2025: RWTH handshapes 80.62→85.15 (Table 7); no gain on HaGRID itself (Table 5). RGB. |
| Anti-patterns | "Generated motion at near-full data" | Dong 2026's loss is at 15% real data. At 95-100% real data, HumanAct12 gains for all four backbones (+1.1 to +5.6). |

## 3. What works

The bar is the shared one: training with the augmentation improved held-out recognition beyond noise, which is about 1 point on 100-class sign benchmarks. The ranking is by how close the evidence is to this project's classifier (pose or landmark input, sign or ADL data, a real with/without arm), then by effect size and replication.

### 3a. Reviewer-confirmed WORKS

| Rank | Entry | Best evidence | Task, data, model | Where |
|---:|---|---|---|---|
| 1 | R-04 Phonology auxiliary heads | +8.7 (SL-GCN 29.4→38.1) and +2.8 (Transformer) top-1, 4 seeds; Sem-Lex +2.0 overall, +6.0 at 4 examples | Pose isolated SLR, WLASL2000, Sem-Lex | [Kezar 2023](https://aclanthology.org/2023.eacl-main.200) Table 2; [Sem-Lex](https://arxiv.org/html/2310.00196v1) Table 6 |
| 2 | T-11 Recover-and-resample | NTU→ETRI 54.9→58.4, average +5.7 cross-dataset, 10 runs (ERM std 0.8) | Skeleton ADL cross-dataset | [Recover-and-resample](https://arxiv.org/html/2410.23641) Tables 1, 19 |
| 3 | Z-07 with R-05 Small label-conditioned generator, pretrain then fine-tune | DiSPLaY 88.3→97.3 and 92.8→95.5, INCLUDE-Mamba 81.9→85.0. The LSFB and INCLUDE-Transformer gains are within noise. No seeds reported. | Pose isolated SLR, MediaPipe keypoints | [HandCraft](https://arxiv.org/html/2508.14345) Tables 6-8 |
| 4 | T-07 Temporal crop-resize, ratio 0.7-1.0 | NTU→ETRI 57.5 vs 54.9, average 56.0 vs 54.4, 10 runs. **SLR warning:** Woods start trims of up to 32 frames -1.8. | Skeleton ADL cross-dataset | [Recover-and-resample](https://arxiv.org/html/2410.23641) Tables 1, 16; [Woods & Rana](https://pmc.ncbi.nlm.nih.gov/articles/PMC10672608) Table 14 |
| 5 | Z-14 Retargeted mocap avatars | Front view .14→.43 with 3 avatar views (one front view .27); 10 runs, one test signer | Pose SLR (MediaPipe, SL-GCN), NGT200. This is added data, not an edit (section 7). | [NGT200](https://arxiv.org/html/2409.15284v1) Table 6 |
| 6 | T-01 Uniform duration (IMPL) | -15.65 top-1 when removed (81.47 vs 65.82). The op is a resize to 48-74 frames and may partly be length normalisation. | Pose isolated SLR | [Laines 2023](https://arxiv.org/abs/2304.05403) Table 6 |
| 7 | X-01 Multilingual pretraining | Frozen encoder +14 to +24 (unfrozen +2.6 to +9.1); OpenHands 1.41→28.86. Tiny test sets, low-resource target. | Pose (MediaPipe) isolated SLR | [Ingimundarson 2026](https://arxiv.org/abs/2609.25862) Tables 6-7 |
| 8 | M-03 Body-part CutMix | ST-Mix 91.6 vs 89.9 | Supervised skeleton HAR, NTU-60 xsub (not sign or ETRI) | [Shap-Mix](https://arxiv.org/abs/2407.12312v1) Table 6 |
| 9 | M-04 Saliency-guided part mixing | Shapley guidance 77.9/80.8 vs random 76.3/80.0 | Long-tailed skeleton HAR, NTU-60 | [Shap-Mix](https://arxiv.org/abs/2407.12312v1) Table 8 |
| 10 | G-01 View yaw (IMPL) | ±20° 3D yaw +1.46 WLASL, +1.29 MSASL (single dev runs, just above noise). Xin: NTU-60 gains in 3 of 3 models. | Pose SLR (NLA-SLR-Keypoint); skeleton HAR | [Spoken2Sign](https://arxiv.org/abs/2401.04730) Table 7; [Xin 2024](https://www.mdpi.com/2079-9292/13/4/747) Table 2 |

Not re-checked by a reviewer (the verifier says WORKS):
- M-05 Rebalanced partial mixup: +2.5 X-sub / +2.1 X-view, long-tailed skeleton HAR.
- M-07 Skeleton-CutMix: "over 3%" on NTU and ETRI cross-age. This is abstract-level only, and the baseline is domain adaptation with labelled target data.

Contested WORKS (section 7):
- **E-28 and Z-14:** whether added avatar data counts as the augmentation.
- **G-13:** MIXED. Woods' replicated null against SPOTER's single split.
- **G-19:** WORKS_ELSEWHERE (3D HAR only).
- **K-02:** SPOTER only, one split.
- **R-13:** MIXED. Masked pretraining gave nothing on INCLUDE.
- **T-08, T-09:** +1.0 and +1.3 against an ERM std of 0.8.
- **Z-01:** only ST-GCN cross-view clears noise.

### 3b. WORKS_ELSEWHERE (gain on another task or modality)

All 58 verifier WORKS_ELSEWHERE entries are listed below, with the review status. The closest to this project are R-15 (ST-Cubism pretext, NTU→ETRI 59.1 vs 54.9, skeleton ADL), T-14 (temporal blur, NTU-60 skeleton) and D-11 (tube masking, SSL on NTU-60).

| ID | Name | What the evidence shows (task, data, model) | Best source and location | Review status |
|---|---|---|---|---|
| G-02 | Wide-yaw ablation arm | Multi-view synthetic data helps unseen-view recognition (pose-based NGT200 front .14 -> .43 for a novel signer; RGB NTU 90 deg 53.6 -> 69.0), but no study isolates wide yaw as an augmentation on landmarks for sign or ADL. The... | [ngt200](https://arxiv.org/html/2409.15284v1) Sec 4.2 (Table 4), Sec 5 (Table 6) | not contested |
| G-04 | Robot-height camera sampling | ST-GCN skeleton cross-view accuracy on ETRI rose 2.96 points with synthetic multi-view data, but the effect is of synthetic data (new bodies, motions and views together), not of the camera sampler. | [eldersim](https://ar5iv.labs.arxiv.org/html/2010.14742) Sec on KIST SynADL viewpoints; Table 4 (cross-view) | not contested |
| G-09 | Uncentre (IMPL) | Translation improved NTU-60 skeleton HAR in all three models; mixed on MSR Action3D; no sign-recognition ablation of shift found. | [gislr2](https://github.com/ffs333/2nd_place_GISLR) GISLR_utils/data.py, do_random_affine calls; best_CFG.txt | not contested |
| B-02 | Body-shape bank retargeting | RGB synthetic appearance diversity gives ~+1-2 points in SURREACT Table 5 (bundled, no shape isolation); BEDLAM gains are pose estimation. No skeleton recognition test. Closer to UNTESTED for skeleton. | [surreact](https://arxiv.org/pdf/1912.04070) Sec 3.1, Table 5 (Sec 4.2) | not contested |
| B-05 | Head and face proportions | Identity editing helps RGB sign translation (BLEU) in SignNet-1M Table 5; no landmark-space face-proportion test. | [signnet](https://arxiv.org/abs/2606.24361) Sec 3.3, Table 5, Sec 6.7 | not contested |
| N-13 | Lexical mouth protection (PART) | Gain from including mouth ROI (+7.7 CSN, +2.4 MViT n.s.) on 12-gloss DGS RGB; no skeleton test of mouth protection. | [how2sign](https://arxiv.org/pdf/2008.08143) Supplementary material (per search summary only) | reviewer: UNTESTED (input ablation) |
| N-18 | Upper-face transfer | RGB I3D on a Spanish ISLR dataset; no landmark upper-face transfer test. | [perea](https://link.springer.com/article/10.1007/s10209-024-01133-y) Abstract (search summary) | reviewer: UNTESTED (source unopened) |
| T-14 | Temporal Gaussian blur | Gains of +2.3, +6.8, +1.8 points on NTU-60 skeleton HAR (CNN, CNNLSTM, LSTM). Not sign or ETRI; no noise estimate seen. | [xin24](https://www.mdpi.com/2079-9292/13/4/747) Sec 3.3.2; Sec 4.3, Table 3 | not contested |
| Q-01 | Outer CutMix, same signer | Fingerspelling sequence recognition (Kaggle, pose), claimed important but unablated; not isolated-sign evidence. Strictly UNTESTED for isolated signs. | [henkel](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution) README, augmentations paragraph | reviewer: maybe UNTESTED (no ablation) |
| Q-02 | LLM-guided clip stitching | BLEU-4 gain on RGB translation, 3 seeds; no pose or isolated-sign test. | [robotka](https://arxiv.org/html/2606.11925) Tables 4,5 (main), Table 8 (sentence ablation), Table 7 (smoothing) | not contested |
| Q-03 | Skeleton stitching with filtered transitions | Pose-based translation BLEU gain with pretrain-then-finetune; mixing did not help. | [walsh](https://arxiv.org/html/2506.09643) Sec 3.1.1; Table 1a-1c; Sec 4.2.1 | not contested |
| Q-07 | Pseudo-segment window shift | Large WER drop on RGB continuous recognition; not pose, not isolated. | [zuo24](https://arxiv.org/abs/2401.05336v2) Sec 3.1 Sign Augmentation; Table 5, Table 7 | not contested |
| M-02 | Temporal CutMix | RGB sign video, transformer only: +1.89 top-1 for CutMix+MixUp together (not separable). No pose-based temporal CutMix result was opened. | [kvanchiani](https://arxiv.org/html/2412.11553v2) Table 3; Sec 5.2; Appendix Table 6 | not contested |
| M-09 | Same-class SMPL-X interpolation | RGB action recognition with synthetic-only training: +3.8 over the matched no-augmentation arm and +1.1 over additive noise (synthetic test set). | [surreact](https://arxiv.org/pdf/1912.04070) Sec 3.1; Table 5 and Table A.4 | label change waits on SURREACT Table A.4 |
| M-10 | Gloss-embedding mixup | WLASL2000 per-instance top-1 +1.25 (per-class +0.98): about one point, borderline against noise; model is RGB+keypoint fused, not landmark-only. | [nlaslr](https://arxiv.org/abs/2303.12080) Table 6; Sec 3 | not contested |
| M-11 | Language-aware label smoothing | WLASL2000 top-1 +1.22 per-instance (+1.39 per-class) on an RGB+heatmap fused model; near the 1-point noise band. | [nlaslr](https://arxiv.org/abs/2303.12080) Table 5, Table 6 | not contested |
| M-14 | Manifold mixup | Gain on CIFAR-10 images only; nothing on skeleton or sign data found. | [manifold](https://arxiv.org/abs/1806.05236) Table 1a (via ar5iv fetch) | not contested |
| M-19 | Attack-augmentation mixing | Gains on NTU-60/120 and PKU-MMD under contrastive pretraining + linear eval, not supervised ADL or ETRI. | [attaug](https://arxiv.org/html/2304.04023) Ablation tables V-VI (row mapping ambiguous in my fetch) | not contested |
| M-20 | Cross-age joint-rotation exchange | Skeleton-CutMix gains (>3%) are for supervised domain adaptation with target-domain data; the SMPL-X rotation version is untested. | [skcutmix](https://pure.psu.edu/en/publications/skeleton-cutmix-mixing-up-skeleton-with-probabilistic-bone-exchan/) abstract | not contested |
| D-10 | Persistent and short-term part occlusion | Gain beyond noise in Kinect skeleton HAR (PKU-MMD, SYSU, UTKinect), small CNN on DCT images; not pose-estimator sign or ETRI data. Leg dropping hurt some settings (MIXED within the paper). | [mathe25](https://pmc.ncbi.nlm.nih.gov/articles/PMC11858887/) Sec 3.3, Sec 4, Tables 1-3 | human: keep in table? |
| D-11 | Tube masking | Gain well beyond noise but in self-supervised pretraining on NTU-60 linear eval. No supervised sign or ADL occlusion test. | [skeleton2vec](https://arxiv.org/pdf/2401.00921) Sec 4.4, Table 5 | not contested |
| D-12 | Empirical per-joint masking | Gains on occluded NTU (self-supervised, synthetic occlusion); no sign or ADL RGB-pose test. | [chen23](https://arxiv.org/html/2309.12029v3) Sec III-A, III-C, Tables I, V | label PUB vs ABL-adjacent open |
| D-15 | Contiguous joint masking | Gain beyond noise on NTU-60 self-supervised pretraining for the bundle; spatial contiguity effect unisolated. | [contigmask](https://arxiv.org/html/2603.10648v2) Sec 3.3, Sec 4.4 Table 6, Appendix 0.C | human: keep in table? (SSL) |
| E-05 | Sparse frame-joint noise | Gain on 3D pose lifting under corruption (100.50 to 92.94 MPJPE); no sign/ADL recognition test. | [tagn](https://ar5iv.labs.arxiv.org/html/2312.06797) Sec 7.1, Table 1, Fig 9 | not contested |
| E-20 | Frame-rate reduction and frame dropping (IMPL) | SHARDeg shows large test-time accuracy loss under dropout on skeleton HAR (NTU-120, cross-subject); no training-with-augmentation gain measured. | [shardeg](https://arxiv.org/html/2505.18048v2) Sec 2.1-2.3, Tables 3-7 | not contested |
| E-23 | Resolution and distance degradation | RGB sign recognition only; bundle gain 4.06 incl. CutMix/MixUp. | [kvanchiani](https://arxiv.org/html/2412.11553v2) Tables 3-4 | not contested |
| E-24 | Compression artefacts | Training the estimator on degraded video helped on compressed data (gait), not a classifier augmentation test. | [h264](https://arxiv.org/html/2404.12183v1) Tables I-III | not contested |
| E-29 | Image degradation, then re-extraction | RGB sign recognition only. | [kvanchiani](https://arxiv.org/html/2412.11553v2) Tables 3-4 | not contested |
| A-05 | Hemiparesis | Gain 63.1->80.2% on stroke reaching-task classification from kinematics with cGAN data; not skeleton ADL and not a hemiparesis edit applied to healthy clips. | [strokegan](https://arxiv.org/abs/2406.09451v1) Abstract (abstract page only; tables not read) | not contested |
| A-06 | Parkinsonian features | GAITGen: +0.08 F1 on PD severity from generated gait (clinical gait, not ADL classes). PGcGAN: -0.40 to +1.66 points (mixed/near noise). | [gaitgen](https://arxiv.org/html/2503.22397v2) Sec. 4.3, Table 2; Table 3 (Sec. 4.3.1) | not contested |
| O-17 | Object nodes with attach/detach | Gain beyond noise on skeleton action recognition (NTU-60, factory set), but as a classifier input, not as augmentation; no ETRI test. | [stvgcn](https://arxiv.org/html/2501.05066v1) Table 2; Sec 3.1.1 | reviewer: input change, not augmentation |
| S-08 | Second-person insertion | Skeleton activity recognition on ExPI gains are small (largest ~1.3-1.5 points on the 50/20/30 split), different operation, different data. | [twoperson](https://arxiv.org/abs/2404.05490) Sec 5.4 Downstream Tasks, Table 5 | not contested |
| Y-09 | Musculoskeletal simulation | Only via PPDA: physics-simulated augmentation helps wearable IMU HAR (+3.7 pp macro F1 over signal transforms), a different modality and not musculoskeletal; abstract-level. | [msksim](https://pmc.ncbi.nlm.nih.gov/articles/PMC7351784) Results, Case studies 1-2; Figs 1-9, Tables 1-2 | not contested |
| Z-02 | Re-render with new bodies and views | RGB action recognition, unseen-view +15.4; no skeleton/landmark test. | [surreact](https://ar5iv.labs.arxiv.org/html/1912.04070) Table 1 (Sec 4); Table 5 for appearance | not contested |
| Z-03 | Pose transfer to new identities | RGB gains on a small-data HAR set; sign identity edits only on translation BLEU. | [posetransfer](https://arxiv.org/html/2506.09411v1) Table 1 (Sec 4.5/6.1) | not contested |
| Z-06 | Few-shot adaptation of a text-to-motion prior | Skeleton HAR 3-class few-shot; marginal gain over plain prior within noise. | [kinemic](https://arxiv.org/html/2512.11654) Table 1, Table 2, Sec 4.3-5.3 | reviewer: no gain shown over plain prior |
| Z-08 | GAN skeleton generators | Few-shot skeleton HAR only (30 samples); not sign or ETRI. | [fukushi](https://mlanthology.org/wacv/2024/fukushi2024wacv-fewshot) Abstract only | not contested |
| Z-18 | Generated rare handshapes | +4.7 points on RWTH handshape images (RGB), none on HaGRID. Not landmark or sequence recognition, so transfer to the landmark classifier is unestablished. | [rioshs](https://arxiv.org/html/2507.17008v1) Table 5, Table 6 (Sec 5) | not contested |
| Z-20 | Video-lifted web motion | IMU HAR only: large gains on PAMAP2 and UTD-MHAD cells, losses on HAD-AW. Not skeleton ADL. | [leng25](https://arxiv.org/html/2506.07612v1) Table 3 (full real data) | not contested |
| Z-21 | Game-engine animation from 2D pose | RGB action recognition under discontinuous video; no skeleton-input recognition test. | [fourA](https://arxiv.org/html/2404.06741) Table 1, H36M table (Sec 4.1.2) | not contested |
| L-01 | RandAugment or TrivialAugment over existing operators | RGB image classification/detection gains only; nothing on skeleton sign or ADL. | [randaugment](https://arxiv.org/abs/1909.13719) Abstract | not contested |
| L-02 | Policy search | RGB image classification only. | [autoaugment](https://arxiv.org/abs/1805.09501) Abstract | not contested |
| L-03 | Population-based schedules | CIFAR/SVHN image classification only. | [pba](https://arxiv.org/abs/1905.05393) Abstract | not contested |
| L-04 | Adversarial policy | Gains on RGB image classification. One skeleton SLR hit (not opened, 403): adversarial skeleton augmentation, +0.58 accuracy, within noise. | [advautoaug](https://arxiv.org/html/1912.11188) Tables 1, 3, 4, 5 | not contested |
| L-07 | Adversarial augmentation mixing | RGB corruption robustness only. | [augmax](https://arxiv.org/abs/2110.13771) Abstract | not contested |
| L-08 | Teacher-guarded adversarial augmentation | Images only. | [teachaugment](https://arxiv.org/abs/2202.12513) Abstract | not contested |
| L-09 | Learned operator composition | Images and text only. | [tanda](https://arxiv.org/abs/1709.01643) Abstract | not contested |
| L-11 | Actionlet-aware augmentation | Gain in KNN/linear accuracy of self-supervised skeleton features on NTU-60 (+2 to +5 KNN points for non-actionlet-only strong aug); not supervised, not sign/ETRI. | [actclr](https://arxiv.org/html/2303.10904) Tables 2, 7, 8 | not contested |
| R-01 | Plausibility gating (PART) | Gains of ~2.4 points (skeleton HAR, HumanAct12, within about 1 std) and +4% on 2 of 5 IMU datasets; no sign or ADL test of a plausibility-gate on augmented clips. | [dong26](https://arxiv.org/html/2604.14933v1) Table V; Section III-G; Table VII | not contested |
| R-06 | Capped, annealed synthetic share | Skeleton HAR (NTU120, HumanAct12) only; no sign or ADL ratio sweep. | [jiang23](https://arxiv.org/html/2302.13434) Tables 2-3; Section 5.3 | not contested |
| R-07 | Separate normalisation for synthetic batches | Image classification only. | [advprop](https://arxiv.org/abs/1911.09665) Sec 4.2, Sec 5; abstract | not contested |
| R-08 | Real-to-edited consistency loss | Vision/NLP only; no skeleton test found. | [augmix](https://arxiv.org/abs/1912.02781) Sec 3, Table 4 | not contested |
| R-11 | Cross-modal distillation | Skeleton HAR on NTU/Penn Action only. | [crossmodalkd](https://arxiv.org/pdf/1910.04641) Table 4; Section 4 | not contested |
| R-12 | Multi-skeleton ensemble | Skeleton HAR, self-supervised linear eval. | [msclr](https://arxiv.org/html/2508.14889v1) Tables 1-4; Sections 3.4, 4.3 | not contested |
| R-15 | Shuffle-pretext pretraining | NTU-to-ETRI skeleton action recognition (ADL data, pose), +4.2 over ERM; ETRI is the project's ADL set, so this is close. Not sign. | [rnr](https://arxiv.org/html/2410.23641) Table 1, Sec 4.2-4.3 | not contested |
| X-02 | Per-language heads | RGB isolated SLR: co-training with per-language heads beat separate training by 4.9 points on WLASL (60.88->65.74) and beat finetuning transfer by ~0.2-1.3 points (within noise for the latter). No pose/skeleton test. | [logos](https://arxiv.org/html/2505.10481v1) Table 2, Sec 4.3, Sec 5.2 | not contested |
| X-09 | Cross-dataset ADL pretraining | Skeleton ADL on Toyota Smarthome and NTU: pretraining on Posetics gives +1.7 to +4.9 points on Smarthome/NTU CS/CV (large on Smarthome CV1). ETRI itself not tested; NTU-only ETRI transfer is poor (43-47%). | [unik](https://arxiv.org/pdf/2107.08580) Table 4, Table 5, Sec 5.3 | UNIK numbers unconfirmed |
| X-11 | Gesture data for hand pretraining | Static handshape image classification on RWTH: gesture-dataset generator pretraining +4.5 points (80.62->85.15, single run, 39 classes, ~2,098 images); no gain on the large gesture set itself. Not a landmark or sign-sequence... | [rioshs](https://arxiv.org/html/2507.17008v1) Table 5, Table 7, Sec 5.2.1 | label SPEC vs PUB open |

### 3c. Where this supersedes the glossary's "What to try first"

| Glossary rank | Entry | Change | Why |
|---|---|---|---|
| SLR 1 | D-05, D-06 | Keep, but label as practitioner only | No ablation exists anywhere opened (PRAC, UNTESTED). D-06's "probabilities" are weights: about 26% pose, 19% face, 9% both hands, 45% none. |
| SLR 2 | D-02, D-03 | Demote | D-02 is a test-time result for clean-trained HAR models (PUB). The "40 points" is up to 39, model-dependent. D-03 is SPEC: Pu 2023 shows blur recall, not a speed link. |
| SLR 6 | G-02, G-06 | Demote | .14→.43 is added avatar data, not wide yaw. Watkins: "BSL signers and learners", 45° not significant, 90° worse. G-06 has no data showing real clips differ in perspective. |
| SLR 7 | G-10, F-10 | Keep, fix the number | G-10 is PRAC with no ablation. The De Coster normalisation gap is 7.1 or 8.1 points, depending on which reviewer's reading holds (section 7). |
| SLR 8 | R-04 | **Promote to SLR 1** | The strongest pose-SLR ablation in the glossary: 4 seeds, +2.8 to +8.7. |
| SLR 9 | M-10, M-11 | Demote | About +1.2 each, within noise, on fused RGB and keypoint models. |
| SLR 10 | Z-07 with R-05 | Promote; fix the wording | Confirmed WORKS. Walsh shows mixing with real data "did not help", not that it hurt. |
| SLR 11 | X-01 | Keep, add caveat | +14 to +24 is the frozen-encoder column. Unfrozen gives +2.6 to +9.1. |
| SLR 12 | T-04, T-06 | Drop T-06 from the list | T-06's source contradicts expand-only. T-04 is WITHIN_NOISE (RGB, single seed). |
| SLR (new) | T-01 | Add | Already implemented. The only pose-SLR temporal ablation (-15.65 when removed), with the length-normalisation caveat. Test the range, not the on/off. |
| ADL 1 | T-07, T-09 | Keep T-07 first; T-09 contested | T-09's +1.3 is mixed per setting (N→P -1.1). |
| ADL 2 | T-11 | Keep | Confirmed. |
| ADL 3 | Z-01 | Demote to contested | +0.2 to +3.0 depends on the model. Only ST-GCN cross-view (+2.96) clears noise. |
| ADL 4 | G-04, G-05 | Demote | The gain comes from the whole synthetic set, not the camera sampler (now PUB). |
| ADL 5 | M-07 | Hold | Abstract-level only, never re-checked. The baseline is domain adaptation with target labels. |
| ADL 6 | E-01 | Demote | MIXED: HAR gains, but no effect on the one pose sign test (Woods Table 10). |
| ADL 8 | D-11, D-12 | Keep as SSL evidence only | Linear evaluation on NTU-60, not supervised ETRI. |
| ADL 9 | Z-05, Z-06 | Demote | KineMIC's gain is mostly the pretrained prior (63.1→83.9 vs 86.2). Z-05 is MIXED and hurts IMU UTD-MHAD by 18.5. |
| ADL 10 | T-19 | Keep as a cheap test | The "elderly slower" claim is a restatement in ElderSim. The "267 vs 189 frames" is unverified. |
| ADL 12 | R-10 | Keep, MIXED | +6.0 and +2.9 in two directions, -0.5 and -1.6 in two others. |
| ADL (new) | R-15 | Add | ST-Cubism pretext 59.1 vs 54.9 NTU→ETRI, beyond the 0.8 std (PUB, whole-method). |

## 4. Speculative entries

The verdicts are the idea agents' critiques after reviewer revision. "WTACT" means WORTH_A_CHEAP_TEST. Each entry's cheapest test is in `ideas/<family>.md`. The ones worth running first are in section 6.

### 4a. The project's own proposals

- **M-21, description-guided nuisance randomisation: WORTH_A_CHEAP_TEST.**
  - The mechanism is sound, but three things are unproven: that the shortcut exists, the joint-limit sampling distribution, and the R-24 spec its safety depends on.
  - Cheapest test, in two steps before any training:
    - (a) Train a classifier on the irrelevant channels only, on a signer-independent split. Above-chance accuracy means a shortcut exists.
    - (b) On a trained baseline, swap the irrelevant channels of each test clip with those of a different-class clip.
  - The review confirmed the M-21 evidence cell should describe the 58.7→95.8 as a fake-node attack result.
  - The critic's "R-03 19% flexion error" has no source.
- **M-22, real-donor irrelevant-channel swap: PROMISING, conditional on M-21 (a)/(b) showing a shortcut.** Run M-22 before M-21. It is cheaper and more realistic, and M-21 (b) is M-22 at test time. Add the uniform-donor gate and "the torso needs an IK re-solve".
- **R-24, class relevance specification: WORTH_A_CHEAP_TEST.** The reviewer downgraded it from PROMISING because there is no recognition evidence either way.
  - (a) Validate the spec against a fluent signer on 50 WLASL glosses, with per-channel agreement.
  - (b) Apply M-22-style swaps of the spec's "free" channels at test time.
  - Many accepted ideas depend on R-24: A-new-3, M-new-2, L-new-3 and CROSS-new-6.
- **R-new-1 / R-25, round-trip-only control arm (new): ACCEPT.** The highest value per hour. Every SX ablation needs its round-tripped, unedited baseline.

### 4b. PROMISING (after review)

| Entry | Condition from the review |
|---|---|
| A-11 Seated/standing posture swap | The gate must exclude sit, stand and walk classes. Measure posture balance class by class first. |
| D-14 Mesh-based occlusion | Only together with G-01, G-02 or G-04 (WEAK alone). |
| E-17 Learned estimator-noise model | Build only after E-new-1 and E-new-2. |
| E-18 Estimator settings (EXT) | The EXT form only. WEAK in landmark space. |
| E-19 | Caution: the support is the project's left-right asymmetry measurement. The BlazePose source is summary-only. |
| F-06 z perturbation | Human decision: first regress MediaPipe z on round-trip z. |
| F-10 Empirical framing prior | The claim about a training-set prior is unsourced. |
| H-03 Selection-aware finger noise | The support covers the thumb only (Ormel 2017). |
| H-05 DIP/PIP coupling | As a constraint. |
| K-06 Elbow swivel | Pending the swivel-spread measurement (MediaPipe elbow z is noisy). |
| M-22 | Conditional on M-21 (a)/(b). |
| N-13 Lexical mouth protection | As a gate. |
| O-02 Hand-to-face lock | PROMISING is the ceiling. Its own count (under 2% of window frames change by 2 cm) may lower it. |
| P-12 Weak-hand drop | Becker 2022 is an acceptability study. Rest-pose form only beyond D-06. |
| X-08 Kinect/MediaPipe conversion | Label stays SPEC. Hetskel is related, not evidence. |
| Y-07 Penetration limits | A useful gate, not an accuracy claim. Hand-head is blocked on the depth gap (O16, about 20 cm in `docs/O11_Frame_Alignment.md`). |

### 4c. WORTH_A_CHEAP_TEST (after review)

| Family | Entries |
|---|---|
| A | A-04 (contact-locked form) |
| B | B-02 (ADL), B-05, B-07 |
| D | D-01, D-03 (from PROMISING), D-13 |
| E | E-02, E-04 (from PROMISING), E-06, E-08, E-09, E-10, E-13, E-15, E-22, E-23 (from PROMISING), E-24, E-26, E-28, E-29 |
| F | F-01, F-03, F-04, F-07, F-11 |
| G | G-03, G-06 (from PROMISING; human decision), G-10, G-21 |
| H | H-01, H-02, H-04, H-06, H-09 (seam-matched) |
| K | K-03, K-04, K-07 (ADL), K-08 (ADL), K-10, K-12 |
| L | L-01, L-06 |
| M | M-09, M-16 (extrapolation only), M-18, M-20 (from PROMISING), M-21 |
| N | N-02, N-08 (from PROMISING), N-12, N-14, N-18 |
| O | O-01 (add a locked-fraction cap), O-03, O-04, O-09, O-13, O-16 (from PROMISING), O-19, O-21 |
| P | P-01, P-07 (after H-04). P-03 was downgraded to WEAK. |
| Q | Q-05, Q-06 (SLR), Q-09 (SLR), Q-10 |
| R | R-02 (stays SPEC), R-03, R-08, R-09 (lower value), R-11 (from PROMISING), R-19, R-21, R-24 (from PROMISING) |
| S | S-01, S-12, and S-10 conditional on a two-person input |
| T | T-15, T-17, T-19, T-21 (ADL), T-23 |
| X | X-02, X-03, X-07, X-09 |
| Y | Y-04, Y-05 (kinematic) |
| Z | Z-19, Z-22 |

The reviewers also confirmed many WEAK, UNSAFE and DUPLICATE_OF verdicts: E-12, L-04 as written, N-15, N-16, O-12 and P-16/P-22/P-29 are UNSAFE. These are listed in each review, section 3. The proposed merges are in section 7.

## 5. New augmentations

The reviewers accepted 55 of 156 ideas. The 53 below get proposed IDs that continue each family's numbering. Cross-family ideas go to the family that would hold them: CROSS-new-7, -8 and -13 to R; CROSS-new-14 to M. Each row is the idea agent's text, unchanged. The "Reviewer" line lists the conditions to apply when the row is written into the glossary. Ideas marked as enablers or procedures may belong in the pipeline notes rather than the augmentation table (section 7).

#### F. Coordinate format and framing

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

#### K. Arm, torso and posture kinematics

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

#### H. Hands and fingers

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

#### N. Face, head and non-manuals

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

#### P. Sign phonology and sociolinguistic variation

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

#### T. Temporal and rhythm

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

#### Q. Sequence composition and splicing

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

#### M. Mixing and regularisation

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

#### D. Masking, dropout and occlusion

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

#### E. Pose-estimator and capture realism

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

#### A. Ageing, clinical and assistive variation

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

#### O. Objects, contact and hand-object interaction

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

#### S. Scene, multi-person and environment

**S-14** (proposed as S-new-4, `ideas/S.md`)

| ID | Name | Dom | What it does | Why it might help | Evidence | Label risk and gate | Pipeline mapping | Amb. |
|---|---|---|---|---|---|---|---|---|
| S-14 | Environment-contact lock | both | During any body edit (K-07, B-01, G-19, A-03, S-01), keeps environmental contacts fixed in world space: pelvis on the seat plane while seated, forearms or hands on the table plane when resting, feet on the floor. Contacts are detected from kinematics (static, low height variance) as in O-01. | Edits without this produce floating or sinking seated bodies and hands hovering over tables. Those are out-of-distribution inputs that a checker should reject and a classifier may learn as an "edited" cue. With the lock, several existing edits become label-safe on seated classes. | **SPEC**; the self-contact analogue is O-04, the object analogue O-01; foot contact is Y-04. | It is a constraint and lowers risk. **Gate:** re-solve must converge with contact error under 1 cm, otherwise reject the edit. | SX + IK + plane | low |

- Not a duplicate of: O-01 locks hand-object contact windows; this locks pelvis-seat, forearm-table and foot-floor contacts. - Y-04 removes foot sliding after edits; this covers seat and table contacts and applies during the IK solve. - O-04 locks hand-body contact in signs
- Reviewer: ACCEPT as an enabler, not an augmentation; needs a seat-plane and table-plane detector that does not exist. List under pipeline constraints like O-01.

#### Y. Physics-based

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

#### Z. Generative and synthetic data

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

#### L. Learned, adversarial and policy augmentation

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

#### R. Training procedure and test time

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

#### X. Cross-dataset, cross-lingual and cross-format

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


Accepted, but without a new row:
- **Y-new-5,** real-residual-preserving contact repair: merge into Y-04's description.
- **CROSS-new-9,** fractional-factorial screening: a test-plan method, used in section 6.

**REVISE (92), not added until revised.** The required revisions are in each `review/<family>.md`, section 3. The most valuable after revision:
- **B-new-1,** measured hand-size drift. The best idea in family B. Resolve the overlap with E-04 and E-new-4.
- **D-new-1,** onset/offset hand absence. Restate with the corrected 17%/16% figures.
- **E-new-1,** residual re-injection, with a handshape-signature reject.
- **G-new-1,** subject-tracking auto-framing. Merge with F-new-1.
- **CROSS-new-1,** edit-aware estimator re-degradation.
- **CROSS-new-5,** handedness ratio, with the Lanza 2026 evidence.
- **CROSS-new-10,** augment or canonicalise per axis.

**Rejected (9):**

| Idea | Reason |
|---|---|
| F-new-1 | Duplicate of G-new-1 (subject-tracking auto-framing); keep one. |
| G-new-4 | Reflecting the arm about the frontal plane puts signing hands behind the torso, so its own gate rejects nearly every edit. |
| H-new-8 | Per-finger z flips bend fingers backward past joint limits. The legal remainder is covered by E-02 and F-06. |
| K-new-3 | A 3-8° sagittal lean moves image x and y by under about 1 cm. The supporting claims were not opened. |
| O-new-9 | A constrained case of Q-10. Record it as a Q-10 variant if wanted. |
| P-new-10 | An ADL posture idea, not phonology. Refile under S or A after counting floor sitting in ETRI. |
| R-new-10 | Changes the classifier's input contract (re-centres, rescales and re-times at inference). Re-timing is unsafe for lexical speed. |
| S-new-6 | No source, and few walking classes. |
| T-new-7 | ETRI's reorderable sub-steps are unverified, and the object-contact gate cannot be checked from landmarks. |

## 6. Test plan

The steps are ordered by expected value per hour of compute. All test-time checks use one trained baseline and need no retraining.

**Rule for every SX check.** Edits that pass through SMPL-X change the input by themselves. So their baseline is the round-tripped, unedited test set (R-25), not the raw test set. Run that first.

### 6a. Measurements (no classifier; they unblock many entries)

1. **ETRI class list and statistics.** Open the 55 class names and the ETRI paper's Tables II and IV. Many verdicts wait on them:
   - whether a fall class exists (Z-23, Y-02);
   - interaction classes (S-new-2, S-new-3);
   - reorderable sub-steps (T-new-7);
   - floor pick-ups (K-new-7);
   - the "23 of 55" overlap (X-09);
   - the age ratios (A-new-1, A-new-2).
2. **Hand absence on about 200 or more clips, with never-detected slots kept separate.** This decides D-01's rate, D-03 (logistic fit of absence on speed), D-new-1 and D-new-3.
3. **Framing and view statistics from the fits.** Gives yaw, pitch, roll, distance and framing priors for F-10 (G-new-2), corrected for the fit's root-pitch bias.
4. **Spread measurements:**
   - elbow swivel (K-06, K-new-1);
   - head rotation between signers (N-08);
   - hand-size drift across more tracks (B-new-1, E-new-4);
   - the Holistic hand-to-pose-wrist seam (H-new-2, E-new-3);
   - MediaPipe z against round-trip z (F-06);
   - the error PSD (E-04);
   - what `variation_id` marks (P-new-6);
   - same-signer renditions per gloss (Q-new-7);
   - the frame-rate cadence count (E-new-7).

### 6b. Test-time sensitivity checks (trained classifier; cheap and label-safe)

Run them as one harness, the sensitivity atlas (R-29 / CROSS-new-7), against the round-trip baseline. Report per-class drops and three seeds of the baseline.

1. **Shortcut probes.** M-21 (a) irrelevant-channels classifier, and (b) the M-22 test-time swap. Then R-24 (b), and N-new-4 for face relevance. These decide whether M-21, M-22 and the R-24 family are worth training.
2. **Framing and camera:**
   - F-01 out-of-frame crop and G-08/G-09 scale and shift sweeps;
   - F-new-3 one-step reframing (F-12);
   - G-03 pitch sweep;
   - G-01 yaw sweep beyond ±20°;
   - K-07 side lean against G-09 at equal image displacement.
   The classifier does no centring, so this group is the most likely to show large drops.
3. **Missingness and fill:**
   - D-01 at the measured rate against D-new-1 onset delay;
   - D-02 bursty against uniform;
   - F-11 zero fill against interpolation;
   - D-new-2 (D-18) MediaPipe-style pose fill against NaN.
4. **Arm and hand geometry:**
   - K-06 swivel sweep, K-04 six-direction placement sweep and K-03 factor sweep (contact subset);
   - H-01 identity round trip;
   - H-03 role-split finger noise.
5. **Boundaries:**
   - T-06/Q-06 arms: first-frame hold, blank padding, slerp lead-in;
   - K-12 trim;
   - the T-new-3 slowed-clip shortcut probe.
6. **Estimator realism:** re-extract 50-200 test videos with `smooth_landmarks=False` and with the Heavy/Tasks models (E-06, E-18 EXT, E-new-6). Also measure X-new-2 (X-12), the accuracy drop on round-tripped test clips.
7. **ADL:**
   - O-01 contact-window check (add a locked-fraction cap);
   - A-new-3 (A-16) bracing (a drop over 3 points means train with it);
   - S-12 tracker identity switch;
   - Y-new-1 (Y-10) and Y-new-4 (Y-11), checker rates on real clips.

### 6c. Training ablations

Three seeds each, with signer-independent (SLR) or cross-subject/cross-view (ETRI) splits. R-25 is in every SX comparison.

1. **R-04 phonology heads (SLR).** Confirmed WORKS. Cheap to add to the existing classifier.
2. **T-07 (ratio 0.7-1.0) plus T-11 (ADL).** Confirmed WORKS on NTU→ETRI. Also run T-07 on SLR at small trims only.
3. **T-01 range (SLR).** Already on. Test 0.6-1.65 against narrower ranges, since only on/off has been tested.
4. **Screen the cheap practitioner and contested operators with CROSS-new-9.** A 16-run resolution-IV fractional factorial over 8 factors: D-05, D-06, D-09, G-08, G-13, G-22, E-01, M-01. Most have no ablation, or a contested one.
5. **The framing group, if 6b(2) shows drops.** F-10 empirical framing, G-01 at a wider yaw against G-02, and G-new-1 auto-framing (after revision).
6. **M-22, then M-21, if the probes in 6b(1) find a shortcut.** Then M-03 ST-Mix as the published comparison.
7. **D-01 + D-new-1 + D-18**, sized by the measured absence pattern.
8. **R-15 shuffle pretext (ADL)** and **Z-07 + R-05 pretrain-then-fine-tune (SLR)**. Both are confirmed elsewhere, but each costs a generator or a pretraining run.
9. **Generator-side ideas, after the chunk-model retrain:** Z-new-1, Z-new-3, Z-new-7 (Z-25, Z-26, Z-28) and R-27 energy weighting.

## 7. Needs a human decision

### Across families

1. **Inference-time preprocessing.** Is preprocessing allowed in front of the raw-input classifier? This decides R-new-6, R-new-7, R-new-8, F-new-5 (F-13), CROSS-new-10 and CROSS-new-5's canonicalisation arm.
2. **Reviewer against reviewer on the De Coster normalisation gap.** `review/F.md` endorses 7.1 points (F-10). `review/CROSS.md` reads Table 3 as MediaPipe 2D 48.15 vs 40.01 = 8.1 points. Read the table once and use one number in F-10, G-22, CROSS-new-10 and "What to try first".
3. **Non-augmentation items.** Should these go in the glossary, or in the pipeline and test-plan notes?
   - enablers: H-16, S-14, CROSS-new-2;
   - controls and procedures: R-25, R-29, R-30, N-22, P-32, CROSS-new-9;
   - data curation: S-new-2;
   - test-time corrections: F-13.
4. **Merges that change IDs or row counts:**
   - H-01 to H-06 into one finger-noise entry;
   - N-02, N-03, N-04 and N-10 into N-18;
   - N-05, N-06 and N-07 into one head-oscillation entry;
   - E-06 + E-07 (+ T-14);
   - E-23, E-24 and E-25 under E-29;
   - E-18 + E-new-6;
   - E-21 into T-02;
   - E-02 into F-06;
   - O-02 + O-04 as one distance lock;
   - O-09 + S-02 + S-03 as one reach-target entry;
   - K-05, K-11 and K-12 as variants of K-01, A-15 and Q-06;
   - B-06 into B-02;
   - G-14 with G-15;
   - F-08 and F-09 folded into E-23 and F-07;
   - P-12, P-13, P-14, P-17, P-18 and P-new-5 into one weak-hand-state operator;
   - A-01, A-03, A-13 and A-15 into an ageing latent;
   - X-06 into P-24;
   - Y-03 into O-08;
   - Z-16 and Z-21 wording ("merge into" or "composite", not "duplicate");
   - S-06 and S-07 as merge notes under G-04/G-06 and K-06;
   - R-16 into E-26 and L-01;
   - M-06 kept separate from M-22 (the reviewer recommends keeping it);
   - the folds of D-new-3 into D-12, H-new-1 into D-14, H-new-2 into H-09, G-new-2 into F-10, G-new-5 into N-08, M-new-1 into F-10, Q-new-2 into K-12/Q-06, O-new-6 into A-02 and O-new-7 into E-17/D-12.
5. **Sources a person with access should read** before any cell cites them:
   - the ETRI-Activity3D PDF (Tables II and IV, class list);
   - SURREACT (Table A.4 for M-09; 53.6→69.0);
   - SkateFormer Table 6;
   - MoGloss (X-07);
   - UNIK Tables 4 and 5 (X-09);
   - Cormier 2024 (E-03, E-09);
   - Skeleton-CutMix (M-07, M-20);
   - SKIM (M-08);
   - InfAGenC and "Fake It" (R-02);
   - Perea-Trigo 2024 (N-18, N-new-6);
   - HUMANISE body statistics (S-01);
   - the Keane 2015 chapter (H-03, P-26);
   - Neidle 2023 Fig. 1 and Russell 2011 (family P);
   - McCaskill, Crasborn, the RIT poster, Lucas 2002 (P-15, P-20 to P-24, P-27);
   - Al-Khazraji 2021 (T-22);
   - BlazePose knee study (E-19);
   - Nakamura and Jing (L-04: year, 2024 or 2025).
6. **Glossary row texts the verifiers rewrote but no reviewer checked.** 166 verifiers proposed Evidence cells. Only reviewer-endorsed ones are in the patch. Decide whether to review the rest.

### Labels and works verdicts left open

| Entry | Verifier | Reviewer | What decides it |
|---|---|---|---|
| E-28 | ABL, WORKS | PUB; added avatar data, not an augmentation of existing clips | Whether "added signer and views" counts as the augmentation |
| Z-14, Z-01 | WORKS | Z-14 WORKS with a data-addition caveat; Z-01 MIXED | Only ST-GCN cross-view clears noise for Z-01 |
| G-13 | WORKS | MIXED | Weight of SPOTER's single split against Woods' replicated null |
| G-19 | WORKS | WORKS_ELSEWHERE | 3D HAR only, pre-normalised input |
| G-08 | WITHIN_NOISE | MIXED | Direction differs across HAR sets |
| G-03 | SPEC | PUB via CV-MIM | Whether a bundled camera augmentation that includes elevation counts |
| G-06 | PROMISING (critic) | WTACT | Run the natural experiment first |
| K-02 | WORKS | WORKS if the cell cites SPOTER only, else MIXED | Cell wording |
| R-13 | WORKS | MIXED | OpenHands SSL: masked pretraining 91.3 vs 91.2 on INCLUDE |
| R-09 | WITHIN_NOISE | "no gain shown, underpowered" | Near-chance regime, no seeds |
| T-08, T-09 | WORKS | Open | +1.0 and +1.3 against ERM std 0.8; T-09 mixed per setting |
| H-08 | HURTS | MIXED | A single translation run on BLEU-1; not the H-08 mechanism |
| F-11 | MIXED | UNTESTED | MIXED describes imputation, not the encoding mix |
| N-13, N-18 | WORKS_ELSEWHERE | UNTESTED | N-13 is an input ablation; N-18's source is unopened. N-18's label: PUB or SPEC. |
| O-17, O-18 | WORKS_ELSEWHERE, MIXED | Input change, not an augmentation; O-18 maybe WITHIN_NOISE on clean accuracy | What "works" should report for robustness-only gains |
| Q-01 | WORKS_ELSEWHERE | Possibly UNTESTED | No ablation reported |
| D-10, D-15 | WORKS_ELSEWHERE | Keep in the works table? | Kinect HAR, small CNN; SSL pretraining |
| D-12 | PUB (JSON) / ABL-adjacent (summary) | Pick one | Verifier inconsistent |
| D-13, D-14 | SPEC | PUB on an abstract (Peng 2022) and search summaries | Full text |
| M-09 | PUB→ABL | Wait | SURREACT Table A.4 |
| M-08 | PRAC | Keep "PRAC; PUB (abstract only)" | Open SKIM |
| X-11 | SPEC→PUB | Keep SPEC (RGB images, not landmarks) | Scope of the entry |
| X-04, X-08 | — | Keep SPEC; cite as related | Whether a nearby published form is enough |
| Z-09 | SPEC | "Partly published" (MacDiff) | Label for the representation-guided variant |
| Z-23 | PUB→SPEC | Critic: PUB with the IMU fall paper | ETRI fall class, first |
| T-03 | SPEC | Maybe "ABL (generic time series)" | Different operation; original paper unopened |
| R-02 | SPEC | Stay SPEC | Read the InfAGenC PDF |
| L-03, L-04, L-06 | — | L-03 WEAK or redundant given R-23; L-04 "UNSAFE as written, WEAK if restricted"; L-06 citation PARTLY or SUPPORTED | Wording |
| R-12, R-16, R-18, R-22 | — | Keep or delete R-12 (not deployable); merge R-16; CUDA as opposing evidence for R-18; R-22 out of scope? | Scope |

### Family-level open items (from each review's "needs a human decision")

- **A:** Fold A-01, A-13 and A-03/A-15 into an ageing latent. Add A-new-1, A-new-2 and A-new-6 only with an elderly fit/test split (the Y→E protocol leaks). Re-check ETRI Tables II and IV.
- **B:**
  - B-01 per-side factors (an IMPL change).
  - B-06 into B-02.
  - B-new-1 as a new entry or an extension of E-04.
  - B-new-2 to B-new-4 as test arms only.
  - Run the three proportion measurements first.
- **D:** How to treat never-detected hand slots. Whether the classifier reads visibility, which decides D-18's value.
- **E:** Whether residuals may be re-injected on hands. E-new-7 and E-new-8: entries or measurements.
- **F:**
  - F-05: merge into G-22, or keep as a hand-slot convention entry (depends on the legacy label swap in any dataset).
  - F-new-1 against G-new-1.
  - F-new-2 into G-06.
  - Confirm Skelbumentations' `set_invalid_to_zero`.
- **G:**
  - G-10's rotation cap is a design choice.
  - Only G-new-1 is a candidate new row.
  - The tolerance report (±5°) disagrees with `scene.py` (±6°).
- **H:**
  - H-10 into P-06 or H-01.
  - Siformer's rectification as related evidence or an R entry.
  - H-new-6 and H-new-7 wait for a lag source and a real ASL-LEX field.
  - H-13's Dom change rests on four ETRI clips.
- **K:**
  - K-new-3 rejected; its test-time check is nearly free if the owner wants it.
  - K-new-5 as an implementation note under O-04/R-24.
  - Order of the cheap K checks.
- **L:** Which of the 7 REVISE ideas enter; L-new-3 as a gate note on L-10; L-new-5's label.
- **M:**
  - M-new-1 as a note under F-10.
  - Run the form-identical-pairs error count before adding M-new-7.
  - Re-check the "R-03 19%" figure.
- **N:**
  - N-17 as a T-01 refinement or drop.
  - N-08 priority.
  - Assign IDs to N-new-1, 3, 5, 7, 8 after revision; N-new-1 and N-new-7 start as measurements.
- **O:**
  - O-01 gate wording (recall against CORE4D GT, kappa 0.22, plus a locked-fraction cap) and whether to cite Li 2024.
  - The WEAK-for-ETRI verdicts rest on a 4-clip hand-coverage sample.
  - Drop the unverified SiMDex, ageing-aperture and unnamed-thesis claims.
- **P:**
  - P-03 as a symmetric lateral budget inside P-new-1, or delete.
  - Confirm an ASL-LEX compound field exists (P-new-4).
  - P-new-8 as a P-24 extension.
  - P-new-10: refile.
- **Q:**
  - Q-06's overlap with T-11 and K-12.
  - Q-new-2 as a sampling spec.
  - Q-new-6 belongs to R.
  - Run the first-frame-hold and blank-pad control arms.
  - The licence of a continuous-signing corpus for Q-new-8.
  - Re-run Step C.
- **R:**
  - Accept R-new-1, 4 and 9 and the R-new-3 logging mode now.
  - Hold R-new-2 and R-new-5 for label fixes.
  - Decide R-new-6, 7 and 8 together with item 1 above.
- **S:**
  - S-02 and S-03 into O-09.
  - Park S-08 to S-11 until a two-person input is chosen.
  - Count ETRI interaction classes before S-new-2 and S-new-3.
  - Re-open HUMANISE.
- **T:**
  - T-16's replacement source.
  - Keep or drop Al-Khazraji (T-22).
  - The T-new revisions (merge T-new-6 into T-new-1).
  - Run Step C for T-01 to T-12.
- **X:** The "from memory" claims: ASL-LEX keying of ASL Citizen and Sem-Lex (X-new-4), and the Kaggle MediaPipe fingerspelling data (X-11). Is X-new-1 an augmentation or a data-preparation recipe?
- **Y:**
  - Y-new-2, Y-new-3, Y-new-6 and Y-new-7 stay as cheap-test candidates.
  - Re-source or drop "1.5-2.5 s stand-up".
  - The wording of the family-intro claim.
- **Z:**
  - Which REVISE ideas go in (Z-new-2, Z-new-5, Z-new-6).
  - Z-new-1, Z-new-3 and Z-new-7 depend on the chunk-model retrain.
- **CROSS:**
  - Keep CROSS-new-12 (the older-signer bundle) before the test signers' age distribution is measured?
  - Four prior-art searches remain open (CROSS-new-3, -6, -9, -13).

## 8. Sources

Every source opened in this pass, with URL. The verifier list comes from `verify/*.json` (citations with `opened: true`, and `extra_evidence`). The review list is every URL in `review/*.md` that is not already above. Each review's own text says which of its links it could only partly read.

Opened by verifiers (citation opened, or extra evidence): 209 URLs. Cited in the reviews (reviewers re-opened or newly found; some review links point to pages the reviewer reports as unreachable, as stated in each review): 80 further URLs. Duplicates removed.

##### Verifier citations and extra evidence

- aberman (verifier citation): https://arxiv.org/abs/2005.05751
- actclr (verifier citation): https://arxiv.org/html/2303.10904
- advattack (verifier citation): https://arxiv.org/pdf/2606.13022
- advautoaug (verifier citation): https://arxiv.org/html/1912.11188
- advprop (verifier citation): https://arxiv.org/abs/1911.09665
- aimclr (verifier citation): https://ar5iv.labs.arxiv.org/html/2112.03590
- algafri (verifier citation): https://arxiv.org/abs/2504.16640
- amassbias (verifier citation): https://arxiv.org/pdf/2604.17971
- amprimo (verifier citation): https://arxiv.org/abs/2308.01088
- aslcitizen (verifier citation): https://arxiv.org/abs/2304.05934
- astf (verifier citation): https://arxiv.org/html/2511.04192v1
- attaug (verifier citation): https://arxiv.org/html/2304.04023
- augmax (verifier citation): https://arxiv.org/abs/2110.13771
- augmix (verifier citation): https://arxiv.org/abs/1912.02781
- autoaugment (verifier citation): https://arxiv.org/abs/1805.09501
- balancedlt (verifier citation): https://arxiv.org/html/2308.14024v2
- bayley02 (verifier citation): https://doi.org/10.1017/s0954394502141020
- becker22 (verifier citation): https://par.nsf.gov/biblio/10401592/media/xml
- bedlam (verifier citation): https://arxiv.org/abs/2306.16940
- blinkent (verifier citation): https://arxiv.org/html/2601.08234v1
- braid (verifier citation): https://arxiv.org/html/2605.14705
- chen23 (verifier citation): https://arxiv.org/html/2309.12029v3
- chois (verifier citation): https://arxiv.org/abs/2312.03913
- collapse (verifier citation): https://arxiv.org/pdf/2606.01643
- Conceptual similarity loss for skeletal and RGB SLR (Wong et al., ICCV 2023 workshop) (verifier extra evidence): https://personalpages.surrey.ac.uk/r.bowden/publications/2023/WongICCV2023-ACVR.pdf
- condmdi (verifier citation): https://arxiv.org/html/2405.11126
- contactopt (verifier citation): https://arxiv.org/abs/2104.07267v1
- contactopt (verifier citation): https://ar5iv.labs.arxiv.org/html/2104.07267
- contigmask (verifier citation): https://arxiv.org/html/2603.10648v2
- cordis (verifier citation): https://cordis.europa.eu/project/id/210373/reporting/pl
- crasborn (verifier citation): https://dev.linguistlist.org/issues/16/2765/
- crossmodalkd (verifier citation): https://arxiv.org/pdf/1910.04641
- decoster (verifier citation): https://arxiv.org/abs/2306.17558
- decoster (verifier citation): https://ar5iv.labs.arxiv.org/html/2306.17558
- devries (verifier citation): https://arxiv.org/abs/1702.05538
- dgsmouth (verifier citation): https://arxiv.org/html/2507.20884v2
- dipratio (verifier citation): https://peerj.com/articles/14051
- distillhq (verifier citation): https://arxiv.org/html/2404.18206v1
- domrand (verifier citation): https://arxiv.org/abs/1703.06907
- dong26 (verifier citation): https://arxiv.org/html/2604.14933v1
- eldersim (verifier citation): https://ar5iv.labs.arxiv.org/html/2010.14742
- EnsAug: Augmentation-Driven Ensembles for Human Motion Sequence Analysis (verifier extra evidence): https://arxiv.org/abs/2603.06661
- etri (verifier citation): https://arxiv.org/pdf/2003.01920
- Evaluation of Head Pose Estimation Algorithms for Sign Language Analysis (Finnish SL; Medi (verifier extra evidence): https://jyx.jyu.fi/jyx/Record/jyx_123456789_100521
- Experimental Machine Translation of the Swiss German Sign Language via 3D augmentation of  (verifier extra evidence): https://aclanthology.org/2022.wmt-1.95.pdf
- Exploring Pose-based Sign Language Translation: Ablation Studies and Attention Insights (verifier extra evidence): https://arxiv.org/abs/2507.01532
- Exploring Self-supervised Skeleton-based Action Recognition in Occluded Environments (OPST (verifier extra evidence): https://arxiv.org/abs/2309.12029
- fixmatch (verifier citation): https://arxiv.org/abs/2001.07685
- fourA (verifier citation): https://arxiv.org/html/2404.06741
- gaitgen (verifier citation): https://arxiv.org/html/2503.22397v2
- gears (verifier citation): https://arxiv.org/abs/2404.01758
- gislr2 (verifier citation): https://github.com/ffs333/2nd_place_GISLR
- grab (verifier citation): https://arxiv.org/abs/2008.11200
- grosvald (verifier citation): https://doi.org/10.1075/sll.15.1.04gro
- h264 (verifier citation): https://arxiv.org/html/2404.12183v1
- handcraft (verifier citation): https://arxiv.org/html/2508.14345
- HandCraft: Dynamic Sign Generation for Synthetic Data Augmentation (verifier extra evidence): https://arxiv.org/html/2508.14345v2
- hands23 (verifier citation): https://github.com/EvaCheng-cty/hands23_detector
- henkel (verifier citation): https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution
- hiclr (verifier citation): https://arxiv.org/pdf/2211.13466
- hoiswap (verifier citation): https://arxiv.org/abs/2406.07754
- huenerfauth (verifier citation): https://api.crossref.org/works/10.1145%2F1530064.1530067
- humanise (verifier citation): https://arxiv.org/abs/2210.09729
- IK-AUG: IK-based sign augmentation (Algorithms 2025, 18(8), 463) (verifier extra evidence): https://www.mdpi.com/1999-4893/18/8/463/html
- Improving Skeleton-based Action Recognition with Interactive Object Information (verifier extra evidence): https://arxiv.org/abs/2501.05066
- imugpt2 (verifier citation): https://arxiv.org/pdf/2402.01049
- Infant Action Generative Modeling (WACV 2025): classifier-confidence filtering of generate (verifier extra evidence): https://openaccess.thecvf.com/content/WACV2025/papers/Huang_Infant_Action_Generative_Modeling_WACV_2025_paper.pdf
- ingimundarson (verifier citation): https://arxiv.org/html/2609.25862v2
- interact (verifier citation): https://arxiv.org/abs/2509.09555
- interdiff (verifier citation): https://arxiv.org/abs/2308.16905
- isharah (verifier citation): https://arxiv.org/html/2610.33200v1
- Isolated Sign Language Recognition with Segmentation and Pose Estimation (verifier extra evidence): https://arxiv.org/pdf/2512.14876
- jerde (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC6742053
- jiang23 (verifier citation): https://arxiv.org/html/2302.13434
- Joint Mixing Data Augmentation for Skeleton-Based Action Recognition (verifier extra evidence): https://dl.acm.org/doi/10.1145/3700878
- keane (verifier citation): https://voices.uchicago.edu/lvc/?p=427
- kezar (verifier citation): https://aclanthology.org/2023.eacl-main.200
- kinemic (verifier citation): https://arxiv.org/html/2512.11654
- kvanchiani (verifier citation): https://arxiv.org/html/2412.11553v2
- l2tax (verifier citation): https://www.jbe-platform.com/content/journals/10.1075/sll.7.1.04beg
- laines (verifier citation): https://arxiv.org/abs/2304.05403
- leng25 (verifier citation): https://arxiv.org/html/2506.07612v1
- leonardi (verifier citation): https://arxiv.org/abs/2312.02672
- lepp26 (verifier citation): https://www.sign-lang.uni-hamburg.de/lrec/pub/26032.html
- lingo (verifier citation): https://arxiv.org/abs/2410.03187
- logos (verifier citation): https://arxiv.org/html/2505.10481v1
- lsfmouth (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC8185165/
- lucas02 (verifier citation): https://doi.org/10.1353/sls.2002.0020
- malaia (verifier citation): https://doi.org/10.1177/0023830911422201
- mamp (verifier citation): https://arxiv.org/abs/2308.07092
- manifold (verifier citation): https://arxiv.org/abs/1806.05236
- marrying (verifier citation): https://arxiv.org/html/2604.17090v1
- MASA: Motion-aware Masked Autoencoder with Semantic Alignment for Sign Language Recognitio (verifier extra evidence): https://arxiv.org/pdf/2405.20666
- mathe25 (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC11858887/
- mccullough (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC2681241/
- MoGloss: Joint Motion and Pseudo-Gloss Pretraining for American Sign Language Understandin (verifier extra evidence): https://arxiv.org/pdf/2611.25333
- motionfix (verifier citation): https://arxiv.org/html/2408.00712
- motionpersona (verifier citation): https://arxiv.org/html/2506.00173v1
- motionx (verifier citation): https://arxiv.org/abs/2307.00818
- mphands (verifier citation): https://arxiv.org/abs/2006.10214
- mphands (verifier citation): https://ar5iv.labs.arxiv.org/html/2006.10214
- msclr (verifier citation): https://arxiv.org/html/2508.14889v1
- msksim (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC7351784
- mt12 (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC4606891
- ngt200 (verifier citation): https://arxiv.org/html/2409.15284v1
- nlaslr (verifier citation): https://arxiv.org/abs/2303.12080
- noisystudent (verifier citation): https://arxiv.org/abs/1911.04252
- nsa (verifier citation): https://arxiv.org/html/2312.02702.pdf
- ntu (verifier citation): https://arxiv.org/abs/1604.02808
- obrien (verifier citation): https://arxiv.org/abs/2604.24609
- oldmocap (verifier citation): https://arxiv.org/html/2511.11713v1
- oneeuro (verifier citation): https://gery.casiez.net/1euro
- openhandsssl (verifier citation): https://arxiv.org/abs/2110.05877
- parc (verifier citation): https://arxiv.org/html/2505.04002v1
- parish (verifier citation): https://pubmed.ncbi.nlm.nih.gov/2142199
- pba (verifier citation): https://arxiv.org/abs/1905.05393
- pdblend (verifier citation): https://mdpi.com/1424-8220/22/12/4463
- pgcgan (verifier citation): https://arxiv.org/html/2603.14409
- phc (verifier citation): https://arxiv.org/abs/2305.06456
- phcrepo (verifier citation): https://github.com/ZhengyiLuo/PHC
- physdiff (verifier citation): https://ar5iv.labs.arxiv.org/html/2212.02500
- posetransfer (verifier citation): https://arxiv.org/html/2506.09411v1
- PPDA: Physically Plausible Data Augmentation for wearable IMU HAR (verifier extra evidence): https://arxiv.org/abs/2508.13284
- priormdm (verifier citation): https://arxiv.org/html/2303.01418
- Proper Body Landmark Subset Enables More Accurate and 5X Faster Recognition of Isolated Si (verifier extra evidence): https://arxiv.org/html/2510.24887v3
- pu23 (verifier citation): https://arxiv.org/abs/2303.04566
- pyskl (verifier citation): https://raw.githubusercontent.com/kennymckormick/pyskl/main/pyskl/datasets/pipelines/pose_related.py
- PYSKL: Towards Good Practices for Skeleton Action Recognition (verifier extra evidence): https://arxiv.org/pdf/2205.09443
- randaugment (verifier citation): https://arxiv.org/abs/1909.13719
- ranges (verifier citation): docs/Augmentation_Ranges.md (repo)
- Ranges (repo) (verifier citation): docs/Augmentation_Ranges.md
- rathmann (verifier citation): https://linguisticsinamsterdam.nl/article/download/27873/28344/77142
- rioshs (verifier citation): https://arxiv.org/html/2507.17008v1
- rnr (verifier citation): https://arxiv.org/html/2410.23641
- robotka (verifier citation): https://arxiv.org/html/2606.11925
- Robust 3D Skeletal Joint Fall Detection in Occluded and Rotated Views (VIRA-GCN) (verifier extra evidence): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12609388/
- russell11 (verifier citation): https://home.cc.umanitoba.ca/~krussll/papers/Russell,%20Wilkinson,%20and%20Janzen%202011%20draft.pdf
- rvq (verifier citation): https://arxiv.org/html/2611.06781v1
- san (verifier citation): https://arxiv.org/pdf/2607.09263
- scenediffuser (verifier citation): https://arxiv.org/abs/2301.06015
- sehyr (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685
- semlex (verifier citation): https://arxiv.org/html/2310.00196v1
- sensors25occ (verifier citation): https://www.mdpi.com/1424-8220/25/4/1163
- shapmix (verifier citation): https://arxiv.org/abs/2407.12312v1
- shardeg (verifier citation): https://arxiv.org/abs/2505.18048
- shardeg (verifier citation): https://arxiv.org/html/2505.18048v2
- shi23 (verifier citation): https://arxiv.org/pdf/2308.12419
- shield18 (verifier citation): https://www.frontiersin.org/articles/10.3389/fpsyg.2018.00811/full
- shubert (verifier citation): https://arxiv.org/abs/2411.16765
- signavatars (verifier citation): https://arxiv.org/html/2310.20436v3
- signbertp (verifier citation): https://arxiv.org/abs/2305.04868
- signnet (verifier citation): https://arxiv.org/abs/2606.24361
- signrr (verifier citation): https://arxiv.org/pdf/2608.28568
- signverse (verifier citation): https://arxiv.org/pdf/2605.01720
- simdiff (verifier citation): https://arxiv.org/pdf/2509.20927
- Simulated whole-hand removal at 10-40% on KArSL, with recovery strategies (Preprints 20261 (verifier extra evidence): https://www.preprints.org/manuscript/202611.1266
- sinc (verifier citation): https://arxiv.org/abs/2304.10417
- skcutmix (verifier citation): https://pure.psu.edu/en/publications/skeleton-cutmix-mixing-up-skeleton-with-probabilistic-bone-exchan/
- skelemix (verifier citation): https://arxiv.org/pdf/2207.03065
- Skeleton long-tail / mixing papers (Shap-Mix 2407.12312, Balanced Representation Learning  (verifier extra evidence): https://arxiv.org/abs/2407.12312
- Skeleton-Based Data Augmentation for Sign Language Recognition Using Adversarial Learning  (verifier extra evidence): https://doaj.org/article/a427a24051744b9daa703a93d63c292c
- skeleton2vec (verifier citation): https://arxiv.org/pdf/2401.00921
- skeleton2vec (verifier citation): https://arxiv.org/html/2401.00921
- smoodi (verifier citation): https://arxiv.org/abs/2407.12783
- smoothnet (verifier citation): https://arxiv.org/abs/2112.13715
- spoken2sign (verifier citation): https://arxiv.org/abs/2401.04730
- spoter (verifier citation): https://openaccess.thecvf.com/content/WACV2022W/HADCV/papers/Bohacek_Sign_Pose-Based_Transformer_for_Word-Level_Sign_Language_Recognition_WACVW_2022_paper.pdf
- SSLR: A Semi-Supervised Learning Method for Isolated Sign Language Recognition (verifier extra evidence): https://arxiv.org/html/2504.16640v1
- stars (verifier citation): https://arxiv.org/pdf/2407.10935
- strokegan (verifier citation): https://arxiv.org/abs/2406.09451v1
- stvgcn (verifier citation): https://arxiv.org/html/2501.05066v1
- surreact (verifier citation): https://arxiv.org/pdf/1912.04070
- surreact (verifier citation): https://ar5iv.labs.arxiv.org/html/1912.04070
- synthda (verifier citation): https://developer.nvidia.com/blog/improving-synthetic-data-augmentation-and-human-action-recognition-with-synthda
- tacnn (verifier citation): https://arxiv.org/pdf/2112.04178
- taco (verifier citation): https://arxiv.org/html/2401.08399v2
- tagn (verifier citation): https://ar5iv.labs.arxiv.org/html/2312.06797
- tamminga (verifier citation): https://par.nsf.gov//servlets/purl/10472381
- tanda (verifier citation): https://arxiv.org/abs/1709.01643
- teachaugment (verifier citation): https://arxiv.org/abs/2202.12513
- tm10 (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC2895670/
- tm12 (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC4489421/
- tol (verifier citation): docs/augmentation-evidence/reports/Sign augmentation tolerance evidence.md
- Towards Multi-View Sign Language Understanding: A Benchmark Dataset and Baseline (MVSign) (verifier extra evidence): https://arxiv.org/abs/2604.18184
- tran15 (verifier citation): https://researchwith.stevens.edu/en/publications/evaluating-intelligibility-and-battery-drain-of-mobile-sign-langu/
- trivialaugment (verifier citation): https://arxiv.org/abs/2103.10158
- trumans (verifier citation): https://arxiv.org/abs/2403.08629
- twoperson (verifier citation): https://arxiv.org/abs/2404.05490
- uda (verifier citation): https://arxiv.org/abs/1904.12848
- unik (verifier citation): https://arxiv.org/pdf/2107.08580
- upose3d (verifier citation): https://arxiv.org/abs/2404.14634
- valstm (verifier citation): https://arxiv.org/abs/1703.08274
- verahand (verifier citation): https://arxiv.org/abs/2610.32517
- walsh (verifier citation): https://arxiv.org/html/2506.09643
- walshpdf (verifier citation): https://personalpages.surrey.ac.uk/r.bowden/publications/2025/Walsh_SLTAT2025pp.pdf
- watkins24 (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC10781993/
- Weak Hand Variation in Philadelphia ASL: A Pilot Study (verifier extra evidence): https://repository.upenn.edu/pwpl/vol25/iss2/15
- weast (verifier citation): https://mavmatrix.uta.edu/linguistics_tesol_dissertations/73
- Week 5 (repo) (verifier citation): docs/Week5_Face_Finger_Augmentations.md
- wilbur09 (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC2837852
- wilbur09 (verifier citation): https://doi.org/10.1177/0023830909103174
- wilbur94 (verifier citation): https://cnlse.es/es/recursos/biblioteca/eyeblinks-and-asl-phrase-structure
- wilburschick (verifier citation): https://doi.org/10.1177/002383098703000402
- woods (verifier citation): https://pmc.ncbi.nlm.nih.gov/articles/PMC10672608
- xin24 (verifier citation): https://www.mdpi.com/2079-9292/13/4/747
- zelezny (verifier citation): https://arxiv.org/html/2507.01532v1
- Zhang et al. View adaptive neural networks (TPAMI version) (verifier extra evidence): https://arxiv.org/pdf/1804.07453
- Zuo et al., Spoken2Sign with 3D avatars (SMPL-X): 3D keypoint augmentation (verifier extra evidence): https://arxiv.org/pdf/2401.04730
- zuo24 (verifier citation): https://arxiv.org/abs/2401.05336v2

##### Further URLs from the reviews

- review CROSS: https://aclanthology.org/2026.wslp-1.10/
- review G: https://albumentations.ai/explore/transform/OpticalDistortion/docs/
- review L: https://api.crossref.org
- review L: https://api.openalex.org/works/doi:10.1109/access.2024.3481254
- review L: https://api.openalex.org/works/doi:10.1145/3659589
- review L: https://ar5iv.labs.arxiv.org/html/1712.02779
- review G: https://ar5iv.labs.arxiv.org/html/2012.01405
- review L: https://ar5iv.labs.arxiv.org/html/2102.08310
- review X: https://ar5iv.labs.arxiv.org/html/2308.10809
- review L: https://arxiv.org/abs/1712.02779
- review G: https://arxiv.org/abs/1804.07453
- review L: https://arxiv.org/abs/1905.00397
- review T: https://arxiv.org/abs/1909.09422
- review Y: https://arxiv.org/abs/1909.10488
- review T: https://arxiv.org/abs/2007.15951
- review L: https://arxiv.org/abs/2010.11882
- review L: https://arxiv.org/abs/2011.01156
- review L: https://arxiv.org/abs/2106.04009
- review X: https://arxiv.org/abs/2107.08580
- review L: https://arxiv.org/abs/2109.05830
- review O: https://arxiv.org/abs/2109.07431
- review G: https://arxiv.org/abs/2205.09443
- review L: https://arxiv.org/abs/2210.08520
- review L: https://arxiv.org/abs/2210.14271
- review O: https://arxiv.org/abs/2211.12883
- review L: https://arxiv.org/abs/2302.05499
- review H: https://arxiv.org/abs/2402.04820
- review O: https://arxiv.org/abs/2403.17827
- review H: https://arxiv.org/abs/2405.03545
- review Y: https://arxiv.org/abs/2405.05691
- review T: https://arxiv.org/abs/2410.23641
- review T: https://arxiv.org/abs/2412.11553
- review H: https://arxiv.org/abs/2603.11383
- review L: https://arxiv.org/abs/2604.17090
- review X: https://arxiv.org/abs/2605.01720
- review L: https://arxiv.org/abs/2606.13022
- review O: https://arxiv.org/abs/2607.17769
- review O: https://arxiv.org/abs/2608.04196
- review X: https://arxiv.org/abs/2611.25333
- review L: https://arxiv.org/html/2202.12513
- review CROSS: https://arxiv.org/html/2304.05403v1
- review Y: https://arxiv.org/html/2305.06456
- review O: https://arxiv.org/html/2312.02672
- review O: https://arxiv.org/html/2403.17827
- review Y: https://arxiv.org/html/2404.04430v1
- review O: https://arxiv.org/html/2404.05490v2
- review O: https://arxiv.org/html/2503.19307v1
- review H: https://arxiv.org/html/2503.20436
- review X: https://arxiv.org/html/2506.03481v1
- review Y: https://arxiv.org/html/2508.13284v1
- review O: https://arxiv.org/html/2509.09555v1
- review Y: https://arxiv.org/html/2509.20927
- review K: https://arxiv.org/html/2603.06661
- review L: https://arxiv.org/html/2606.13022
- review X: https://arxiv.org/html/2609.18772v2
- review G: https://arxiv.org/pdf/1703.08274
- review G: https://arxiv.org/pdf/2010.14742
- review G: https://arxiv.org/pdf/2012.01405
- review G: https://arxiv.org/pdf/2304.05403
- review G: https://arxiv.org/pdf/2409.15284
- review G: https://arxiv.org/pdf/2412.11553
- review G: https://arxiv.org/pdf/2504.16640
- review G: https://arxiv.org/pdf/2507.01532
- review G: https://arxiv.org/pdf/2603.06661
- review G: https://arxiv.org/pdf/2610.33200
- review H: https://doi.org/10.1037/0096-1523.7.2.430
- review H: https://doi.org/10.1075/sll.6.2.03nap
- review H: https://doi.org/10.1075/sll.7.1.04beg
- review H: https://doi.org/10.5334/labphon.45
- review F: https://github.com/google-ai-edge/mediapipe/blob/v0.10.9/docs/solutions/hands.md
- review G: https://github.com/kennymckormick/pyskl
- review H: https://journal.unnes.ac.id/journals/sji/article/view/42221
- review K: https://linguistlist.org/issues/16/16-2765/
- review G: https://openaccess.thecvf.com/content/WACV2024W/RWS/papers/Cormier_Enhancing_Skeleton-Based_Action_Recognition_in_Real-World_Scenarios_Through_Realistic_Data_WACVW_2024_paper.pdf
- review Y: https://pmc.ncbi.nlm.nih.gov/articles/PMC4293702
- review O: https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685/
- review T: https://pubmed.ncbi.nlm.nih.gov/?term=Effects+of+rate+of+presentation+on+the+reception+of+American+Sign+Language
- review K: https://scholarlypublications.universiteitleiden.nl/handle/1887/12147
- review G: https://support.apple.com/HT212315
- review H: https://www.ebi.ac.uk/europepmc/
