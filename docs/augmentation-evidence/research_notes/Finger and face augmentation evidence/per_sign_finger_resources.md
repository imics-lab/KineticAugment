# Per-sign finger annotation resources for gating finger augmentation (ASL)

Scope: lexical databases and datasets that say, per sign, which fingers matter (selected fingers, flexion,
spread, thumb), how to join them to recognition datasets, the phonology behind "selected vs non-selected",
and prior work that used per-sign phonological labels during training. Researched 2026-11-25.
Items marked **[unverified]** come from background knowledge, not from a source fetched in this session.

## ASL-LEX 2.0: handshape fields, value sets, coding unit, size, licence, download

### Takeaway
ASL-LEX 2.0 is the one public ASL lexicon with machine-readable per-sign finger features: 2,723 entries,
coded under Brentari's Prosodic Model, with Selected Fingers, Flexion, Flexion Change, Spread, Spread Change,
Thumb Position, Thumb Contact, Handshape and Non-dominant Handshape. Coding is per sign (per morpheme for
compounds), taken at sign onset, with change captured only by binary "change" flags, so there is no explicit
start and end handshape. The data sits on OSF at https://osf.io/zpha4/; the licence is stated inconsistently
(CC BY 4.0 vs CC BY-NC 4.0).

### Cited Findings
- Size: 2,723 sign entries, which map to 2,663 lemmas. ASL-LEX 1.0 had 993 signs. — [Sehyr et al. 2021, JDSD (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685); [asl-lex.org/about](https://asl-lex.org/about.html)
- The phonology block has "23 features, including dominant and non-dominant handshape and sign complexity", plus handshape reference images, per-morpheme coding, neighbourhood density and phonotactic probability. — [asl-lex.org/about](https://asl-lex.org/about.html)
- Coding is "guided by the Prosodic Model" (Brentari 1998), with modifications. — [Sehyr et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685)
- Field value sets as described in the paper text:
  - **Selected Fingers**: finger groupings (for example index; index+middle+ring+pinky). The thumb is selected only in special cases. The full list is not in the text. Sem-Lex reports **8 classes**. — [Sehyr et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685); [Sem-Lex Table 1](https://arxiv.org/html/2310.00196v1)
  - **Flexion**: the position of the selected fingers, with values including fully extended, fully closed, stacked and crossed, and NA when the thumb is the selected finger. The full key is in Supplementary Table S1. Sem-Lex reports **8 classes**. — same sources
  - **Spread**: spread / not spread / NA, which gives **3 classes**. — same sources
  - **Flexion Change**, **Spread Change** and **Ulnar Rotation** (wrist twist): present / absent. Sem-Lex lists Spread Change with 3 classes and Wrist Twist with 2. — same sources
  - **Thumb Position**: open / closed, **2 classes**. **Thumb Contact**: whether the thumb touches the selected fingers. The paper text gives this as +/-, but Sem-Lex counts **3 classes**, probably including NA. — same sources
  - **Handshape**: named categories, generated automatically and then collapsed or split by hand. The key is in Supplementary Table S2. Sem-Lex counts **58 classes**. **Non-dominant Handshape** uses the Battison inventory for asymmetrical signs with different handshapes and otherwise copies the dominant hand. Sem-Lex counts **56 classes**. — same sources
  - **Sign Type**: one-handed; symmetrical/alternating; asymmetrical with the same handshape; asymmetrical with different handshapes; plus SymmetryViolation and DominanceViolation. Sem-Lex counts **6 classes**. — same sources
- Coding unit and timing: one row per sign, and each sequential morpheme (for example in compounds) gets its own full coding. Flexion and spread are taken at morpheme onset, and thumb position "at the onset of the sign (or morpheme)". Change during the sign appears only as the binary change flags. Neighbourhood density and complexity use first-morpheme features only. — [Sehyr et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685)
- How Selected Fingers are assigned, with the rules applied in order: (1) the fingers that move; (2) if none move, the fingers that are neither fully extended nor fully flexed; (3) if both an extended and a flexed group could be non-selected, the extended group counts as selected. — [Sehyr et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685)
- The thumb is left out of Selected Fingers unless it is the only active digit. When the thumb is extended alongside other fingers, it goes into Thumb Position = open. For example, thumb+index+middle becomes SF = index+middle plus thumb open. — [Zero-shot cross-lingual handshape recognition, arXiv 2609.18772](https://arxiv.org/pdf/2609.18772) (it describes ASL-LEX conventions while mapping another scheme onto them)
- Reliability: only 50 signs (1.8%) were double-coded, with Cohen's kappa > .6 for every property (p < .01). — [Sehyr et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685)
- Cross-references: ASL Signbank, SLAAASh and ASL-CDI 2.0, plus English translations for 25% of signs. Each sign has a reference video with clip length, sign onset and sign offset. — [asl-lex.org/about](https://asl-lex.org/about.html)
- Download: https://osf.io/zpha4/ for both 1.0 and 2.0, and the paper names the same OSF project. — [asl-lex.org/download](https://asl-lex.org/download.html); [Sehyr et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685)
- Licence: the download page body says CC BY 4.0 for the database and visualisation, excluding the videos, which are "© ASL-LEX.org". The site footer says CC BY-NC 4.0. Contact: asllexproject@gmail.com. — [asl-lex.org/download](https://asl-lex.org/download.html); [asl-lex.org/about](https://asl-lex.org/about.html)
- Citations: Sehyr, Caselli, Cohen-Goldberg & Emmorey (2021), JDSD, doi:10.1093/deafed/enaa038; Caselli et al. (2017), Behavior Research Methods 49(2):784–801, doi:10.3758/s13428-016-0742-0. — [asl-lex.org/download](https://asl-lex.org/download.html)

### Inferences
- For a finger-noise gate, the useful ASL-LEX fields are: Selected Fingers (which fingers to protect), Flexion (the target posture of those fingers), Spread (whether inter-finger abduction is contrastive), Thumb Position and Thumb Contact (whether the thumb is free), and the change flags (whether the handshape changes mid-sign, which calls for gentler time-varying noise). Non-selected fingers are, by the coding rule, the fully open or fully closed rest group, so they are the natural home for larger noise.
- Because coding is at onset with no end handshape, signs with Flexion Change or Spread Change = 1 (for example opening or closing handshapes) are only partly described. A cautious gate would apply less finger noise to those signs over the whole clip.
- Thumb Position open/closed is a coarse binary. Thumb opposition and abduction angle within "open" are not coded, so the data does not settle how much the thumb may vary inside a class.
- Handshape (58 classes) could map to a hand-made per-handshape finger-tolerance table, which is coarser but simpler than combining the separate features.

### Gaps
- Exact CSV column names and file names on OSF were not confirmed. I could not open the OSF file listing. Background knowledge suggests columns such as `SelectedFingers.2.0`, `Flexion.2.0`, `ThumbPosition.2.0`, `Handshape.2.0` and `SignType.2.0` **[unverified]**.
- The full value lists for Selected Fingers (8) and Flexion (8), from Table S1, and the Handshape key (Table S2) were not retrieved. They are in the supplementary materials on OSF / OUP.
- Whether a "Second Selected Fingers" field exists was not confirmed. The paper text does not mention one.
- The licence conflict (CC BY vs CC BY-NC) is unresolved.

## Matching ASL-LEX to WLASL, ASL Citizen and Sem-Lex

### Takeaway
ASL Citizen and Sem-Lex were built on the ASL-LEX vocabulary, so they join almost fully. ASL Citizen's
vocabulary was "taken from ASL-LEX" (2,731 signs), and about 91% of Sem-Lex's lemmatised videos align to
ASL-LEX. WLASL joins only through English glosses: 754 of 2,000 glosses (about 38%), covering 48% of videos.
No official WLASL↔ASL-LEX mapping file was found apart from the code released with the Kezar et al. paper.

### Cited Findings
- **ASL Citizen**: 83,399 videos, 2,731 signs, 52 signers (49 Deaf, 3 hard of hearing; split 35 train / 6 val / 11 test). The vocabulary was "taken from ASL-LEX" and each video maps to an ASL-LEX entry. The paper's own experiments use no phonology. Its 2,731 count does not match ASL-LEX's 2,723, and the paper does not explain the gap. — [ASL Citizen, arXiv 2304.05934](https://arxiv.org/html/2304.05934)
- ASL Citizen download: https://www.microsoft.com/en-us/download/details.aspx?id=105253; direct zip https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip. The dataset licence is behind a "Dataset License" tab I could not read. Commercial use: ASL_Citizen@microsoft.com. — [MSR ASL Citizen project](https://www.microsoft.com/en-us/research/project/asl-citizen/)
- **Sem-Lex Benchmark** (Kezar et al., ASSETS 2023): 84,568 videos, 65,935 lemmatised, 3,149 signs, 41 Deaf signers. **60,203** lemmatised videos align with ASL-LEX and 5,732 with ASL SignBank (about 91% / 9%). Only the ASL-LEX-aligned videos carry phonology labels. — [Sem-Lex, arXiv 2310.00196](https://arxiv.org/html/2310.00196v1)
- Sem-Lex uses 16 ASL-LEX feature types (class counts): Major Location 5, Minor Location 37, Second Minor Location 37, Contact 2, Thumb Contact 3, Thumb Position 2, Non-dominant Handshape 56, Handshape 58, Selected Fingers 8, Flexion 8, Spread 3, Spread Change 3, Repeated Movement 2, Sign Type 6, Wrist Twist 2, Path Movement 8. — [Sem-Lex Table 1](https://arxiv.org/html/2310.00196v1)
- Sem-Lex feature-recognition accuracy (SL-GCN on pose, fine-tuned / multitask): Handshape 0.774/0.747, Non-dominant Handshape 0.835/0.817, Selected Fingers 0.911/0.902, Flexion 0.812/0.810, Thumb Position 0.915/0.915, Thumb Contact 0.917/0.911, Spread 0.884/0.880, Spread Change 0.903/0.895. — [Sem-Lex Table 5](https://arxiv.org/html/2310.00196v1)
- Sem-Lex access: https://github.com/leekezar/SemLex. Videos are released after agreeing to a terms-of-use form. Pose files were "available soon" at the time of fetching. The repo carries an Apache-2.0 tag, but it is unclear whether that covers the data. The README says 91,148 videos, which differs from the paper. Sem-Lex can be combined with ASL Citizen for about 174k videos. — [SemLex GitHub](https://github.com/leekezar/SemLex)
- **WLASL**: matched to ASL-LEX by English gloss. 754 of 2,000 WLASL glosses appear in ASL-LEX (about 38%), covering 9,438 of 21,083 videos (48%). Unmatched videos get the label −1, which is ignored in the loss. — [Kezar et al., EACL 2023, arXiv 2302.05759](https://ar5iv.labs.arxiv.org/html/2302.05759); code: https://github.com/leekezar/ImprovingSignRecognitionWithPhonology
- **WLASL-LEX** (Tavella et al. 2022): WLASL2000 crossed with ASL-LEX **1.0** by gloss gives 10,017 videos and 800 glosses, with 6 properties: flexion, major location, minor location, movement, selected fingers and sign type. No download URL or licence was seen on the ar5iv page. — [WLASL-LEX, arXiv 2203.06096](https://ar5iv.labs.arxiv.org/html/2203.06096)

### Inferences
- For a KineticAugment pipeline trained on WLASL, expect per-sign finger gating for only about half of the videos. A fallback is needed for the rest, for example uniform moderate noise, or a gate driven by a handshape classifier trained on Sem-Lex, which reaches about 0.91 accuracy on Selected Fingers.
- English-gloss matching is many-to-many and noisy (homonyms, variant signs). For the same gloss, ASL-LEX's citation form may use a different handshape variant from a WLASL video, so a gate should fail soft and never zero out noise entirely.
- ASL Citizen is the cleanest test bed: the same vocabulary and IDs as ASL-LEX, MediaPipe-friendly webcam video, and many signers.

### Gaps
- I did not confirm whether the ASL Citizen release includes ASL-LEX codes or IDs in its CSVs. The paper says each video maps to an entry, but the release schema was not inspected.
- No public, curated WLASL↔ASL-LEX mapping file was found besides the code in the Kezar et al. repo.
- The ASL Citizen dataset licence text was not retrieved.

## Other resources (Signbank, HamNoSys corpora, handshape datasets, PopSign)

### Takeaway
ASL Signbank (CC BY-NC-SA 4.0) carries per-sign phonology, including flexion and non-dominant handshape, but
I found no bulk download. HamNoSys corpora (DGS Corpus, Dicta-Sign) encode finger configuration in more detail
than ASL-LEX but are for other sign languages. Handshape image datasets give per-image labels, not per-sign
rules. Nothing found beats ASL-LEX 2.0 for ASL per-sign finger gating.

### Cited Findings
- ASL Signbank (Haskins/Yale, https://aslsignbank.haskins.yale.edu/) is licensed CC BY-NC-SA 4.0, which bars commercial reuse. It provides an ELAN external controlled vocabulary at aslsignbank.com/static/ecv/asl.ecv. Search snippets show "Dominant hand - Flexion" (values 1–7) and "Nondominant Handshape" fields. No bulk-export page was found. — [ASL Signbank copyright](https://aslsignbank.haskins.yale.edu/about/copyright/); [conditions](https://aslsignbank.haskins.yale.edu/about/conditions/); [sign-lang LR compendium](https://www.sign-lang.uni-hamburg.de/lr/compendium/lex/aslsignbank.html)
- ASL-LEX 2.0 cross-references ASL Signbank, and Sem-Lex aligns videos to both, so Signbank IDs act as a second join key. — [asl-lex.org/about](https://asl-lex.org/about.html); [SemLex GitHub](https://github.com/leekezar/SemLex)
- SLP-AA (Sign Language Phonetic Annotator-Analyzer) defines handshapes per joint. Its documentation distinguishes fully flexed from extended joints, and for "L" it notes the non-selected fingers (middle, ring, pinky) are tucked and fully flexed. It is a joint-level transcription tool and could serve as a template for defining finger tolerance. — [SLP-AA predefined handshapes](https://slp-aa.readthedocs.io/en/latest/predefined_handshapes.html)
- The DGS-Korpus publishes a HamNoSys handshape chart, a reference for the HamNoSys base handshapes plus thumb and bending diacritics. — [HamNoSys Handshapes (DGS-Korpus PDF)](https://www.sign-lang.uni-hamburg.de/dgs-korpus/files/inhalt_pdf/HamNoSys_Handshapes.pdf)
- A 2026 zero-shot cross-lingual handshape paper maps other annotation schemes onto the 5 ASL-LEX handshape features (selected fingers, flexion, spread, thumb position, thumb contact) plus handshape. This shows the ASL-LEX scheme being used as a common label space. — [arXiv 2609.18772](https://arxiv.org/pdf/2609.18772)
- Zhang & Duh (EMNLP Findings 2023) added gloss-level handshape labels to PHOENIX14T (DGS) for continuous recognition. — [handshape.pdf, JHU](https://www.cs.jhu.edu/~xzhan138/papers/handshape.pdf); [ACL Anthology 2023.findings-emnlp.198](https://preview.aclanthology.org/update-py-deps/2023.findings-emnlp.198/)
- 1-Million-Hands (Koller, Ney & Bowden, CVPR 2016, "Deep Hand"): about 1M hand crops weakly labelled with roughly 60 Danish/NZSL-dictionary handshape classes, plus about 3k manually labelled PHOENIX frames. It labels images per frame, not per sign. **[unverified in this session]**
- PopSign ASL (Georgia Tech/Google, 2023): isolated signs from a 250-sign vocabulary, the one used in the Kaggle Isolated Sign Language Recognition competition. I found no per-sign phonology field in it. **[unverified in this session]**

### Inferences
- For ASL, Signbank is useful mainly as a cross-check and an ID bridge, not as the primary source, given its NC-SA licence and lack of bulk export.
- HamNoSys or DGS resources are worth using only for joint-level (bending and thumb) detail that ASL-LEX lacks. They do not cover ASL vocabulary.
- PopSign / Kaggle ASL glosses (250) could be matched to ASL-LEX by English gloss in the same way as WLASL. The match rate is unknown.

### Gaps
- No confirmed bulk download or field schema for ASL Signbank phonology.
- Dicta-Sign, Hand Talk and the Sem-Lex "handshape heads" licences and contents were not checked.
- No fingerspelling-specific per-letter finger-tolerance resource was investigated. Letters have fixed handshapes, so a 26-row hand-made table would be enough.

## Phonology: selected vs non-selected fingers and how much each may vary

### Takeaway
In Brentari's Prosodic Model, which underlies ASL-LEX, the handshape node splits into selected and non-selected
fingers. Selected fingers carry contrast (which fingers, their joint configuration, spread). Non-selected
fingers are restricted to fully open or fully closed and are essentially redundant, so they can vary more
without changing the sign. The thumb is coded separately and coarsely (open/closed, contact). No source found
gives measured cross-signer variability per finger class.

### Cited Findings
- ASL-LEX follows Brentari (1998): non-selected fingers "must either be fully open or fully closed". Selected fingers are those that move or, failing that, those not in a fully extended or fully flexed rest position. — [Sehyr et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685)
- In the Brentari (1998) hierarchy, the handshape node branches into selected-fingers and unselected-fingers feature classes, and selected fingers branch further into joint complexity and finger complexity. Finger-group complexity classes are defined from this structure, with low-complexity groups having a single, non-branching elaboration. — [PMC3665423 figure](https://pmc.ncbi.nlm.nih.gov/articles/PMC3665423/figure/F3); [PMC3758436](https://pmc.ncbi.nlm.nih.gov/articles/PMC3758436)
- Eccarius & Brentari (2008), "Handshape coding made easier: a theoretically based notation for phonological transcription", Sign Language & Linguistics 11(1):69–101, doi:10.1075/sll.11.1.11ecc. It is the coding system built on this hierarchy. The full text was not retrieved. — [Benjamins](https://benjamins.com/catalog/sll.11.1.11ecc)
- Eccarius's later data-glove work notes that earlier coding relied on visually salient categories rather than measured joint angles. — [search result summary pointing to Benjamins / SLL 18001](https://lwc1.benjamins.com/catalog/sll.18001.weh) (the claim was seen in a snippet only, so it is weak)
- Background, **[unverified in this session]**: Mandel (1981) proposed the Selected Finger Constraint, which allows one specified set of selected fingers per sign (morpheme), with changes only in their joint configuration. Battison (1978) gave the Symmetry Condition (in two-handed signs where both hands move, the handshapes are identical) and the Dominance Condition (if the hands differ, the passive hand is still and uses one of a small set of unmarked handshapes: B, A, S, 1/G, C, O, 5). Unmarked handshapes such as B, A/S, 5, 1, C and O are the most frequent and earliest acquired. Brentari treats the non-selected fingers' open/closed value as predictable from the selected fingers' configuration, which is why they carry no contrast.

### Inferences
- A defensible per-sign gate built from ASL-LEX:
  - **Selected fingers**: low noise on the flexion pattern, kept within the coded Flexion class. Keep spread state if Spread is contrastive (spread / not spread), and allow only small abduction jitter.
  - **Non-selected fingers**: larger noise, but stay on the same side, open or closed. They can vary between fully extended and partly relaxed (or curled), but must never cross into the selected group's configuration, since that would make them look selected.
  - **Thumb**: moderate noise if Thumb Position is open and Thumb Contact is absent. Low noise if Thumb Contact is present, because contact is coded and contrastive, or if the thumb is the sole selected finger.
  - **Non-dominant hand**: in Battison-type asymmetric signs it uses a small unmarked set and is static, so it tolerates moderate noise, but its handshape class should be preserved because it is coded and contrastive (56 classes).
- The theory gives a qualitative ordering (non-selected > thumb-free > selected), not magnitudes. Noise sizes still need calibrating, for example against the MediaPipe signer spread already measured in this repo.

### Gaps
- No source found quantifies how much non-selected fingers or the thumb vary across signers in degrees. The phonetic-variation literature (Eccarius data gloves; Brentari, Eccarius and others on handshape variation and iconicity) was not retrieved and is the best lead.
- The Mandel and Battison specifics above need checking against the primary texts.

## Prior work using per-sign phonological labels to guide training (augmentation or loss weighting)

### Takeaway
Per-sign ASL-LEX labels have been used only as auxiliary multi-task targets, with unweighted summed
cross-entropy, curriculum ordering, or handshape heads. I found no published work that uses them to gate or
scale augmentation per sign or per finger, so KineticAugment's idea appears new. That conclusion rests on
limited searching.

### Cited Findings
- Kezar, Thomason & Sehyr (EACL 2023), "Improving Sign Recognition with Phonology": auxiliary heads for ASL-LEX phoneme types on WLASL. Total loss = gloss CE + Σ phoneme CE, with no weights. The best pair of heads was Dominant Handshape + Minor Location, giving +3–9% top-1 and +8.7 points top-1 for SL-GCN on WLASL-all. Using all 16 heads helped less. — [arXiv 2302.05759](https://ar5iv.labs.arxiv.org/html/2302.05759)
- Sem-Lex: phonological features were recognised at about 85% accuracy. Training them as an auxiliary target gave +6% few-shot and +2% overall ISR accuracy, again with summed CE and no per-feature weights. — [Sem-Lex, arXiv 2310.00196](https://arxiv.org/html/2310.00196v1)
- "Exploring Strategies for Modeling Sign Language Phonology": curriculum learning reached about 87% average accuracy across phoneme types, beating fine-tuning and multitask for most of them. — [arXiv 2310.00195](https://arxiv.org/html/2310.00195v1)
- Zhang & Duh (2023): handshape-aware continuous SLR that optimises CTC plus frame-level handshape cross-entropy on PHOENIX14T. — [JHU PDF](https://www.cs.jhu.edu/~xzhan138/papers/handshape.pdf)
- A search for phonology-aware data augmentation found no papers. — search on "sign language recognition phonology-aware augmentation handshape loss weighting", 2026-11-25

### Inferences
- The auxiliary-head results show that handshape and selected-finger labels carry information the classifier uses, which supports protecting those dimensions from destructive noise.
- An alternative to gating augmentation is an auxiliary SF / Flexion / Thumb head on augmented samples: if the augmentation alters the coded features, the head's loss penalises it. That makes the labels a check on augmentation validity.

### Gaps
- Searching was limited (one targeted query). Workshop papers (SLTAT, sign-lang@LREC) may contain phonology-conditioned augmentation and were not exhaustively checked.
- Per-feature accuracy in Kezar et al. 2023 (their Figure 3) was not retrieved.
