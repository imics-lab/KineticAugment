# Linguistically grounded and generative augmentations for sign language recognition

Research date: 2026-12-01. Scope: augmentations for a classifier that reads raw MediaPipe Holistic landmarks as a time series, produced through the KineticAugment SMPL-X (body, MANO hands, FLAME-like face/jaw) edit-and-readback pipeline. Focus on ASL; other sign languages where the phenomenon generalises.

How to read these notes:

- This file deliberately goes beyond two existing project notes, which already verify much of the core phonology: `docs/augmentation-evidence/linguistics.md` (lowering, weak drop, dominance, categorical perception, timing, ASL-LEX gating) and `docs/augmentation-evidence/reports/Finger and face augmentation evidence.md` (finger ranges, mouth vs upper-face scope). Where a finding comes from those notes, the primary-source URL they verified is cited and the note says "(via project notes)". I did not re-open those primary sources in this session.
- "(search summary)" marks a claim I saw only in a search-engine summary of the named page, not in the page itself. Treat these as leads.
- Every row in the catalogue tables names an edit. The edit and the label-risk judgement are my inferences; the phenomenon column is the cited part.
- "Recognition evidence" says "none found" when I found no recognition experiment for that augmentation. That is the common case: almost all linguistic studies measure production or perception, not classifier robustness.

---

## 1. Phonological parameters: which variations are allophonic and safe to vary?

### Takeaway
Location (downward, toward the midline, front/back), movement size, rate, within-category finger and thumb detail, hand dominance and (for a gated subset) the weak hand are the parameters natural signing varies without changing the sign. Handshape category, palm-orientation category, movement shape, repetition structure and contrastive location must be held fixed, and each safe edit has a directional or per-sign gate that ASL-LEX 2.0 fields can supply.

### Cited Findings

Location
- Forehead signs such as KNOW are often produced lower; ~2,900 tokens from 200+ signers at 7 US sites show lowering constrained by linguistic and social factors, with change in progress (Lucas, Bayley, Rose & Wulf 2002) — [Lucas et al. 2002](https://doi.org/10.1353/sls.2002.0020) (via project notes)
- Motion capture of WONDER from 6 native signers at 3 rates: lowering occurred in all signers; rate, phonetic context and utterance position all mattered (Tyrone & Mauk 2010) — [Tyrone & Mauk 2010](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:PMC2895670) (via project notes)
- Vertical location of KNOW tracked the following sign (r² ≈ 0.78) far more than the preceding one (r² ≈ 0.14); in fast signing the preceding point's endpoint dropped ~150 mm; shifts also occurred left-right and front-back (Mauk & Tyrone 2012) — [Mauk & Tyrone 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC4606891) (via project notes)
- Faster rate caused unexpected leftward shifts toward the midline; forward or sideways shifts "cannot create a different lexical item"; rate also causes handshape and location undershoot (Tyrone & Mauk 2016, citing Mauk 2003) — [Tyrone & Mauk](https://pmc.ncbi.nlm.nih.gov/articles/PMC4489421) (via project notes)
- Corpus of 3,000+ tokens from 6 signers: lowering is mostly undershoot with a categorical process in a minority of signs; signers "systematically avoid contacting their eyes"; lowering is large at the forehead, small from nose level down; BROTHER (forehead) has a lowered tail while SISTER (chin) stays clustered, i.e. lowering acts on the higher member of a gender pair only (Russell, Wilkinson & Janzen 2011) — [Russell et al. 2011](https://home.cc.umanitoba.ca/~krussll/papers/Russell,%20Wilkinson,%20and%20Janzen%202011%20draft.pdf) (via project notes)
- Location minimal pairs: APPLE/ONION, MOTHER/FATHER (Battison 1974, tabulated on Wikipedia) — [ASL phonology (Wikipedia)](https://en.wikipedia.org/wiki/American_Sign_Language_phonology) (via project notes)
- Deaf signers show categorical perception only for contrastive handshape continua; "neither group exhibited CP for the place of articulation continua" (Emmorey, McCullough & Brentari 2003, via Baker et al. 2005) — [Baker et al. 2005 / summary](https://terpconnect.umd.edu/~idsardi/papers/2005memcog.pdf) (via project notes)
- Location-to-location coarticulation in ASL is weaker than vowel-to-vowel coarticulation in speech, and perceivers show "relatively little evidence of sensitivity" to it (Grosvald & Corina 2012) — [Grosvald & Corina 2012](https://doi.org/10.1075/sll.15.1.04gro) (via project notes)

Handshape
- The ASL 1-handshape has three main variants across 5,000+ tokens from 200+ signers, conditioned by grammatical function (first-order constraint), progressive and regressive assimilation to neighbouring signs, and social factors; the pattern is similar across US regions (Bayley, Lucas & Rose 2002) — [Bayley et al. 2002](https://doi.org/10.1017/s0954394502141020) (via project notes)
- Finger bending and thumb position in /B/ vary allophonically with context, e.g. whether fingertips contact the body — [ASL phonology (Wikipedia)](https://en.wikipedia.org/wiki/American_Sign_Language_phonology) (via project notes)
- Handshape minimal pair CAR/WHICH; orientation pair TEMPORARY/TRAIN; movement pair PROPOSE/MAYBE (Battison 1974) — [ASL phonology (Wikipedia)](https://en.wikipedia.org/wiki/American_Sign_Language_phonology) (via project notes)
- ASL-LEX 2.0 codes 2,723 signs for Selected Fingers, Flexion, Spread, Thumb Position, Thumb Contact and Flexion/Spread Change under Brentari's Prosodic Model (Sehyr et al. 2021) — [Sehyr et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685) (via project notes)
- The project's finger report found no source giving between- or within-signer SDs (degrees) of finger joint angles for the same handshape; recommended noise is bounded by class margins, with the thumb and selected fingers tightest — [project report](../../reports/Finger%20and%20face%20augmentation%20evidence.md)

Movement, size, stress
- Whispered (short-distance) signing reduces movement and shouted (long-distance) signing enlarges it in Sign Language of the Netherlands; in enlarged signing handshape or orientation changes can be carried out as location changes, and the reverse in reduced signing; lexical entries specify perceptual targets (Crasborn 2001) — [Crasborn 2001 (LINGUIST List)](https://dev.linguistlist.org/issues/16/2765/) (via project notes)
- Linguistic stress shows up as sharp sign boundaries, signs produced higher in space, added path movement for signs lacking one, repetition and non-manual change; size and intensity changes were only partially confirmed (Wilbur & Schick 1987) — [Wilbur & Schick 1987](https://doi.org/10.1177/002383098703000402) (via project notes)
- Adult learners reproducing unfamiliar isolated signs often proximalize, pulling movement to joints nearer the torso (Mirus, Rathmann & Meier 2001) — [search summary of L2 literature](https://www.jbe-platform.com/content/journals/10.1075/sll.7.1.04beg); record [Mirus et al. 2001](https://doi.org/10.2307/j.ctv2rh296t.10) (search summary)

Timing, repetition, aspect
- Signers change rate by changing sign duration, not sign count; faster rate also shortens pauses, brow raises and blinks (Wilbur 2009) — [Wilbur 2009](https://doi.org/10.1177/0023830909103174) (via project notes)
- Telic verbs (THROW, HIT) end with significantly greater deceleration than atelic verbs (SWIM, TRAVEL), robust to sentence position (Malaia & Wilbur 2011/2012) — [Malaia & Wilbur](https://doi.org/10.1177/0023830911422201) (via project notes)
- Aspectual modulations change reduplication, holds, tension and rate (Klima & Bellugi 1979; Rathmann 2005 reduces them to continuative, iterative, habitual, hold, conative) — [Linguistics in Amsterdam summary](https://linguisticsinamsterdam.nl/article/download/27873/28344/77142) (via project notes)
- ASL-LEX 2.0 sign durations average 851 ms (SD 301), from one model signer — [Sehyr et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685) (via project notes)

Hands: dominance, weak drop, weak freeze, weak lowering, weak add/prop
- "Signing with the left or the right hand is not lexically contrastive in ASL"; dominant/weak are abstract phonological roles (Becker 2022) — [Becker 2022](https://par.nsf.gov/biblio/10401592/media/xml) (via project notes)
- In ChicagoFSWild, 522 of 7,425 fingerspelling sequences (~7%) are left-handed; flipping them and training a right-hand-only recognizer gave the same letter accuracy (76.0% vs 76.1%) (Shi 2023) — [Shi 2023](https://arxiv.org/pdf/2308.12419) (via project notes)
- Corpus NGT, 92 signers: the dominant hand in a sign does not always match the preferred hand; reversal rates vary strongly by signer and are mostly functional (contrast marking) — [CORDIS "On the other hand"](https://cordis.europa.eu/project/id/210373/reporting/pl) (via project notes)
- Weak Drop is a post-lexical process (Padden & Perlmutter 1987); Battison (1974) noted it can neutralize PURPLE/PARTY; blocking conditions (Brentari 1998): alternating movement with same handshape (BICYCLE), continuous hand contact (WITH), contact between analogous hand parts (SCHOOL), certain orientations (WHEN, JAIL), and type-3 contact with non-palm weak-hand parts (AREA) — [Becker 2022](https://par.nsf.gov/biblio/10401592/media/xml) (via project notes)
- 40 Deaf signers rated one-handed forms of highly iconic two-handed signs more acceptable than those of less iconic signs — [Becker 2022 abstract](https://par.nsf.gov/biblio/10401592) (via project notes)
- Weak-hand freeze: if both hands move, the non-dominant hand may stay fixed instead of dropping — [Becker 2022 (search summary)](https://par.nsf.gov/servlets/purl/10401592)
- A Philadelphia ASL pilot (Tamminga, Fisher & Hochgesang) describes weak-hand lowering "to a variable degree relative to the dominant hand, up to and including omission" — [search summary; URL attribution unverified](https://par.nsf.gov//servlets/purl/10472381)
- Lepp, De Sisto & Shterionov (LREC 2026 sign-lang workshop) model weak add, weak prop and weak drop as "constrained adjustments within the phonological system"; the abstract gives no corpus rates and does not mention dominance reversal — [Lepp et al. 2026](https://www.sign-lang.uni-hamburg.de/lrec/pub/26032.html) (abstract read this session)
- Battison's Symmetry and Dominance Conditions: both hands moving share handshape and movement; if handshapes differ, the weak hand is static and limited to a small unmarked set (Napoli & Wu 2003) — [Napoli & Wu](https://doi.org/10.1075/sll.6.2.03nap) (via project notes)

Recognition evidence tied to phonology
- Training pose-based ISLR models with ASL-LEX 2.0 phonological features as auxiliary outputs (16 phoneme types, masked when a WLASL gloss is missing; 48% of videos labelled) gave a nearly 9-point absolute gain on WLASL-2000, consistent across architectures (Kezar, Thomason & Sehyr, EACL 2023) — [Kezar et al. 2023](https://aclanthology.org/2023.eacl-main.200) (search summary)
- Sem-Lex Benchmark (2023): phonological features recognized at ~85%; joint phoneme + gloss learning gave +6% few-shot ISR and +2% overall — [Sem-Lex](https://arxiv.org/html/2310.00196v1) (search summary)

### Inferences

Catalogue (edit = SMPL-X/landmark implementation; risk = when the label could change).

| # | Augmentation | Phenomenon modelled (source) | Edit in the SMPL-X/landmark pipeline | Label-safety risk | Recognition evidence |
|---|---|---|---|---|---|
| P1 | Directional forehead lowering | Lowering of forehead signs (Lucas 2002; Tyrone & Mauk 2010; Russell 2011) | Offset dominant-wrist target downward by a sampled fraction of the forehead-to-cheek distance; re-solve arm IK; keep hand pose | Unsafe for the higher member of location pairs (FATHER/MOTHER, BROTHER/SISTER, MAN/WOMAN) when it crosses toward chin; never lower into the eyes; never raise low signs | none found |
| P2 | Rate-coupled lowering | Lowering grows with rate (Tyrone & Mauk 2010, 2016) | Couple P1 magnitude to the sampled time-compression factor | As P1 | none found |
| P3 | Midline drift | Leftward/medial shift at fast rate (Tyrone & Mauk 2016) | Shift hand targets 1–5 cm medially for neutral-space and body-anchored signs | Low; laterality contrasts on the body (side of chest, ipsi vs contra cheek) need checking | none found |
| P4 | Front/back depth shift | Forward/back shifts "cannot create a different lexical item" (Tyrone & Mauk 2016) | Translate hand trajectory along the body's forward axis, re-solve IK | Low except for contact signs (contact must survive) | none found |
| P5 | Coarticulatory onset/offset pull | Location tracks the following sign (r² ≈ 0.78) (Mauk & Tyrone 2012) | Blend the first/last ~20% of the trajectory toward a sampled neighbour-sign location (drawn from other clips' endpoints) | Low for the sign core; avoid moving holds | none found; weak perceptual salience (Grosvald & Corina 2012) suggests a classifier should be robust to it |
| P6 | Undershoot | Rate-driven location and handshape undershoot (Mauk 2003 via Tyrone & Mauk) | Shrink each movement's excursion toward its mean by 0–25%; blend handshape toward a relaxed hand by a small fraction mid-sign | Unsafe if undershoot erases a contact or a handshape change that is contrastive | none found |
| P7 | 1-handshape thumb variant | Three variants of 1 (Bayley et al. 2002) | For ASL-LEX Handshape = 1, sample thumb-extended vs thumb-closed MANO thumb pose | Unsafe if the target sign uses L handshape contrastively (thumb out); gate by ASL-LEX Thumb Position | none found |
| P8 | Handshape assimilation | Progressive/regressive assimilation (Bayley et al. 2002) | At onset/offset, blend MANO pose toward the handshape of a sampled neighbour sign (e.g. another clip's first/last frame) | Keep the sign core (middle 60%) untouched; never across selected-finger class during the core | none found |
| P9 | Within-class finger jitter | Allophony of /B/; categorical handshape perception (Emmorey 2003; Baker 2005) | Margin-aware MANO noise per finger, tight for selected fingers and thumb (project report ranges) | Crossing a Flexion/Spread/Thumb class (CAR/WHICH) | Kezar 2023 shows phonology is learnable and helpful; no direct jitter test found |
| P10 | Selected-finger spread jitter | Spread coded as 3-way contrast in ASL-LEX (Sehyr 2021) | Abduction noise only when Spread is not contrastive | Spread flips (e.g. V vs U-type contrasts) | none found |
| P11 | Thumb-position freedom | Thumb Position/Contact coded (Sehyr 2021) | Larger thumb noise only for open, no-contact thumbs | Thumb class change (A vs S type) | none found |
| P12 | Whisper (reduced) | Short-distance signing reduces movement (Crasborn 2001) | Scale path amplitude about the sign's centroid by 0.5–0.9; optionally distalize (move rotation from shoulder/elbow to wrist/fingers) | Path-shape distinctions must survive; tiny circles vs arcs may collapse | none found |
| P13 | Shout (enlarged) | Long-distance signing enlarges movement and converts handshape/orientation change into location change (Crasborn 2001) | Scale path 1.1–1.6; proximalize (transfer wrist rotation into elbow/shoulder rotation) | Enlarged signs may leave the signing space or hit body; check self-collision | none found |
| P14 | Proximalization / distalization | Learners proximalize (Mirus et al. 2001); register trades joints (Crasborn 2001) | Redistribute a movement's angular change across shoulder/elbow/wrist chain while holding the hand's world path approximately | Low for path; can change orientation contour if done naively | none found |
| P15 | Stress emphasis | Stress = higher location, sharp boundaries, added path, repetition (Wilbur & Schick 1987) | Raise sign 2–5 cm, sharpen onset/offset velocity; do NOT add repetition | Adding path or repetition to a sign without one can create a different sign or aspect; restrict to height + boundary sharpness | none found |
| P16 | Global tempo change | Rate realized as duration (Wilbur 2009) | Uniform time resampling within the ASL-LEX/WLASL duration spread | Low within natural range | Speed variation 1.5x gave the best pose-to-text test BLEU-4 in a stitching study (Walsh et al. 2025, §4) |
| P17 | Non-uniform warp that keeps endpoint deceleration | Telic deceleration marker (Malaia & Wilbur) | Warp only interior frames; keep last 15–20% velocity profile | Erasing the telic deceleration may confuse telic/atelic verb pairs | none found |
| P18 | Hold shortening / lengthening | Faster rate shortens pauses (Wilbur 2009) | Trim or extend near-static segments at sign start/end | Protractive aspect = held sign (Klima & Bellugi); avoid long holds in mid-sign | none found |
| P19 | Repetition count change | Reduplication marks aspect and noun/verb pairs (Klima & Bellugi 1979) | Remove or duplicate a cycle only for signs whose ASL-LEX Repeated Movement = + and whose dataset already shows mixed counts | High: iterative/habitual aspect, noun-verb pairs (e.g. CHAIR/SIT); treat as forbidden by default | none found |
| P20 | Palm-orientation jitter within category | TEMPORARY/TRAIN orientation contrast (Battison 1974) | Small forearm pronation/supination and wrist noise (±10° class-internal) | Crossing an orientation category | none found |
| P21 | Contact softening | Signers avoid eye contact; contact is coded (Russell 2011; Sehyr 2021) | Replace contact with near-contact (1–2 cm gap) or vice versa for non-contrastive contact signs | Contact = + vs − is coded in ASL-LEX; some pairs may hinge on it | none found |
| P22 | Whole-body mirror (dominance reversal) | Dominance non-contrastive (Becker 2022); ~7% left-handed (Shi 2023) | Reflect SMPL-X body, swap MANO hands, swap face sides | Lateralized-location signs (heart side) unverified | Flip of left-handed data gave equal accuracy in ChicagoFSWild (Shi 2023) |
| P23 | Weak drop | Post-lexical Weak Drop (Padden & Perlmutter 1987) with Brentari's blocking conditions | Replace weak-hand trajectory with a rest pose (or remove its landmarks to emulate MediaPipe missing hand) | Unsafe for type-3, contact, alternating-same-handshape, weak-hand-location signs; PURPLE/PARTY neutralization | none found for recognition; one-handed selfie corpus exists (§2) |
| P24 | Weak freeze | Weak hand stays static while dominant moves (Becker 2022) | Hold the weak hand at its first-frame pose for symmetric signs | Turns symmetric into asymmetric form; same gates as P23 | none found |
| P25 | Weak lowering | Variable weak-hand lowering up to omission (Tamminga et al., unverified URL) | Drop the weak-hand target vertically by a fraction of its height above the waist | Contact signs with the weak hand as base | none found |
| P26 | Weak add | Weak add (Lepp et al. 2026); Black ASL two-handed forms (§2) | Add a mirrored copy of the dominant hand for one-handed signs with known two-handed variants | High unless the two-handed variant is attested (WANT, TIRED, DON'T-KNOW, TEACHER); never generic | none found |
| P27 | Weak prop | Weak hand as a prop/base (Lepp et al. 2026) | Add a static weak hand beneath the dominant hand in neutral space | Speculative; may imitate type-3 signs | none found |

- Combining the ASL-LEX fields with these edits gives a per-sign "permission mask": P1–P2 need Major Location = head and a forehead minor location; P23–P25 need Sign Type = symmetric/alternating without contact; P7, P10, P11 need the finger fields; P19 needs Repeated Movement.
- The Kezar et al. result implies the phonological features that gate augmentations are also useful training targets. An augmentation that keeps the phonological labels fixed can be checked automatically by a phonology classifier (Sem-Lex style) before the sample is accepted.

### Gaps
- I found no numeric perceptual tolerances (mm, degrees) for handshape, orientation or location beyond the Russell et al. distributions; all magnitudes in the table are design choices.
- No recognition paper tests any individual phonological augmentation (lowering, weak drop, undershoot, assimilation) against a baseline. This is the largest gap.
- The Tamminga et al. weak-hand lowering finding came from a search summary; I could not confirm which URL hosts it.
- Lateralized body locations under mirroring: no source found.
- No source quantified how often each blocking condition applies across WLASL or ASL Citizen vocabulary.

---

## 2. Sociolinguistic variation: register, age, region, handedness, fluency, speed, space, one-handed signing

### Takeaway
Real signer populations vary in signing-space size, one- vs two-handed forms, dominance, rate and fluency; Black ASL and L2 learners give documented, directional variants, and selfie/phone signing gives a real one-handed register. Each maps to an SMPL-X edit, but L2 errors and regional lexical variants can cross into different signs and need generative or gated treatment.

### Cited Findings
- Black ASL (BASL; McCaskill, Lucas, Bayley & Hill 2011, *The Hidden Treasure of Black ASL*): Black signers were more likely than White signers to produce signs outside the typical signing space and to use two-handed citation forms; adverbs were most likely to use the larger space — [Wikipedia: Black ASL](https://EN.wikipedia.com/wiki/Black_ASL) (search summary); [Sage encyclopedia entry](https://sk.sagepub.com/ency/edvol/embed/the-sage-deaf-studies-encyclopedia/chpt/sociolinguistics-black-american-sign-language) (search summary)
- Two-handed variants named: WANT, DON'T-KNOW, TIRED, TEACHER; choice is conditioned by the handedness of neighbouring signs, and age (with school type: segregated vs integrated) is the significant social factor, older signers from segregated schools using two-handed forms more — [McCaskill et al. (UCLA course PDF)](https://linguistics.ucla.edu/people/zuraw/251_2020/McCaskill%20et%20al_KZ.pdf) (search summary)
- A McCaskill slideshow notes that the earlier finding that White signers use smaller signing space "may be becoming obsolete" — [DSDJ slideshow](https://quod.lib.umich.edu/d/dsdj/images/15499139.0005.010-slideshow.pdf) (search summary)
- 1-handshape variation is socially and linguistically conditioned but similar across US regions (Bayley et al. 2002) — [Bayley et al. 2002](https://doi.org/10.1017/s0954394502141020) (via project notes)
- Forehead lowering shows age-related change in progress and social conditioning (Lucas et al. 2002) — [Lucas et al. 2002](https://doi.org/10.1353/sls.2002.0020) (via project notes)
- L2 learners (hearing adults): an RIT study of 50 learners (2013–2015) found movement errors most frequent (~24%) followed by location (~20%) and palm orientation, handshape easiest — [RIT NTID poster](https://www.rit.edu/ntid/sites/rit.edu.ntid/files/pd/Symposium_2016/DSchlehofer_ITyler_poster.pdf) (search summary)
- Swiss German Sign Language learners: movement most error-prone, then location, orientation, handshape; most frequent combined error was movement + location — [Ebling et al. (SLL)](https://www.jbe-platform.com/content/journals/10.1075/sll.19002.ebl) (search summary); an LIS study reports the opposite ordering (handshape hardest, location easiest) — [Digiorgio, Fornasiero & Branchini](https://iris.unive.it/retrieve/721031e8-65ab-456e-9a61-185d590a5526/Digiorgio%2c%20Fornasiero%2c%20Branchini.pdf) (search summary)
- L2 error taxonomies separate motor errors (substitution, displacement, switch, addition, deletion, incompletion) from perception-driven errors (mirrorization, parallelization) — [Rosen/related review (SLL 7.1)](https://www.jbe-platform.com/content/journals/10.1075/sll.7.1.04beg) (search summary)
- Left and right-handed signers responded faster to right-handed models for simple one-handed signs (frequency effect); left-handers preferred matched handedness for complex two-handed asymmetric signs (Watkins & Thompson 2017) — [Watkins & Thompson 2017](https://research.birmingham.ac.uk/en/publications/the-relationship-between-sign-production-and-sign-comprehension-w/) (via project notes)
- Isharah-Selfie (Saudi Sign Language, 2026): 8,997 clips, 16 signers, 1,493 sentences recorded one-handed while holding a phone; frames show right hand only 49.1%, left hand only 16.6%, both hands 2.7%, no hands detected 31.6%; one-handed signing "compress[es] inherently bimanual gestures into a single active hand"; best CSLR model (CorrNet+) WER 39.83% test signer-independent, 68.29% on unseen sentences. The paper does not report accuracy of models trained on two-handed data — [Isharah-Selfie](https://arxiv.org/html/2610.33200v1) (read this session)
- Rate is realized via duration, with nonmanual shortening at fast rates (Wilbur 2009) — [Wilbur 2009](https://doi.org/10.1177/0023830909103174) (via project notes)
- Whisper/shout registers change movement size and joint use (Crasborn 2001) — [Crasborn 2001](https://dev.linguistlist.org/issues/16/2765/) (via project notes)

### Inferences

| # | Augmentation | Phenomenon (source) | Edit | Label-safety risk | Recognition evidence |
|---|---|---|---|---|---|
| S1 | Signing-space enlargement | BASL larger signing space (McCaskill et al. 2011) | Scale hand trajectories about the chest centroid by 1.1–1.4, re-solve IK, clamp at arm reach | Low for neutral-space signs; body-anchored signs must keep their anchor | none found |
| S2 | Signing-space compression | Smaller space, whisper register (Crasborn 2001; BASL comparison) | Scale 0.6–0.9 toward chest centroid | Path-shape collapse | none found |
| S3 | Two-handed citation restore (weak add) | BASL/older signers' two-handed forms of WANT, TIRED, DON'T-KNOW, TEACHER (McCaskill et al.) | Add mirrored weak hand only for a lexicon list of signs with attested two-handed variants | High outside the list | none found |
| S4 | One-handed phone/selfie register | Isharah-Selfie one-handed signing (2026) | Weak drop (P23) + weak hand placed in a "holding phone" pose near the face/chest + camera moved to arm's-length selfie view (near, low, wide-angle) | Weak-drop gates apply; selfie camera distorts depth | Dataset exists; no transfer result reported |
| S5 | Object-in-weak-hand register (cup, bag, phone) | One-handed signing while holding objects; I found no linguistic study (see Gaps) | Weak hand fixed in a grasp pose (MANO grasp) at waist or chest, optionally with occluded fingers in MediaPipe output | As S4; speculative | none found |
| S6 | Left-handed signer | ~7% left-handed in ChicagoFSWild (Shi 2023); signer-specific reversal rates (CORDIS) | Whole-body mirror (P22) at the clip level | Low | Shi 2023 |
| S7 | Per-sign dominance reversal within a right-handed signer | Functional reversals in Corpus NGT (CORDIS) | Mirror only the hands' role assignment (and arms) while keeping head/torso unmirrored | Moderate; mirroring body but not face is unnatural; use only for symmetric signs | none found |
| S8 | L2 "accent": proximalization | Learners pull movement toward torso (Mirus et al. 2001) | P14 with shoulder-heavy redistribution | Low if path preserved | none found |
| S9 | L2 "accent": movement imprecision | Movement most error-prone in L2 (RIT; Swiss DSGS) | Smooth noise on path curvature and direction, bounded so the movement class stays the same | High if path shape changes class (arc vs straight) | none found |
| S10 | L2 "accent": location displacement | Location errors ~20% in L2 (RIT) | Small location offsets in non-contrastive directions (P3–P4) | As P1 | none found |
| S11 | L2 "accent": handshape laxness | Handshape errors (LIS study) | Blend MANO pose 10–20% toward relaxed hand, keep class | Class crossing | none found |
| S12 | Mirrorization error | Learners mirror the model (L2 taxonomy) | Mirror the hand trajectory of a sign relative to the signer (as if copied face-to-face) | Equivalent to P22 for symmetric signs; for directional verbs it reverses agreement and changes meaning | none found |
| S13 | Native fast casual | Rate + lowering + undershoot co-occur (Tyrone & Mauk 2010; Wilbur 2009) | Joint sample of P2 + P6 + P16 with correlated magnitudes | Inherits P1/P6 gates | none found |
| S14 | Age-graded lowering | Lowering shows change in progress (Lucas 2002) | Bias P1 magnitude by a sampled "signer age" latent | As P1 | none found |
| S15 | Regional lexical variant | Regional variation in ASL (Lucas et al. project) | Not an edit: requires generating the other lexical form (§4 generative) or collecting it; never approximated by geometric edits | Different sign forms; label is the meaning, but edits cannot create them | none found |
| S16 | Older-signer slower tempo / larger holds | Inference only (no source found linking age to tempo) | P16 + P18 | Low | none found |
| S17 | Signer body-proportion change | Lexical entries specify perceptual targets (Crasborn 2001); the project memory notes MediaPipe inter-signer proportion spread is near noise floor | SMPL-X betas with targets re-anchored to body landmarks | Low | Project verdict: scrapped (proportion spread at noise floor) |

### Gaps
- No peer-reviewed study of one-handed signing while carrying an object (not a phone) turned up; S5 is purely speculative.
- No source quantified signing-space size in cm by register, age or ethnicity; BASL findings are categorical (inside vs outside typical space).
- Regional and generational lexical variants (e.g. older vs newer signs for the same concept) need a lexicon; I did not find a machine-readable ASL regional-variant list.
- L2 error rates conflict across sign languages (DSGS/ASL vs LIS ordering), so the most realistic L2 noise channel is unclear.
- Whether training on BASL-style space enlargement helps recognition on BASL signers is untested; I found no BASL recognition dataset.

---

## 3. Prosody and non-manuals: lexical vs grammatical

### Takeaway
For isolated citation-form labels, grammatical non-manuals (brow raise, wh-brow furrow, negative headshake, rate-linked blinks) are not part of the lexical item and are candidates for random insertion or removal; lexically specified mouth morphemes (NOT-YET with TH) and lexical facial expressions (UGLY) are part of the sign and must be preserved. The mouth is also where recognition gains are measured, so it deserves protection, not noise.

### Cited Findings
- Brow raise marks [−wh] operators (yes/no questions, topics, conditionals); ASL has raised, furrowed and neutral brow positions tied to [−wh], [+wh] and no operator (Wilbur & Patschke 1999) — [Wilbur & Patschke 1999](https://doi.org/10.1075/sll.2.1.03wil) (via project notes)
- Across 6 native signers and 3,500+ brow measurements, brow maxima rose 21% for yes/no questions and fell 30% for wh-questions relative to neutral (Weast 2008) — [project report](../../reports/Finger%20and%20face%20augmentation%20evidence.md) (via project notes)
- The negative headshake marks negation syntactically and aligns with constituents; "no negative sign was found to require a headshake" (Veinberg & Wilbur 1990) — [Veinberg & Wilbur 1990](https://doi.org/10.1353/sls.1990.0013) (via project notes)
- Lexically required mouth morpheme: NOT-YET requires TH, LATE has the same manual form without it (How2Sign, 2021) — [How2Sign](https://arxiv.org/pdf/2008.08143) (via project notes)
- Mouth morphemes are "almost always used in combination with individual manual signs" with "severe restrictions" on pairing (Bickford & Fraychineaud) — [project report](../../reports/Finger%20and%20face%20augmentation%20evidence.md) (via project notes)
- Deaf signers perceive linguistic facial expressions categorically but not affective ones (McCullough & Emmorey 2009) — [McCullough & Emmorey 2009](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:PMC2681241) (via project notes)
- Faster signing shortens brow raises, lowered brows and blinks (Wilbur 2009) — [Wilbur 2009](https://doi.org/10.1177/0023830909103174) (via project notes)
- On 12 DGS glosses, adding the mouth to the body raised top-1 from 80.53 to 88.24 (CSN) and 84.03 to 86.42 (MViT); adding the eyes was not significant — [project report citing arXiv 2507.20884](../../reports/Finger%20and%20face%20augmentation%20evidence.md) (via project notes)
- The current project face augmentation moves brows 0.27 mm, eyes 0.40 mm on average, below within-clip expression spread (1.3 mm) — [project report](../../reports/Finger%20and%20face%20augmentation%20evidence.md)
- UGLY is usually signed with a negative facial expression and can look like DRY in casual signing (Lifeprint, practitioner source) — [Lifeprint DRY](https://lifeprint.com/asl101/pages-signs/d/dry.htm) (via project notes)
- Adverbial mouth morphemes MM ('normal, relaxed'), TH ('careless'), CHA ('large') modify verbs (Liddell 1980; Bickford & Fraychineaud) — [Liddell 1980 record](https://doi.org/10.1515/9783112418260) (via project notes; content unverified)

### Inferences

| # | Augmentation | Phenomenon (source) | Edit | Label-safety risk | Recognition evidence |
|---|---|---|---|---|---|
| N1 | Yes/no brow raise overlay | [−wh] brow raise (Wilbur & Patschke 1999); +21% (Weast 2008) | FLAME/face expression: raise inner and outer brow landmarks by a Weast-scaled amount across a random sub-span | Low for citation labels; brow is categorical for Deaf perceivers, so it is "grammatical noise", not lexical | none found |
| N2 | Wh-brow furrow overlay | [+wh] brow lowering, −30% (Weast 2008) | Lower and draw brows together | Low, except wh-signs (WHAT, WHERE, WHO) where furrow is habitual; adding it is consistent, removing it may be less natural | none found |
| N3 | Negative headshake overlay | Syntactic headshake not required by any negative sign (Veinberg & Wilbur 1990) | Add a 2–4 Hz side-to-side head yaw of 5–15° to SMPL-X head/neck | Low for most signs; adding it to affirmative signs is grammatical negation in sentence context but does not change the gloss | none found |
| N4 | Headshake removal | Same | Damp head yaw oscillation on negative signs (NOT, NONE) | Low by Veinberg & Wilbur; but negative signs often co-occur with it, so removal is a domain shift | none found |
| N5 | Affirmative head nod | Grammatical nods (inference, no source opened) | Small head pitch oscillation | Low | none found |
| N6 | Head tilt / torso lean (role-shift-like) | Role shift and topic marking (no source opened this session) | Rotate SMPL-X spine/neck 5–15° yaw/roll for a sub-span | Low for citation forms; risk if a lexical sign uses body lean (none verified) | none found |
| N7 | Blink insertion / removal | Blinks shorten with rate (Wilbur 2009); blinks also mark prosodic boundaries (no source opened) | FLAME eyelid close for 100–300 ms at random or at sign boundaries | Low | Eyes add little to recognition (project report) |
| N8 | Eye-gaze shift | Gaze used for agreement/reference (no source opened) | Rotate FLAME eye/iris landmarks; MediaPipe iris points move | Low for citation forms; possibly meaningful for directional verbs | none found |
| N9 | Affective expression overlay | Affective expressions are not perceived categorically by signers (McCullough & Emmorey 2009) | Global FLAME expression blend (smile, frown, surprise) at low weight | Unsafe for signs with lexical facial expression (UGLY, perhaps SAD/HAPPY variants) | none found |
| N10 | Lexical mouth protection | NOT-YET/TH vs LATE (How2Sign); mouth helps recognition (DGS study) | Freeze jaw and lip landmarks or apply only sub-mm noise on signs flagged as having mouth morphemes | Mouth edits on these signs change the sign | Mouth adds up to +7.7 top-1 in DGS (project report) |
| N11 | Mouthing on/off (spoken-word mouthing) | ASL mouthing literature (Nadolske & Rosenstock 2007, record only) | Generate jaw opening sequences from a spoken-word viseme model or remove them | Unclear: mouthing can disambiguate manual homophones; unsafe until sign-specific data exist | none found |
| N12 | Adverbial mouth morpheme swap (MM/TH/CHA) | Adverbial mouth morphemes (Liddell 1980) | Overlay MM (lips pressed), TH (tongue out), CHA (open) on verb clips | Changes meaning at the adverbial level; gloss label unchanged in most datasets, but it is a different utterance; risky | none found |
| N13 | Rate-linked nonmanual shortening | Wilbur 2009 | When time-compressing manuals, shorten brow and blink events proportionally | Low | none found |

- The safe/unsafe split for isolated labels is: upper face (brows, eye gaze, blinks) and head (nod, shake, tilt) are grammatical or prosodic and may be overlaid; mouth and lexical facial expression are lexical and should be protected. This matches the project report's conclusion.

### Gaps
- I did not open primary sources this session for role shift, eye gaze, blinks as boundary markers or nods; these rows rely on general knowledge and are flagged "no source opened".
- No list exists (that I found) of ASL signs with obligatory mouth morphemes or lexical facial expressions; ASL-LEX does not code them in the fields I saw.
- No recognition study tests adding grammatical non-manuals to isolated clips.

---

## 4. Generative data: avatars, text/gloss-to-pose, stitching, retargeting, synthetic signers, minimal-pair negatives

### Takeaway
Generative sign data has measured benefits in two settings: retargeted mocap avatars in multi-view low-resource ISLR (NGT200: front-view top-1 0.14 → 0.43) and stitched isolated signs for translation pretraining (PHOENIX-2014T BLEU-4 11.32 → 14.71). Text-to-sign diffusion and token models (Neural Sign Actors, T2S-GPT, SignAvatars, Spoken2Sign) exist but have not been shown to improve isolated recognition, and a 2026 paper reports that a Neural Sign Actors reimplementation collapses. Phonology-driven minimal-pair negatives are unpublished; the closest work mines visually confusable negatives.

### Cited Findings

Avatars and retargeting
- NGT200 (Ranum, Wessels, Otterspeer, Bekkers, Roelofsen, Andersen; arXiv 2409.15284, 2024): ~200 3D-LEX mocap animations retargeted to a Ready Player Me avatar, rendered from three camera angles in Babylon.js, then MediaPipe Holistic; 600 avatar videos/pose sequences. Test on signer 3, top-1 (left/front/right): human signers 1+2 only 0.03/0.14/0.14; + avatar all 3 views 0.19/0.43/0.38; + avatar + SignBank front 0.32/0.48/0.43. No peer-reviewed venue listed — [NGT200](https://arxiv.org/html/2409.15284v1) (read this session)
- NGT200 also reports the difference between adding a human SignBank signer and adding avatar data is marginal, human slightly better — [NGT200](https://arxiv.org/html/2409.15284) (search summary)
- SignNet-1M (arXiv 2606.24361, ECCV 2026 per search summary): ~1M clips across ASL, DGS and CSL augmented with 3D-aware avatars and diffusion-based background and signer edits; cross-identity reenactment adds synthetic identities, which are counted in the signer total — [SignNet-1M](https://arxiv.org/abs/2606.24361) (search summary)
- SignAvatars (Yu et al., ECCV 2024): large-scale 3D holistic sign motion dataset with SMPL-X annotations, 70,000 videos from 153 signers, isolated and continuous, with 3D sign recognition as a task — [SignAvatars](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/00653.pdf) (search summary)
- SMPLify-SL (Forte et al., CVPR 2023): SMPL-X reconstruction of isolated signs with linguistic priors; human participants identified signs from avatar renderings — [Forte et al. 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Forte_Reconstructing_Signing_Avatars_From_Video_Using_Linguistic_Priors_CVPR_2023_paper.pdf) (search summary)
- DexAvatar (arXiv 2512.21054): 3D sign reconstruction with hand and body pose priors — [DexAvatar](https://arxiv.org/pdf/2512.21054) (search summary)
- PHOSA/MVSign (arXiv 2609.29292, ECCV 2026 per search summary): photorealistic 3D sign avatar with decoupled body/head/hands and a multi-view CSL dataset; avatar generation, not recognition training — [PHOSA](https://arxiv.org/abs/2609.29292v1) (search summary)

Stitching and appearance synthesis
- Walsh, Ivashechkin & Bowden (arXiv 2506.09643, 2025): stitched isolated signs from a 7,206-sign DGS dictionary with interpolated transitions and Butterworth low-pass filtering, plus gloss-order permutation and speed variation. Pose-to-text on PHOENIX-2014T test: BLEU-4 11.32 → 13.68 with stitched pretraining; 14.71 with a 1.5× speed variant; BLEU-1 32.41 → 37.86. Training on stitched data alone reached BLEU-1 16.74. Permuting up to 3 glosses helped slightly; more hurt — [Walsh et al. 2025](https://arxiv.org/html/2506.09643) (read this session)
- Same paper: SignSplat (Gaussian splatting on SMPL-X, ~800 frames, 6 views) was the best appearance augmentation for video-to-text, BLEU-4 ~21.35 → 21.79 over a VLP baseline (text and table disagree slightly: +0.49 vs +0.44); SignGAN gave inconsistent results attributed to artefacts — [Walsh et al. 2025](https://arxiv.org/html/2506.09643) (read this session)

Text/gloss-to-pose production
- Neural Sign Actors (arXiv 2312.02702, CVPR 2024): diffusion model generating 3D SMPL-X sign motion from text, with a 3D ASL dataset built by annotating How2Sign — [Neural Sign Actors](https://arxiv.org/html/2312.02702.pdf) (search summary)
- A 2026 paper (arXiv 2606.01643, "Conditional Collapse in Sign Language Production") reports its best-effort reimplementation of Neural Sign Actors landed in a collapsed regime failing a faithfulness criterion, attributed mainly to limited sentence-level paired data — [arXiv 2606.01643](https://arxiv.org/pdf/2606.01643) (search summary)
- T2S-GPT (Yin et al., ACL 2024, arXiv 2406.07119): autoregressive text-to-sign with dynamic vector quantization — [cited in arXiv 2611.06781](https://arxiv.org/html/2611.06781v1) (search summary)
- Spoken2Sign (arXiv 2401.04730): builds a gloss-indexed 3D mesh vocabulary, retrieves and interpolates signs; a 2026 critique says retrieval ignores motion mismatch with the preceding gloss, limiting variation and transition naturalness — [Spoken2Sign](https://arxiv.org/pdf/2401.04730); [critique arXiv 2606.21234](https://arxiv.org/pdf/2606.21234) (search summary)
- Further 2026 production methods surfaced: context-aware autoregressive diffusion for gloss-wise SLP ([2606.21234](https://arxiv.org/pdf/2606.21234)), semantic residual VQ ([2611.06781](https://arxiv.org/html/2611.06781v1)), SignRR retrieve-and-refine real motion ([2608.28568](https://arxiv.org/pdf/2608.28568)), SIGNTOK continuous pose tokenizer ([2611.23944](https://arxiv.org/pdf/2611.23944)), MV-Sign multi-view 3D text-to-motion ([2611.07811](https://arxiv.org/pdf/2611.07811)), Stable Signer V3 4D splatting ([2610.24926](https://arxiv.org/pdf/2610.24926)), Teach Me Sign LLM prompting ([2507.10972](https://arxiv.org/pdf/2507.10972)), SignGPT ([2609.21709](https://arxiv.org/pdf/2609.21709)), Signs as Tokens multilingual generator ([2411.17799](https://arxiv.org/html/2411.17799)) (all search summary; none reported as an ISLR augmentation)

Generative augmentation in adjacent skeleton recognition
- Conditional diffusion augmentation for 3D skeleton action recognition with explicit diversity/fidelity control (arXiv 2604.14933, 2026) — [arXiv 2604.14933](https://arxiv.org/pdf/2604.14933) (search summary; no numbers seen)
- Transformer-guided diffusion augmentation for skeleton action recognition reports "significant" improvements (arXiv 2302.13434, 2023) — [arXiv 2302.13434](https://arxiv.org/pdf/2302.13434) (search summary; no numbers seen)
- SKIM (skeleton ISLR with part mixing): swaps hand and face regions between samples as augmentation — [SKIM](https://www.researchgate.net/publication/378989556_SKIM_Skeleton-Based_Isolated_Sign_Language_Recognition_With_Part_Mixing) (search summary)

Hard negatives and phonology
- Sign-Aware Hard Negative Mining (arXiv 2607.09263, 2026) builds negatives from visually confusable signs in embedding space rather than linguistic similarity, via keyword substitution in captions, evaluated on PHOENIX-2014T retrieval — [SAN](https://arxiv.org/pdf/2607.09263) (search summary)
- SSL-SLR (arXiv 2509.05188) argues shared movements make negative pairs too similar and removes explicit negatives — [SSL-SLR](https://arxiv.org/html/2509.05188v1) (search summary)
- Phonology as auxiliary target helps ISLR (Kezar et al. 2023 ~+9 WLASL; Sem-Lex +2/+6) — see §1 — [Kezar et al. 2023](https://aclanthology.org/2023.eacl-main.200) (search summary)

### Inferences

| # | Augmentation | Phenomenon / method (source) | Edit or pipeline | Label-safety risk | Recognition evidence |
|---|---|---|---|---|---|
| G1 | Cross-body retargeting | Avatars retargeted from mocap (NGT200) | Transfer SMPL-X pose of a clip onto sampled body shapes and re-render MediaPipe landmarks; already possible in KineticAugment | Low if hand-to-body contacts are re-solved | NGT200 multi-view gains; project found body-proportion spread small |
| G2 | Multi-view rendering | Avatar 3-view recording (NGT200) | Render the fitted SMPL-X from sampled camera yaw/pitch/distance, project to MediaPipe image coords | Low | NGT200: front top-1 0.14 → 0.43 |
| G3 | Cross-identity reenactment | SignNet-1M synthetic identities | Drive one signer's face/body shape with another's motion; in landmark space = G1 + face shape swap | Low | Reported in SignNet-1M (numbers not seen) |
| G4 | Isolated-sign stitching for coarticulated contexts | Walsh et al. 2025 stitching | Concatenate two or three fitted clips with interpolated transitions; crop the target sign plus partial neighbours to emulate continuous-signing tokens | Neighbour fragments must not dominate; keep label on the central sign | Translation gains only (BLEU-4 +2.4 to +3.4) |
| G5 | Speed-varied stitching | 1.5× speed variant best (Walsh et al.) | P16 applied inside G4 | Low | Translation only |
| G6 | Coarticulation via stitching neighbours | Following-sign effect (Mauk & Tyrone 2012) | Use G4 transitions to generate P5/P8 endpoint pulls realistically | Low | none found for ISLR |
| G7 | Retrieval-and-refine generation | SignRR, Spoken2Sign | Retrieve a real clip of the same gloss from another signer, refine with small learned residual | Low (real motion) | none found |
| G8 | Text/gloss-conditioned diffusion samples | Neural Sign Actors, autoregressive diffusion (2606.21234) | Generate new SMPL-X sequences for a gloss, filter by a phonology classifier and a recognizer-agreement check | High: collapse and low faithfulness reported (2606.01643); generated signs may be wrong signs | none found for ISLR |
| G9 | Token-model sampling | T2S-GPT, SIGNTOK, semantic RVQ | Sample multiple decodings per gloss with temperature | As G8 | none found |
| G10 | Diffusion "variation" around a real clip | Conditional skeleton diffusion with diversity/fidelity control (2604.14933) | Noise a real clip's SMPL-X sequence to an intermediate step and denoise (SDEdit-style), conditioned on gloss | Moderate; fidelity knob controls risk | Action recognition only (numbers not seen) |
| G11 | Part mixing across signs | SKIM part mixing | Swap face (and, carefully, weak hand) between clips of the same class | Swapping hands across different classes changes the sign; restrict to same class or to non-lexical face regions | Reported in SKIM (numbers not seen) |
| G12 | Phonological minimal-pair hard negatives | Minimal pairs (Battison 1974); ASL-LEX feature coding; Kezar et al. phonology supervision | Edit one ASL-LEX parameter of a clip beyond its category (e.g. move FATHER to chin, change selected fingers) and use the result as (a) a negative in a contrastive loss, (b) an "other/none" class, or (c) a sample whose phonology labels are changed for the auxiliary head | By design changes meaning; must never be given the original label; if the edit lands on a real sign (MOTHER), it could be relabelled positive for that sign | No paper found; closest is SAN (visual confusability) |
| G13 | Real-minimal-pair relabelling | ASL-LEX neighbourhood density and minimal-pair structure (Sehyr 2021) | When a G12 edit lands within tolerance of a real sign's phonology, label it as that sign (synthetic positive) | High; requires a verified mapping and probably human checking | none found |
| G14 | Phonology-consistency filter for all generative output | Kezar et al.; Sem-Lex phonology classifier ~85% | Reject generated or augmented samples whose predicted phonology differs from the source gloss's ASL-LEX coding | Reduces risk of G8–G10 | none found |
| G15 | Sign-language-agnostic avatar mocap libraries | 3D-LEX mocap (NGT200) | Import mocap from other lexicons as extra signers (if gloss mapping exists) | Cross-language false friends (§5) | NGT200 |
| G16 | Appearance-level synthesis (SignSplat, SignGAN, Stable Signer) | Walsh et al. 2025; Stable Signer V3 | Not needed for a landmark classifier except to generate realistic MediaPipe detection failures (render → run MediaPipe) | Low | SignSplat +0.4 BLEU-4 video-to-text |
| G17 | Detector-in-the-loop render | NGT200 ran MediaPipe on avatar renders | Render the edited SMPL-X mesh and re-run MediaPipe rather than projecting joints, to reproduce real detector noise and dropouts | Low | NGT200 used this route |

### Gaps
- I found no paper showing that diffusion or token-model generated sign motion improves isolated sign recognition. NGT200's avatar data is retargeted mocap, not generated.
- SignGen and SignDiff: not found in my searches; I cannot confirm their details. SynthSL-type purely synthetic signer datasets: none found; SignNet-1M is the closest (synthetic identities on real motion).
- No published phonological minimal-pair negative augmentation for SLR; G12–G13 are untested proposals.
- I did not obtain accuracy numbers for SKIM, SignNet-1M or the skeleton diffusion papers.
- The Neural Sign Actors collapse finding comes from a single 2026 reimplementation report seen in a summary.

---

## 5. Cross-lingual transfer augmentation

### Takeaway
Using other sign languages' pose data is one of the best-measured "augmentations" for low-resource ISLR: ASL pretraining lifted Icelandic SL recognition by 14–24 points, and multilingual training lifted OpenHands from 1.41% to 28.86% on an 849-class one-shot task. Joint multi-language training with separate heads works better than single-head pooling for the low-resource target.

### Cited Findings
- Ingimundarson, Þorvaldsdóttir, Müller & Ebling (arXiv 2609.25862, 2026): ÍTM SignWiki, 1,845 videos, 849 classes, ~86% of classes with two examples. Pretraining SPOTER on ASL before fine-tuning raised accuracy by 14–24 pp (final 72.7%, 47.9%, 22.6% on 22-, 117- and 849-class tasks). Multilingual training with six other sign languages raised OpenHands from 1.41% to 28.86% on the 849-class task — [arXiv 2609.25862](https://arxiv.org/abs/2609.25862) (abstract read this session)
- Logos (EMNLP 2025): joint training on several sign languages with one classification head per language benefits low-resource targets most; the Logos-pretrained model can act as a universal encoder for other languages including few-shot — [Logos](https://arxiv.org/html/2505.10481v1); [ACL Anthology](https://aclanthology.org/2025.emnlp-main.1238.pdf) (search summary)
- OpenHands reported self-supervised pose pretraining helps low-resource fine-tuning and high crosslingual transfer from Indian SL to other sign languages — [search summary referencing OpenHands](https://arxiv.org/html/2505.10481v1) (search summary)
- MS-MAE: skeleton masked autoencoder pretrained on YouTube-ASL and adapted to ISLR and gloss-free translation across several sign languages — [search result](https://arxiv.org/pdf/2403.14534v2.pdf) (search summary; attribution of this URL to MS-MAE not confirmed)
- Sigma: skeleton cross-modal pretraining across multiple sign and spoken languages, under review — [Sigma](https://arxiv.org/html/2509.21223v2) (search summary)
- SignVerse-2M: two-million-clip pose-native corpus of 55+ sign languages — [SignVerse-2M](https://arxiv.org/pdf/2605.01720) (search summary)
- NGT200 used 3D-LEX mocap animations overlapping the NGT vocabulary, i.e. cross-source lexicon reuse — [NGT200](https://arxiv.org/html/2409.15284v1) (read this session)

### Inferences

| # | Augmentation | Basis (source) | Edit / pipeline | Label-safety risk | Recognition evidence |
|---|---|---|---|---|---|
| X1 | Multilingual pose pretraining | Ingimundarson et al. 2026; Logos 2025 | Fit other languages' landmarks through the same SMPL-X round trip so all languages share the landmark distribution, then pretrain | None for labels (pretraining only) | +14–24 pp (ÍTM); 1.41 → 28.86% |
| X2 | Multi-head joint training | Logos 2025 | One head per language, shared encoder; ASL head is the target | None | Logos (search summary) |
| X3 | Phonology-shared auxiliary across languages | Kezar et al. phonology heads; handshape/location features are cross-linguistic categories (inference) | Map other languages' handshapes to ASL-LEX-like classes and train shared phonology heads | Category inventories differ per language | none found |
| X4 | Cross-language lexical borrowing as positives | Cognate/borrowed signs (inference; no source opened) | Use another language's clip as an ASL positive only when a verified cognate list exists | False friends: same form, different meaning, or vice versa | none found |
| X5 | Cross-language minimal-pair negatives | Inference from G12 | Use other-language signs that are near-identical in form to an ASL sign but not cognate as hard negatives or "other" class | Low as negatives | none found |
| X6 | Cross-language signer-style transfer | Signing space, rate, dominance differ across communities (inference) | Estimate per-language style statistics (space size, rate, face activity) and apply them as S1/S2/P16 parameters to ASL clips | Low | none found |

### Gaps
- I did not find a public ASL cognate/false-friend list usable for X4–X5.
- The OpenHands and MS-MAE cross-lingual claims were only seen in search summaries.
- No study compares cross-lingual pretraining against within-language geometric augmentation on the same benchmark, so their relative value is unknown.
