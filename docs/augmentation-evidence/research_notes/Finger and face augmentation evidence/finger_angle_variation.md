# Finger joint angle variation in sign production and hand posture (for finger-noise ranges on SMPL-X/MANO)

Scope note: 17 tool calls were used. Several key full texts could not be read (PMC reCAPTCHA on Ingram 2008, J Neurosci 403 on Häger-Ross & Schieber 2000, an unextractable PDF for Baker et al. 2005, a 10 MB cap on the NSF PAR copy of a fingerspelling paper). Those gaps are listed explicitly. Every number below comes from a fetched page or a search-result snippet with its URL. Where the source was only a search snippet, it is marked "(snippet)".

## (a) Between-signer and (b) within-signer variation of finger joint angles for the same handshape or sign

### Takeaway
No source found reports a between-signer or within-signer SD, in degrees, of MCP/PIP/DIP angles for the same handshape. This confirms the project's prior review. The dataglove and mocap sign studies that exist (Jerde et al. 2003, Eccarius et al. 2012) report either sensor resolution, calibration fit (VAF %), correlations, or single-signer pilot angles. They say qualitatively that acceptable within-category variation is "a great deal", but they do not quantify it.

### Cited Findings
- Jerde, Soechting & Flanders 2003, "Coarticulation in fluent fingerspelling" (J Neurosci 23(6):2383–2393). n = 4 female professional interpreters. CyberGlove-type recording of 17 DOF: MCP and PIP of thumb and four fingers (10), abduction of thumb, middle, ring and little (4), thumb rotation (1), wrist pitch and yaw (2). Angular resolution "<0.5°" at 12 ms intervals. No per-letter joint-angle SDs are given in the text; they appear only in figures. — [PMC6742053](https://pmc.ncbi.nlm.nih.gov/articles/PMC6742053)
- Same paper: coarticulation is reported as correlations, not degrees. Little-finger MCP assimilation r = +0.86 (subject 10) to +0.65 (subject 11). Index MCP dissimilation r = −0.51 / −0.50. Index PIP dissimilation r = −0.48 (p = 0.01). Ring/little PIP r = −0.59. Significance threshold ±0.39 (n = 25, α = 0.05). Vowel classification at the hold was perfect for one subject but "100% was not usually achieved" (chance 20%). — [PMC6742053](https://pmc.ncbi.nlm.nih.gov/articles/PMC6742053)
- Same paper, citing the companion study (Jerde, Soechting & Flanders 2003, IEEE TBME 50(2)): static ASL letters could be classified correctly "88% of the time using only four joint angles". — [PMC6742053](https://pmc.ncbi.nlm.nih.gov/articles/PMC6742053)
- Eccarius, Bour & Scheidt 2012, "Dataglove measurement of joint angles in sign language handshapes" (Sign Language & Linguistics 15(1):39–72). The calibration study had 7 subjects (4 F, 3 M); the sign data are pilot data from 2 signers (1 hearing, 1 Deaf), "used only for demonstration purposes". Calibration fit is reported as VAF: MCP 98.9% ± 1.7%, PIP 99.3% ± 0.89%, flat-hand abduction (index–middle) 99.9% ± 0.1%, falling to 92.6% ± 0.2% (middle–ring) when the 60° wedge is included. No RMS calibration error in degrees is reported. — [PMC3758436](https://pmc.ncbi.nlm.nih.gov/articles/PMC3758436)
- Eccarius et al. 2012, single-signer pilot angles (Section 5.2.1, Fig. 7). Index MCP in SHIRT in an O-type transition is 50–60°, then returns to ~60°, then ~15°. In the large-dot classifier the index MCP is hyperextended ~−20° with PIP ~60°. Middle finger: in SHIRT, PIP and MCP are both ~20°; in large-dot, PIP ~50° with MCP ~0°. A MCP flexion differential of 28.5° appears in the moving-finger coupling test (Fig. 6, Section 4.3.3). — [PMC3758436](https://pmc.ncbi.nlm.nih.gov/articles/PMC3758436)
- Eccarius et al. 2012 on within-category variation, qualitative only: between visually distinct handshape phonemes "there is often a great deal of acceptable variation". Within the two distinctions studied, "there is a great deal of acceptable phonetic variation". Fingerspelled -E- differs between the two signers: one is "slightly flexed", the other "slightly hyper-extended", with no degrees given. Initialized signs are "rounder than core forms". The paper calls for future work on "the amount of variation that is or is not acceptable". — [PMC3758436](https://pmc.ncbi.nlm.nih.gov/articles/PMC3758436)
- Eccarius et al. 2012 also state that "no comprehensive analysis of handshape thus far has been based on quantitative measurement of joint angles during sign production" (snippet). — [IU ScholarWorks record](https://scholarworks.indianapolis.iu.edu/items/3da3180b-a240-4c41-87b5-ceb554db0316)
- Cheek (2001) measured pinky extension as the fingertip-to-wrist marker distance, "not … joint angle, per se" (as summarised by Eccarius et al.; snippet). — [PMC3758436](https://pmc.ncbi.nlm.nih.gov/articles/PMC3758436)
- Keane, Brentari & Riggle 2015 (pinky extension in ASL fingerspelling). This is a large-corpus analysis showing that pinky extension is conditioned by neighbouring letters with an extended pinky. It codes extension categorically, not in degrees (snippet). — [Benjamins, The Phonetics of Fingerspelling](https://benjamins.com/catalog/sspcl.4); [record](https://vufind-test.katalog.k.utb.cz/SummonRecord/FETCH-LOGICAL-c2455-5670855091c9e2d7e49f4e69fdee47b93bb47bfa8907311ca1d76bf54b2e6e03)
- Sign mocap corpora found (CUNY ASL mocap corpus, 3D-LEX ASL/NGT, Austrian Sign Language mocap with 4 Deaf signers) report wrist velocity and duration, or release the data, but no finger-angle dispersion statistics (snippet). — [arXiv 2405.05161](https://arxiv.org/pdf/2405.05161); [CUNY LREC 2012](https://huenerfauth.ist.rit.edu/pubs/lu-huenerfauth-2012-lrec.pdf); [3D-LEX](https://arxiv.org/html/2409.01901v1)

### Inferences
- The angles Eccarius reports for one signer show how far the same finger travels between handshapes in running signing: 15° to 60° at index MCP, and PIP 20° vs 50° at roughly equal MCP. These are between-handshape distances. A per-joint jitter well below about 10–15° would stay inside a category, but that bound is inferred from these between-handshape distances, not measured.
- The Jerde result that four joint angles classify static letters at 88% implies that handshape identity lives in a few joints. Noise on those discriminative joints (for example little-finger MCP, index MCP/PIP) is riskier than noise on non-selected fingers. This is inferred.
- Within-signer coarticulation is large enough to give r ≈ 0.5–0.86 between a letter's joint angle and its neighbours. Context-driven shifts are therefore systematic, not small random noise. Correlated noise across the temporal window may be more realistic than i.i.d. per-frame noise (inferred).

### Gaps
- No within-category handshape SD in degrees was found: not between signers, not across repetitions. Unread candidates that might hold it: the Jerde et al. 2003 figures (joint-angle traces with SD), the Eccarius 2012 Figs 5b/6c SD bars, Keane 2014 dissertation (U Chicago), Mauk & Tyrone (articulatory undershoot, mocap), Tyrone et al. handshape kinematics, and the CUNY / 3D-LEX raw data, from which SDs could be computed directly.
- Emmorey et al. 2009, de Meijer et al. 2017, Ann 2006, and the NGT/DGS mocap corpora were not reached within the call budget.
- A fetch of the NSF PAR paper ([par.nsf.gov/servlets/purl/10472381](https://par.nsf.gov//servlets/purl/10472381)), which looked relevant to fingerspelling and pinky kinematics, failed on size, so its content is unknown.

## (c) Category boundary along a handshape continuum (categorical perception)

### Takeaway
Categorical perception of handshape is established for Deaf signers but not for non-signers (Emmorey, McCullough & Brentari 2003; Baker et al. 2005). No step size or boundary location in degrees was recovered. The continua were computer-generated images, and the papers parameterise them by morph step, not by joint angle.

### Cited Findings
- Emmorey, McCullough & Brentari 2003, "Categorical perception in American Sign Language", Language & Cognitive Processes 18(1):21–45. Computer-generated continua of ASL hand configurations; Deaf signers showed CP for phonologically contrastive handshapes, and hearing non-signers did not (snippet). — [PMC2681241](https://pmc.ncbi.nlm.nih.gov/articles/PMC2681241)
- Baker, Idsardi, Golinkoff & Petitto 2005, Memory & Cognition 33(5):887–904. Both signers and non-signers split the handshapes into two perceptual classes, but only ASL signers showed linguistic CP (snippet). — [Springer](https://link.springer.com/article/10.3758/BF03193083); full PDF (not extractable here): [umd.edu](https://terpconnect.umd.edu/~idsardi/papers/2005memcog.pdf)
- A BSL handling-handshape categorisation study used the same identification and discrimination design (snippet). — [Cambridge, Language and Cognition](https://www.cambridge.org/core/journals/language-and-cognition/article/perceptual-categorization-of-handling-handshapes-in-british-sign-language/63291E3DB422EC8BC23E932B04E9BA5B)

### Inferences
- Even with the step count, the step would be in image-morph units. Converting it to degrees means taking the endpoint handshapes' joint angles (for example a B vs C, or 1 vs X, aperture continuum) and dividing by the number of steps. This was not done here.

### Gaps
- Number of steps, which step holds the boundary, and endpoint joint angles for Emmorey 2003 and Baker 2005. The Baker PDF was downloaded, but no PDF text extractor (pypdf, pdftotext, fitz) was available locally. Re-run with a PDF tool on that file to read the stimulus section.
- Morford et al. handshape-perception studies were not reached.

## (d) Anatomical / biomechanical limits and inter-joint couplings

### Takeaway
DIP flexion follows PIP flexion with a slope of about 0.6–0.77 (lower for the little finger, ~0.57). DIP and PIP are almost perfectly correlated (r ≈ 0.98) when driven passively. Everyday functional postures use only part of active ROM. Finger enslaving is strongest between adjacent fingers. Enslaving percentages and natural-use joint-angle SDs (Häger-Ross & Schieber 2000; Ingram et al. 2008) could not be read.

### Cited Findings
- DIP–PIP coupling, cadaver tendon-driven flexion: r = 0.979 (± 0.028); slope of DIP on PIP = 0.692 (± 0.358) (snippet). — [PMC4981463 / related search](https://pmc.ncbi.nlm.nih.gov/articles/PMC4981463) (exact source among the search hits not confirmed; the figures came from a search snippet)
- DIP/PIP ratios in vivo, as listed in a PeerJ review table. Hahn et al. 1995: index ~0.76. Mentzel et al. 2011: index 0.77, middle 0.75, ring 0.75, little 0.57. Kim 2006: index slope 0.6175 with offset 0.4199 (snippet). — [PeerJ 14051](https://peerj.com/articles/14051)
- With the deep flexor and the medial and terminal slips taut, PIP and DIP "rotate as a mechanism with one degree of freedom" (snippet). — [Kamper et al. 2003 / search hit](https://www.ece.uvic.ca/~bctill/papers/mocap/Kamper_etal_2003.pdf)
- Functional ROM, Hume et al. 1990 (J Hand Surg Am 15(2):240–3), 11 ADLs: mean functional flexion MCP 61°, PIP 60°, DIP 39°. Only "a small percentage" of active ROM was needed (snippet). — [record](https://vufind-test.katalog.k.utb.cz/SummonRecord/FETCH-LOGICAL-c503t-7323cb79f0745afec0c626bead61f9354cdb4da36ec770cf5022f0d62ac154712)
- Functional ROM, Bain et al. 2015: MCP 19–71°, PIP 23–87°, DIP 10–64°, which is 48%, 59% and 60% of active motion (snippet). — [Adelaide thesis record](https://digital.library.adelaide.edu.au/items/6980b88b-ecd1-4d54-9fb9-4330b359e4ad); [PMC3652995](https://pmc.ncbi.nlm.nih.gov/articles/PMC3652995)
- In a 22-subject sensor-glove grip/release study, PIP had a larger dynamic ROM than MCP and DIP (snippet). — [PMC10296280](https://pmc.ncbi.nlm.nih.gov/articles/PMC10296280)
- Häger-Ross & Schieber 2000, "Quantifying the independence of human finger movements" (J Neurosci 20(22):8542–8550). This is the standard enslaving reference. Highest enslaving is between adjacent fingers (per a 2016 study; snippet). — [J Neurosci PDF (403 here)](https://www.jneurosci.org/content/jneuro/20/22/8542.full.pdf); [PMC5167409](https://pmc.ncbi.nlm.nih.gov/articles/PMC5167409)
- Ingram, Körding, Howard & Wolpert 2008, "The statistics of natural hand movements" (Exp Brain Res 188:223–236). CyberGlove, 19 DOF; sensor resolution 0.3–0.9° (mean ~0.6°, SD 0.2°). The thumb is the most independent digit and the index the most independent finger (snippet). — [Wolpert lab PDF](https://wolpertlab.neuroscience.columbia.edu/sites/default/files/content/papers/IngKorHow08.pdf); [PMC2636901](https://pmc.ncbi.nlm.nih.gov/articles/PMC2636901)

### Inferences
- If noise is applied independently to MANO PIP and DIP, it breaks a coupling that holds at r ≈ 0.98 in passive flexion. A more plausible augmentation samples PIP noise and sets DIP noise to ≈0.7 × PIP noise (≈0.57 for the little finger), plus a small residual. These ratios come from the cited studies; the augmentation rule itself is inferred.
- Neighbouring-finger noise should be positively correlated (enslaving), most strongly for middle–ring–little. The index and thumb can be perturbed more independently. This follows qualitatively from Ingram and Häger-Ross; no correlation coefficients were obtained.

### Gaps
- Active ROM norms (for example AAOS MCP 0–90°, PIP 0–100°, DIP 0–80°) were not retrieved from a source in this pass, so they are not cited.
- Häger-Ross & Schieber individuation and stationarity indices, Ingram per-joint SDs and inter-joint r, and Santello 1998 synergy variance (the first 2 PCs explaining >80%) were not retrieved, so they are not cited.

## (e) Finger-rotation noise used in hand-pose / MANO / sign-language augmentation work

### Takeaway
Explicit per-finger rotation noise in degrees is rare. The only explicit figure found is ±7.5° uniform perturbation of kinematic parameters in a non-MANO depth-hand paper. HandAugment uses Gaussian noise on the MANO pose with variance matched to the data. The Kaggle ASL Fingerspelling 1st-place dataset file has no finger rotation at all (only flip and cutmix).

### Cited Findings
- Global-to-local CNN for hand pose from depth (arXiv 1705.09606): kinematic parameters perturbed by uniform random values in [−7.5°, +7.5°], plus finger-length scaling and in-plane rotation of ±30° or ±90° (snippet). — [arXiv 1705.09606](https://arxiv.org/pdf/1705.09606)
- HandAugment (arXiv 2001.00702): new MANO parameters are made by adding Gaussian noise to camera, pose and shape, with each dimension assumed independent and following "the same distribution as the original data". No degree value was seen in the snippet. — [arXiv 2001.00702](https://arxiv.org/pdf/2001.00702)
- StableHand (arXiv 2605.18553): Gaussian noise with σ = 0.05 rad (~2.9°) on wrist rotation (rot6d), with finger articulation left unchanged (snippet). — [arXiv 2605.18553](https://arxiv.org/pdf/2605.18553)
- Kaggle ASL Fingerspelling 1st place (Henkel & Hanley), `data/ds_1.py`: augmentations are horizontal flip (`cfg.flip_aug`), outer cutmix within the same participant (`cfg.outer_cutmix_aug`), and an external `self.aug` hook whose parameters are defined elsewhere. There is no finger-tree rotation in this file. — [GitHub ds_1.py](https://raw.githubusercontent.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution/main/data/ds_1.py)
- Henkel: "Data augmentation was essential, because an AI for fingerspelling needs to generate well across different signers." — [NVIDIA blog](https://blogs.nvidia.com/blog/2023/10/23/nvidia-life-kaggle-ai-contest-sign-language-recognition/)

### Inferences
- σ = 0.05 rad (~3°) is the only MANO-pipeline rotation-noise σ found, and it is for the wrist. A finger σ of a few degrees, and ±7.5° as a uniform upper bound, are both within the range used in published hand-pose work (inferred).

### Gaps
- The augmentation configs of the Kaggle 1st-place solution (its `configs/` and the augmentation module passed as `self.aug`) were not read. GISLR (Isolated Signs) top solutions, SignAvatars, SGNify, GRAB, HO3D and DexYCB augmentation settings were not reached.

## (f) MediaPipe hand detector noise in degrees, for comparison

### Takeaway
MediaPipe Hands joint-angle error against marker mocap is about 10° RMSE overall (10.9 ± 7.8°), and roughly 8–15° per finger joint. The thumb MCP is much worse at 27°. That is larger than any finger-noise σ found in the augmentation literature. The detector noise floor in degrees therefore likely exceeds plausible augmentation jitter.

### Cited Findings
- Comparison of markerless and marker-based mocap, n = 15 healthy adults, 5 tasks (static, piano, flexion, extension, ball). MediaPipe global RMSE is 10.9 ± 7.8° (Leap Motion 14.7°). Per joint (mean ± SD RMSE): thumb CMC 10.2 ± 5.6, thumb MCP 27.3 ± 8.1, thumb IP 3.9 ± 1.6; index MCP 11.0 ± 6.1, PIP 14.8 ± 6.4, DIP 11.8 ± 7.0; middle 9.5 / 8.3 / 9.0; ring 10.0 / 9.3 / 9.9; little 10.5 / 8.5 / 9.2 (MCP / PIP / DIP). The PIP/DIP labels ("pm", "md") were mapped by finger position because the paper does not define them. — [PMC11858933](https://pmc.ncbi.nlm.nih.gov/articles/PMC11858933/)
- Thumb vs goniometer, MediaPipe live capture: mean error −2.13 ± 2.81° over 14 thumb parameters (snippet). — [PMC12349048](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12349048/)
- Raw MediaPipe-Hands thumb radial abduction correlates with goniometry at r = 0.84 (snippet). — [PMC11540810](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11540810/)

### Inferences
- Because the classifier reads MediaPipe landmarks, finger-angle augmentation of ≲5° per joint would sit below MediaPipe's own ~10° per-joint error. Such noise may add little beyond detector noise, unless it is temporally correlated (slow drift) rather than per-frame. This is inferred; the cited RMSEs mix bias and jitter, and frame-to-frame jitter was not reported separately.

### Gaps
- Frame-to-frame MediaPipe hand landmark jitter in mm or degrees (as opposed to bias vs mocap) was not found in this pass.
