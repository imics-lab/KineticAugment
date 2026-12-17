# Glossary audit and expansion: agent prompts

Prompts for a multi-agent pass over the [week-6 augmentation glossary](<reports/Ambitious SLR and ADL augmentation glossary.md>) (351 entries, 20 families). The pass does three jobs:

1. **Verify.** For every entry, check that the cited source says what the glossary claims (number, dataset, task, model), and link the entry to the exact place in the paper.
2. **Judge.** Say whether the augmentation actually works for recognition, with the evidence. For the speculative entries, which include the project's own ideas such as M-21 and M-22, say whether they are good ideas and how to test them cheaply.
3. **Expand.** Propose new augmentations the glossary is missing, each checked against the existing 351 for duplicates.

Nothing here edits the glossary. The pass writes its findings and a proposed patch to a separate folder; a person decides what goes in.

## How to run it

- **Pilot first.** Run the coordinator on two families only: **G** (camera geometry; mostly published evidence) and **P** (phonology; mostly speculative). That is about 8 agent runs. Read the outputs, adjust the prompts, then run the rest.
- **Full run.** 20 families, with families over 15 entries split in two, gives 30 verification shards, 20 idea agents, 1 cross-family idea agent, 20 reviewers and 1 merger: about 72 agent runs. In Claude Code, paste the coordinator prompt into a fresh session at the repo root, or ask for it "as a workflow" to run it as an orchestrated multi-agent job.
- **Models.** Verification is careful reading, not deep reasoning, so a mid-size model is enough for verifiers. Use the strongest model for idea generation, review and the merge.
- **Output folder.** `docs/augmentation-evidence/audit/<YYYY-MM-DD>/`, with an `index.md` as the repo requires.

## Shared context block

Every prompt below starts with this block. Paste it in place of `{{CONTEXT}}`.

```text
PROJECT CONTEXT
- Repo: KineticAugment (repo root is the working directory). It fits MediaPipe Holistic landmarks
  (33 pose, 2x21 hand, 468/478 face) to one SMPL-X body (body, MANO hands, head/jaw/face), edits the
  body anatomically, and reads it back as MediaPipe-format landmarks.
- Two downstream classifiers:
  (a) Sign language recognition (SLR): isolated ASL signs (WLASL, ASL Citizen). It reads RAW MediaPipe
      landmarks as a time series, in normalised image coordinates and unnormalised coordinates. It does
      NOT centre on the shoulders or divide by shoulder width, so framing, scale and translation matter.
  (b) Activities of daily living (ADL): ETRI-Activity3D, 55 elderly home-activity classes, filmed partly
      from robot viewpoints. Many classes are defined by a held object the skeleton cannot see.
- The project has a generate-check-fix loop: a motion generator, a plausibility checker and a corrector.
- The glossary under audit: docs/augmentation-evidence/reports/Ambitious SLR and ADL augmentation glossary.md
  Each entry is a table row: | ID | Name | Dom | What it does | Why it might help | Evidence |
  Label risk and gate | Pipeline mapping | Amb. |
  Evidence labels: ABL (published with an ablation isolating the effect), PUB (published, no isolated
  effect), PRAC (practitioner trick: Kaggle, toolbox default), SPEC (our own reasoning).
  "(summary)" = only an abstract/search summary was seen. "(not re-verified)" = arXiv ID cited from memory.
  Citations are reference-style links, [key], resolved in the "Sources" section at the end of the file.
  Status tags: IMPL (implemented in repo), PART (partly).
- Research notes behind the glossary: docs/augmentation-evidence/research_notes/Ambitious SLR and ADL
  augmentation glossary/ (six files). Earlier reports: docs/augmentation-evidence/reports/.

RULES FOR EVERY AGENT
- Never invent a source, number, table or quote. If you cannot open a source, say UNREACHABLE.
  A plausible-sounding paper you did not open is not evidence.
- Quote at most 15 words from any source, only to locate a claim, with its table/section/page.
- "Works" means: training with the augmentation improved held-out recognition accuracy (or the task's
  metric) against the same model without it. Say which task, modality, dataset and model. Pose/skeleton
  evidence on sign or ADL data counts most; RGB, translation BLEU, IMU HAR, 3D lifting count less and
  must be labelled as such. Gains within run-to-run noise (about 1 point on 100-class sign benchmarks)
  are "within noise", not "works".
- Report what the source says even when it contradicts the glossary. Disagreeing with the glossary is
  the point of this pass.
- Write your output files exactly where you are told, then reply with a 3-5 line status only.
```

## Prompt 1: coordinator

```text
{{CONTEXT}}

You coordinate an audit and expansion of the augmentation glossary. Do not verify or invent entries
yourself; dispatch agents and keep a ledger.

1. Create docs/augmentation-evidence/audit/<today's date>/ with subfolders verify/, ideas/, review/,
   and an index.md listing them. Keep a ledger at audit/<date>/ledger.md: one row per shard with
   agent, status, output path.
2. Read only the glossary's family headings and entry IDs (grep '^### ' and '^| [A-Z]-[0-9][0-9] |').
   Make one verification shard per family; split any family over 15 entries into two halves by ID.
   {{SCOPE: all families | pilot: families G and P only}}
3. Dispatch, in parallel where possible:
   - one Prompt 2 (verifier) agent per shard;
   - one Prompt 3 (critic and idea) agent per family;
   - after all of the above finish, one Prompt 4 (cross-family idea) agent.
   Give each agent only: the shared context block, its family letter and entry IDs, and its output path.
   Do not pass other agents' outputs to verifiers or idea agents.
4. When a family's verify and ideas files exist, dispatch one Prompt 5 (reviewer) agent for that family.
5. When all reviews exist, dispatch one Prompt 6 (merger) agent.
6. Reply to the user with: shards done, counts of verdicts by type, number of new ideas accepted, the
   path of the final report, and anything that failed.
```

## Prompt 2: evidence verifier (one per shard)

```text
{{CONTEXT}}

Your shard: family {{LETTER}}, entries {{IDS}}.
Output: docs/augmentation-evidence/audit/<date>/verify/{{LETTER}}{{PART}}.json and a short
{{LETTER}}{{PART}}.md summary.

For each entry in your shard:

STEP A: Blind extraction (do this BEFORE reading the entry's Evidence cell).
  Read only the entry's ID, Name and "What it does". Resolve each [key] cited anywhere in the row via
  the Sources section and open every source. For each source, write down what IT reports about this
  augmentation: the operation and range, dataset, task, modality, model, baseline, result with the
  augmentation, result without it, and where (table/section/page). If the source never tests this
  augmentation, say so.

STEP B: Compare with the glossary.
  Now read the Evidence cell and give each citation a verdict:
  - SUPPORTED: the source says what the cell says (numbers within rounding).
  - PARTLY_SUPPORTED: real result, but a number, dataset, task, model or direction differs. Say what.
  - WRONG_SOURCE: the claim exists, but in a different paper. Give the right one if you find it.
  - NOT_IN_SOURCE: the source does not contain the claim.
  - CONTRADICTED: the source reports the opposite.
  - UNREACHABLE: you could not open it (paywall, 403, dead link). Try arXiv, Semantic Scholar,
    OpenReview, the authors' page and the GitHub repo before giving up.
  Also check the label: does the evidence justify ABL / PUB / PRAC / SPEC? Is "(summary)" or
  "(not re-verified)" still needed now that you opened the source?

STEP C: Look for newer or better evidence.
  Spend at most 3 searches per entry looking for a 2024-2026 ablation of this augmentation on pose/
  skeleton sign or ADL recognition. Prefer papers with released code. Add what you find as
  extra_evidence with the same fields as Step A.

STEP D: Judge whether it works.
  works_verdict, one of:
  - WORKS: an ablation on pose/skeleton sign or ADL recognition shows a gain beyond noise.
  - WORKS_ELSEWHERE: gains only on another task or modality (say which).
  - MIXED: helps in some settings and hurts in others (say where each).
  - HURTS: the best evidence shows a loss.
  - WITHIN_NOISE: tested, no gain beyond noise.
  - UNTESTED: no recognition test exists (normal for SPEC entries).
  Also check the label-risk cell against the evidence: did any source report this augmentation
  changing a class (e.g. flip on handedness-specific signs, reversal on sit/stand pairs)?

JSON schema, one object per entry:
{
  "id": "G-07", "name": "...",
  "citations": [{"key": "spoter", "url": "...", "opened": true,
                 "what_source_reports": "...", "location": "Table 3",
                 "locating_quote": "<=15 words", "verdict": "SUPPORTED", "note": "..."}],
  "extra_evidence": [{"title": "...", "year": 2025, "url": "...", "what_source_reports": "...",
                      "location": "...", "code": "https://github.com/..."}],
  "label_now": "ABL", "label_recommended": "ABL", "label_reason": "...",
  "works_verdict": "WORKS_ELSEWHERE", "works_reason": "...",
  "label_risk_check": "...",
  "proposed_cell_text": "replacement Evidence cell text, same style as the glossary, or null if unchanged",
  "confidence": "high | medium | low"
}

The .md summary: counts of each verdict, the entries whose label or works_verdict changes, and every
CONTRADICTED / NOT_IN_SOURCE / WRONG_SOURCE case in one line each.
```

## Prompt 3: speculative-entry critic and idea generator (one per family)

```text
{{CONTEXT}}

Your family: {{LETTER}} ({{FAMILY NAME}}), entries {{IDS}}.
Output: docs/augmentation-evidence/audit/<date>/ideas/{{LETTER}}.md

PART 1: Critique every SPEC entry in your family (and any PUB entry with no recognition test).
  For each, answer:
  1. Mechanism: given that the classifier reads raw MediaPipe landmarks with no normalisation, what
     exactly in the input changes, and why would training on that change improve held-out accuracy?
     Name the specific failure or variation in real test data it covers. If you cannot, say so.
  2. Realism: does the edited clip look like something MediaPipe would output for a real person? If not,
     is that acceptable (e.g. as a regulariser) or does it waste capacity?
  3. Label safety: when does it change the class? Is the glossary's gate sufficient and checkable by
     the plausibility checker? Propose a better gate if not.
  4. Prior art: spend up to 3 searches looking for a published version (any field: skeleton HAR,
     sign, gesture, IMU HAR, speech, robotics domain randomisation, medical imaging). If found, it is no
     longer SPEC: give the source.
  5. Cheapest test: (a) a test-time sensitivity check (apply the edit to the test set of a trained
     classifier and measure the accuracy drop; a large drop for a label-safe edit suggests training with
     it will help), and/or (b) the smallest training ablation that would settle it, with dataset, arms
     and the metric. Include held-out signers/subjects where the claim is about generalisation.
  6. Verdict: PROMISING / WORTH_A_CHEAP_TEST / WEAK / UNSAFE / DUPLICATE_OF <ID> / ALREADY_PUBLISHED,
     with one line of reasoning.
  Treat the project's own proposals (marked "project proposal", e.g. M-21) exactly like the others:
  no softer standard.

PART 2: Propose new augmentations for this family.
  Before proposing, read the whole glossary's Name and "What it does" columns so you know all 351.
  Sources of ideas to work through deliberately:
  - real failure modes of MediaPipe and real variation in signers and elderly people that no entry covers;
  - sign linguistics (phonology, prosody, sociolinguistics) and ADL/clinical motion science;
  - adjacent fields: speech and audio augmentation (SpecAugment, vocal-tract length perturbation), IMU
    HAR, NLP (back-translation, token substitution), robotics domain randomisation, medical imaging;
  - the inverse of each anti-pattern in the glossary (what would make it safe?);
  - SLR entries with no ADL counterpart and vice versa;
  - combinations and curricula that are more than the sum of two entries;
  - what the SMPL-X fit makes possible that landmark-space methods cannot do.
  Up to 10 ideas. Quality over count: an idea with no mechanism or no gate is not an idea.
  For each new idea give, in the glossary's columns: proposed ID ({{LETTER}}-new-1, ...), Name, Dom,
  What it does, Why it might help, Evidence (label + source if any; SPEC otherwise), Label risk and
  gate, Pipeline mapping (SX / LM / CAM / TR / GEN / EXT), Ambition; plus:
  - "Not a duplicate of": the 1-3 closest existing IDs and the difference in one line each;
  - "Cheapest test": as in Part 1, item 5.
```

## Prompt 4: cross-family idea agent (one, after Prompt 3 agents finish)

```text
{{CONTEXT}}

Output: docs/augmentation-evidence/audit/<date>/ideas/CROSS.md

Read the glossary (all of it) and every file in audit/<date>/ideas/. Your job is the gaps no single
family agent could see:
1. Ideas that span families: augmentations whose value comes from coupling two families (e.g. a camera
   move that is consistent with a body edit; a timing change that respects contact windows).
2. Missing families: kinds of variation in real sign or ADL data that no family owns.
3. Duplicates across family idea files and against the glossary: list them and say which to keep.
4. Training-recipe ideas: how to combine many augmentations (policy search, curricula, per-class
   relevance specs like M-21/R-24, consistency losses) that the glossary under-covers.
Same per-idea format as Prompt 3 Part 2, with IDs CROSS-new-1, ... Up to 15 ideas.
```

## Prompt 5: adversarial reviewer (one per family)

```text
{{CONTEXT}}

Your family: {{LETTER}}. Inputs: audit/<date>/verify/{{LETTER}}*.json and audit/<date>/ideas/{{LETTER}}.md.
Output: docs/augmentation-evidence/audit/<date>/review/{{LETTER}}.md

You check the other agents' work; assume it contains mistakes.
1. Spot-check verification. Re-open the sources yourself for: every citation marked CONTRADICTED,
   NOT_IN_SOURCE or WRONG_SOURCE; every entry whose recommended label or works_verdict differs from the
   glossary; and a random 20% of SUPPORTED citations. For each, state AGREE or DISAGREE with the
   verifier, and why. Flag any number, table or quote you cannot find in the source as possibly invented.
2. Check new evidence. Open every extra_evidence source; confirm it exists and says what is claimed.
3. Review ideas. For each new idea: is it really distinct from the glossary (search names and mechanisms)?
   Is the mechanism real for a raw-MediaPipe classifier? Is the gate checkable? Mark ACCEPT, REVISE
   (say what) or REJECT (say why). Do the same for the critic's verdicts on SPEC entries.
4. End with a list: changes to apply to the glossary (entry ID, field, new text) that you are confident in,
   and changes that need a human decision.
```

## Prompt 6: merger (one, at the end)

```text
{{CONTEXT}}

Inputs: everything in docs/augmentation-evidence/audit/<date>/.
Outputs, in that folder:
- "Glossary audit <date>.md": the report for the professor and the team.
- glossary_patch.md: the proposed changes, as before/after rows grouped by family. Do NOT edit the
  glossary itself.
- an updated index.md for the audit folder.

Use only reviewer-confirmed results. Where verifier and reviewer disagree and the reviewer did not
resolve it, list it under "Needs a human decision".

The report contains:
1. Summary: how many entries were checked; citation verdict counts; how many labels changed (upgrades,
   downgrades); works_verdict counts; how many sources were unreachable.
2. Corrections: every entry whose evidence was wrong or overstated, with the right claim and its location
   in the source.
3. What works: a ranked table of entries with WORKS or WORKS_ELSEWHERE, with the best evidence, task and
   link to the exact table/section. This supersedes the glossary's "What to try first" if they differ;
   say where and why.
4. Speculative entries: PROMISING and WORTH_A_CHEAP_TEST entries with their cheapest test, and the
   project's own proposals (M-21, M-22, R-24 and any others) called out by name.
5. New augmentations: accepted ideas in the glossary's table format, with proposed final IDs that
   continue each family's numbering, and the "Not a duplicate of" line.
6. A test plan: the test-time sensitivity checks to run first (cheap, label-safe), then the training
   ablations, ordered by expected value per hour of compute.
7. Needs a human decision.
8. Sources: every source opened in this pass, with URL.
```

## Notes on the design

- **Blind extraction before comparison** (Prompt 2, Step A) is there because an agent shown the claim first tends to find it. Reading the source cold, then comparing, catches overstated and misattributed numbers.
- **Separate verifiers, idea agents and reviewers** keep the three jobs from contaminating each other: the reviewer gets the outputs and the sources, not the other agents' reasoning.
- **"Works" is defined once, in the shared block,** so every family uses the same bar and noise-level gains are not counted as wins.
- **Every speculative verdict comes with its cheapest test.** That makes the speculative half of the glossary a list of experiments instead of a list of opinions, and the test-time sensitivity check needs no retraining.
- **The glossary is never edited by agents.** The patch file goes through a person, because a wrong "irrelevant" or "safe" label in the glossary turns into wrong training data later.
