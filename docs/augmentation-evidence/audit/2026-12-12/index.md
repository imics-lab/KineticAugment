# Glossary audit 2026-12-12

Run of [`../../Glossary_Audit_Prompt.md`](../../Glossary_Audit_Prompt.md) over all 20 families of the week-6 glossary. Verifiers and reviewers ran on Sonnet; idea agents and the merger on the session model.

The working folders `verify/`, `ideas/` and `review/` are not committed; the report and the patch cite them as the basis for each change.

| Path | Description |
|---|---|
| `verify/` | One JSON + summary per shard: citation verdicts, extra evidence, label and works verdicts (Prompt 2) |
| `ideas/` | One file per family plus `CROSS.md`: speculative-entry critiques and new augmentation ideas (Prompts 3 and 4) |
| `review/` | One adversarial review per family plus `CROSS.md` (Prompt 5) |
| [`Glossary audit 2026-12-12.md`](<Glossary audit 2026-12-12.md>) | Merged report (Prompt 6): verdict counts, corrections, what works, speculative entries, accepted new augmentations, test plan, human decisions, sources |
| [`glossary_patch.md`](glossary_patch.md) | Proposed glossary changes (Prompt 6): field-level before/after edits and new rows, grouped by family; the glossary itself is not edited |
| `ledger.md` | Per-shard status of the run |
| `index.md` | This index |
