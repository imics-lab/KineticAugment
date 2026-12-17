# Ledger: glossary audit 2026-12-12

Status of every agent in workflow run `wf_c26b9501-daa`, which carried out [`Glossary_Audit_Prompt.md`](../../Glossary_Audit_Prompt.md) over the 351-entry glossary. The run started on 2026-12-12, was paused at the user's request, and was resumed at about 02:04 on 2026-12-13. On resume, the 15 agents that had already finished were served from cache, and the rest ran fresh.

**Totals:** 73 agents (30 verify, 20 family idea agents, 20 reviews, cross-family ideas, cross-family review, merge). 73 finished, 0 errors, 0 skipped. About 8.9M subagent tokens and 2,119 tool calls. Verifiers and reviewers ran on Sonnet; idea agents and the merger ran on Opus.

**Output check:** the "Out" column says whether the agent's expected files exist in this folder. The glossary itself was not edited.

**Known gaps** (from the reviewers and the merged report, section 1):
- Step C (the search for newer evidence) was not run for family A, shard T1 and family Q.
- The cross-family idea agent ran with no web-search budget left, so all of its ideas are labelled SPEC.
- Several reviewers could not extract text from large PDFs. Each review lists these under "Not done".
- 19 citations stay unreachable after review.

| Agent | Phase | Model | State | Out | Tokens | Min | Note |
|---|---|---|---|---|---:|---:|---|
| verify G1 | Verify and ideas | sonnet | done | yes | 0k | 0 |  |
| verify G2 | Verify and ideas | sonnet | done | yes | 0k | 0 |  |
| ideas G | Verify and ideas | opus-5-5 | done | yes | 0k | 0 |  |
| review G | Review | sonnet-5-5 | done | yes | 215k | 9 |  |
| verify F | Verify and ideas | sonnet | done | yes | 0k | 0 |  |
| ideas F | Verify and ideas | opus-5-5 | done | yes | 0k | 0 |  |
| review F | Review | sonnet-5-5 | done | yes | 150k | 3 |  |
| verify B | Verify and ideas | sonnet | done | yes | 0k | 0 |  |
| ideas B | Verify and ideas | opus-5-5 | done | yes | 0k | 0 |  |
| review B | Review | sonnet-5-5 | done | yes | 99k | 2 |  |
| verify K | Verify and ideas | sonnet | done | yes | 0k | 0 |  |
| ideas K | Verify and ideas | opus-5-5 | done | yes | 0k | 0 |  |
| review K | Review | sonnet-5-5 | done | yes | 150k | 3 |  |
| verify H | Verify and ideas | sonnet | done | yes | 0k | 0 |  |
| ideas H | Verify and ideas | opus-5-5 | done | yes | 0k | 0 |  |
| review H | Review | sonnet-5-5 | done | yes | 171k | 10 |  |
| verify N1 | Verify and ideas | sonnet | done | yes | 0k | 0 |  |
| verify N2 | Verify and ideas | sonnet | done | yes | 0k | 0 |  |
| ideas N | Verify and ideas | opus-5-5 | done | yes | 162k | 6 |  |
| verify P1 | Verify and ideas | sonnet-5-5 | done | yes | 119k | 3 |  |
| verify P2 | Verify and ideas | sonnet | done | yes | 0k | 0 |  |
| ideas P | Verify and ideas | opus-5-5 | done | yes | 164k | 7 |  |
| verify T1 | Verify and ideas | sonnet-5-5 | done | yes | 116k | 3 |  |
| verify T2 | Verify and ideas | sonnet-5-5 | done | yes | 105k | 5 |  |
| ideas T | Verify and ideas | opus-5-5 | done | yes | 153k | 6 |  |
| verify Q | Verify and ideas | sonnet | done | yes | 0k | 0 |  |
| ideas Q | Verify and ideas | opus-5-5 | done | yes | 151k | 6 |  |
| verify M1 | Verify and ideas | sonnet-5-5 | done | yes | 132k | 4 |  |
| verify M2 | Verify and ideas | sonnet-5-5 | done | yes | 97k | 2 |  |
| ideas M | Verify and ideas | opus-5-5 | done | yes | 151k | 5 |  |
| verify D1 | Verify and ideas | sonnet-5-5 | done | yes | 138k | 4 |  |
| verify D2 | Verify and ideas | sonnet-5-5 | done | yes | 92k | 2 |  |
| ideas D | Verify and ideas | opus-5-5 | done | yes | 138k | 5 |  |
| verify E1 | Verify and ideas | sonnet-5-5 | done | yes | 91k | 1 |  |
| verify E2 | Verify and ideas | sonnet-5-5 | done | yes | 95k | 2 |  |
| ideas E (after usage limit) | Verify and ideas | opus-5-5 | done | yes | 234k | 7 | retried (throttled) |
| verify A | Verify and ideas | sonnet-5-5 | done | yes | 82k | 1 |  |
| ideas A (after usage limit) | Verify and ideas | opus-5-5 | done | yes | 317k | 12 | retried (throttled) |
| verify O1 | Verify and ideas | sonnet-5-5 | done | yes | 87k | 1 |  |
| verify O2 | Verify and ideas | sonnet-5-5 | done | yes | 88k | 2 |  |
| ideas O (after usage limit) | Verify and ideas | opus-5-5 | done | yes | 232k | 7 | retried (throttled) |
| verify S | Verify and ideas | sonnet-5-5 | done | yes | 99k | 1 |  |
| ideas S (after usage limit) | Verify and ideas | opus-5-5 | done | yes | 281k | 11 | retried (throttled) |
| verify Y | Verify and ideas | sonnet-5-5 | done | yes | 99k | 2 |  |
| ideas Y (after usage limit) | Verify and ideas | opus-5-5 | done | yes | 214k | 5 | retried (throttled) |
| verify Z1 | Verify and ideas | sonnet-5-5 | done | yes | 105k | 2 |  |
| verify Z2 (after usage limit) | Verify and ideas | sonnet-5-5 | done | yes | 295k | 6 | retried (throttled) |
| ideas Z (after usage limit) | Verify and ideas | opus-5-5 | done | yes | 291k | 10 | retried (throttled) |
| verify L (after usage limit) | Verify and ideas | sonnet-5-5 | done | yes | 167k | 2 | retried (throttled) |
| ideas L | Verify and ideas | opus-5-5 | done | yes | 153k | 5 |  |
| verify R1 | Verify and ideas | sonnet-5-5 | done | yes | 162k | 4 |  |
| verify R2 | Verify and ideas | sonnet-5-5 | done | yes | 95k | 2 |  |
| ideas R | Verify and ideas | opus-5-5 | done | yes | 157k | 7 |  |
| verify X | Verify and ideas | sonnet-5-5 | done | yes | 128k | 2 |  |
| ideas X | Verify and ideas | opus-5-5 | done | yes | 158k | 5 |  |
| review N | Review | sonnet-5-5 | done | yes | 120k | 3 |  |
| review P | Review | sonnet-5-5 | done | yes | 127k | 6 |  |
| review T | Review | sonnet-5-5 | done | yes | 188k | 8 |  |
| review Q | Review | sonnet-5-5 | done | yes | 157k | 4 |  |
| review M | Review | sonnet-5-5 | done | yes | 122k | 2 |  |
| review D | Review | sonnet-5-5 | done | yes | 119k | 2 |  |
| review Y | Review | sonnet-5-5 | done | yes | 140k | 3 |  |
| review O | Review | sonnet-5-5 | done | yes | 152k | 4 |  |
| review E | Review | sonnet-5-5 | done | yes | 137k | 3 |  |
| review L | Review | sonnet-5-5 | done | yes | 168k | 5 |  |
| review S | Review | sonnet-5-5 | done | yes | 110k | 2 |  |
| review A | Review | sonnet-5-5 | done | yes | 97k | 4 |  |
| review R | Review | sonnet-5-5 | done | yes | 192k | 5 |  |
| review Z | Review | sonnet-5-5 | done | yes | 127k | 3 |  |
| review X | Review | sonnet-5-5 | done | yes | 108k | 2 |  |
| ideas CROSS (after usage limit) | Cross-family | opus-5-5 | done | yes | 271k | 9 | retried (throttled) |
| review CROSS | Cross-family | sonnet-5-5 | done | yes | 138k | 3 |  |
| merge | Merge | opus-5-5 | done | yes | 326k | 14 |  |
