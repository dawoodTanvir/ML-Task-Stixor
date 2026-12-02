# AI tool usage

**Tool:** Claude Code (Claude Opus) in the terminal, used heavily because of a one-day deadline.

| What | How AI was used | What I did |
|---|---|---|
| Planning | Broke the brief into a plan and a study list | Chose the scope and the order of work |
| Part A code | Wrote `fraud/train.py` | Ran it; reviewed the split, threshold and results |
| Data sourcing | Found that the live CFPB data no longer has narratives; found the Kaggle CFPB snapshot | Approved the switch |
| Part B code | Wrote `fetch.py`, `triage.py`, `evaluate.py` and the injection cases | Reviewed and ran them |
| **Labels** | **Claude labelled all 60 complaints** from the written rubric, without seeing the triage model's (gpt-oss-120b) output | Did not label (time). Disclosed in the README as the main weakness of the evaluation |
| Writing | Drafted README, memo and this file | Edited |
| Review pass | Re-ran everything from a clean environment (Python 3.14, Windows), checked the deliverables against the brief, ran Part B three times to measure run-to-run variation, and drafted the memo additions (diagram, silent failures, data section, what PayGuard must provide) | Decided to report ranges instead of a single run; reviewed the edits |

**Rough split:** AI wrote most of the code, labels and first drafts (~80%); my part was direction, decisions and review.

**What was verified rather than trusted:** every number in the README comes from running the scripts; the CFPB
narrative removal was checked against the live API and bulk file. The Groq price came from third-party trackers.
