# Memo: taking complaint triage to production

**To:** PayGuard leadership  **Re:** LLM triage of ~50,000 complaints/month under the in-country data rule

## Recommendation
Ship the triage pipeline as an **assistant to agents, not a replacement**, running on an **open-weight model hosted
in-country**, rolled out in three gated stages over about three months. Sensitive complaints (fraud, legal, threats,
vulnerable customers) always reach a human, decided by code, not by the model.

## Why the prototype can't go to production as is
The prototype calls a US-hosted API (Groq). Complaint text contains personal and financial data, and the residency
rule says it can't leave the country. So the production question isn't "which API?" but "what can we run ourselves?".

## Proposed architecture
1. **Model:** `gpt-oss-120b`, the model the prototype already uses. Its weights are open (Apache 2.0), so the
   **same model runs in our own in-country cloud region or data centre** (vLLM on one or two GPUs). The serving API is
   OpenAI-compatible, so the code change is a base URL; the evaluation numbers carry over and get re-checked.
   The smaller `gpt-oss-20b` fits on a single 16-24 GB GPU; the same evaluation decides whether it is good enough.
2. **Redaction before anything is stored or logged** (names, account and card numbers, phone, address), e.g. with
   Microsoft Presidio. Logs and prompts stay in-country, with a retention limit.
3. **The guardrails stay outside the model:** schema validation, the safe fallback and the keyword rules that force
   human review are plain code, so they don't depend on model behaviour.
4. **Volume is small:** 50,000/month is ~1-2 complaints a minute. One GPU is mostly idle; budget roughly
   EUR 2-3k/month for a dedicated in-country GPU versus ~USD 11/month on the US API. **Residency, not compute, drives
   the cost.** The 20b model on a smaller GPU is the main lever to bring it down.

## Rollout
| Stage | What happens | Exit gate |
|---|---|---|
| 1. Shadow (4 weeks) | Model triages every complaint; agents never see it. We compare with what agents actually did. | Category accuracy >= 85% vs agent routing; `requires_human` recall 100% on the weekly audit |
| 2. Assist (4 weeks) | Agents see the suggested category, urgency and summary and accept or change it. | Override rate < 15%; no increase in handling-time complaints or SLA misses |
| 3. Partial automation | Non-sensitive complaints in categories with low override rates are auto-routed; everything else stays in assist. | Weekly audit holds; any regression rolls back to stage 2 |

## How we'll know it's working
- **Weekly audit:** ~200 random complaints labelled by senior agents. Track accuracy, `requires_human` recall and
  summary faithfulness.
- **Agent overrides** are free labels; a rising override rate in one category is the earliest warning.
- **Operational:** schema failures, fallbacks, % sent to humans, latency, cost per complaint.
- **Release gate:** no prompt or model change ships unless it matches or beats the current version on the labelled
  set and passes the prompt-injection set.

## Risks
- **Over-flagging:** the keyword guardrails sent ~32% of sample complaints to humans. That's safe but costs agent time;
  tune it with override data in stage 2.
- **Prompt injection:** complaint text is untrusted. Mitigations: delimiting, schema enforcement, guardrails in code,
  and the model never takes actions (it only labels).
- **Small evaluation set:** the prototype was measured on 60 labelled complaints from one labeller. Stage 1 exists to
  get a real baseline before anyone relies on the numbers.

## Decision needed
Approve stage 1 (shadow mode) and an in-country GPU budget for three months.
