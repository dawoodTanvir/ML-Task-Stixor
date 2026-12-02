# Memo: taking complaint triage to production

**To:** PayGuard CTO  **Re:** LLM triage of ~50,000 complaints/month under the in-country data rule

## Recommendation
Ship the triage pipeline as an **assistant to agents, not a replacement**, running on an **open-weight model hosted
in-country**, rolled out in three gated stages over about three months. Sensitive complaints (fraud, legal, threats,
vulnerable customers) always reach a human, decided by code, not by the model.

I chose triage over fraud for this memo because the fraud prototype can't go further without PayGuard's own
transaction data: the ULB features are an anonymised PCA that doesn't exist in your systems. Triage can start in
shadow mode on real complaints next month.

## Why the prototype can't go to production as is
The prototype calls a US-hosted API (Groq). Complaint text contains personal and financial data, and the residency
rule says it can't leave the country. So the production question isn't "which API?" but "what can we run ourselves?".

## Proposed architecture
```
+-------------------------- in-country boundary (VPC / data centre) ---------------------------+
|                                                                                             |
|  complaint ──► intake ──► PII redaction ──► triage worker ◄──► gpt-oss-120b on vLLM         |
|  channels      queue      (Presidio)             │            (1-2 GPUs, OpenAI-style API) |
|                                                  ▼                                          |
|                               schema check + guardrails (plain code)                       |
|                                                  │                                          |
|                    ┌─────────────────────────────┴─────────────────────────┐                |
|                    ▼                                                       ▼                |
|        ticketing: queue per category                 audit store: redacted text, record,   |
|        + human queue for flagged cases                model / prompt / guardrail version   |
|                    │                                                       │                |
|                    └──► agent overrides ──► weekly eval set ──► release gate for changes    |
+---------------------------------------------------------------------------------------------+
```
1. **Model:** `gpt-oss-120b`, the model the prototype already uses. Its weights are open (Apache 2.0), so the
   **same model runs in our own in-country cloud region or data centre** (vLLM on one or two GPUs). The serving API is
   OpenAI-compatible, so the code change is a base URL; the evaluation numbers carry over and get re-checked.
   The smaller `gpt-oss-20b` fits on a single 16-24 GB GPU; the same evaluation decides whether it is good enough.
2. **The guardrails stay outside the model:** schema validation, the safe fallback and the keyword rules that force
   human review are plain code, so they don't depend on model behaviour.
3. **Every record is versioned:** model id, prompt hash and guardrail version are stored with each triage, so any
   decision can be traced and replayed.
4. **Volume is small:** 50,000/month is ~1-2 complaints a minute. One GPU is mostly idle; budget roughly
   EUR 2-3k/month for a dedicated in-country GPU versus ~USD 11/month on the US API. **Residency, not compute, drives
   the cost.** The 20b model on a smaller GPU is the main lever to bring it down.

## Data: privacy, residency, retention
- **Residency:** model, queue, logs, audit store and backups all sit inside the in-country boundary. No complaint
  text goes to a third-party API, including for evaluation or debugging. Model weights are downloaded once; nothing
  calls out at inference time.
- **Privacy:** names, account and card numbers, phone numbers and addresses are redacted (Microsoft Presidio plus
  rules for local ID formats) **before** the model sees the text or anything is logged. The model only labels; it
  can't take actions or read other systems.
- **Retention:** raw complaint text stays in the ticketing system under PayGuard's existing policy. The triage audit
  store keeps redacted text and the record for 12 months (or what the regulator requires), then deletes it.
  Evaluation samples are redacted and access-controlled.

## Rollout
| Stage | What happens | Exit gate |
|---|---|---|
| 1. Shadow (4 weeks) | Model triages every complaint; agents never see it. We compare with what agents actually did. | Category accuracy >= 85% vs agent routing; `requires_human` recall 100% on the weekly audit |
| 2. Assist (4 weeks) | **Human in the loop:** agents see the suggested category, urgency and summary and accept or change it. | Override rate < 15%; no increase in handling-time complaints or SLA misses |
| 3. Partial automation | Non-sensitive complaints in categories with low override rates are auto-routed; everything else stays in assist. Nothing is ever auto-closed. | Weekly audit holds; any regression rolls back to stage 2 |

## Monitoring: what breaks silently, and how we catch it
Nothing below throws an error; each one just quietly makes triage worse.

| Silent failure | How we catch it |
|---|---|
| Accuracy drifts as complaint topics change (new product, new scam) | Weekly audit of ~200 random complaints labelled by senior agents; override rate per category, alert on a rising trend |
| The model stops flagging sensitive cases | `requires_human` rate and guardrail-vs-LLM disagreement tracked daily; any sensitive case found unflagged in the audit is an incident |
| Model or prompt changes behaviour after an upgrade | Version pinned per record; no change ships unless it matches or beats the current version on the labelled set and passes the prompt-injection set |
| Same input, different answer (the model is not fully deterministic, even at temperature 0) | Re-triage a fixed set of 100 complaints nightly; alert if agreement with yesterday drops |
| Summaries start adding facts that aren't in the complaint | Agents can flag a bad summary in one click; audit includes a faithfulness check |
| Redaction misses a new ID format | Monthly scan of the audit store for PII patterns |
| Fallbacks, latency or tokens creep up (e.g. longer complaints, GPU saturation) | Dashboards with thresholds on fallback rate, p95 latency and tokens per complaint |

## What I need from PayGuard
- **Data:** read access to ~3 months of historical complaints with the team each was finally routed to, plus a
  named data-protection contact to sign off on redaction and retention.
- **People:** two senior support agents for ~4 hours a week to label the weekly audit and agree the taxonomy
  (the prototype's 6 categories are a draft; your real routing queues decide the final list).
- **Platform:** an in-country GPU (or cloud region with GPUs), and an engineer who owns the ticketing integration.
- **Decisions:** what counts as "sensitive" under your regulator, the urgency SLAs per level, and who can approve
  moving from stage 2 to stage 3.

## Risks
- **Over-flagging:** the keyword guardrails sent ~32% of sample complaints to humans. That's safe but costs agent time;
  tune it with override data in stage 2.
- **Prompt injection:** complaint text is untrusted. Mitigations: delimiting, schema enforcement, guardrails in code,
  and the model never takes actions (it only labels).
- **Small evaluation set:** the prototype was measured on 60 labelled complaints from one labeller, and results vary
  a few points between runs. Stage 1 exists to get a real baseline before anyone relies on the numbers.

## Decision needed
Approve stage 1 (shadow mode), the in-country GPU budget for three months, and the agent time listed above.
