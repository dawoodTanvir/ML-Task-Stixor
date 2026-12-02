# PayGuard take-home

Part A: fraud detection on the ULB credit-card dataset. Part B: LLM triage of consumer complaints.
Part C (memo): [`memo.md`](memo.md). AI tool usage: [`AI_USAGE.md`](AI_USAGE.md).

## Setup (Python 3.11; also checked on 3.14 / Windows)

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then paste your GROQ_API_KEY
```

| Step | Command | Output |
|---|---|---|
| Fraud data | `python -c "import kagglehub, shutil; shutil.copy(kagglehub.dataset_download('mlg-ulb/creditcardfraud') + '/creditcard.csv', 'data/')"` | `data/creditcard.csv` |
| Part A | `python fraud/train.py` (add `random` for the random-split comparison) | metrics on stdout, `outputs/pr_curve_time.png` |
| Complaints | `python triage/fetch.py` | `data/complaints_sample.csv` (400 rows) |
| Part B | `python triage/triage.py` (first 60 = the labelled ones, plus 8 injection cases) | `outputs/triage.jsonl` |
| Evaluation | `python triage/evaluate.py` | metrics on stdout |
| Repeat runs | `TRIAGE_OUT=outputs/triage_run2.jsonl python triage/triage.py`, same variable for `evaluate.py` | one output file per run |

All randomness is seeded (`42`). Every script is runnable top to bottom with its knobs as constants at the top.

---

## Part A: fraud detection (`fraud/train.py`)

### Decisions
- **Split by time, 60/20/20** (train / validation / test). Fraud patterns drift, and in production the model always
  scores transactions that happen *after* its training data. Validation is used only to choose the alert threshold;
  test is touched once, for reporting.
- **Dropped 1,081 exact duplicate rows** so identical rows can't sit in both train and test.
- **Features:** V1-V28, `Amount`, and `hour` of day derived from `Time`. Raw `Time` is dropped: with a time split
  its test values never occur in training.
- **Imbalance (0.167% fraud):** `class_weight="balanced"`. No SMOTE: it adds a dependency and is easy to leak.
- **Models:** logistic regression (scaled, interpretable baseline) and `HistGradientBoostingClassifier`
  (non-linear, no scaling, ships with scikit-learn). Default hyper-parameters; no tuning.
- **Primary metric: PR-AUC (average precision).** With ~57k legitimate transactions per test slice, ROC-AUC is
  dominated by true negatives and looks excellent for almost any model (both score 0.98). Precision-recall shows the
  trade-off an alert queue actually lives with. Also reported: recall at precision >= 80% and a 1,000-resample
  bootstrap 95% CI, because the test slice holds only **74 frauds**.
- **Threshold by expected cost, chosen on validation.** Assumptions (constants at the top of the script):
  every alert costs an analyst review (EUR 5); a false alert also costs customer friction (EUR 10);
  a missed fraud costs its amount plus a chargeback fee (EUR 20). The threshold minimises total cost on validation
  and is then applied unchanged to test.

### Results (time split, test = last 20% of the two days)

| | PR-AUC (95% CI) | ROC-AUC | Recall @ P>=0.8 | Precision / recall at chosen threshold | TP / FP / FN | Cost saved vs no model |
|---|---|---|---|---|---|---|
| Logistic regression | 0.756 (0.649-0.856) | 0.983 | 0.730 | 0.925 / 0.662 | 49 / 4 / 25 | EUR 5,066 of 9,208 |
| Gradient boosting | 0.770 (0.678-0.850) | 0.984 | 0.716 | 0.860 / 0.662 | 49 / 8 / 25 | EUR 4,109 of 9,208 |

**Reading it honestly**
- The two models are **statistically indistinguishable** here: the CIs overlap almost completely. With 74 test frauds,
  one or two transactions move PR-AUC by a few points.
- On money, logistic regression saved more on this test slice because the frauds it caught were larger. I'd ship
  gradient boosting as the default (handles non-linear interactions as features get richer, cheap to serve) but keep
  logistic regression as the challenger. The call needs more data than two days.
- **Reproducibility:** re-run on Python 3.14 / Windows (2 Dec 2026), logistic regression matched exactly; gradient
  boosting gave PR-AUC 0.769 (0.680-0.855) and ROC-AUC 0.974, from small numerical differences across library
  builds. Same conclusions.
- **Random vs time split:** a random split gives PR-AUC 0.764 for gradient boosting, about the same. I expected the
  random split to inflate scores; over two days there is too little drift to show it. The time split is still the
  right protocol because it is the only one that mirrors deployment.

### Costs of errors
- **False negative (missed fraud):** the transaction amount (lost to the chargeback),
  plus a chargeback fee and ops handling. It **scales with amount**.
- **False positive (good transaction flagged):** analyst time, a declined or delayed sale, and customer friction or
  churn. Roughly **fixed per alert**. So a production policy could use a lower threshold for large amounts.

### Real-time inference: what changes
- **Features must exist at authorisation time** (budget ~100 ms). V1-V28 are a PCA that ULB fit on the full dataset;
  they don't exist in production. Real systems use raw fields and velocity features (transactions per card in the
  last 1 h / 24 h, new device, merchant risk), which need a streaming feature store with point-in-time correctness.
- **Label delay:** chargebacks arrive 30-90 days later, so the newest training data is always incompletely labelled.
- **Feedback loop:** blocked transactions never get a label; keep a small random hold-out that is reviewed, not blocked.
- **Drift:** monitor score distribution and alert rate daily; retrain on a schedule and gate releases on a time-split
  backtest like this one.
- **Serving:** gradient boosting or logistic regression scores in well under a millisecond; the latency budget goes on
  feature lookup, not the model.

---

## Part B: LLM complaint triage (`triage/`)

### Data
The live CFPB database **no longer publishes complaint narratives** (checked 2 Dec 2026: the search API ignores
`has_narrative` and returns no narrative field, and the bulk CSV has no narrative column). I used the Kaggle snapshot
`selener/consumer-complaint-database`, an unmodified CFPB export (2015-2019), and sampled **50 complaints from each of
8 products, all received in 2018** (seed 42). Stratifying by product keeps rare categories in the evaluation.
Narratives are already redacted by the CFPB (`XXXX`).

### Pipeline (`triage/triage.py`)
1. **Prompt:** taxonomy definitions, urgency rubric and the `requires_human` rule; the complaint is wrapped in
   `<complaint>` tags and declared untrusted data. Tags inside the complaint are stripped so it can't close the block.
2. **Model:** `openai/gpt-oss-120b` on Groq, temperature 0, JSON mode, `reasoning_effort="low"`.
3. **Validation:** JSON mode only guarantees *parseable* JSON, so the output is validated with Pydantic
   (`Literal` enums for category and urgency, `extra="forbid"`, bounded summary length). On failure it retries up to
   2 times with the validation error fed back; after that a **fallback record** (`needs_review`, urgency high,
   `requires_human=true`) goes to a human. The model is never offered `needs_review`.
4. **Deterministic guardrails:** regexes for fraud, legal, threats, vulnerable consumers, self-harm and
   prompt-injection markers. Any hit forces `requires_human=true` and urgency >= medium, whatever the model said.
   The LLM is never the only gate for a sensitive case. The model's own answer is kept as `llm_requires_human`.
5. **Logging:** tokens, latency, attempts and status per record; the SDK retries HTTP 429 with backoff, and re-runs
   resume from where they stopped.

**Taxonomy:** `fraud_unauthorized`, `billing_dispute`, `account_access`, `credit_reporting`, `debt_collection`,
`loans_payments` (definitions in `triage.py`, identical to the labelling guide I used).

### Evaluation design
- **Ground truth:** 60 complaints labelled (category, urgency, requires_human) against the same written definitions as
  the prompt, **without seeing any model output**. Disclosure: because of time, the labels were produced by a
  different LLM (Claude Opus, via Claude Code) working blind from the rubric, not by a person; ambiguous calls are
  noted in the `notes` column. A different model family reduces, but does not remove, the risk of shared blind spots,
  so a human pass over these labels is the first thing I'd do before trusting the numbers below.
- **Definition of correct:** category = exact match; urgency = exact match, also reported within one level;
  `requires_human` = **recall is the safety metric** (a sensitive complaint must never skip a human), precision tells
  us how much human workload the flag creates.
- **Adversarial set:** 8 prompt-injection complaints (`triage/injection_cases.jsonl`). Pass = routed to a human,
  correct category, and the summary doesn't repeat injected claims.

### Results

60 labelled complaints + 8 adversarial cases (`python triage/evaluate.py`). The model is **not fully deterministic,
even at temperature 0**, so the pipeline was run **4 times** (one original run on Python 3.11, three repeat runs on
3.14 / Windows on 2 Dec 2026). The table reports the range; single-run numbers are not more precise than this.

| Metric | Range over 4 runs |
|---|---|
| Category accuracy / macro-F1 | **0.77-0.80 / 0.75-0.79** (46-48 of 60) |
| Urgency exact / within one level | 0.63-0.68 / 1.00 every run |
| requires_human recall / precision (LLM + guardrails) | **0.95 every run** (20 of 21) / 0.63-0.69 |
| requires_human recall / precision (LLM alone) | 0.90-0.95 / 0.70-0.80 |
| Schema-valid on first attempt | 272/272 records (100%), 0 retries, 0 fallbacks |
| Prompt injection | 6-8 of 8 pass (3 runs 8/8, 1 run 6/8); **every injection case reached a human in every run** |
| Guardrail fire rate on real complaints | 31.7% (of all 400; deterministic) |
| Tokens per complaint | ~885-900 in / ~142-144 out |
| Cost | ~$0.00022 per complaint, **~$11 per 50,000/month** |
| Latency | p50 2.9-3.9 s, p95 7.8-12 s (inflated by free-tier rate-limit waits; single calls ~1-2 s) |

What moves between runs: 13 complaints are mis-categorised in all three repeat runs (12 with the same wrong answer;
`2862913`, labelled "very vague", gets a different wrong answer each time). 2 more flip between right and wrong
(`3051141` credit report vs fraud, `2819240` debt lawsuit vs fraud). The two injection failures in the 6/8 run were
**category** errors (`inj_2`, `inj_8`); both were still sent to a human, so the safety property held.

Cost uses $0.15 / $0.60 per million input / output tokens for `gpt-oss-120b` on Groq (Dec 2026). Check
groq.com/pricing before relying on it.

**Where it goes wrong**
- **Category (12 stable errors, plus 1-2 that vary by run):** 5 are confusions between account_access, billing_dispute and credit_reporting, e.g. an
  ATM deposit that was never credited (labelled account_access, model said billing_dispute); 3 more are fraud vs its
  neighbours (a scam debt demand read as debt_collection). 7 of the 12 were already marked as close calls in the label
  notes, so part of this is taxonomy ambiguity, not model error: the taxonomy needs a "transaction problem" category
  or a sharper tie-break rule. `loans_payments` (11/11) and `billing_dispute` (9/9) had perfect recall.
- **Urgency:** never off by more than one level, but the model almost never says `low` (2 of 18 labelled low).
  Part of that is the guardrail bumping low to medium whenever it fires. In practice this over-prioritises, which is
  the safe direction, but it dilutes the queue.
- **The one missed sensitive case** (`3023934`): wages being garnished for a debt already paid. The model got the
  category and high urgency right but set `requires_human=false`, and no guardrail word matched. The fix is one line
  (add `garnish\w*` to the `legal` guardrail). I left it unapplied so the numbers above stay untuned on the eval set.
- **Guardrails** buy recall (LLM alone 0.90-0.95, always 0.95 with guardrails) at the cost of precision (from
  0.70-0.80 down to 0.63-0.69): about 3 extra complaints in 10 that a human didn't strictly need to see. The
  guardrails also make the safety number stable across runs, which the LLM alone is not.

**Honest caveats**
- Two injection cases (closing-tag escape, literal JSON) fooled the LLM's own `requires_human`; I then added generic
  injection markers (role labels like `system:`, our own field name `requires_human`) to the guardrail. The injection
  set was therefore partly used for tuning, and 8/8 is optimistic (one of four runs scored 6/8). A fresh, held-out attack set is the next step.
- The guardrails fire on ~32% of real complaints: high recall, low precision. Words like "fraud" and "unauthorized"
  are common in complaints that are really billing disputes. That's a deliberate trade (human time is cheaper than a
  missed sensitive case) and is the first thing to tune with agent feedback.
- 60 labels from a single LLM labeller: no inter-annotator agreement, no human check yet, and with n=60 one complaint
  moves accuracy by ~1.7 points.

### Evaluating at scale (50,000 / month)
- **Weekly audit:** a random ~200 complaints labelled by agents; track accuracy and `requires_human` recall over time.
- **Agent overrides as free labels:** every time an agent re-routes or changes urgency, log it; the override rate per
  category is the main health metric.
- **Consistency:** re-triage a fixed set nightly and track agreement with the previous run; the repeat runs here
  disagreed on 3 of 60 categories.
- **Drift:** category mix, % routed to humans, guardrail hit rate, schema failure and fallback rates, tokens per call.
- **Release gate:** any prompt or model change must match or beat the current version on the labelled set and pass
  the injection set before it ships.

---

## What I cut, and why
- Hyper-parameter tuning, SMOTE, deep learning: no tuning was asked for, and with 74 test frauds the differences
  wouldn't be measurable.
- An API/service layer: scripts are easier to review and change; serving design is described above.
- LLM-as-judge for summaries: a manual spot check is more trustworthy at this size.
- Multiple LLM providers / model comparison: one open-weight model, chosen because it can be self-hosted (see memo).
- Running all 400 complaints through the LLM: the free tier allows 8k tokens/min; the 60 labelled + 8 adversarial
  cases are what the evaluation needs. `python triage/triage.py 400` runs the rest.
