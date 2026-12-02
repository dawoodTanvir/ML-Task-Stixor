"""Part A: fraud detection on the ULB credit-card dataset (data/creditcard.csv).

Run:  python fraud/train.py          time-based split (the honest one)
      python fraud/train.py random   random split, only to show how much it inflates scores
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "time"
SEED = 42
# Cost assumptions in EUR (see README). Every alert is reviewed by an analyst; a false alert
# also costs a good customer some friction; a missed fraud loses the amount plus a chargeback fee.
REVIEW_COST = 5.0
FRICTION_COST = 10.0
CHARGEBACK_FEE = 20.0
MIN_PRECISION = 0.80   # "recall at precision >= 80%": how much fraud we catch at a tolerable alert quality
N_BOOT = 1000          # bootstrap resamples for the PR-AUC confidence interval

# --- data ---
df = pd.read_csv("data/creditcard.csv")
n_raw = len(df)
df = df.drop_duplicates()  # otherwise identical rows can land in train and test
print(f"rows {n_raw} -> {len(df)} after dropping duplicates; "
      f"{df.Class.sum()} frauds ({df.Class.mean():.3%})")

df["hour"] = (df.Time % 86400) // 3600  # hour of day; raw Time never repeats across a time split
FEATURES = [c for c in df.columns if c not in ("Time", "Class")]

# --- split: 60% train / 20% validation (threshold choice) / 20% test (report only) ---
if SPLIT == "time":
    df = df.sort_values("Time")
    a, b = int(0.6 * len(df)), int(0.8 * len(df))
    train, val, test = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
else:
    train, rest = train_test_split(df, test_size=0.4, stratify=df.Class, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.Class, random_state=SEED)
for name, part in [("train", train), ("val", val), ("test", test)]:
    print(f"{name:5s} {len(part):6d} rows, {part.Class.sum():3d} frauds, "
          f"Time {part.Time.min():.0f}-{part.Time.max():.0f}s")


def cost(y, scores, amount, threshold):
    alert = scores >= threshold
    fp = alert & (y == 0)
    fn = ~alert & (y == 1)
    return REVIEW_COST * alert.sum() + FRICTION_COST * fp.sum() + (amount[fn] + CHARGEBACK_FEE).sum()


def pr_auc_ci(y, scores):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].any():
            vals.append(average_precision_score(y[i], scores[i]))
    return np.percentile(vals, [2.5, 97.5])


models = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
    "hgb": HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
}
y_val, amt_val = val.Class.to_numpy(), val.Amount.to_numpy()
y_test, amt_test = test.Class.to_numpy(), test.Amount.to_numpy()
no_model_cost = (amt_test[y_test == 1] + CHARGEBACK_FEE).sum()  # every fraud goes through

os.makedirs("outputs", exist_ok=True)
plt.figure(figsize=(6, 5))
print(f"\nno-model cost on test (all fraud missed): {no_model_cost:,.0f}")
for name, model in models.items():
    model.fit(train[FEATURES], train.Class)
    s_val = model.predict_proba(val[FEATURES])[:, 1]
    s_test = model.predict_proba(test[FEATURES])[:, 1]

    # threshold picked on validation, never on test. Candidates = the top 1,000 validation scores,
    # i.e. "alert on between 1 and 1,000 of ~57k transactions" (a fixed 0.001 grid is too coarse near 1.0)
    t = min(np.sort(s_val)[-1000:], key=lambda th: cost(y_val, s_val, amt_val, th))

    ap = average_precision_score(y_test, s_test)
    lo, hi = pr_auc_ci(y_test, s_test)
    p, r, _ = precision_recall_curve(y_test, s_test)
    alert = s_test >= t
    tp, fp = (alert & (y_test == 1)).sum(), (alert & (y_test == 0)).sum()
    fn, tn = (~alert & (y_test == 1)).sum(), (~alert & (y_test == 0)).sum()
    c = cost(y_test, s_test, amt_test, t)

    print(f"\n== {name} ({SPLIT} split) ==")
    print(f"PR-AUC {ap:.3f} (95% CI {lo:.3f}-{hi:.3f})   ROC-AUC {roc_auc_score(y_test, s_test):.4f}")
    print(f"recall at precision >= {MIN_PRECISION:.0%}: {r[p >= MIN_PRECISION].max():.3f}")
    print(f"threshold {t:.6f} (min cost on validation)")
    print(f"test confusion: TP {tp}  FP {fp}  FN {fn}  TN {tn}   "
          f"precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}")
    print(f"fraud amount caught {amt_test[alert & (y_test == 1)].sum():,.0f} of {amt_test[y_test == 1].sum():,.0f}")
    print(f"test cost {c:,.0f} vs no model {no_model_cost:,.0f} -> saved {no_model_cost - c:,.0f}")
    plt.plot(r, p, label=f"{name} (AP {ap:.3f})")

plt.xlabel("recall")
plt.ylabel("precision")
plt.title(f"Precision-recall on test ({SPLIT} split)")
plt.legend()
plt.savefig(f"outputs/pr_curve_{SPLIT}.png", dpi=120, bbox_inches="tight")
print(f"\nsaved outputs/pr_curve_{SPLIT}.png")
