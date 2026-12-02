"""Save a fixed, reproducible sample of CFPB complaints that have a consumer narrative.

Why a Kaggle snapshot: as of 2 Dec 2026 the live CFPB database no longer publishes narratives
(the search API ignores has_narrative and the bulk CSV has no narrative column). The Kaggle dataset
selener/consumer-complaint-database is an unmodified CFPB export (2015-2019) that still has them.
"""
import os

import kagglehub
import pandas as pd

OUT_PATH = "data/complaints_sample.csv"
YEAR = "2018"        # first full year on the CFPB's current product taxonomy
PER_PRODUCT = 50     # stratify by product so rare categories still show up in the eval
SEED = 42
PRODUCTS = [
    "Credit reporting, credit repair services, or other personal consumer reports",
    "Debt collection",
    "Credit card or prepaid card",
    "Checking or savings account",
    "Money transfer, virtual currency, or money service",
    "Mortgage",
    "Student loan",
    "Payday loan, title loan, or personal loan",
]
COLS = {"Complaint ID": "complaint_id", "Date received": "date_received", "Product": "product",
        "Issue": "issue", "Consumer complaint narrative": "narrative"}

path = kagglehub.dataset_download("selener/consumer-complaint-database")
df = pd.read_csv(os.path.join(path, "rows.csv"), usecols=list(COLS), dtype=str).rename(columns=COLS)
df = df[df.narrative.notna() & df["product"].isin(PRODUCTS) & df.date_received.str.endswith(YEAR)]
print(f"{len(df)} complaints with a narrative in {YEAR}")

sample = (df.groupby("product").sample(n=PER_PRODUCT, random_state=SEED)
            .sample(frac=1, random_state=SEED))  # shuffle so products are mixed
os.makedirs("data", exist_ok=True)
sample.to_csv(OUT_PATH, index=False)
print(f"saved {len(sample)} complaints to {OUT_PATH}")
print(sample["product"].value_counts().to_string())
print("narrative length (chars):", sample.narrative.str.len().describe()[["50%", "max"]].to_dict())
