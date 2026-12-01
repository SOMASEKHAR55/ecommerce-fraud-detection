
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "fraud_transactions_recovered.csv"

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

print("\n1. DATASET OVERVIEW")
print("-" * 50)
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Duplicate rows:", df.duplicated().sum())

print("\n2. TARGET DISTRIBUTION")
print("-" * 50)
print(df["is_fraud"].value_counts(dropna=False))
print("\nFraud percentage:")
print((df["is_fraud"].mean() * 100).round(3), "%")

print("\n3. MISSING VALUES")
print("-" * 50)
print(df.isnull().sum().sort_values(ascending=False))

print("\n4. TARGET LEAKAGE CHECK")
print("-" * 50)
for col in ["fraud_probability", "fraud_prediction"]:
    if col in df.columns:
        print(f"\n{col}:")
        print("Unique values:", df[col].nunique())
        if col == "fraud_prediction":
            print("Matches target:", (df[col] == df["is_fraud"]).mean())

print("\n5. DATE QUALITY")
print("-" * 50)
dt = pd.to_datetime(df["Transaction Date"], errors="coerce")
print("Invalid dates:", dt.isna().sum())
print("Date range:", dt.min(), "to", dt.max())

print("\n6. CUSTOMER HISTORY")
print("-" * 50)
print("Unique customers:", df["Customer ID"].nunique())
print("Missing customer IDs:", df["Customer ID"].isna().sum())

print("\n7. NUMERIC FEATURE SUMMARY")
print("-" * 50)
numeric_cols = [
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days"
]
print(df[numeric_cols].describe().round(2))

print("\n8. FRAUD RATE BY PAYMENT METHOD")
print("-" * 50)
print(
    df.groupby("Payment Method", dropna=False)["is_fraud"]
      .agg(["count", "mean"])
      .assign(fraud_percent=lambda x: x["mean"] * 100)
      .round(3)
)

print("\n9. FRAUD RATE BY DEVICE")
print("-" * 50)
print(
    df.groupby("Device Used", dropna=False)["is_fraud"]
      .agg(["count", "mean"])
      .assign(fraud_percent=lambda x: x["mean"] * 100)
      .round(3)
)

print("\n10. FRAUD RATE BY MONTH")
print("-" * 50)
print(
    df.assign(month=dt.dt.month)
      .groupby("month")["is_fraud"]
      .agg(["count", "mean"])
      .assign(fraud_percent=lambda x: x["mean"] * 100)
      .round(3)
)

print("\nDATASET DIAGNOSIS COMPLETED")

from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

print("\n11. FRAUD PROBABILITY ANALYSIS")
print("-" * 50)

prob = pd.to_numeric(df["fraud_probability"], errors="coerce")
valid = prob.notna()

print("Fraud probability range:", prob.min(), "to", prob.max())
print("Average probability for legitimate transactions:",
      prob[valid & (df["is_fraud"] == 0)].mean().round(4))
print("Average probability for fraud transactions:",
      prob[valid & (df["is_fraud"] == 1)].mean().round(4))

print("ROC-AUC of fraud_probability:",
      round(roc_auc_score(df.loc[valid, "is_fraud"], prob[valid]), 4))

print("\n12. EXISTING FRAUD PREDICTION ANALYSIS")
print("-" * 50)

print("Confusion matrix:")
print(confusion_matrix(df["is_fraud"], df["fraud_prediction"]))

print("\nClassification report:")
print(classification_report(df["is_fraud"], df["fraud_prediction"]))

print("\n13. FRAUD RATE BY TRANSACTION AMOUNT")
print("-" * 50)

df["amount_group"] = pd.qcut(
    df["Transaction Amount"], q=10, duplicates="drop"
)

print(
    df.groupby("amount_group", observed=True)["is_fraud"]
      .agg(["count", "mean"])
      .assign(fraud_percent=lambda x: x["mean"] * 100)
      .round(3)
)

print("\n14. FRAUD RATE BY PRODUCT CATEGORY")
print("-" * 50)

print(
    df.groupby("Product Category")["is_fraud"]
      .agg(["count", "mean"])
      .assign(fraud_percent=lambda x: x["mean"] * 100)
      .round(3)
)

print("\nDEEPER DIAGNOSIS COMPLETED")

print("\n15. IP AND LOCATION ANALYSIS")
print("-" * 50)

for col in ["IP Address", "Customer Location",
            "Shipping Address", "Billing Address"]:
    print(f"\n{col}")
    print("Unique values:", df[col].nunique())
    print("Fraud rate by top 10 frequent values:")

    top_values = df[col].value_counts().head(10).index
    result = (
        df[df[col].isin(top_values)]
        .groupby(col)["is_fraud"]
        .agg(["count", "mean"])
    )
    result["fraud_percent"] = result["mean"] * 100
    print(result.drop(columns="mean").round(3))

print("\n16. ADDRESS MISMATCH ANALYSIS")
print("-" * 50)

mismatch = (
    df["Shipping Address"].astype(str).str.strip()
    != df["Billing Address"].astype(str).str.strip()
)

print("Address mismatch transactions:", mismatch.sum())
print("Fraud rate when addresses match:",
      round(df.loc[~mismatch, "is_fraud"].mean() * 100, 3))
print("Fraud rate when addresses differ:",
      round(df.loc[mismatch, "is_fraud"].mean() * 100, 3))

print("\n17. FRAUD RATE BY ACCOUNT AGE")
print("-" * 50)

df["account_age_group"] = pd.cut(
    df["Account Age Days"],
    bins=[0, 30, 90, 180, 270, 366],
    include_lowest=True
)

print(
    df.groupby("account_age_group", observed=True)["is_fraud"]
      .agg(["count", "mean"])
      .assign(fraud_percent=lambda x: x["mean"] * 100)
      .round(3)
)

print("\n18. FRAUD RATE BY CUSTOMER AGE")
print("-" * 50)

df["customer_age_group"] = pd.cut(
    df["Customer Age"],
    bins=[0, 20, 30, 40, 50, 60, 100],
    include_lowest=True
)

print(
    df.groupby("customer_age_group", observed=True)["is_fraud"]
      .agg(["count", "mean"])
      .assign(fraud_percent=lambda x: x["mean"] * 100)
      .round(3)
)

print("\n19. FRAUD RATE BY QUANTITY")
print("-" * 50)

print(
    df.groupby("Quantity")["is_fraud"]
      .agg(["count", "mean"])
      .assign(fraud_percent=lambda x: x["mean"] * 100)
      .round(3)
)

print("\n20. FRAUD RATE BY TRANSACTION HOUR")
print("-" * 50)

print(
    df.groupby("Transaction Hour")["is_fraud"]
      .agg(["count", "mean"])
      .assign(fraud_percent=lambda x: x["mean"] * 100)
      .round(3)
)

print("\n21. TRANSACTION HOUR CONSISTENCY CHECK")
print("-" * 50)

date_hour = pd.to_datetime(
    df["Transaction Date"], errors="coerce"
).dt.hour

source_hour = pd.to_numeric(
    df["Transaction Hour"], errors="coerce"
)

mismatch = date_hour != source_hour

print("Date-derived hour vs original hour mismatches:", mismatch.sum())
print("Mismatch percentage:", round(mismatch.mean() * 100, 3), "%")

print("\nFraud rate using original Transaction Hour:")
print(
    df.groupby("Transaction Hour")["is_fraud"]
      .mean()
      .mul(100)
      .round(3)
)

print("\nFraud rate using date-derived hour:")
print(
    df.assign(date_hour=date_hour)
      .groupby("date_hour")["is_fraud"]
      .mean()
      .mul(100)
      .round(3)
)
