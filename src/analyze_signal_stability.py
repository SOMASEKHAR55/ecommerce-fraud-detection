
import pandas as pd

DATA_PATH = "data/processed/fraud_transactions_recovered.csv"
TARGET = "is_fraud"

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

df["Transaction Date"] = pd.to_datetime(
    df["Transaction Date"], errors="coerce"
)

# Same chronological split used in model training
ordered_indices = (
    df["Transaction Date"]
    .sort_values(kind="stable")
    .index
)

n = len(ordered_indices)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

splits = {
    "Train": df.loc[ordered_indices[:train_end]].copy(),
    "Validation": df.loc[ordered_indices[train_end:val_end]].copy(),
    "Test": df.loc[ordered_indices[val_end:]].copy()
}

# Group 1: Account age
def account_age_group(value):
    if pd.isna(value) or value <= 0:
        return "Invalid/Missing"
    elif value <= 30:
        return "1-30 days"
    elif value <= 90:
        return "31-90 days"
    elif value <= 180:
        return "91-180 days"
    elif value <= 270:
        return "181-270 days"
    return "271+ days"

# Group 2: Transaction hour
def hour_group(value):
    if pd.isna(value):
        return "Missing"
    elif 0 <= value <= 5:
        return "00-05"
    elif 6 <= value <= 23:
        return "06-23"
    return "Invalid"

for split_name, data in splits.items():

    print("\n" + "=" * 60)
    print(f"{split_name.upper()} DATA")
    print("=" * 60)

    data["Account Age Group"] = (
        data["Account Age Days"].apply(account_age_group)
    )

    data["Hour Group"] = (
        data["Transaction Hour"].apply(hour_group)
    )

    print("\nACCOUNT AGE FRAUD RATE")

    account_result = data.groupby(
        "Account Age Group", observed=False
    )[TARGET].agg(["count", "sum", "mean"])

    account_result["fraud_rate_percent"] = (
        account_result["mean"] * 100
    )

    print(account_result[["count", "sum", "fraud_rate_percent"]])

    print("\nTRANSACTION HOUR FRAUD RATE")

    hour_result = data.groupby(
        "Hour Group", observed=False
    )[TARGET].agg(["count", "sum", "mean"])

    hour_result["fraud_rate_percent"] = (
        hour_result["mean"] * 100
    )

    print(hour_result[["count", "sum", "fraud_rate_percent"]])

print("\nAnalysis completed successfully.")
