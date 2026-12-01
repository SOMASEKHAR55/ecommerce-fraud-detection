
import pandas as pd
from pathlib import Path

# File paths
INPUT_FILE = Path("data/raw/fraud_predictions_final_v2.csv")
OUTPUT_FILE = Path("data/processed/fraud_transactions_cleaned.csv")

print("Loading original dataset...")

df = pd.read_csv(INPUT_FILE)

print("Original shape:", df.shape)

# 1. Remove exact duplicate records
df = df.drop_duplicates()

# 2. Convert transaction date into datetime
df["Transaction Date"] = pd.to_datetime(
    df["Transaction Date"],
    errors="coerce"
)

# 3. Handle invalid customer ages
# Preserve ages 1-17; convert zero and negative ages to missing
df["Customer Age"] = df["Customer Age"].astype("Int64")

df.loc[
    df["Customer Age"] <= 0,
    "Customer Age"
] = pd.NA

# 4. Clean categorical text
categorical_columns = [
    "Payment Method",
    "Product Category",
    "Device Used"
]

for column in categorical_columns:
    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
        .str.lower()
    )

# 5. Remove columns not suitable as model inputs
excluded_columns = [
    "Transaction ID",
    "Customer ID",
    "Customer Location",
    "IP Address",
    "Shipping Address",
    "Billing Address",
    "fraud_probability",
    "fraud_prediction"
]

df = df.drop(columns=excluded_columns)


df["Transaction Day"] = df["Transaction Date"].dt.day
df["Transaction Month"] = df["Transaction Date"].dt.month
df["Transaction Weekday"] = df["Transaction Date"].dt.dayofweek
df["Is Weekend"] = (
    df["Transaction Weekday"] >= 5
).astype(int)

df = df.drop(columns=["Transaction Date"])

# 8. Save cleaned dataset separately
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)

# 9. Display cleaning report
print("\nDATA CLEANING COMPLETED")

print("Final shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nFraud distribution:")
print(df["is_fraud"].value_counts())

print("\nCleaned dataset saved at:")
print(OUTPUT_FILE)
