
"""Leakage-aware feature engineering for e-commerce fraud detection."""

import numpy as np
import pandas as pd

TARGET = "is_fraud"

NUMERIC_FEATURES = [
    "Transaction Amount",
    "log_transaction_amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "shipping_billing_match",
    "transaction_hour",
    "transaction_dayofweek",
    "transaction_month",
    "new_account_30d",
    "overnight_hour_flag",
]

CATEGORICAL_FEATURES = [
    "Payment Method",
    "Product Category",
    "Device Used",
]


def build_features(df):
    data = df.copy()

    dt = pd.to_datetime(
        data["Transaction Date"], errors="coerce"
    )

    amount = pd.to_numeric(
        data["Transaction Amount"], errors="coerce"
    )

    data["Transaction Amount"] = amount
    data["log_transaction_amount"] = np.log1p(
        amount.clip(lower=0)
    )

    data["transaction_hour"] = pd.to_numeric(
        data["Transaction Hour"], errors="coerce"
    )

    data["transaction_dayofweek"] = dt.dt.dayofweek
    data["transaction_month"] = dt.dt.month

    data["shipping_billing_match"] = (
        data["Shipping Address"].fillna("").astype(str).str.strip()
        == data["Billing Address"].fillna("").astype(str).str.strip()
    ).astype("int8")

    data["Customer Age"] = pd.to_numeric(
        data["Customer Age"], errors="coerce"
    )
    data.loc[data["Customer Age"] <= 0, "Customer Age"] = np.nan

    data["Account Age Days"] = pd.to_numeric(
        data["Account Age Days"], errors="coerce"
    )

    # Explicit risk-pattern indicators
    data["new_account_30d"] = (
        data["Account Age Days"].between(1, 30)
    ).astype("int8")

    data["overnight_hour_flag"] = (
        data["transaction_hour"].between(0, 5)
    ).astype("int8")

    X = data[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ].copy()

    y = data[TARGET].astype("int8")

    return X, y, dt
