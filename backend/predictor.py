from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import joblib
import keras

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.feature_policy import NUMERIC_FEATURES, CATEGORICAL_FEATURES

ARTIFACTS_DIR = BASE_DIR / "artifacts"

ann_model = keras.models.load_model(
    ARTIFACTS_DIR / "standalone_ann.keras"
)

dnn_model = keras.models.load_model(
    ARTIFACTS_DIR / "extended_dnn.keras"
)

ann_preprocessor = joblib.load(
    ARTIFACTS_DIR / "ann_preprocessor.joblib"
)

dnn_preprocessing = joblib.load(
    ARTIFACTS_DIR / "extended_dnn_preprocessing.joblib"
)

dnn_preprocessor = dnn_preprocessing["preprocessor"]
onehot = dnn_preprocessing["onehot"]
lda = dnn_preprocessing["lda"]
numeric_features = dnn_preprocessing["numeric_features"]

with open(BASE_DIR / "reports" / "optimized_extended_hybrid_metrics.json", "r") as file:
    hybrid_config = json.load(file)

ANN_WEIGHT = float(hybrid_config["ann_weight"])
DNN_WEIGHT = float(hybrid_config["dnn_weight"])
THRESHOLD = float(hybrid_config["threshold"])


def build_inference_features(payload):
    required_fields = [
        "Transaction Amount", "Transaction Hour", "Transaction Date",
        "Quantity", "Customer Age", "Account Age Days",
        "Shipping Address", "Billing Address",
        "Payment Method", "Product Category", "Device Used"
    ]

    missing = [field for field in required_fields if field not in payload]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    amount = float(payload["Transaction Amount"])
    hour = float(payload["Transaction Hour"])
    quantity = float(payload["Quantity"])
    age = float(payload["Customer Age"])
    account_age = float(payload["Account Age Days"])

    if not np.isfinite([amount, hour, quantity, account_age]).all():
        raise ValueError("Transaction numeric fields must be finite numbers")

    if not 0 <= hour <= 23:
        raise ValueError("Transaction Hour must be between 0 and 23")

    if not np.isfinite(age):
        age = np.nan
    elif age <= 0:
        age = np.nan

    transaction_date = pd.to_datetime(
        payload["Transaction Date"], errors="coerce"
    )
    if pd.isna(transaction_date):
        raise ValueError("Invalid Transaction Date")

    shipping = str(payload["Shipping Address"] or "").strip()
    billing = str(payload["Billing Address"] or "").strip()

    features = {
        "Transaction Amount": amount,
        "log_transaction_amount": np.log1p(max(amount, 0)),
        "Quantity": quantity,
        "Customer Age": age,
        "Account Age Days": account_age,
        "shipping_billing_match": int(shipping == billing),
        "transaction_hour": hour,
        "transaction_dayofweek": transaction_date.dayofweek,
        "transaction_month": transaction_date.month,
        "new_account_30d": int(1 <= account_age <= 30),
        "overnight_hour_flag": int(0 <= hour <= 5),
        "Payment Method": str(payload["Payment Method"]),
        "Product Category": str(payload["Product Category"]),
        "Device Used": str(payload["Device Used"])
    }

    X = pd.DataFrame([features])
    return X[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def predict_transaction(payload):
    X = build_inference_features(payload)

    ann_input = ann_preprocessor.transform(X)
    if hasattr(ann_input, "toarray"):
        ann_input = ann_input.toarray()

    ann_score = float(
        ann_model.predict(
            np.asarray(ann_input, dtype=np.float32), verbose=0
        )[0][0]
    )

    dnn_encoded = dnn_preprocessor.transform(X)
    if hasattr(dnn_encoded, "toarray"):
        dnn_encoded = dnn_encoded.toarray()

    dnn_encoded = np.asarray(dnn_encoded)
    numeric_count = len(numeric_features)

    numeric_data = dnn_encoded[:, :numeric_count]
    categorical_data = dnn_encoded[:, numeric_count:].astype(int)

    categorical_onehot = onehot.transform(categorical_data)
    encoded_features = np.hstack([numeric_data, categorical_onehot])
    lda_features = lda.transform(encoded_features)

    dnn_input = np.hstack([encoded_features, lda_features])

    dnn_score = float(
        dnn_model.predict(
            np.asarray(dnn_input, dtype=np.float32), verbose=0
        )[0][0]
    )

    hybrid_score = ANN_WEIGHT * ann_score + DNN_WEIGHT * dnn_score

    return {
        "prediction": "FRAUD" if hybrid_score >= THRESHOLD else "LEGITIMATE",
        "ann_score": round(ann_score, 6),
        "dnn_score": round(dnn_score, 6),
        "hybrid_score": round(float(hybrid_score), 6),
        "threshold": round(THRESHOLD, 6),
        "ann_weight": ANN_WEIGHT,
        "dnn_weight": DNN_WEIGHT
    }
