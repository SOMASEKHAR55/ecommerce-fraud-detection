
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_policy import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_features,
)

USECOLS = [
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Transaction Date",
    "Shipping Address",
    "Billing Address",
    "Payment Method",
    "Product Category",
    "Device Used",
    "is_fraud",
]


def metric_pack(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(
            precision_score(y_true, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, pred, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(
            average_precision_score(y_true, prob)
        ),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "false_positive_rate": float(
            fp / (fp + tn)
        ) if (fp + tn) else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/processed/fraud_transactions_recovered.csv"
    )

    parser.add_argument(
        "--artifacts",
        default="artifacts"
    )

    parser.add_argument(
        "--report",
        default="reports/baseline_metrics.json"
    )

    args = parser.parse_args()

    print("Loading dataset...")

    df = pd.read_csv(
        args.input,
        usecols=USECOLS
    )

    print("Dataset shape:", df.shape)

    X, y, dates = build_features(df)

    print("Preparing chronological data split...")

    # Chronological split:
    # Earliest 70% = Training
    # Next 15% = Validation
    # Latest 15% = Testing

    order = np.argsort(
        dates.fillna(pd.Timestamp.min).values
    )

    n = len(order)

    i_train = int(n * 0.70)
    i_val = int(n * 0.85)

    train_idx = order[:i_train]
    val_idx = order[i_train:i_val]
    test_idx = order[i_val:]

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_val = X.iloc[val_idx]
    y_val = y.iloc[val_idx]

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Testing rows:", len(X_test))

    print("Building preprocessing pipeline...")

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        ),
    ])

    preprocessor = ColumnTransformer([
        (
            "num",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "cat",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        ),
    ])

    print("Building Logistic Regression model...")

    model = Pipeline([
        (
            "preprocess",
            preprocessor
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                solver="saga",
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        ),
    ])

    print("Training model...")

    model.fit(X_train, y_train)

    print("Training completed.")

    print("Evaluating validation data...")

    val_prob = model.predict_proba(X_val)[:, 1]

    thresholds = np.arange(
        0.10,
        0.91,
        0.01
    )

    val_scores = [
        (
            threshold,
            f1_score(
                y_val,
                (val_prob >= threshold).astype(int),
                zero_division=0
            )
        )
        for threshold in thresholds
    ]

    chosen_threshold = float(
        max(val_scores, key=lambda x: x[1])[0]
    )

    print("Selected threshold:", chosen_threshold)

    print("Evaluating test data...")

    test_prob = model.predict_proba(X_test)[:, 1]

    metrics = metric_pack(
        y_test,
        test_prob,
        chosen_threshold
    )

    metrics.update({
        "model": (
            "Logistic Regression + "
            "Class Weight Balanced"
        ),

        "split": {
            "train": len(train_idx),
            "validation": len(val_idx),
            "test": len(test_idx),
        },

        "fraud_counts": {
            "train": int(y_train.sum()),
            "validation": int(y_val.sum()),
            "test": int(y_test.sum()),
        },

        "note": (
            "Chronological split. Imputation, scaling and "
            "encoding are fitted on training data only. "
            "Class weighting handles class imbalance. "
            "Validation selects threshold; test remains untouched."
        ),
    })

    print("Saving model and evaluation report...")

    artifacts = Path(args.artifacts)
    artifacts.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        artifacts / "baseline_pipeline.joblib"
    )

    report = Path(args.report)
    report.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    print("\nBASELINE MODEL RESULTS")

    print(
        json.dumps(
            metrics,
            indent=2
        )
    )


if __name__ == "__main__":
    main()
