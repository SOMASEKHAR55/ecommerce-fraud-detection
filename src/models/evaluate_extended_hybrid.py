
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from feature_policy import build_features


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

print("Loading original dataset...")

df = pd.read_csv(
    ROOT / "data" / "processed" / "fraud_transactions_recovered.csv"
)

X, y, dt = build_features(df)


# --------------------------------------------------
# CHRONOLOGICAL SPLIT
# --------------------------------------------------

order = dt.sort_values(kind="stable").index

X = X.loc[order].reset_index(drop=True)
y = y.loc[order].reset_index(drop=True)

n = len(X)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_val = X.iloc[train_end:val_end]
X_test = X.iloc[val_end:]

y_val = y.iloc[train_end:val_end].to_numpy()
y_test = y.iloc[val_end:].to_numpy()


# --------------------------------------------------
# LOAD ANN MODEL
# --------------------------------------------------

print("\nLoading ANN model and preprocessor...")

ann_model = tf.keras.models.load_model(
    ROOT / "artifacts" / "standalone_ann.keras"
)

ann_preprocessor = joblib.load(
    ROOT / "artifacts" / "ann_preprocessor.joblib"
)


# --------------------------------------------------
# LOAD EXTENDED DNN MODEL
# --------------------------------------------------

print("\nLoading EXTENDED DNN model and data...")

dnn_model = tf.keras.models.load_model(
    ROOT / "artifacts" / "extended_dnn.keras"
)

extended_data = np.load(
    ROOT / "artifacts" / "extended_dnn_data.npz"
)

X_val_dnn = extended_data["X_val"]
X_test_dnn = extended_data["X_test"]

y_val_dnn = extended_data["y_val"]
y_test_dnn = extended_data["y_test"]


# --------------------------------------------------
# VERIFY LABEL ALIGNMENT
# --------------------------------------------------

if not np.array_equal(y_val, y_val_dnn):
    raise ValueError("Validation labels do not match!")

if not np.array_equal(y_test, y_test_dnn):
    raise ValueError("Test labels do not match!")

print("Validation and test labels successfully aligned.")


# --------------------------------------------------
# GENERATE ANN PREDICTIONS
# --------------------------------------------------

print("\nGenerating ANN predictions...")

X_val_ann = ann_preprocessor.transform(X_val).astype("float32")
X_test_ann = ann_preprocessor.transform(X_test).astype("float32")

ann_val_prob = ann_model.predict(
    X_val_ann,
    batch_size=8192,
    verbose=1
).ravel()

ann_test_prob = ann_model.predict(
    X_test_ann,
    batch_size=8192,
    verbose=1
).ravel()


# --------------------------------------------------
# GENERATE EXTENDED DNN PREDICTIONS
# --------------------------------------------------

print("\nGenerating EXTENDED DNN predictions...")

dnn_val_prob = dnn_model.predict(
    X_val_dnn,
    batch_size=8192,
    verbose=1
).ravel()

dnn_test_prob = dnn_model.predict(
    X_test_dnn,
    batch_size=8192,
    verbose=1
).ravel()


# --------------------------------------------------
# VALIDATION-BASED FUSION WEIGHT OPTIMIZATION
# --------------------------------------------------

print("\nOptimizing ANN-DNN fusion weights...")

best_f1 = -1.0
best_ann_weight = None
best_dnn_weight = None
best_threshold = None
best_val_pr_auc = None

# Test ANN weights from 0% to 100% in 5% increments.
# DNN weight is the remaining percentage.

for ann_weight in np.arange(0.0, 1.001, 0.05):

    dnn_weight = 1.0 - ann_weight

    hybrid_val_prob = (
        ann_weight * ann_val_prob
        + dnn_weight * dnn_val_prob
    )

    precision, recall, thresholds = precision_recall_curve(
        y_val,
        hybrid_val_prob
    )

    if len(thresholds) == 0:
        continue

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-8)
    )

    best_index = int(np.argmax(f1_values))

    current_f1 = float(f1_values[best_index])
    current_threshold = float(thresholds[best_index])

    current_pr_auc = float(
        average_precision_score(y_val, hybrid_val_prob)
    )

    print(
        f"ANN: {ann_weight:.2f} | "
        f"DNN: {dnn_weight:.2f} | "
        f"Validation F1: {current_f1:.4f} | "
        f"PR-AUC: {current_pr_auc:.4f}"
    )

    # Select highest validation F1.
    # If F1 ties, prefer higher validation PR-AUC.
    if (
        current_f1 > best_f1
        or (
            np.isclose(current_f1, best_f1)
            and (
                best_val_pr_auc is None
                or current_pr_auc > best_val_pr_auc
            )
        )
    ):
        best_f1 = current_f1
        best_ann_weight = float(ann_weight)
        best_dnn_weight = float(dnn_weight)
        best_threshold = current_threshold
        best_val_pr_auc = current_pr_auc


if best_ann_weight is None:
    raise RuntimeError("Fusion weight optimization failed.")


print("\nBEST VALIDATION FUSION CONFIGURATION")
print("------------------------------------")
print("ANN Weight:", round(best_ann_weight, 2))
print("DNN Weight:", round(best_dnn_weight, 2))
print("Validation Threshold:", round(best_threshold, 4))
print("Validation F1:", round(best_f1, 4))
print("Validation PR-AUC:", round(best_val_pr_auc, 4))


# --------------------------------------------------
# FINAL TEST EVALUATION
# --------------------------------------------------

print("\nEvaluating optimized hybrid on untouched test data...")

hybrid_test_prob = (
    best_ann_weight * ann_test_prob
    + best_dnn_weight * dnn_test_prob
)

hybrid_predictions = (
    hybrid_test_prob >= best_threshold
).astype(int)


# --------------------------------------------------
# TEST METRICS
# --------------------------------------------------

results = {
    "ann_weight": best_ann_weight,
    "dnn_weight": best_dnn_weight,
    "threshold": best_threshold,
    "validation_f1": best_f1,
    "validation_pr_auc": best_val_pr_auc,

    "accuracy": float(
        accuracy_score(y_test, hybrid_predictions)
    ),

    "precision": float(
        precision_score(
            y_test,
            hybrid_predictions,
            zero_division=0
        )
    ),

    "recall": float(
        recall_score(
            y_test,
            hybrid_predictions,
            zero_division=0
        )
    ),

    "f1_score": float(
        f1_score(
            y_test,
            hybrid_predictions,
            zero_division=0
        )
    ),

    "roc_auc": float(
        roc_auc_score(y_test, hybrid_test_prob)
    ),

    "pr_auc": float(
        average_precision_score(y_test, hybrid_test_prob)
    ),

    "confusion_matrix": confusion_matrix(
        y_test,
        hybrid_predictions
    ).tolist()
}


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\nOPTIMIZED EXTENDED HYBRID ANN-DNN TEST RESULTS")
print("----------------------------------------------")

for metric, value in results.items():
    print(f"{metric}: {value}")


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

report_dir = ROOT / "reports"
report_dir.mkdir(exist_ok=True)

report_path = (
    report_dir / "optimized_extended_hybrid_metrics.json"
)

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)
print("\nOPTIMIZED HYBRID EVALUATION COMPLETED")
print("Saved:", report_path)


# --------------------------------------------------
# GENERATE AND SAVE ROC CURVE DATA
# --------------------------------------------------

print("\nGenerating ROC curve...")

fpr, tpr, roc_thresholds = roc_curve(
    y_test,
    hybrid_test_prob
)

roc_data = pd.DataFrame({
    "False Positive Rate": fpr,
    "True Positive Rate": tpr,
    "Threshold": roc_thresholds
})

roc_path = report_dir / "optimized_extended_hybrid_roc_curve.csv"

roc_data.to_csv(roc_path, index=False)

print("ROC curve data saved:", roc_path)
print("ROC-AUC:", round(results["roc_auc"], 4))
