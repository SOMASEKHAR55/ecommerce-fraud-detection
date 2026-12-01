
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
    precision_recall_curve
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from feature_policy import build_features

print("Loading original dataset...")

df = pd.read_csv(
    ROOT / "data" / "processed" / "fraud_transactions_recovered.csv"
)

X, y, dt = build_features(df)

# Use the same chronological split as the hybrid preparation script
order = np.argsort(dt.to_numpy(), kind="stable")

X = X.iloc[order].reset_index(drop=True)
y = y.iloc[order].reset_index(drop=True)

n = len(X)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_val = X.iloc[train_end:val_end]
X_test = X.iloc[val_end:]

y_val = y.iloc[train_end:val_end].to_numpy()
y_test = y.iloc[val_end:].to_numpy()

print("Loading saved ANN model and preprocessor...")

ann_model = tf.keras.models.load_model(
    ROOT / "artifacts" / "standalone_ann.keras"
)

ann_preprocessor = joblib.load(
    ROOT / "artifacts" / "ann_preprocessor.joblib"
)

print("Loading saved DNN model and hybrid data...")

dnn_model = tf.keras.models.load_model(
    ROOT / "artifacts" / "hybrid_dnn.keras"
)

hybrid_data = np.load(ROOT / "artifacts" / "hybrid_data.npz")

X_val_dnn = hybrid_data["X_val"]
X_test_dnn = hybrid_data["X_test"]

y_val_dnn = hybrid_data["y_val"]
y_test_dnn = hybrid_data["y_test"]

# Confirm that both models use exactly the same validation/test labels
if not np.array_equal(y_val, y_val_dnn):
    raise ValueError("Validation labels do not match!")

if not np.array_equal(y_test, y_test_dnn):
    raise ValueError("Test labels do not match!")

print("Validation and test labels successfully aligned.")

# ANN predictions using its original preprocessing
print("\nGenerating ANN predictions...")

X_val_ann = ann_preprocessor.transform(X_val).astype("float32")
X_test_ann = ann_preprocessor.transform(X_test).astype("float32")

ann_val_prob = ann_model.predict(
    X_val_ann, batch_size=8192, verbose=1
).ravel()

ann_test_prob = ann_model.predict(
    X_test_ann, batch_size=8192, verbose=1
).ravel()

# DNN predictions using LDA-transformed data
print("\nGenerating DNN predictions...")

dnn_val_prob = dnn_model.predict(
    X_val_dnn, batch_size=8192, verbose=1
).ravel()

dnn_test_prob = dnn_model.predict(
    X_test_dnn, batch_size=8192, verbose=1
).ravel()

# Equal-weight probability fusion
hybrid_val_prob = (ann_val_prob + dnn_val_prob) / 2
hybrid_test_prob = (ann_test_prob + dnn_test_prob) / 2

# Select threshold using validation data only
print("\nSelecting hybrid validation threshold...")

precision, recall, thresholds = precision_recall_curve(
    y_val, hybrid_val_prob
)

f1_values = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-8)
)

best_index = np.argmax(f1_values)
best_threshold = float(thresholds[best_index])

print("Best Hybrid Validation Threshold:", round(best_threshold, 4))

# Evaluate once on untouched test data
hybrid_predictions = (
    hybrid_test_prob >= best_threshold
).astype(int)

results = {
    "accuracy": float(accuracy_score(y_test, hybrid_predictions)),
    "precision": float(precision_score(
        y_test, hybrid_predictions, zero_division=0
    )),
    "recall": float(recall_score(
        y_test, hybrid_predictions, zero_division=0
    )),
    "f1_score": float(f1_score(
        y_test, hybrid_predictions, zero_division=0
    )),
    "roc_auc": float(roc_auc_score(y_test, hybrid_test_prob)),
    "pr_auc": float(average_precision_score(y_test, hybrid_test_prob)),
    "threshold": best_threshold,
    "confusion_matrix": confusion_matrix(
        y_test, hybrid_predictions
    ).tolist()
}

print("\nHYBRID ANN-DNN TEST RESULTS")
print("---------------------------")

for metric, value in results.items():
    print(f"{metric}: {value}")

# Save evaluation report
report_dir = ROOT / "reports"
report_dir.mkdir(exist_ok=True)

report_path = report_dir / "hybrid_metrics.json"

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\nHYBRID EVALUATION COMPLETED")
print("Saved:", report_path)
