
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load saved validation and test data
data = np.load("artifacts/extended_dnn_data.npz")

X_val = data["X_val"]
y_val = data["y_val"]

# Load trained models
from tensorflow.keras.models import load_model

ann_model = load_model("artifacts/standalone_ann.keras")
dnn_model = load_model("artifacts/extended_dnn.keras")

# Load ANN preprocessing
import joblib

ann_preprocessor = joblib.load("artifacts/ann_preprocessor.joblib")

# Rebuild the original features in the same chronological order
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feature_policy import build_features

df = pd.read_csv("data/processed/fraud_transactions_recovered.csv")

X, y, dt = build_features(df)

order = np.argsort(dt.to_numpy(), kind="stable")
X = X.iloc[order].reset_index(drop=True)
y = y.iloc[order].reset_index(drop=True)

n = len(X)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_val_ann = X.iloc[train_end:val_end]
y_val_original = y.iloc[train_end:val_end].to_numpy()

# Verify validation labels are aligned
assert np.array_equal(y_val_original, y_val), "Validation labels do not match!"

# Generate validation probabilities
X_val_ann_processed = ann_preprocessor.transform(X_val_ann)

ann_prob = ann_model.predict(
    X_val_ann_processed, verbose=0
).ravel()

dnn_prob = dnn_model.predict(
    X_val, verbose=0
).ravel()

# Use the selected hybrid weights
hybrid_prob = 0.10 * ann_prob + 0.90 * dnn_prob

# Compare thresholds on validation data
thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.7532]

results = []

for threshold in thresholds:
    predictions = (hybrid_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions, zero_division=0),
        "Recall": recall_score(y_val, predictions, zero_division=0),
        "F1": f1_score(y_val, predictions, zero_division=0),
        "True_Positives": tp,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Negatives": tn
    })

result_df = pd.DataFrame(results)

print("\nVALIDATION THRESHOLD ANALYSIS")
print(result_df.round(4).to_string(index=False))

result_df.to_csv(
    "reports/hybrid_threshold_analysis.csv",
    index=False
)

print("\nSaved: reports/hybrid_threshold_analysis.csv")

from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt

# Calculate Precision-Recall values
precision_values, recall_values, pr_thresholds = precision_recall_curve(
    y_val, hybrid_prob
)

pr_auc = average_precision_score(y_val, hybrid_prob)

# Plot Precision-Recall Curve
plt.figure(figsize=(8, 6))

plt.plot(
    recall_values,
    precision_values,
    label=f"Hybrid PR-AUC = {pr_auc:.4f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Hybrid Fraud Detection")
plt.legend()
plt.grid(True)

plt.savefig(
    "reports/hybrid_precision_recall_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"\nValidation PR-AUC: {pr_auc:.4f}")
print("Saved: reports/hybrid_precision_recall_curve.png")
