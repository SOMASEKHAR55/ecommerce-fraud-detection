
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# Project imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feature_policy import (
    build_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

# Load dataset
ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "fraud_transactions_recovered.csv"

df = pd.read_csv(DATA_PATH)

X, y, transaction_dates = build_features(df)

# Chronological sorting
order = transaction_dates.sort_values(kind="stable").index

X = X.loc[order].reset_index(drop=True)
y = y.loc[order].reset_index(drop=True)

# Split dataset: 70% train, 15% validation, 15% test
total_rows = len(X)

train_end = int(total_rows * 0.70)
validation_end = int(total_rows * 0.85)

X_train = X.iloc[:train_end]
X_val = X.iloc[train_end:validation_end]
X_test = X.iloc[validation_end:]

y_train = y.iloc[:train_end]
y_val = y.iloc[train_end:validation_end]
y_test = y.iloc[validation_end:]

# Use shared feature definitions from feature_policy.py
numeric_features = NUMERIC_FEATURES
categorical_features = CATEGORICAL_FEATURES

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)

# Numerical preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation and test data
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# Convert to dense float32 arrays
X_train_processed = X_train_processed.astype("float32")
X_val_processed = X_val_processed.astype("float32")
X_test_processed = X_test_processed.astype("float32")

print("\nPreprocessing completed successfully!")
print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Testing shape:", X_test_processed.shape)
print("Data type:", X_train_processed.dtype)

# ANN architecture
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_processed.shape[1],)),

    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.AUC(name="pr_auc", curve="PR")
    ]
)

print("\nANN Model Architecture:")
model.summary()

# Class weights for imbalanced data
fraud_count = int(y_train.sum())
legitimate_count = len(y_train) - fraud_count

class_weights = {
    0: 1.0,
    1: legitimate_count / fraud_count
}

print("\nClass Weights:")
print(class_weights)

# Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_pr_auc",
    mode="max",
    patience=3,
    restore_best_weights=True
)

# Train ANN
print("\nStarting ANN Training...")

history = model.fit(
    X_train_processed,
    y_train,
    validation_data=(X_val_processed, y_val),
    epochs=15,
    batch_size=4096,
    class_weight=class_weights,
    callbacks=[early_stopping],
    verbose=1
)

print("\nANN Training Completed!")
print("Epochs completed:", len(history.history["loss"]))

# Validation predictions
val_probabilities = model.predict(
    X_val_processed,
    batch_size=8192
).ravel()

# Select threshold using validation F1-score
precision, recall, thresholds = precision_recall_curve(
    y_val, val_probabilities
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

print("\nBest Validation Threshold:", round(float(best_threshold), 4))

# Test predictions
test_probabilities = model.predict(
    X_test_processed,
    batch_size=8192
).ravel()

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

# Evaluate on untouched test data
print("\nANN TEST RESULTS")
print("-------------------------")

print("Accuracy:", round(accuracy_score(y_test, test_predictions), 4))
print("Precision:", round(precision_score(y_test, test_predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, test_predictions, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_test, test_predictions, zero_division=0), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, test_probabilities), 4))
print("PR-AUC:", round(average_precision_score(y_test, test_probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

# Save model and preprocessor
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

model.save(ARTIFACT_DIR / "standalone_ann.keras")

joblib.dump(
    preprocessor,
    ARTIFACT_DIR / "ann_preprocessor.joblib"
)

print("\nANN MODEL AND PREPROCESSOR SAVED")
print("Model: artifacts/standalone_ann.keras")
print("Preprocessor: artifacts/ann_preprocessor.joblib")
