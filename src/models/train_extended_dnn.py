
from pathlib import Path

import numpy as np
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

# Project paths
ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "artifacts" / "extended_dnn_data.npz"
MODEL_PATH = ROOT / "artifacts" / "extended_dnn.keras"

print("Loading extended DNN data...")

data = np.load(DATA_PATH)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)

# Reproducibility
tf.keras.utils.set_random_seed(42)

# Build extended DNN model
print("\nBuilding Extended DNN model...")

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.30),

    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.25),

    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.20),

    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="roc_auc"),
        tf.keras.metrics.AUC(name="pr_auc", curve="PR")
    ]
)

model.summary()

# Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_pr_auc",
    mode="max",
    patience=3,
    restore_best_weights=True
)

# Train extended DNN
print("\nStarting Extended DNN training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=4096,
    callbacks=[early_stopping],
    verbose=1
)

# Select threshold using validation data
print("\nSelecting best validation threshold...")

val_probabilities = model.predict(
    X_val,
    batch_size=8192,
    verbose=1
).ravel()

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_val, val_probabilities)
)

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (precision_values[:-1] + recall_values[:-1] + 1e-8)
)

best_index = np.argmax(f1_values)
best_threshold = thresholds[best_index]

print("Best Validation Threshold:", round(float(best_threshold), 4))

# Test evaluation
print("\nEvaluating Extended DNN on test data...")

test_probabilities = model.predict(
    X_test,
    batch_size=8192,
    verbose=1
).ravel()

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nEXTENDED DNN TEST RESULTS")
print("-------------------------")

print("Accuracy:", round(
    accuracy_score(y_test, test_predictions), 4
))

print("Precision:", round(
    precision_score(y_test, test_predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, test_predictions, zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(y_test, test_predictions, zero_division=0), 4
))

print("ROC-AUC:", round(
    roc_auc_score(y_test, test_probabilities), 4
))

print("PR-AUC:", round(
    average_precision_score(y_test, test_probabilities), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

# Save extended DNN model
model.save(MODEL_PATH)

print("\nEXTENDED DNN TRAINING COMPLETED")
print("Saved:", MODEL_PATH)
