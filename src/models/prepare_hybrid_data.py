
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OrdinalEncoder,
    OneHotEncoder
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from imblearn.over_sampling import SMOTENC


# --------------------------------------------------
# PROJECT PATHS AND IMPORTS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src"))

from feature_policy import (
    build_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

print("Loading dataset...")

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "fraud_transactions_recovered.csv"
)

df = pd.read_csv(DATA_PATH)

X, y, dt = build_features(df)

print("Dataset loaded:", X.shape)


# --------------------------------------------------
# CHRONOLOGICAL SPLIT
# Same sorting method as train_ann.py
# --------------------------------------------------

order = dt.sort_values(kind="stable").index

X = X.loc[order].reset_index(drop=True)
y = y.loc[order].reset_index(drop=True)

n = len(X)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train = X.iloc[:train_end]
X_val = X.iloc[train_end:val_end]
X_test = X.iloc[val_end:]

y_train = y.iloc[:train_end]
y_val = y.iloc[train_end:val_end]
y_test = y.iloc[val_end:]

print("\nDataset split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\nOriginal training distribution:")
print(y_train.value_counts().sort_index())


# --------------------------------------------------
# FEATURE DEFINITIONS
# --------------------------------------------------

numeric_features = NUMERIC_FEATURES
categorical_features = CATEGORICAL_FEATURES

print("\nNumeric features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "encoder",
        OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )
    )
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Fit only on training data
print("\nFitting preprocessing on training data...")

X_train_encoded = preprocessor.fit_transform(X_train)
X_val_encoded = preprocessor.transform(X_val)
X_test_encoded = preprocessor.transform(X_test)

X_train_encoded = np.asarray(X_train_encoded, dtype=np.float32)
X_val_encoded = np.asarray(X_val_encoded, dtype=np.float32)
X_test_encoded = np.asarray(X_test_encoded, dtype=np.float32)

print("Preprocessing completed.")


# --------------------------------------------------
# SMOTENC
# Apply only to training data
# --------------------------------------------------

categorical_indices = list(
    range(
        len(numeric_features),
        len(numeric_features) + len(categorical_features)
    )
)

print("\nApplying SMOTENC to training data only...")

smote = SMOTENC(
    categorical_features=categorical_indices,
    random_state=42
)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_encoded,
    y_train
)

X_train_resampled = np.asarray(
    X_train_resampled,
    dtype=np.float32
)

y_train_resampled = np.asarray(
    y_train_resampled,
    dtype=np.int8
)

print("\nAfter SMOTENC:")
print(
    pd.Series(y_train_resampled)
    .value_counts()
    .sort_index()
)


# --------------------------------------------------
# SEPARATE NUMERIC AND CATEGORICAL FEATURES
# --------------------------------------------------

num_count = len(numeric_features)

X_train_num = X_train_resampled[:, :num_count]
X_train_cat = X_train_resampled[:, num_count:].astype(int)

X_val_num = X_val_encoded[:, :num_count]
X_val_cat = X_val_encoded[:, num_count:].astype(int)

X_test_num = X_test_encoded[:, :num_count]
X_test_cat = X_test_encoded[:, num_count:].astype(int)


# --------------------------------------------------
# ONE-HOT ENCODING
# --------------------------------------------------

print("\nApplying One-Hot Encoding...")

onehot = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False,
    dtype=np.float32
)

X_train_cat_encoded = onehot.fit_transform(X_train_cat)
X_val_cat_encoded = onehot.transform(X_val_cat)
X_test_cat_encoded = onehot.transform(X_test_cat)


# --------------------------------------------------
# COMBINE NUMERIC AND CATEGORICAL FEATURES
# --------------------------------------------------

X_train_final = np.hstack([
    X_train_num,
    X_train_cat_encoded
]).astype(np.float32)

X_val_final = np.hstack([
    X_val_num,
    X_val_cat_encoded
]).astype(np.float32)

X_test_final = np.hstack([
    X_test_num,
    X_test_cat_encoded
]).astype(np.float32)

print("\nPreprocessed feature shapes:")
print("Training:", X_train_final.shape)
print("Validation:", X_val_final.shape)
print("Testing:", X_test_final.shape)


# --------------------------------------------------
# PRESERVE ORIGINAL FEATURES
# --------------------------------------------------

X_train_original = X_train_final.copy()
X_val_original = X_val_final.copy()
X_test_original = X_test_final.copy()


# --------------------------------------------------
# LDA FEATURE EXTRACTION
# --------------------------------------------------

print("\nApplying LDA...")

lda = LinearDiscriminantAnalysis(n_components=1)

X_train_lda = lda.fit_transform(
    X_train_final,
    y_train_resampled
).astype(np.float32)

X_val_lda = lda.transform(
    X_val_final
).astype(np.float32)

X_test_lda = lda.transform(
    X_test_final
).astype(np.float32)


# --------------------------------------------------
# EXTENDED DNN FEATURES
# Original features + LDA feature
# --------------------------------------------------

X_train_extended = np.hstack([
    X_train_original,
    X_train_lda
]).astype(np.float32)

X_val_extended = np.hstack([
    X_val_original,
    X_val_lda
]).astype(np.float32)

X_test_extended = np.hstack([
    X_test_original,
    X_test_lda
]).astype(np.float32)


# --------------------------------------------------
# DISPLAY FINAL SHAPES
# --------------------------------------------------

print("\nLDA FEATURE SHAPES")
print("Training:", X_train_lda.shape)
print("Validation:", X_val_lda.shape)
print("Testing:", X_test_lda.shape)

print("\nEXTENDED DNN FEATURE SHAPES")
print("Training:", X_train_extended.shape)
print("Validation:", X_val_extended.shape)
print("Testing:", X_test_extended.shape)


# --------------------------------------------------
# SAVE ARTIFACTS
# --------------------------------------------------

artifact_dir = ROOT / "artifacts"
artifact_dir.mkdir(exist_ok=True)

report_dir = ROOT / "reports"
report_dir.mkdir(exist_ok=True)


# Save LDA-only data
np.savez_compressed(
    artifact_dir / "hybrid_data.npz",
    X_train=X_train_lda,
    y_train=y_train_resampled,
    X_val=X_val_lda,
    y_val=y_val.to_numpy(),
    X_test=X_test_lda,
    y_test=y_test.to_numpy()
)


# Save extended DNN data
np.savez_compressed(
    artifact_dir / "extended_dnn_data.npz",
    X_train=X_train_extended,
    y_train=y_train_resampled,
    X_val=X_val_extended,
    y_val=y_val.to_numpy(),
    X_test=X_test_extended,
    y_test=y_test.to_numpy()
)


# Save preprocessing objects
preprocessing_objects = {
    "preprocessor": preprocessor,
    "onehot": onehot,
    "lda": lda,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features
}

joblib.dump(
    preprocessing_objects,
    artifact_dir / "hybrid_preprocessing.joblib"
)

joblib.dump(
    preprocessing_objects,
    artifact_dir / "extended_dnn_preprocessing.joblib"
)


# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\nHYBRID DATA PREPARATION COMPLETED")

print("\nSaved files:")
print("1. artifacts/hybrid_data.npz")
print("2. artifacts/extended_dnn_data.npz")
print("3. artifacts/hybrid_preprocessing.joblib")
print("4. artifacts/extended_dnn_preprocessing.joblib")
