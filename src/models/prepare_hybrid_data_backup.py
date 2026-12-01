
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from imblearn.over_sampling import SMOTENC

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))

from feature_policy import (
    build_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

print("Loading dataset...")

df = pd.read_csv(
    ROOT / "data" / "processed" / "fraud_transactions_recovered.csv"
)

X, y, dt = build_features(df)

# Chronological split: 70% train, 15% validation, 15% test
order = np.argsort(dt.to_numpy(), kind="stable")

X = X.iloc[order].reset_index(drop=True)
y = y.iloc[order].reset_index(drop=True)

n = len(X)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train = X.iloc[:train_end]
X_val = X.iloc[train_end:val_end]
X_test = X.iloc[val_end:]

y_train = y.iloc[:train_end]
y_val = y.iloc[train_end:val_end]
y_test = y.iloc[val_end:]

print("\nOriginal training distribution:")
print(y_train.value_counts().sort_index())

# Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, NUMERIC_FEATURES),
    ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
])

X_train_encoded = preprocessor.fit_transform(X_train)
X_val_encoded = preprocessor.transform(X_val)
X_test_encoded = preprocessor.transform(X_test)

# Categorical columns follow numeric columns
categorical_indices = list(
    range(len(NUMERIC_FEATURES),
          len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))
)

# SMOTENC: training data only
print("\nApplying SMOTENC...")

smote = SMOTENC(
    categorical_features=categorical_indices,
    random_state=42
)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_encoded,
    y_train
)

print("\nAfter SMOTENC:")
print(pd.Series(y_train_resampled).value_counts().sort_index())

# Convert categorical columns to integers for one-hot encoding
X_train_num = X_train_resampled[:, :len(NUMERIC_FEATURES)]
X_train_cat = X_train_resampled[:, len(NUMERIC_FEATURES):].astype(int)

X_val_num = X_val_encoded[:, :len(NUMERIC_FEATURES)]
X_val_cat = X_val_encoded[:, len(NUMERIC_FEATURES):].astype(int)

X_test_num = X_test_encoded[:, :len(NUMERIC_FEATURES)]
X_test_cat = X_test_encoded[:, len(NUMERIC_FEATURES):].astype(int)

onehot = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False,
    dtype=np.float32
)

X_train_cat_encoded = onehot.fit_transform(X_train_cat)
X_val_cat_encoded = onehot.transform(X_val_cat)
X_test_cat_encoded = onehot.transform(X_test_cat)

X_train_final = np.hstack([
    X_train_num, X_train_cat_encoded
]).astype(np.float32)

X_val_final = np.hstack([
    X_val_num, X_val_cat_encoded
]).astype(np.float32)

X_test_final = np.hstack([
    X_test_num, X_test_cat_encoded
]).astype(np.float32)

# LDA feature extraction
print("\nApplying LDA...")

lda = LinearDiscriminantAnalysis(n_components=1)

X_train_lda = lda.fit_transform(
    X_train_final, y_train_resampled
).astype(np.float32)

X_val_lda = lda.transform(X_val_final).astype(np.float32)
X_test_lda = lda.transform(X_test_final).astype(np.float32)

# Save processed data and fitted transformations
artifact_dir = ROOT / "artifacts"
artifact_dir.mkdir(exist_ok=True)

report_dir = ROOT / "reports"
report_dir.mkdir(exist_ok=True)

np.savez_compressed(
    artifact_dir / "hybrid_data.npz",
    X_train=X_train_lda,
    y_train=np.asarray(y_train_resampled),
    X_val=X_val_lda,
    y_val=np.asarray(y_val),
    X_test=X_test_lda,
    y_test=np.asarray(y_test)
)

joblib.dump(
    {
        "preprocessor": preprocessor,
        "onehot": onehot,
        "lda": lda
    },
    artifact_dir / "hybrid_preprocessing.joblib"
)

print("\nHYBRID DATA PREPARATION COMPLETED")
print("Training shape:", X_train_lda.shape)
print("Validation shape:", X_val_lda.shape)
print("Testing shape:", X_test_lda.shape)
print("LDA components:", lda.n_components)
print("Saved: artifacts/hybrid_data.npz")
print("Saved: artifacts/hybrid_preprocessing.joblib")
