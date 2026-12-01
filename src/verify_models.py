from pathlib import Path
import tensorflow as tf
import joblib

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"

models = [
    "standalone_ann.keras",
    "hybrid_dnn.keras",
    "extended_dnn.keras"
]

preprocessors = [
    "ann_preprocessor.joblib",
    "hybrid_preprocessing.joblib",
    "extended_dnn_preprocessing.joblib"
]

print("\nMODEL VERIFICATION")
print("-" * 40)

for name in models:
    path = ARTIFACTS / name
    model = tf.keras.models.load_model(path)
    print(f"{name}: LOADED | Input shape: {model.input_shape}")

print("\nPREPROCESSOR VERIFICATION")
print("-" * 40)

for name in preprocessors:
    path = ARTIFACTS / name
    if path.exists():
        obj = joblib.load(path)
        print(f"{name}: LOADED")
    else:
        print(f"{name}: NOT FOUND")

print("\nVERIFICATION COMPLETED")