# E-Commerce Transaction Fraud Detection

An end-to-end machine learning project for detecting fraudulent e-commerce transactions using Artificial Neural Networks (ANN), Deep Neural Networks (DNN), and a hybrid prediction approach.

The project combines data preprocessing, class-imbalance handling, model training, evaluation, and an interactive React dashboard powered by a Flask API.

## Project Overview

The main objective is to identify potentially fraudulent e-commerce transactions while evaluating model performance using metrics suitable for imbalanced classification.

### Key Features

- Transaction dataset analysis and preprocessing
- Leakage-aware feature selection
- Chronological train, validation, and test split
- SMOTENC-based class imbalance handling
- Linear Discriminant Analysis (LDA) where appropriate
- ANN and DNN model training
- Hybrid probability fusion and threshold optimization
- Individual and bulk transaction prediction
- Prediction history
- Model training and evaluation through the dashboard
- Interactive performance metrics and visualizations

## Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Machine Learning | TensorFlow, Keras, Scikit-learn |
| Data Processing | Pandas, NumPy |
| Imbalance Handling | Imbalanced-learn |
| Backend | Flask, Flask-CORS |
| Frontend | React, Vite |
| Visualization | Recharts |
| Model Storage | Keras, Joblib |
| Database | SQLite |

## Machine Learning Workflow

1. Dataset loading and preprocessing
2. Feature engineering and leakage prevention
3. Chronological dataset splitting
4. Class imbalance handling using SMOTENC
5. ANN and DNN model training
6. Hybrid probability fusion
7. Validation-based threshold optimization
8. Final evaluation on the test dataset

## Dataset Information

- Dataset: E-commerce transaction records
- Total transactions: 1,472,952
- Legitimate transactions: 1,399,114
- Fraudulent transactions: 73,838
- Fraud rate: Approximately 5.01%

### Data Integrity and Feature Policy

The original dataset is retained separately from the processed dataset.

The preprocessing workflow excludes identifiers and potentially misleading prediction outputs, including:

- Transaction ID
- Customer ID
- IP Address
- Shipping Address
- Billing Address
- fraud_probability
- fraud_prediction

Engineered features and selected transaction attributes are used for model training.

**Dataset files are not included in this GitHub repository** because of their large size. Place the required dataset files in the appropriate local project directories before running the complete training workflow.

## Latest Model Evaluation

The following results represent the latest hybrid model evaluation on the held-out test dataset, completed on December 1, 2026.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 94.072% |
| Precision | 40.280% |
| Recall | 38.562% |
| F1-score | 39.402% |
| ROC-AUC | 81.511% |
| PR-AUC | 37.887% |

### Hybrid Model Configuration

- ANN weight: 0.45
- DNN weight: 0.55
- Optimized decision threshold: 0.768986

These results are from the project's latest recorded evaluation.

## Project Structure

```text
ecommerce-fraud-detection/
│
├── backend/
│   ├── app.py
│   ├── predictor.py
│   └── test_predictor.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   ├── package.json
│   └── vite.config.js
│
├── data/
│   ├── raw/
│   └── processed/
│
├── artifacts/
│   ├── standalone_ann.keras
│   ├── extended_dnn.keras
│   ├── ann_preprocessor.joblib
│   └── extended_dnn_preprocessing.joblib
│
├── reports/
│   ├── optimized_extended_hybrid_metrics.json
│   └── optimized_extended_hybrid_roc_curve.csv
│
├── src/
│   ├── feature_policy.py
│   └── models/
│       ├── prepare_hybrid_data.py
│       ├── train_ann.py
│       ├── train_extended_dnn.py
│       └── evaluate_extended_hybrid.py
│
├── requirements.txt
├── .gitignore
└── .python-version
```

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/SOMASEKHAR55/ecommerce-fraud-detection.git
cd ecommerce-fraud-detection
```

### 2. Create and activate a Python environment

```bash
python -m venv tf-env
```

Windows PowerShell:

```powershell
.\tf-env\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the dataset

Place the required recovered dataset at:

```text
data/processed/fraud_transactions_recovered.csv
```

The original dataset, if needed for preprocessing, belongs in:

```text
data/raw/fraud_predictions_final_v2.csv
```

### 5. Start the Flask backend

From the project root:

```bash
python backend/app.py
```

Backend default address:

```text
http://127.0.0.1:5000
```

### 6. Start the React frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL displayed by Vite in your browser.

## Backend API

The Flask backend provides endpoints for:

- `/api/transactions` – Transaction dataset access
- `/api/predict` – Individual transaction prediction
- `/api/predict/bulk` – Bulk CSV prediction
- `/api/history` – Prediction history
- `/api/training/start` – Start model training
- `/api/training/status` – Check training progress
- `/api/training/evaluate` – Model evaluation

## Future Improvements

- Improve fraud detection recall and precision
- Explore additional feature engineering techniques
- Improve model explainability
- Optimize inference performance
- Enhance deployment and dataset storage
- Evaluate model performance on additional transaction data

## Author

**Somashekar Veerla**

GitHub: [SOMASEKHAR55](https://github.com/SOMASEKHAR55)


