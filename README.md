# E-Commerce Transaction Fraud Detection

A reproducible implementation of the research direction:
- SMOTE for training-set class balancing
- LDA for supervised dimensionality reduction (only where mathematically appropriate)
- ANN and DNN branches with probability fusion
- Evaluation focused on fraud recall, precision, F1, PR-AUC, ROC-AUC and false-positive rate
- FastAPI + MERN application integration (later phase)

## Important data-integrity note

The uploaded `fraud_predictions_final_v2.csv` ends inside a quoted address field.
Do not overwrite the original. Put the original file in `data/raw/` and run:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
python src/audit_dataset.py --input data/raw/fraud_predictions_final_v2.csv
```

The audit script makes a separate recovered copy by excluding only the incomplete trailing record, then validates the CSV. Review `reports/dataset_audit.json` before training.

## Dataset policy

Target: `is_fraud`

Never use these as model inputs:
- `fraud_probability`
- `fraud_prediction`

They are pre-existing prediction outputs, and the supplied file shows `fraud_prediction` is exactly derived from `fraud_probability >= 0.85`.

Raw identifiers and high-risk leakage/overfitting fields are excluded from the first baseline:
- Transaction ID, Customer ID, IP Address
- Shipping Address, Billing Address, raw Transaction Date
- pre-existing prediction columns

The first baseline uses transaction amount, quantity, age, account age, transaction hour,
address-match indicator, and selected low-cardinality categories.

## Next phases

1. Dataset audit and provenance confirmation
2. Leakage-safe chronological split and baseline models
3. ANN/DNN hybrid and fusion evaluation
4. Explainability and threshold selection
5. FastAPI prediction service
6. React dashboard, Node/Express APIs and MongoDB
7. Testing and deployment

Do not claim the paper's 95.46% accuracy / 97.04% AUC until independently reproduced on a clean, untouched test set.
