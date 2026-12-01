print("TEST PREDICTOR FILE STARTED")

import pandas as pd
from predictor import predict_transaction

df = pd.read_csv("data/processed/fraud_transactions_recovered.csv")
row = df.iloc[0]

payload = {
    "Transaction Amount": row["Transaction Amount"],
    "Transaction Hour": row["Transaction Hour"],
    "Transaction Date": row["Transaction Date"],
    "Quantity": row["Quantity"],
    "Customer Age": row["Customer Age"],
    "Account Age Days": row["Account Age Days"],
    "Shipping Address": row["Shipping Address"],
    "Billing Address": row["Billing Address"],
    "Payment Method": row["Payment Method"],
    "Product Category": row["Product Category"],
    "Device Used": row["Device Used"]
}

result = predict_transaction(payload)

print("\nACTUAL MODEL PREDICTION")

for key, value in result.items():
    print(f"{key}: {value}")

print("\nActual dataset label:", int(row["is_fraud"]))
print("PREDICTION TEST COMPLETED")