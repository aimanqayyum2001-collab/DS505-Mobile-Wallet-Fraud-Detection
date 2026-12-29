
import pandas as pd
import numpy as np
from pathlib import Path

# Fixed seed for reproducibility
SEED = 42
np.random.seed(SEED)

# Dataset settings
N = 20000
CUSTOMERS = 500
FRAUD_RATE = 0.02

def generate_dataset():

    customer_ids = [f"CUST{i:04d}" for i in range(1, CUSTOMERS + 1)]
    device_ids = [f"DEV{i:04d}" for i in range(1, 701)]

    df = pd.DataFrame({
        "transaction_id": [f"TXN{i:06d}" for i in range(1, N + 1)],
        "customer_id": np.random.choice(customer_ids, N),
        "timestamp": pd.date_range(
            start="2026-01-01", periods=N, freq="min"
        ),
        "amount": np.round(np.random.uniform(100, 50000, N), 2),
        "transaction_type": np.random.choice(
            ["TRANSFER", "PAYMENT", "CASH_IN", "CASH_OUT"], N
        ),
        "device_id": np.random.choice(device_ids, N),
        "recipient_id": [
            f"REC{i:04d}" for i in np.random.randint(1, 1001, N)
        ],
        "is_new_device": np.random.choice([0, 1], N, p=[0.85, 0.15]),
        "account_age_days": np.random.randint(1, 2000, N),
        "hour": np.random.randint(0, 24, N),
        "is_night": 0,
        "transfers_last_10min": np.random.poisson(1, N),
        "is_fraud": 0
    })

    df["is_night"] = (
        (df["hour"] >= 22) | (df["hour"] <= 5)
    ).astype(int)

    fraud_count = int(N * FRAUD_RATE)
    fraud_indices = np.random.choice(
        df.index, fraud_count, replace=False
    )

    df.loc[fraud_indices, "is_fraud"] = 1
    df.loc[fraud_indices[:130], "is_new_device"] = 1
    df.loc[fraud_indices[130:260], "transfers_last_10min"] = 5
    df.loc[fraud_indices[260:], "amount"] = np.random.uniform(
        30000, 50000, len(fraud_indices[260:])
    )
    df.loc[fraud_indices[260:], "is_night"] = 1
    df.loc[fraud_indices[260:], "hour"] = 23

    output_folder = Path("/content/DS505_Mobile_Wallet_Complete")
    output_folder.mkdir(parents=True, exist_ok=True)

    csv_path = output_folder / "synthetic_mobile_wallet_dataset_generated.csv"
    df.to_csv(csv_path, index=False)

    print("Dataset generated successfully!")
    print("Total transactions:", len(df))
    print("Unique customers:", df["customer_id"].nunique())
    print("Total columns:", len(df.columns))
    print("Fraud transactions:", df["is_fraud"].sum())
    print("Fraud rate:", round(df["is_fraud"].mean() * 100, 2), "%")
    print("CSV saved at:", csv_path)

    return df

if __name__ == "__main__":
    dataset = generate_dataset()
    print(dataset.head())
