
import pandas as pd
import joblib

bundle = joblib.load("mobile_wallet_model.pkl")

preprocessor = bundle["preprocessor"]
model = bundle["model"]

def predict_file(input_file, output_file="predictions.csv"):
    data = pd.read_csv(input_file)

    features = [
        "amount",
        "transaction_type",
        "is_new_device",
        "account_age_days",
        "hour",
        "is_night",
        "transfers_last_10min"
    ]

    X_new = data[features]
    processed = preprocessor.transform(X_new)

    scores = model.predict_proba(processed)[:, 1]

    data["fraud_score"] = scores
    data["decision"] = [
        "Block" if s >= 0.80 else
        "Review" if s >= 0.30 else
        "Approve"
        for s in scores
    ]

    data["reason"] = [
        "High fraud probability" if s >= 0.80 else
        "Needs manual review" if s >= 0.30 else
        "Low fraud probability"
        for s in scores
    ]

    data.to_csv(output_file, index=False)
    print("Predictions saved:", output_file)
