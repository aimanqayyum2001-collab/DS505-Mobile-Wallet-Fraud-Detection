
import pandas as pd
from predict import preprocessor, model

def test_model_loaded():
    assert model is not None

def test_preprocessor_loaded():
    assert preprocessor is not None

def test_prediction_output():
    sample = pd.DataFrame([{
        "amount": 1000,
        "transaction_type": "TRANSFER",
        "is_new_device": 0,
        "account_age_days": 200,
        "hour": 12,
        "is_night": 0,
        "transfers_last_10min": 1
    }])

    processed = preprocessor.transform(sample)
    prediction = model.predict(processed)

    assert prediction[0] in [0, 1]

def test_probability_range():
    sample = pd.DataFrame([{
        "amount": 1000,
        "transaction_type": "TRANSFER",
        "is_new_device": 0,
        "account_age_days": 200,
        "hour": 12,
        "is_night": 0,
        "transfers_last_10min": 1
    }])

    processed = preprocessor.transform(sample)
    probability = model.predict_proba(processed)[0, 1]

    assert 0 <= probability <= 1

def test_probability_shape():
    sample = pd.DataFrame([{
        "amount": 1000,
        "transaction_type": "TRANSFER",
        "is_new_device": 0,
        "account_age_days": 200,
        "hour": 12,
        "is_night": 0,
        "transfers_last_10min": 1
    }])

    processed = preprocessor.transform(sample)
    probability = model.predict_proba(processed)

    assert probability.shape == (1, 2)
