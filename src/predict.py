
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd

from src.features import extract_features


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "url_model_v2.joblib"
)


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Please ensure url_model_v2.joblib exists."
        )

    return joblib.load(MODEL_PATH)


def predict_url(url):
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please provide a valid URL.")

    bundle = load_model()

    model = bundle["model"]
    feature_names = bundle["feature_names"]

    features = extract_features(url.strip())

    input_data = pd.DataFrame(
        [features],
        columns=feature_names
    )

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]

    phishing_index = list(model.classes_).index(1)
    risk_score = float(probabilities[phishing_index])

    confidence = float(max(probabilities))

    return {
        "url": url.strip(),
        "prediction": (
            "phishing" if prediction == 1 else "legitimate"
        ),
        "risk_score": round(risk_score, 4),
        "confidence": round(confidence, 4),
        "model_version": bundle["model_version"]
    }


if __name__ == "__main__":
    test_urls = [
        "https://google.com",
        "http://facebook-login.xyz/verify"
    ]

    for test_url in test_urls:
        print("\nTesting:", test_url)
        print(predict_url(test_url))
