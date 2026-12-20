
import pytest

from src.features import extract_features
from src.predict import predict_url


def test_feature_extraction():
    url = "https://example.com/login"

    features = extract_features(url)

    assert isinstance(features, dict)
    assert len(features) == 16
    assert "url_length" in features
    assert "https_used" in features


def test_prediction_output():
    result = predict_url("https://example.com")

    assert isinstance(result, dict)
    assert result["prediction"] in ["phishing", "legitimate"]
    assert 0 <= result["risk_score"] <= 1
    assert 0 <= result["confidence"] <= 1
    assert result["model_version"] == "2.0"


def test_empty_url():
    with pytest.raises(ValueError):
        predict_url("")


def test_invalid_url_type():
    with pytest.raises(ValueError):
        predict_url(None)
