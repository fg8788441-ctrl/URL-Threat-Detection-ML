# URL Threat Detection ML

## Project Overview

This project uses Machine Learning to classify URLs as either legitimate or phishing.

It uses a Random Forest Classifier trained on URL-based features extracted from the PhiUSIIL Phishing URL Dataset.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Random Forest Classifier
- Joblib
- FastAPI (for backend integration)

## Project Structure

    URL Threat Detection ML/
    |
    |-- data/
    |-- models/
    |   |-- url_model_v2.joblib
    |
    |-- src/
    |   |-- features.py
    |   |-- predict.py
    |   |-- train.py
    |
    |-- tests/
    |-- requirements.txt
    |-- README.md
    |-- .gitignore

## Installation

Clone the repository:

    git clone YOUR_REPOSITORY_URL

Navigate to the project folder:

    cd URL-Threat-Detection-ML

Create a virtual environment:

    python -m venv .venv

Activate it on Windows:

    .venv\Scripts\activate

Install dependencies:

    pip install -r requirements.txt

## Running Predictions

Make sure the trained model is available at:

    models/url_model_v2.joblib

Run:

    python -m src.predict

## Using the Prediction Function

You can import the prediction function into another Python module:

    from src.predict import predict_url

    result = predict_url("https://example.com")

    print(result)

## Prediction Output

The prediction function returns:

- URL
- Prediction: phishing or legitimate
- Risk score
- Confidence
- Model version

The risk score represents the model's estimated phishing probability. It is not a guarantee that a URL is safe or malicious.

## Dataset Information

The primary training dataset is the UCI PhiUSIIL Phishing URL Dataset.

Member 1 also provided a small sample dataset.

A Tranco domain list was collected for supplementary domain coverage analysis. It is not treated as a verified legitimate URL dataset.

Dataset files are excluded from this Git repository.

## Model Information

- Algorithm: Random Forest Classifier
- Model version: 2.0
- Feature count: 16
- Model serialization: Joblib

## Integration

The ML prediction function is designed to be called by the main backend.

FastAPI integration will be coordinated with the backend team.

## Disclaimer

This project is developed for educational and research purposes. Predictions are model estimates and should not be treated as definitive security verification.
