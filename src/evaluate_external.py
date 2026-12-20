import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from src.features import extract_features, FEATURE_NAMES


DATASET_PATH = "data/prepared_v3/grouped_dataset.csv"
EXTERNAL_PATH = "data/external_validation/legitimate_urls.csv"
REPORT_PATH = "reports/external_legitimate_predictions.csv"

RANDOM_STATE = 42

MODEL_PARAMS = {
    "n_estimators": 150,
    "max_features": "sqrt",
    "min_samples_leaf": 2,
    "class_weight": "balanced_subsample",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def main():
    print("Loading prepared v3 dataset...")

    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["URL", "label", "group"]).copy()

    # Convert original UCI labels to project labels:
    # 0 = Legitimate, 1 = Phishing
    df["label"] = df["label"].map({1: 0, 0: 1}).astype(int)

    print("Extracting training features...")

    feature_rows = [
        extract_features(url)
        for url in df["URL"]
    ]

    X = pd.DataFrame(feature_rows, columns=FEATURE_NAMES)
    y = df["label"].reset_index(drop=True)
    groups = df["group"].reset_index(drop=True)

    print("Creating the original grouped split...")

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    fold_assignments = np.full(len(y), -1)

    for fold_number, (_, test_indices) in enumerate(
        splitter.split(X, y, groups)
    ):
        fold_assignments[test_indices] = fold_number

    # Use training + validation folds.
    # Keep fold 0 (final test) completely untouched.
    train_validation_idx = np.where(fold_assignments != 0)[0]

    X_train = X.iloc[train_validation_idx]
    y_train = y.iloc[train_validation_idx]

    print("Training records:", len(X_train))
    print("Final test records excluded:", (fold_assignments == 0).sum())

    print("\nTraining baseline Random Forest...")

    model = RandomForestClassifier(**MODEL_PARAMS)
    model.fit(X_train, y_train)

    print("Model training complete.")

    print("\nLoading external legitimate URLs...")

    external = pd.read_csv(
        EXTERNAL_PATH,
        encoding="utf-8-sig"
    )

    external = external.dropna(subset=["URL"]).copy()

    external_features = pd.DataFrame(
        [extract_features(url) for url in external["URL"]],
        columns=FEATURE_NAMES
    )

    probabilities = model.predict_proba(external_features)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    external["predicted_label"] = predictions
    external["phishing_probability"] = probabilities
    external["prediction_result"] = np.where(
        predictions == 0,
        "Correct: Predicted Legitimate",
        "FALSE POSITIVE: Predicted Phishing"
    )

    false_positives = int((predictions == 1).sum())

    print("\n========== EXTERNAL VALIDATION RESULTS ==========")
    print(external[
        [
            "URL",
            "category",
            "predicted_label",
            "phishing_probability",
            "prediction_result"
        ]
    ].to_string(index=False))

    print("\nTotal external URLs:", len(external))
    print("Correctly predicted legitimate:", len(external) - false_positives)
    print("False positives:", false_positives)

    os.makedirs("reports", exist_ok=True)

    external.to_csv(REPORT_PATH, index=False)

    print("\nPrediction report saved to:", REPORT_PATH)
    print("Original test fold was not used.")
    print("No model was saved or overwritten.")
    print("v2 remains untouched.")


if __name__ == "__main__":
    main()
