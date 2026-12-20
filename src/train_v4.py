import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, average_precision_score
)

from src.train_v3 import (
    load_dataset, prepare_features, split_dataset, MODEL_PARAMS
)
from src.features import extract_features, FEATURE_NAMES

CANDIDATE_PATH = "data/candidate_v4/verified_legitimate_urls.csv"
MODEL_PATH = "models/url_model_v4_candidate.joblib"
RESULT_PATH = "reports/v4_validation_comparison.csv"


def evaluate(model, X, y, name):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    result = {
        "experiment": name,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else 0,
        "fnr": fn / (fn + tp) if (fn + tp) else 0,
        "pr_auc": average_precision_score(y, probabilities),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp
    }

    print("\n", "=" * 50)
    print(name)
    for key, value in result.items():
        if isinstance(value, float):
            print(f"{key}: {value:.5f}")
        else:
            print(f"{key}: {value}")

    return result


def main():
    print("Loading original dataset...")
    df = load_dataset()

    X, y, groups = prepare_features(df)

    train_idx, val_idx, test_idx = split_dataset(X, y, groups)

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_val = X.iloc[val_idx]
    y_val = y.iloc[val_idx]

    print("\nLoading candidate URLs...")
    candidates = pd.read_csv(CANDIDATE_PATH)
    candidates = candidates.dropna(subset=["URL", "label"]).copy()

    if not set(candidates["label"].unique()).issubset({0}):
        raise ValueError("Unexpected candidate labels.")

    candidate_features = pd.DataFrame(
        [extract_features(url) for url in candidates["URL"]],
        columns=FEATURE_NAMES
    )

    candidate_y = candidates["label"].astype(int).reset_index(drop=True)

    print("Candidate records:", len(candidate_features))
    print("Original training records:", len(X_train))

    X_augmented = pd.concat(
        [X_train.reset_index(drop=True), candidate_features],
        ignore_index=True
    )
    y_augmented = pd.concat(
        [y_train.reset_index(drop=True), candidate_y],
        ignore_index=True
    )

    print("Combined training records:", len(X_augmented))
    print("Validation records:", len(X_val))

    print("\nTraining baseline model...")
    baseline = RandomForestClassifier(**MODEL_PARAMS)
    baseline.fit(X_train, y_train)

    baseline_result = evaluate(
        baseline, X_val, y_val, "Original_v3_baseline"
    )

    print("\nTraining augmented v4 candidate...")
    candidate_model = RandomForestClassifier(**MODEL_PARAMS)
    candidate_model.fit(X_augmented, y_augmented)

    candidate_result = evaluate(
        candidate_model, X_val, y_val, "V4_augmented_candidate"
    )

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    joblib.dump(candidate_model, MODEL_PATH)

    pd.DataFrame(
        [baseline_result, candidate_result]
    ).to_csv(RESULT_PATH, index=False)

    print("\nV4 candidate saved:", MODEL_PATH)
    print("Comparison saved:", RESULT_PATH)
    print("\nOriginal test partition was NOT used.")
    print("Original v2 and v3 models were NOT modified.")
    print("V4 has NOT been promoted to production.")


if __name__ == "__main__":
    main()
