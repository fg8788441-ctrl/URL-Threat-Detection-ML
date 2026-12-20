
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from src.features import extract_features, FEATURE_NAMES


DATASET_PATH = "data/phiusiil_dataset/PhiUSIIL_Phishing_URL_Dataset.csv"
MODEL_PATH = "models/url_model_v2.joblib"

RANDOM_STATE = 42


def load_dataset():
    print("Loading dataset...")

    df = pd.read_csv(
        DATASET_PATH,
        usecols=["URL", "Domain", "label"]
    )

    # Remove repeated URLs.
    df = df.drop_duplicates(subset="URL").copy()

    # Convert UCI labels:
    # UCI 1 = legitimate, UCI 0 = phishing
    # Project 0 = legitimate, Project 1 = phishing
    df["label"] = df["label"].map({1: 0, 0: 1})

    df = df.dropna(subset=["URL", "Domain", "label"])

    print(f"Dataset loaded: {len(df)} unique URLs")
    print("Label distribution:")
    print(df["label"].value_counts().sort_index())

    return df


def prepare_features(df):
    print("\nExtracting URL features...")

    feature_rows = [
        extract_features(url)
        for url in df["URL"]
    ]

    X = pd.DataFrame(feature_rows, columns=FEATURE_NAMES)
    y = df["label"].astype(int)
    groups = df["Domain"].astype(str)

    print(f"Feature extraction completed: {X.shape}")

    return X, y, groups


def split_dataset(X, y, groups):
    print("\nCreating domain-grouped data splits...")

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

    # Fold 0 = test, Fold 1 = validation,
    # Folds 2, 3, 4 = training.
    train_indices = np.where(fold_assignments >= 2)[0]
    validation_indices = np.where(fold_assignments == 1)[0]
    test_indices = np.where(fold_assignments == 0)[0]

    train_groups = set(groups.iloc[train_indices])
    validation_groups = set(groups.iloc[validation_indices])
    test_groups = set(groups.iloc[test_indices])

    assert not train_groups.intersection(validation_groups)
    assert not train_groups.intersection(test_groups)
    assert not validation_groups.intersection(test_groups)

    print(f"Training records: {len(train_indices)}")
    print(f"Validation records: {len(validation_indices)}")
    print(f"Testing records: {len(test_indices)}")

    return (
        train_indices,
        validation_indices,
        test_indices
    )


def evaluate_model(model, X, y, split_name):
    predictions = model.predict(X)

    print(f"\n--- {split_name} Results ---")

    print(f"Accuracy:  {accuracy_score(y, predictions):.4f}")
    print(f"Precision: {precision_score(y, predictions, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y, predictions, zero_division=0):.4f}")
    print(f"F1 Score:  {f1_score(y, predictions, zero_division=0):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, predictions, labels=[0, 1]))

    print("\nClassification Report:")
    print(
        classification_report(
            y,
            predictions,
            labels=[0, 1],
            target_names=["Legitimate", "Phishing"],
            zero_division=0
        )
    )


def train_model():
    df = load_dataset()

    X, y, groups = prepare_features(df)

    train_idx, validation_idx, test_idx = split_dataset(
        X, y, groups
    )

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_validation = X.iloc[validation_idx]
    y_validation = y.iloc[validation_idx]

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    print("\nTraining Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=150,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("\nTraining completed!")

    evaluate_model(
        model,
        X_validation,
        y_validation,
        "Validation"
    )

    evaluate_model(
        model,
        X_test,
        y_test,
        "Final Test"
    )

    os.makedirs("models", exist_ok=True)

    model_bundle = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "model_version": "2.0",
        "label_mapping": {
            0: "legitimate",
            1: "phishing"
        }
    }

    joblib.dump(model_bundle, MODEL_PATH)

    print(f"\nModel saved successfully: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
