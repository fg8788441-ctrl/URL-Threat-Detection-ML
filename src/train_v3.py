
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)

from src.features import extract_features, FEATURE_NAMES


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASET_PATH = "data/prepared_v3/grouped_dataset.csv"
RESULTS_PATH = "reports/v3_feature_ablation.csv"

RANDOM_STATE = 42

MODEL_PARAMS = {
    "n_estimators": 150,
    "max_features": "sqrt",
    "min_samples_leaf": 2,
    "class_weight": "balanced_subsample",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset():
    print("Loading prepared v3 dataset...")

    df = pd.read_csv(DATASET_PATH)

    df = df.dropna(subset=["URL", "label", "group"]).copy()

    # Original UCI labels:
    # 0 = Phishing
    # 1 = Legitimate
    #
    # Project labels:
    # 0 = Legitimate
    # 1 = Phishing

    df["label"] = df["label"].map({1: 0, 0: 1})

    if df["label"].isna().any():
        raise ValueError("Unexpected labels found in dataset.")

    df["label"] = df["label"].astype(int)

    print("Dataset records:", len(df))
    print("\nProject label distribution:")
    print(df["label"].value_counts().sort_index())

    return df


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def prepare_features(df):
    print("\nExtracting URL features...")

    feature_rows = [
        extract_features(url)
        for url in df["URL"]
    ]

    X = pd.DataFrame(
        feature_rows,
        columns=FEATURE_NAMES
    )

    y = df["label"].reset_index(drop=True)
    groups = df["group"].reset_index(drop=True)

    print("Feature matrix shape:", X.shape)
    print("Feature count:", len(FEATURE_NAMES))

    return X, y, groups


# --------------------------------------------------
# GROUPED DATA SPLIT
# --------------------------------------------------

def split_dataset(X, y, groups):
    print("\nCreating grouped train/validation/test splits...")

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

    train_indices = np.where(fold_assignments >= 2)[0]
    validation_indices = np.where(fold_assignments == 1)[0]
    test_indices = np.where(fold_assignments == 0)[0]

    train_groups = set(groups.iloc[train_indices])
    validation_groups = set(groups.iloc[validation_indices])
    test_groups = set(groups.iloc[test_indices])

    assert not train_groups.intersection(validation_groups)
    assert not train_groups.intersection(test_groups)
    assert not validation_groups.intersection(test_groups)

    print("\nSplit sizes:")
    print("Training:", len(train_indices))
    print("Validation:", len(validation_indices))
    print("Testing:", len(test_indices))

    print("\nGroup overlap check: PASSED")

    return train_indices, validation_indices, test_indices


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_model(model, X_validation, y_validation, experiment_name):

    probabilities = model.predict_proba(X_validation)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0
    fnr = fn / (fn + tp) if (fn + tp) else 0

    results = {
        "experiment": experiment_name,
        "feature_count": X_validation.shape[1],
        "accuracy": accuracy_score(y_validation, predictions),
        "precision": precision_score(
            y_validation,
            predictions,
            zero_division=0
        ),
        "recall": recall_score(
            y_validation,
            predictions,
            zero_division=0
        ),
        "f1": f1_score(
            y_validation,
            predictions,
            zero_division=0
        ),
        "fpr": fpr,
        "fnr": fnr,
        "pr_auc": average_precision_score(
            y_validation,
            probabilities
        ),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
    }

    print("\n" + "=" * 55)
    print("EXPERIMENT:", experiment_name)
    print("=" * 55)

    for metric, value in results.items():
        if isinstance(value, (float, np.floating)):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    print("\nConfusion Matrix:")
    print([[tn, fp], [fn, tp]])

    return results


# --------------------------------------------------
# FEATURE ABLATION EXPERIMENTS
# --------------------------------------------------

def run_experiments():

    df = load_dataset()

    X, y, groups = prepare_features(df)

    train_idx, validation_idx, test_idx = split_dataset(
        X, y, groups
    )

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_validation = X.iloc[validation_idx]
    y_validation = y.iloc[validation_idx]

    experiments = {
        "A_baseline_16_features": FEATURE_NAMES,

        "B_without_https": [
            f for f in FEATURE_NAMES
            if f != "https_used"
        ],

        "C_without_path_length": [
            f for f in FEATURE_NAMES
            if f != "path_length"
        ],

        "D_without_https_and_path": [
            f for f in FEATURE_NAMES
            if f not in ["https_used", "path_length"]
        ],
    }

    all_results = []

    for experiment_name, selected_features in experiments.items():

        print("\n\nStarting:", experiment_name)

        X_train_exp = X_train[selected_features]
        X_validation_exp = X_validation[selected_features]

        model = RandomForestClassifier(**MODEL_PARAMS)

        model.fit(X_train_exp, y_train)

        results = evaluate_model(
            model,
            X_validation_exp,
            y_validation,
            experiment_name
        )

        all_results.append(results)

        del model

    # Save experiment results.
    os.makedirs("reports", exist_ok=True)

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        RESULTS_PATH,
        index=False
    )

    print("\n\n========== FINAL EXPERIMENT COMPARISON ==========")

    print(
        results_df[
            [
                "experiment",
                "feature_count",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "fpr",
                "fnr",
                "pr_auc",
            ]
        ].to_string(index=False)
    )

    print("\nResults saved to:", RESULTS_PATH)

    print("\nIMPORTANT:")
    print("Only validation data was evaluated.")
    print("The final test dataset was NOT used for model evaluation.")
    print("No model was saved or overwritten.")
    print("v2 remains untouched.")


if __name__ == "__main__":
    run_experiments()
