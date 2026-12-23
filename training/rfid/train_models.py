from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    ROOT / "dataset" / "RFID" / "rfid_labeled_dataset.csv"
)

MODEL_DIR = ROOT / "models" / "rfid_models"
METRICS_DIR = ROOT / "results" / "rfid_metrics"

RANDOM_STATE = 42
TEST_SIZE = 0.25

FEATURES = [
    "attempts_5min",
    "failed_attempts_5min",
    "attempts_24h",
    "hour",
    "day_of_week",
    "time_since_last_scan",
    "unique_devices_24h",
    "previous_access_denied",
]

LABELS = ["NORMAL", "SUSPICIOUS"]


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_dataset():
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}"
        )

    df = pd.read_csv(DATASET_FILE)

    required = FEATURES + ["label", "data_source"]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Only synthetic labelled examples are used for model development.
    df = df[
        (df["data_source"] == "SYNTHETIC")
        & (df["label"].isin(LABELS))
    ].copy()

    if df.empty:
        raise ValueError("No labelled synthetic records found.")

    for feature in FEATURES:
        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    df = df.dropna(subset=FEATURES + ["label"])

    if df["label"].nunique() != 2:
        raise ValueError(
            "Both NORMAL and SUSPICIOUS labels are required."
        )

    print(f"Synthetic labelled records: {len(df)}")
    print("\nClass distribution:")
    print(df["label"].value_counts())

    return df


# --------------------------------------------------
# DEFINE MODELS
# --------------------------------------------------

def build_models():
    models = {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=5
            )),
        ]),

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                random_state=RANDOM_STATE,
            )),
        ]),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    # Add XGBoost only if installed.
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    except ImportError:
        print(
            "\nXGBoost is not installed. "
            "It will be skipped for this run."
        )

    return models


# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

def evaluate_models(df):
    X = df[FEATURES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    detailed_results = {}
    trained_models = {}

    models = build_models()

    for name, model in models.items():
        print(f"\nTraining {name}...")

        try:
            if name == "XGBoost":
                # XGBoost requires numeric class labels.
                label_encoder = LabelEncoder()
                y_train_encoded = label_encoder.fit_transform(y_train)
                model.fit(X_train, y_train_encoded)

                predictions_encoded = model.predict(X_test).astype(int)

                predictions = label_encoder.inverse_transform(
                    predictions_encoded
                )

                joblib.dump(
                    label_encoder,
                    MODEL_DIR / "xgboost_label_encoder.joblib"
                )

            else:
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)


            accuracy = accuracy_score(y_test, predictions)
            precision = precision_score(
                y_test,
                predictions,
                pos_label="SUSPICIOUS",
                zero_division=0,
            )
            recall = recall_score(
                y_test,
                predictions,
                pos_label="SUSPICIOUS",
                zero_division=0,
            )
            f1 = f1_score(
                y_test,
                predictions,
                pos_label="SUSPICIOUS",
                zero_division=0,
            )

            matrix = confusion_matrix(
                y_test,
                predictions,
                labels=LABELS,
            )

            model_filename = (
                name.lower().replace(" ", "_") + ".joblib"
            )

            joblib.dump(
                model,
                MODEL_DIR / model_filename
            )

            results.append({
                "model": name,
                "accuracy": round(accuracy, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
                "status": "SUCCESS",
            })

            detailed_results[name] = {
                "accuracy": float(accuracy),
                "precision": float(precision),
                "recall": float(recall),
                "f1_score": float(f1),
                "confusion_matrix": matrix.tolist(),
                "confusion_matrix_labels": LABELS,
                "classification_report": classification_report(
                    y_test,
                    predictions,
                    labels=LABELS,
                    zero_division=0,
                    output_dict=True,
                ),
                "model_file": model_filename,
            }

            trained_models[name] = model

            print(
                f"{name}: "
                f"Accuracy={accuracy:.4f}, "
                f"Precision={precision:.4f}, "
                f"Recall={recall:.4f}, "
                f"F1={f1:.4f}"
            )

        except Exception as error:
            print(f"{name} failed: {error}")

            results.append({
                "model": name,
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "status": f"FAILED: {error}",
            })

    successful = [
        result for result in results
        if result["status"] == "SUCCESS"
    ]

    if not successful:
        raise RuntimeError(
            "No models were successfully trained."
        )

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        METRICS_DIR / "model_comparison.csv",
        index=False,
    )

    # Select the best successful model by suspicious-class F1.
    best = max(
        successful,
        key=lambda result: result["f1_score"]
    )

    best_model = trained_models[best["model"]]

    joblib.dump(
        best_model,
        MODEL_DIR / "best_rfid_model.joblib"
    )

    summary = {
        "dataset": "Synthetic RFID behavioral scenarios",
        "real_records_used_for_training": 0,
        "synthetic_records_used": int(len(df)),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "features": FEATURES,
        "positive_class": "SUSPICIOUS",
        "selection_metric": "F1-score",
        "best_model": best["model"],
        "best_model_f1_score": best["f1_score"],
        "models": detailed_results,
        "results": results,
    }

    with open(
        METRICS_DIR / "model_comparison.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 55)
    print("RFID MODEL COMPARISON")
    print("=" * 55)

    print(
        comparison.to_string(index=False)
    )

    print("\nSelected model:", best["model"])
    print("Selection metric: F1-score")

    print(f"\nModels saved to: {MODEL_DIR}")
    print(f"Metrics saved to: {METRICS_DIR}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    print("=" * 55)
    print("RFID MACHINE LEARNING TRAINING")
    print("=" * 55)

    df = load_dataset()
    evaluate_models(df)

    print("\nTraining pipeline completed.")


if __name__ == "__main__":
    main()
