
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    ROOT / "dataset" / "RFID" / "processed_rfid_features.csv"
)

MODEL_DIR = ROOT / "models" / "rfid_models"

MODEL_FILES = {
    "KNN": "knn.joblib",
    "SVM": "svm.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}

DEFAULT_MODEL = "SVM"

FEATURE_COLUMNS = [
    "attempts_5min",
    "failed_attempts_5min",
    "attempts_24h",
    "hour",
    "day_of_week",
    "time_since_last_scan",
    "unique_devices_24h",
    "previous_access_denied",
]


def get_available_models():
    """Return RFID models whose saved artifacts exist."""

    return [
        name
        for name, filename in MODEL_FILES.items()
        if (MODEL_DIR / filename).exists()
    ]


def predict_real_events(limit=50, model_name=None):
    """
    Predict RFID behavioural risk using a selected trained model.

    Models were trained on synthetic labelled scenarios.
    Predictions on real RFID events are therefore experimental.
    """

    if model_name is None:
        model_name = DEFAULT_MODEL

    if model_name not in MODEL_FILES:
        raise ValueError(
            f"Unknown RFID model: {model_name}. "
            f"Available models: {list(MODEL_FILES)}"
        )

    available_models = get_available_models()

    if model_name not in available_models:
        raise FileNotFoundError(
            f"The RFID model artifact for '{model_name}' "
            "was not found. Train the RFID models first."
        )

    model_path = MODEL_DIR / MODEL_FILES[model_name]

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Processed RFID dataset not found: {DATASET_FILE}"
        )

    # Load selected model.
    model = joblib.load(model_path)

    # Load processed RFID events.
    df = pd.read_csv(DATASET_FILE)

    if df.empty:
        return pd.DataFrame()

    # Validate required model features.
    missing_features = [
        column
        for column in FEATURE_COLUMNS
        if column not in df.columns
    ]

    if missing_features:
        raise ValueError(
            "Processed RFID dataset is missing features: "
            + ", ".join(missing_features)
        )

    # Convert features to numeric.
    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Keep only records with valid model features.
    valid_mask = df[FEATURE_COLUMNS].notna().all(axis=1)

    valid_df = df.loc[valid_mask].copy()

    if valid_df.empty:
        return pd.DataFrame()

    X = valid_df[FEATURE_COLUMNS]

    # Generate predictions.
    predictions = model.predict(X)

    # XGBoost predictions may be encoded as integers.
    if model_name == "XGBoost":
        encoder_path = (
            MODEL_DIR / "xgboost_label_encoder.joblib"
        )

        if not encoder_path.exists():
            raise FileNotFoundError(
                "XGBoost label encoder was not found."
            )

        encoder = joblib.load(encoder_path)

        predictions = encoder.inverse_transform(
            predictions.astype(int)
        )

    # Attach predictions to event records.
    valid_df["predicted_risk"] = (
        pd.Series(predictions, index=valid_df.index)
        .astype(str)
        .str.upper()
    )

    valid_df["model_used"] = model_name

    # Ensure optional metadata fields are available.
    metadata_columns = [
        "event_id",
        "card_id",
        "deviceId",
        "location",
        "createdAt",
        "access",
        "reason",
    ]

    for column in metadata_columns:
        if column not in valid_df.columns:
            valid_df[column] = None

    # Sort newest events first when timestamps are available.
    if "createdAt" in valid_df.columns:
        valid_df = valid_df.sort_values(
            "createdAt",
            ascending=False,
            na_position="last"
        )

    return valid_df.head(limit).reset_index(drop=True)
