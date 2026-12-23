
# =========================================================
# RFID SECURITY AI
# =========================================================

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from training.rfid.predictor import (
    get_available_models,
    predict_real_events,
)
from training.rfid.preprocessing import preprocess_rfid_logs
from training.rfid.data_collector import collect_rfid_logs
from dashboard.api_client import TrustConnectAPI

from shared import (
    ROOT,
    RFID_METRICS_DIR,
    section_header,
)


# =========================================================
# PATHS AND CONFIGURATION
# =========================================================

RFID_DATASET = ROOT / "dataset" / "RFID"

RAW_DATA_FILE = RFID_DATASET / "raw_rfid_logs.csv"
PROCESSED_DATA_FILE = RFID_DATASET / "processed_rfid_features.csv"

EVALUATION_FILE = (
    RFID_METRICS_DIR / "model_comparison.json"
)


# =========================================================
# HELPERS
# =========================================================

def format_metric(value):
    """Format a model metric as a percentage."""

    try:
        value = float(value)
    except (TypeError, ValueError):
        return "N/A"

    if 0 <= value <= 1:
        value *= 100

    return f"{value:.2f}%"


def load_rfid_evaluation():
    """Load the RFID model comparison and evaluation results."""

    if not EVALUATION_FILE.exists():
        return {}

    try:
        with EVALUATION_FILE.open(
            "r",
            encoding="utf-8"
        ) as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError) as exc:
        st.error(f"Could not load RFID evaluation results: {exc}")
        return {}


def load_local_rfid_data():
    """Sync backend RFID events, then load and preprocess local data."""

    sync_error = None

    # Backend synchronization disabled for the public synthetic dataset.
    sync_error = None

    try:
        if not RAW_DATA_FILE.exists():
            return [], sync_error or "The local raw RFID dataset was not found."

        logs_df = pd.read_csv(
            RAW_DATA_FILE,
            dtype=str
        ).fillna("")

        logs = logs_df.to_dict(orient="records")

        raw_signature = hashlib.sha256(
            RAW_DATA_FILE.read_bytes()
        ).hexdigest()

        previous_signature = st.session_state.get(
            "rfid_raw_signature"
        )

        needs_preprocessing = (
            not PROCESSED_DATA_FILE.exists()
            or previous_signature != raw_signature
        )

        if needs_preprocessing:
            with st.spinner("Preparing RFID behavioral features..."):
                preprocess_rfid_logs()

            st.session_state["rfid_raw_signature"] = raw_signature

        return logs, sync_error

    except Exception as exc:
        return [], str(exc)


def get_access_statistics(logs):
    """Calculate granted and denied access counts."""

    if not logs:
        return 0, 0, 0

    df = pd.DataFrame(logs)

    if df.empty or "access" not in df.columns:
        return len(df), 0, 0

    access_values = (
        df["access"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    granted = int(
        access_values.isin(
            ["GRANTED", "ALLOW", "SUCCESS"]
        ).sum()
    )

    denied = int(
        access_values.isin(
            ["DENIED", "BLOCKED", "FAILED"]
        ).sum()
    )

    return len(df), granted, denied


def get_prediction_statistics(predictions):
    """Calculate NORMAL and SUSPICIOUS prediction counts."""

    if predictions.empty or "predicted_risk" not in predictions.columns:
        return 0, 0

    risks = (
        predictions["predicted_risk"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    suspicious = int(
        (risks == "SUSPICIOUS").sum()
    )

    normal = int(
        (risks == "NORMAL").sum()
    )

    return normal, suspicious


# =========================================================
# PAGE HEADER
# =========================================================

st.title("RFID Security AI")

st.caption(
    "Behavioral analysis and machine-learning detection "
    "for physical access events."
)


# =========================================================
# LOCAL RFID DATA
# =========================================================

logs, data_error = load_local_rfid_data()

if data_error:
    st.warning(f"RFID data preparation: {data_error}")


# =========================================================
# MODEL AVAILABILITY
# =========================================================

available_models = get_available_models()

evaluation = load_rfid_evaluation()

model_metrics = evaluation.get("models", {})


# =========================================================
# MAIN WORKSPACE
# MODEL SELECTION LEFT / STATISTICS RIGHT
# =========================================================

left_column, right_column = st.columns(
    [1, 2.2],
    gap="large",
)


# ---------------------------------------------------------
# LEFT: MODEL CONFIGURATION
# ---------------------------------------------------------

with left_column:

    section_header(
        "01",
        "Model configuration",
        "Choose the classifier for RFID behavioral analysis."
    )

    selected_model = None
    run_analysis = False

    if available_models:

        default_index = (
            available_models.index("SVM")
            if "SVM" in available_models
            else 0
        )

        selected_model = st.selectbox(
            "Select machine-learning model",
            options=available_models,
            index=default_index,
            key="rfid_selected_model",
        )

        st.caption(
            f"{len(available_models)} trained models available"
        )

        run_analysis = st.button(
            "Run RFID analysis",
            type="primary",
            use_container_width=True,
        )

    else:
        st.warning(
            "No trained RFID models were found. "
            "Check the models/rfid_models directory."
        )

    st.divider()

    st.markdown("**Data source**")
    st.caption("Local RFID dataset")

    st.markdown("**Feature engineering**")
    st.caption("8 behavioral features")

    st.markdown("**Prediction classes**")
    st.caption("NORMAL / SUSPICIOUS")


# ---------------------------------------------------------
# RIGHT: ACCESS STATISTICS AND PREDICTIONS
# ---------------------------------------------------------

with right_column:

    section_header(
        "02",
        "Access intelligence",
        "Physical access activity and behavioral risk predictions."
    )

    total_events, granted_events, denied_events = (
        get_access_statistics(logs)
    )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Access events",
        total_events,
    )

    metric2.metric(
        "Granted",
        granted_events,
    )

    metric3.metric(
        "Denied",
        denied_events,
    )

    st.divider()

    # Run prediction only when the user clicks the button.
    if run_analysis and selected_model:

        if data_error:
            st.error(
                "Cannot run predictions because RFID data "
                "preparation failed."
            )

        else:
            try:
                with st.spinner(
                    f"Analyzing RFID events with {selected_model}..."
                ):
                    new_predictions = predict_real_events(
                        limit=100,
                        model_name=selected_model,
                    )

                st.session_state["rfid_predictions"] = (
                    new_predictions
                )

                st.session_state["rfid_prediction_model"] = (
                    selected_model
                )

                st.session_state["rfid_prediction_error"] = None

            except Exception as exc:
                st.session_state["rfid_prediction_error"] = str(exc)

    # Reuse results from the last analysis if the selected
    # model has not changed.
    saved_model = st.session_state.get(
        "rfid_prediction_model"
    )

    saved_predictions = st.session_state.get(
        "rfid_predictions"
    )

    prediction_error = st.session_state.get(
        "rfid_prediction_error"
    )

    if (
        selected_model
        and saved_model == selected_model
        and isinstance(saved_predictions, pd.DataFrame)
    ):
        predictions = saved_predictions

    else:
        predictions = pd.DataFrame()

    if prediction_error:
        st.error(
            f"Prediction error: {prediction_error}"
        )

    if not predictions.empty:

        normal_count, suspicious_count = (
            get_prediction_statistics(predictions)
        )

        analyzed_count = len(predictions)

        suspicious_rate = (
            suspicious_count / analyzed_count * 100
            if analyzed_count
            else 0
        )

        st.markdown("#### AI prediction results")

        prediction_col1, prediction_col2, prediction_col3 = (
            st.columns(3)
        )

        prediction_col1.metric(
            "Analyzed",
            analyzed_count,
        )

        prediction_col2.metric(
            "Normal",
            normal_count,
        )

        prediction_col3.metric(
            "Suspicious",
            suspicious_count,
            delta=f"{suspicious_rate:.1f}% of predictions",
            delta_color="inverse",
        )

        distribution = pd.DataFrame(
            {
                "Prediction": [
                    "Normal",
                    "Suspicious",
                ],
                "Events": [
                    normal_count,
                    suspicious_count,
                ],
            }
        ).set_index("Prediction")

        st.bar_chart(
            distribution,
            horizontal=True,
            height=145,
        )

        with st.expander("View individual predictions"):

            display_columns = [
                column
                for column in [
                    "createdAt",
                    "card_id",
                    "deviceId",
                    "location",
                    "access",
                    "predicted_risk",
                    "reason",
                ]
                if column in predictions.columns
            ]

            st.dataframe(
                predictions[display_columns],
                use_container_width=True,
                hide_index=True,
            )

        st.caption(
            f"Predictions generated using {saved_model}."
        )

    else:

        st.info(
            "Choose a trained model and click "
            "'Run RFID analysis' to generate predictions."
        )


# =========================================================
# MODEL EVALUATION
# =========================================================

st.divider()

section_header(
    "03",
    "Model evaluation",
    "Test-set performance of the trained RFID classifiers."
)


# ---------------------------------------------------------
# SELECTED MODEL METRICS
# ---------------------------------------------------------

if selected_model and selected_model in model_metrics:

    selected_metrics = model_metrics[selected_model]

    st.markdown(f"#### {selected_model} performance")

    accuracy_col, precision_col, recall_col, f1_col = (
        st.columns(4)
    )

    accuracy_col.metric(
        "Accuracy",
        format_metric(
            selected_metrics.get("accuracy")
        ),
    )

    precision_col.metric(
        "Precision",
        format_metric(
            selected_metrics.get("precision")
        ),
    )

    recall_col.metric(
        "Recall",
        format_metric(
            selected_metrics.get("recall")
        ),
    )

    f1_col.metric(
        "F1-score",
        format_metric(
            selected_metrics.get("f1_score")
        ),
    )

else:

    selected_metrics = None

    if not evaluation:
        st.warning(
            "RFID evaluation results were not found. "
            "Expected: results/rfid_metrics/model_comparison.json"
        )

    elif selected_model:
        st.info(
            "Evaluation metrics for the selected model "
            "are not available in the results file."
        )


# ---------------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------------

if model_metrics:

    comparison_rows = []

    for model_name, metrics in model_metrics.items():

        comparison_rows.append(
            {
                "Model": model_name,
                "Accuracy": format_metric(
                    metrics.get("accuracy")
                ),
                "Precision": format_metric(
                    metrics.get("precision")
                ),
                "Recall": format_metric(
                    metrics.get("recall")
                ),
                "F1-score": format_metric(
                    metrics.get("f1_score")
                ),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)

    with st.expander("Compare all trained models"):

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------------

if selected_metrics:

    with st.expander("Confusion matrix"):

        matrix = selected_metrics.get(
            "confusion_matrix"
        )

        labels = selected_metrics.get(
            "confusion_matrix_labels",
            ["NORMAL", "SUSPICIOUS"],
        )

        if matrix:

            matrix_df = pd.DataFrame(
                matrix,
                index=labels,
                columns=labels,
            )

            matrix_df.index.name = "Actual"
            matrix_df.columns.name = "Predicted"

            st.dataframe(
                matrix_df,
                use_container_width=True,
            )

        else:
            st.info(
                "No confusion matrix is available for this model."
            )


# ---------------------------------------------------------
# CLASSIFICATION REPORT
# ---------------------------------------------------------

if selected_metrics:

    with st.expander("Classification report"):

        report = selected_metrics.get(
            "classification_report"
        )

        if isinstance(report, dict):

            report_df = pd.DataFrame(report).transpose()

            st.dataframe(
                report_df,
                use_container_width=True,
            )

        elif report:

            st.code(str(report))

        else:

            st.info(
                "No classification report is available."
            )


# ---------------------------------------------------------
# EVALUATION DATASET INFORMATION
# ---------------------------------------------------------

if evaluation:

    with st.expander("Evaluation dataset information"):

        info_col1, info_col2, info_col3 = st.columns(3)

        info_col1.metric(
            "Training records",
            evaluation.get("training_records", "N/A"),
        )

        info_col2.metric(
            "Testing records",
            evaluation.get("testing_records", "N/A"),
        )

        info_col3.metric(
            "Synthetic records",
            evaluation.get("synthetic_records_used", "N/A"),
        )

        st.caption(
            f"Dataset: {evaluation.get('dataset', 'RFID dataset')}"
        )

        st.caption(
            f"Positive class: "
            f"{evaluation.get('positive_class', 'SUSPICIOUS')}"
        )

        st.caption(
            f"Model selection metric: "
            f"{evaluation.get('selection_metric', 'F1-score')}"
        )

        best_model = evaluation.get("best_model")

        if best_model:
            st.success(
                f"Best evaluated model: {best_model}"
            )


# =========================================================
# IMPORTANT EVALUATION NOTE
# =========================================================

st.caption(
    "Important: The evaluation metrics above are calculated "
    "on the held-out test set using synthetic labelled RFID "
    "scenarios. Predictions on real local RFID access events "
    "are experimental and do not represent validated "
    "real-world detection performance."
)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "IoT-Sentinel | RFID Security AI | Local RFID dataset"
)
