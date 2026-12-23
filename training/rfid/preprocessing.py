
from pathlib import Path
import hashlib

import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "dataset" / "RFID" / "raw_rfid_logs.csv"

OUTPUT_DIR = ROOT / "dataset" / "RFID"
OUTPUT_FILE = OUTPUT_DIR / "processed_rfid_features.csv"


# These are the ONLY columns used by the trained ML model.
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


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def anonymize_uid(uid):
    return hashlib.sha256(
        str(uid).encode("utf-8")
    ).hexdigest()


def normalize_access(value):
    return str(value).strip().upper()


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"RFID dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE, dtype=str)

    if df.empty:
        raise ValueError("The RFID dataset is empty.")

    if "card_id" not in df.columns:

        if "uid" in df.columns:
            df["card_id"] = df["uid"].apply(anonymize_uid)

        else:
            raise ValueError(
                "Neither card_id nor uid exists in the RFID dataset."
            )

    required_columns = [
        "card_id",
        "deviceId",
        "access",
        "createdAt",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Preserve optional metadata fields.
    for column in [
        "event_id",
        "location",
        "reason",
    ]:
        if column not in df.columns:
            df[column] = ""

    df["createdAt"] = pd.to_datetime(
        df["createdAt"],
        errors="coerce",
        utc=True
    )

    df["access"] = df["access"].apply(normalize_access)

    for column in [
        "card_id",
        "deviceId",
        "location",
        "reason",
        "event_id",
    ]:
        df[column] = df[column].fillna("").astype(str)

    df = df.dropna(subset=["createdAt"])

    df = df[
        df["card_id"].str.strip() != ""
    ]

    df = df.sort_values(
        "createdAt",
        kind="stable"
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No valid RFID records remain after cleaning."
        )

    return df


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def extract_features(df):

    records = []

    # Process each card independently.
    for card_id, group in df.groupby(
        "card_id",
        sort=False
    ):

        group = group.sort_values(
            "createdAt",
            kind="stable"
        ).reset_index(drop=True)

        history = []

        for _, row in group.iterrows():

            current_time = row["createdAt"]
            current_access = row["access"]
            current_device = row["deviceId"]

            previous_events = history

            events_5min = [
                event for event in previous_events
                if 0 <= (
                    current_time - event["time"]
                ).total_seconds() <= 300
            ]

            events_24h = [
                event for event in previous_events
                if 0 <= (
                    current_time - event["time"]
                ).total_seconds() <= 86400
            ]

            if previous_events:
                time_since_last_scan = (
                    current_time
                    - previous_events[-1]["time"]
                ).total_seconds()

            else:
                time_since_last_scan = -1

            previous_access_denied = (
                int(previous_events[-1]["denied"])
                if previous_events else 0
            )

            current_denied = int(
                current_access == "DENIED"
            )

            # Preserve event information for dashboard display.
            record = {
                "event_id": row["event_id"],
                "card_id": card_id,
                "deviceId": current_device,
                "location": row["location"],
                "createdAt": current_time.isoformat(),
                "access": current_access,
                "reason": row["reason"],

                # Eight behavioural ML features.
                "attempts_5min": len(events_5min) + 1,

                "failed_attempts_5min": (
                    sum(
                        event["denied"]
                        for event in events_5min
                    ) + current_denied
                ),

                "attempts_24h": len(events_24h) + 1,

                "hour": current_time.hour,

                "day_of_week": current_time.day_of_week,

                "time_since_last_scan": time_since_last_scan,

                "unique_devices_24h": len(
                    {
                        event["device"]
                        for event in events_24h
                    } | {current_device}
                ),

                "previous_access_denied": (
                    previous_access_denied
                ),

                "label": "",
            }

            records.append(record)

            # Add current event to history after feature extraction.
            history.append({
                "time": current_time,
                "denied": current_denied,
                "device": current_device,
            })

    return pd.DataFrame(records)


# --------------------------------------------------
# REUSABLE PREPROCESSING FUNCTION
# --------------------------------------------------

def preprocess_rfid_logs():

    print("Loading RFID access history...")

    df = load_data()

    print(f"Valid records loaded: {len(df)}")

    print("Extracting behavioral features...")

    processed = extract_features(df)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    processed.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nRFID preprocessing completed.")
    print(f"Processed records: {len(processed)}")
    print(f"Features generated: {len(FEATURE_COLUMNS)}")
    print(f"Output saved to: {OUTPUT_FILE}")

    return processed


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    preprocess_rfid_logs()


if __name__ == "__main__":
    main()
