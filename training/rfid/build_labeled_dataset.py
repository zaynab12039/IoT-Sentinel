
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "dataset" / "RFID" / "processed_rfid_features.csv"
)

OUTPUT_FILE = (
    ROOT / "dataset" / "RFID" / "rfid_labeled_dataset.csv"
)

RANDOM_SEED = 42

# Number of examples generated for each class.
SAMPLES_PER_CLASS = 600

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


# --------------------------------------------------
# SYNTHETIC NORMAL BEHAVIOR
# --------------------------------------------------

def generate_normal(rng, count):
    attempts_5min = rng.choice(
        [1, 2, 3],
        size=count,
        p=[0.65, 0.25, 0.10]
    )

    failed_attempts_5min = np.array([
        rng.choice([0, 1], p=[0.92, 0.08])
        if attempts > 1 else 0
        for attempts in attempts_5min
    ])

    return pd.DataFrame({
        "attempts_5min": attempts_5min,
        "failed_attempts_5min": failed_attempts_5min,
        "attempts_24h": rng.integers(1, 7, count),
        "hour": rng.choice(
            np.arange(7, 23),
            size=count
        ),
        "day_of_week": rng.integers(0, 7, count),
        "time_since_last_scan": rng.uniform(
            300, 86400, count
        ),
        "unique_devices_24h": rng.choice(
            [1, 2],
            size=count,
            p=[0.90, 0.10]
        ),
        "previous_access_denied": rng.choice(
            [0, 1],
            size=count,
            p=[0.95, 0.05]
        ),
        "label": "NORMAL",
        "data_source": "SYNTHETIC",
    })


# --------------------------------------------------
# SYNTHETIC SUSPICIOUS BEHAVIOR
# --------------------------------------------------

def generate_suspicious(rng, count):
    # Different suspicious behavior patterns.
    patterns = rng.choice(
        ["rapid_attempts", "repeated_failures", "device_hopping"],
        size=count,
        p=[0.45, 0.35, 0.20]
    )

    attempts_5min = np.zeros(count, dtype=int)
    failed_attempts_5min = np.zeros(count, dtype=int)
    attempts_24h = np.zeros(count, dtype=int)
    unique_devices_24h = np.zeros(count, dtype=int)
    previous_access_denied = np.zeros(count, dtype=int)

    for i, pattern in enumerate(patterns):

        if pattern == "rapid_attempts":
            attempts_5min[i] = rng.integers(6, 16)
            failed_attempts_5min[i] = rng.integers(
                0, attempts_5min[i] + 1
            )
            attempts_24h[i] = rng.integers(10, 35)
            unique_devices_24h[i] = rng.integers(1, 3)
            previous_access_denied[i] = rng.integers(0, 2)

        elif pattern == "repeated_failures":
            attempts_5min[i] = rng.integers(3, 11)
            failed_attempts_5min[i] = rng.integers(
                max(2, attempts_5min[i] - 2),
                attempts_5min[i] + 1
            )
            attempts_24h[i] = rng.integers(5, 25)
            unique_devices_24h[i] = rng.integers(1, 3)
            previous_access_denied[i] = 1

        else:
            attempts_5min[i] = rng.integers(2, 7)
            failed_attempts_5min[i] = rng.integers(
                0, attempts_5min[i] + 1
            )
            attempts_24h[i] = rng.integers(8, 30)
            unique_devices_24h[i] = rng.integers(3, 7)
            previous_access_denied[i] = rng.integers(0, 2)

    return pd.DataFrame({
        "attempts_5min": attempts_5min,
        "failed_attempts_5min": failed_attempts_5min,
        "attempts_24h": attempts_24h,
        "hour": rng.integers(0, 24, count),
        "day_of_week": rng.integers(0, 7, count),
        "time_since_last_scan": rng.uniform(
            0, 300, count
        ),
        "unique_devices_24h": unique_devices_24h,
        "previous_access_denied": previous_access_denied,
        "label": "SUSPICIOUS",
        "data_source": "SYNTHETIC",
    })


# --------------------------------------------------
# BUILD DATASET
# --------------------------------------------------

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Processed RFID dataset not found: {INPUT_FILE}"
        )

    rng = np.random.default_rng(RANDOM_SEED)

    print("Loading real RFID records...")

    real_df = pd.read_csv(INPUT_FILE)

    missing = [
        feature for feature in FEATURES
        if feature not in real_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features in processed data: {missing}"
        )

    # Preserve real observations without inventing labels.
    real_df = real_df.copy()
    real_df["label"] = ""
    real_df["data_source"] = "REAL"

    normal_df = generate_normal(
        rng, SAMPLES_PER_CLASS
    )

    suspicious_df = generate_suspicious(
        rng, SAMPLES_PER_CLASS
    )

    synthetic_df = pd.concat(
        [normal_df, suspicious_df],
        ignore_index=True
    )

    # Give synthetic rows unique internal identifiers.
    synthetic_df.insert(
        0,
        "event_id",
        [
            f"SYNTH-{i:06d}"
            for i in range(1, len(synthetic_df) + 1)
        ]
    )

    synthetic_df.insert(
        1,
        "card_id",
        ""
    )

    # Keep the same schema for real and synthetic records.
    for column in ["event_id", "card_id"]:
        if column not in real_df.columns:
            real_df[column] = ""

    columns = [
        "event_id",
        "card_id",
        *FEATURES,
        "label",
        "data_source",
    ]

    real_df = real_df.reindex(columns=columns)
    synthetic_df = synthetic_df.reindex(columns=columns)

    combined = pd.concat(
        [real_df, synthetic_df],
        ignore_index=True
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    combined.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nRFID labelled dataset created successfully.")
    print(f"Real records: {len(real_df)}")
    print(f"Synthetic records: {len(synthetic_df)}")
    print(f"Total records: {len(combined)}")

    print("\nSynthetic class distribution:")
    print(synthetic_df["label"].value_counts())

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
