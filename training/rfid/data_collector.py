
from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset" / "RFID"
DATASET_FILE = DATASET_DIR / "raw_rfid_logs.csv"

COLUMNS = [
    "event_id",
    "card_id",
    "deviceId",
    "location",
    "access",
    "reason",
    "createdAt",
]


def anonymize_uid(uid):
    return hashlib.sha256(
        str(uid).encode("utf-8")
    ).hexdigest()


def make_event_id(uid, device_id, created_at, access):
    value = f"{uid}|{device_id}|{created_at}|{access}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def collect_rfid_logs(logs):
    if not logs:
        return {"collected": 0, "total": 0}

    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    new_records = []

    for log in logs:
        uid = log.get("uid")
        created_at = log.get("createdAt")

        if uid is None or created_at is None:
            continue

        device_id = log.get("deviceId", "")
        access = log.get("access", "")

        event_id = str(
            log.get("_id")
            or make_event_id(uid, device_id, created_at, access)
        )

        new_records.append({
            "event_id": event_id,
            "card_id": anonymize_uid(uid),
            "deviceId": device_id,
            "location": log.get("location", ""),
            "access": access,
            "reason": log.get("reason", ""),
            "createdAt": created_at,
        })

    if not new_records:
        return {"collected": 0, "total": 0}

    new_df = pd.DataFrame(new_records, columns=COLUMNS)

    # Load the previous dataset safely.
    if DATASET_FILE.exists() and DATASET_FILE.stat().st_size > 0:
        old_df = pd.read_csv(DATASET_FILE, dtype=str)

        # Normalize old CSV columns, regardless of their previous format.
        if "card_id" not in old_df.columns:
            if "uid" in old_df.columns:
                old_df["card_id"] = old_df["uid"].apply(anonymize_uid)
            else:
                old_df["card_id"] = ""

        for column in COLUMNS:
            if column not in old_df.columns:
                old_df[column] = ""

        # reindex guarantees that every required column exists.
        old_df = old_df.reindex(columns=COLUMNS).fillna("")

        # Reconstruct missing event IDs without Series column lookups.
        old_records = old_df.to_dict(orient="records")

        for record in old_records:
            if not str(record.get("event_id", "")).strip():
                record["event_id"] = make_event_id(
                    record.get("card_id", ""),
                    record.get("deviceId", ""),
                    record.get("createdAt", ""),
                    record.get("access", ""),
                )

        old_df = pd.DataFrame(old_records, columns=COLUMNS)

    else:
        old_df = pd.DataFrame(columns=COLUMNS)

    # Ensure event_id exists before deduplication.
    old_df = old_df.reindex(columns=COLUMNS).fillna("")
    new_df = new_df.reindex(columns=COLUMNS).fillna("")

    existing_ids = set(old_df["event_id"].astype(str))

    new_df = new_df[
        ~new_df["event_id"].astype(str).isin(existing_ids)
    ]

    combined_df = pd.concat(
        [old_df, new_df],
        ignore_index=True
    )

    combined_df = combined_df.drop_duplicates(
        subset=["event_id"],
        keep="first"
    )

    combined_df = combined_df.reindex(columns=COLUMNS)
    combined_df.to_csv(DATASET_FILE, index=False)

    return {
        "collected": len(new_df),
        "total": len(combined_df),
    }
