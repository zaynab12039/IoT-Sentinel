
from pathlib import Path
import sys
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

# =========================================================
# PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if str(ROOT / "dashboard") not in sys.path:
    sys.path.insert(0, str(ROOT / "dashboard"))

from api_client import TrustConnectAPI

RFID_MODEL_DIR = ROOT / "models" / "rfid_models"
RFID_METRICS_DIR = ROOT / "results" / "rfid_metrics"

RFID_DATASET = ROOT / "dataset" / "RFID"

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="IoT Sentinel | AI Security",
    page_icon="\U0001F6E1",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# SHARED DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #080e1b;
    --surface: #111d30;
    --surface2: #172740;
    --border: #263b58;
    --text: #edf4ff;
    --muted: #91a5c0;
    --cyan: #42d9ed;
    --teal: #42d6b0;
    --blue: #6295ff;
    --violet: #a98aff;
    --red: #ff7188;
}

.stApp {
    background:
        radial-gradient(ellipse at 8% 0%, rgba(45,145,190,.15), transparent 34%),
        linear-gradient(145deg, #080e1b, #0a1221 55%, #0b1424);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3, h4 {
    color: var(--text) !important;
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: -.035em;
}

p, label, .stCaption {
    color: var(--muted);
}

.block-container {
    max-width: 1600px;
    padding: 1.2rem 1.7rem 2rem;
}

div[data-testid="stVerticalBlock"] {
    gap: 0.65rem;
}

[data-testid="stSidebar"] {
    background: #0d192a;
    border-right: 1px solid var(--border);
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172942, #101b2d);
    border: 1px solid #2b4260;
    border-radius: 11px;
    padding: 10px 13px;
    min-height: 85px;
}

[data-testid="stMetricLabel"] {
    color: #9bb0ca !important;
    font-size: .70rem !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #f0f6ff !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1.4rem !important;
    font-weight: 700 !important;
}

.stButton > button,
.stDownloadButton > button {
    min-height: 40px;
    border: 1px solid #34728a;
    border-radius: 9px;
    background: linear-gradient(110deg, #16465c, #173750);
    color: #f0fbff;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: var(--cyan);
    color: white;
}

[data-baseweb="select"] > div {
    background: #111f33;
    border-color: var(--border);
    border-radius: 9px;
    color: var(--text);
}

[data-testid="stExpander"] {
    background: rgba(17,29,48,.8);
    border: 1px solid var(--border);
    border-radius: 11px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

.soc-eyebrow {
    color: var(--cyan);
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .17em;
    text-transform: uppercase;
}

.section-note {
    color: #91a5c0;
    font-size: .86rem;
    margin-bottom: 12px;
}

.gradient-line {
    height: 2px;
    width: 100%;
    margin: 12px 0 18px;
    background: linear-gradient(
        90deg, var(--cyan), var(--teal),
        var(--blue), var(--violet), transparent
    );
    border-radius: 10px;
}

.kpi-card {
    position: relative;
    overflow: hidden;
    min-height: 78px;
    padding: 9px 12px;
    background: linear-gradient(145deg, #172942, #101b2d);
    border: 1px solid #2b4260;
    border-radius: 10px;
}

.kpi-card:before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    width: 100%;
    height: 2px;
    background: var(--accent, var(--cyan));
}

.kpi-label {
    color: #9aafc9;
    font-size: .64rem;
    font-weight: 700;
}

.kpi-value {
    color: #f1f6ff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    margin-top: 3px;
}

.kpi-foot {
    color: #8399b5;
    font-size: .62rem;
}

@media (max-width: 900px) {
    .block-container {
        padding: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# AUTHENTICATION AND API
# =========================================================

def require_auth():
    """Prevent access to AI pages without a valid session."""

    if "token" not in st.session_state:
        st.warning("Please sign in through the main IoT-Sentinel page.")
        st.page_link("app.py", label="Return to sign in")
        st.stop()

    return TrustConnectAPI(
        st.session_state.api_url,
        st.session_state.token
    )


def current_user():
    return st.session_state.get("user", {})


def sign_out_button():
    if st.sidebar.button("Sign out", use_container_width=True):
        for key in (
            "token",
            "user",
            "api_url",
            "network_result",
        ):
            st.session_state.pop(key, None)

        st.rerun()


# =========================================================
# DATA HELPERS
# =========================================================

def extract_records(payload):
    if isinstance(payload, list):
        return payload

    if isinstance(payload, dict):
        data = payload.get("data", [])

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            nested = data.get(
                "items",
                data.get("results", [])
            )
            return nested if isinstance(nested, list) else []

    return []


def api_get(client, endpoint):
    try:
        return extract_records(client.get(endpoint))
    except Exception as exc:
        st.error(f"TrustConnect error ({endpoint}): {exc}")
        return []


def load_trustconnect_data(api):
    return {
        "events": api_get(api, "/security-events"),
        "logs": api_get(api, "/access/logs"),
        "cards": api_get(api, "/cards"),
        "alerts": api_get(api, "/alerts"),
        "devices": api_get(api, "/devices"),
    }


# =========================================================
# DISPLAY HELPERS
# =========================================================

def safe_float(value, default=0.0):
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def pct(value):
    if value is None:
        return "â€”"

    return f"{safe_float(value) * 100:.2f}%"


def device_is_online(device):
    last_seen = device.get(
        "lastSeen",
        device.get("last_seen")
    )

    if not last_seen:
        return str(device.get("status", "")).upper() == "ONLINE"

    try:
        timestamp = datetime.fromisoformat(
            str(last_seen).replace("Z", "+00:00")
        )

        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)

        age = (
            datetime.now(timezone.utc) - timestamp
        ).total_seconds()

        return age <= 60

    except (ValueError, TypeError):
        return str(device.get("status", "")).upper() == "ONLINE"


def section_header(number, title, description=None):
    st.markdown(
        f'<div class="soc-eyebrow">{number} / IOT SENTINEL</div>',
        unsafe_allow_html=True
    )

    st.markdown(f"### {title}")

    if description:
        st.markdown(
            f'<div class="section-note">{description}</div>',
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="gradient-line"></div>',
        unsafe_allow_html=True
    )


def kpi_card(label, value, foot, accent):
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent:{accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_table(
    items,
    empty_message,
    limit=100,
    columns=None,
    expander_label="View records"
):
    with st.expander(expander_label, expanded=False):
        if not items:
            st.info(empty_message)
            return

        df = pd.json_normalize(items)
        df = df.drop(
            columns=["_id", "__v"],
            errors="ignore"
        )

        if columns:
            available = [
                column for column in columns
                if column in df.columns
            ]
            df = df[available]

        displayed = min(len(df), limit)

        st.dataframe(
            df.head(limit),
            use_container_width=True,
            hide_index=True,
            height=min(420, 40 * displayed + 45)
        )

        st.caption(
            f"Displaying {displayed} of {len(df)} records."
        )


