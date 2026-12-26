import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from database.history import get_prediction_history, get_total_predictions


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AERIS | Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://127.0.0.1:8000"


# =========================================================
# PREMIUM INDUSTRIAL DASHBOARD DESIGN
# =========================================================

st.html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --background: #080e19;
    --sidebar: #0c1524;
    --card: #111d2e;
    --card2: #15243a;
    --border: #263a55;
    --text: #edf5ff;
    --muted: #91a4bd;
    --cyan: #43d9e8;
    --blue: #548cff;
    --green: #42d6a4;
    --orange: #ffb454;
    --red: #ff667a;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            circle at 10% 0%,
            rgba(40, 105, 180, 0.16),
            transparent 35%
        ),
        radial-gradient(
            circle at 95% 5%,
            rgba(35, 190, 210, 0.09),
            transparent 30%
        ),
        var(--background);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(8, 14, 25, 0.9);
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0d192a 0%,
        #091321 100%
    );
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text) !important;
    letter-spacing: -0.03em;
}

h1 {
    font-size: 2.15rem !important;
    font-weight: 700 !important;
}

h2 {
    font-size: 1.55rem !important;
}

h3 {
    font-size: 1.12rem !important;
}

p {
    color: var(--muted);
}

.eyebrow {
    color: var(--cyan);
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.17em;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.hero {
    background:
        linear-gradient(
            115deg,
            rgba(24, 48, 78, 0.98),
            rgba(13, 29, 48, 0.96)
        );
    border: 1px solid #2a496b;
    border-radius: 20px;
    padding: 28px 30px;
    margin-bottom: 24px;
    box-shadow: 0 15px 45px rgba(0,0,0,0.20);
}

.hero-title {
    color: #f4f8ff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2rem;
    font-weight: 700;
}

.hero-subtitle {
    color: #a8bdd6;
    font-size: 0.92rem;
    margin-top: 8px;
}

.status {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 0.72rem;
    font-weight: 700;
}

.online {
    color: #58e5b5;
    background: rgba(66, 214, 164, 0.12);
    border: 1px solid rgba(66, 214, 164, 0.3);
}

.offline {
    color: #ff8795;
    background: rgba(255, 102, 122, 0.12);
    border: 1px solid rgba(255, 102, 122, 0.3);
}

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #16263d,
        #101b2c
    );
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
    min-height: 115px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.12);
}

div[data-testid="stMetricLabel"] {
    color: #9eb2cd !important;
    font-size: 0.82rem;
}

div[data-testid="stMetricValue"] {
    color: #f3f8ff !important;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
}

div[data-testid="stMetricDelta"] {
    color: var(--cyan) !important;
}

.section-label {
    color: var(--cyan);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 25px;
    margin-bottom: 12px;
}

.info-card {
    background: linear-gradient(
        145deg,
        #16263d,
        #101b2c
    );
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 18px;
    min-height: 110px;
}

.info-card .label {
    color: var(--muted);
    font-size: 0.78rem;
}

.info-card .value {
    color: #f3f8ff;
    font-size: 1.3rem;
    font-weight: 700;
    margin-top: 8px;
}

.small-muted {
    color: var(--muted);
    font-size: 0.82rem;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #147eac, #2869dc);
    color: white;
    border: 1px solid #3999d4;
    border-radius: 10px;
    min-height: 2.7rem;
    font-weight: 700;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    border-color: var(--cyan);
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
}

[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background: #111e31;
    color: white;
    border-color: #304762;
}

[data-testid="stSelectbox"] > div > div {
    background: #111e31;
}

hr {
    border-color: var(--border) !important;
}

</style>
""")


# =========================================================
# COMMON FUNCTIONS
# =========================================================

def check_api():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=3
        )
        return response.status_code == 200

    except requests.RequestException:
        return False


def api_post(endpoint, payload):
    try:
        response = requests.post(
            f"{API_URL}/{endpoint}",
            json=payload,
            timeout=20
        )

        response.raise_for_status()
        return response.json()

    except requests.RequestException as exc:
        st.error(f"API request failed: {exc}")
        return None


def page_header(kicker, title, subtitle):
    st.html(
        f"""
        <div class="eyebrow">{kicker}</div>
        <h1>{title}</h1>
        <p class="small-muted">{subtitle}</p>
        """
    )


def sensor_inputs(prefix):

    defaults = {
        "sensor_2": 642.58,
        "sensor_3": 1581.22,
        "sensor_4": 1398.91,
        "sensor_6": 21.61,
        "sensor_7": 554.42,
        "sensor_8": 2388.08,
        "sensor_9": 9056.4,
        "sensor_11": 47.23,
        "sensor_12": 521.79,
        "sensor_13": 2388.06,
        "sensor_14": 8130.11,
        "sensor_15": 8.4024,
        "sensor_17": 393.0,
        "sensor_20": 38.81,
        "sensor_21": 23.3552,
    }

    values = {}
    columns = st.columns(3)

    for index, (sensor, default) in enumerate(defaults.items()):

        with columns[index % 3]:

            values[sensor] = st.number_input(
                sensor.replace("_", " ").title(),
                value=float(default),
                key=f"{prefix}_{sensor}"
            )

    return values


def base_inputs(prefix):

    col1, col2, col3 = st.columns(3)

    with col1:

        cycle = st.number_input(
            "Operating cycle",
            min_value=1.0,
            value=31.0,
            key=f"{prefix}_cycle"
        )

        setting_1 = st.number_input(
            "Setting 1",
            value=-0.0006,
            format="%.4f",
            key=f"{prefix}_s1"
        )

    with col2:

        setting_2 = st.number_input(
            "Setting 2",
            value=0.0004,
            format="%.4f",
            key=f"{prefix}_s2"
        )

        setting_3 = st.number_input(
            "Setting 3",
            value=100.0,
            key=f"{prefix}_s3"
        )

    with col3:

        st.html("""
        <div class="info-card">
            <div class="label">MODEL DATASET</div>
            <div class="value">NASA C-MAPSS FD001</div>
            <div class="small-muted">
                CPU-friendly machine learning inference
            </div>
        </div>
        """)

    return {
        "cycle": cycle,
        "setting_1": setting_1,
        "setting_2": setting_2,
        "setting_3": setting_3,
    }


# =========================================================
# API STATUS
# =========================================================

api_status = check_api()


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.html("""
    <div style="padding: 5px 5px 25px 5px;">

        <div style="font-size: 2.2rem;">⚙️</div>

        <div style="
            font-family: 'Space Grotesk';
            font-size: 1.45rem;
            font-weight: 700;
            color: #f2f7ff;
        ">
            AERIS <span style="color:#43d9e8;">AI</span>
        </div>

        <div style="
            font-size: 0.68rem;
            color: #91a4bd;
            letter-spacing: 0.14em;
        ">
            ENGINE INTELLIGENCE PLATFORM
        </div>

    </div>
    """)

    st.markdown("#### WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Engine Prediction",
            "Anomaly Detection",
            "Maintenance Risk",
            "Prediction History",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    if api_status:

        st.html(
            '<span class="status online">● BACKEND ONLINE</span>'
        )

    else:

        st.html(
            '<span class="status offline">● BACKEND OFFLINE</span>'
        )

        st.caption(
            "Start FastAPI in another PowerShell window."
        )

    st.markdown("---")

    st.caption("Predictive Maintenance AI")
    st.caption("NASA C-MAPSS FD001")
    st.caption("Research prototype")


# =========================================================
# MAIN HERO SECTION
# =========================================================

left, right = st.columns([5, 1])

with left:

    st.html("""
    <div class="hero">

        <div class="eyebrow">
            INTELLIGENT ASSET MONITORING
        </div>

        <div class="hero-title">
            Predictive Maintenance AI
        </div>

        <div class="hero-subtitle">
            Engine health intelligence · Remaining useful life
            · Sensor anomaly monitoring
        </div>

    </div>
    """)

with right:

    st.write("")
    st.write("")

    if api_status:

        st.html(
            '<div style="text-align:right">'
            '<span class="status online">● SYSTEM ONLINE</span>'
            '</div>'
        )

    else:

        st.html(
            '<div style="text-align:right">'
            '<span class="status offline">● SYSTEM OFFLINE</span>'
            '</div>'
        )


# =========================================================
# PAGE CONTENT STARTS IN PART 2
# =========================================================
# =========================================================
# 1. MAIN DASHBOARD
# =========================================================

if page == "Dashboard":

    page_header(
        "OVERVIEW / LIVE INSIGHTS",
        "Engine Health Overview",
        "Monitor engine health, maintenance risk, anomalies and model performance."
    )

    reports = ROOT / "reports"

    risk_path = reports / "maintenance_risk_results.csv"
    anomaly_path = reports / "test_engine_anomaly_summary.csv"
    evaluation_path = reports / "model_evaluation.csv"
    graph_path = reports / "actual_vs_predicted.png"

    if risk_path.exists() and anomaly_path.exists():

        risk_df = pd.read_csv(risk_path)
        anomaly_df = pd.read_csv(anomaly_path)

        total_engines = len(risk_df)

        average_rul = (
            risk_df["predicted_RUL"].mean()
            if "predicted_RUL" in risk_df.columns
            else 0
        )

        total_records = (
            anomaly_df["total_records"].sum()
            if "total_records" in anomaly_df.columns
            else 0
        )

        total_anomalies = (
            anomaly_df["anomalous_records"].sum()
            if "anomalous_records" in anomaly_df.columns
            else 0
        )

        anomaly_rate = (
            total_anomalies / total_records * 100
            if total_records
            else 0
        )

        high_critical = (
            risk_df["maintenance_risk"]
            .isin(["High", "Critical"])
            .sum()
            if "maintenance_risk" in risk_df.columns
            else 0
        )

        # KPI CARDS

        st.html(
            '<div class="section-label">FLEET PERFORMANCE</div>'
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Engines analysed",
            f"{total_engines:,}"
        )

        m2.metric(
            "Average predicted RUL",
            f"{average_rul:.1f} cycles"
        )

        m3.metric(
            "Anomaly rate",
            f"{anomaly_rate:.2f}%"
        )

        m4.metric(
            "High / critical risk",
            f"{high_critical:,}"
        )

        # FLEET CHARTS

        st.html(
            '<div class="section-label">FLEET INTELLIGENCE</div>'
        )

        left, right = st.columns(2)

        with left:

            st.markdown("### Maintenance risk distribution")

            if "maintenance_risk" in risk_df.columns:

                order = [
                    "Low",
                    "Medium",
                    "High",
                    "Critical"
                ]

                counts = (
                    risk_df["maintenance_risk"]
                    .value_counts()
                    .reindex(order, fill_value=0)
                )

                st.bar_chart(
                    counts,
                    color="#43d9e8"
                )

                st.dataframe(
                    counts.rename("Engines").rename_axis("Risk level"),
                    width="stretch"
                )

        with right:

            st.markdown("### Sensor anomaly rate by engine")

            if {
                "engine_id",
                "anomaly_percentage"
            }.issubset(anomaly_df.columns):

                top_anomalies = (
                    anomaly_df
                    .sort_values(
                        "anomaly_percentage",
                        ascending=False
                    )
                    .head(10)
                    [["engine_id", "anomaly_percentage"]]
                    .set_index("engine_id")
                )

                st.bar_chart(
                    top_anomalies,
                    color="#548cff"
                )

        # HIGH-RISK ENGINES

        st.html(
            '<div class="section-label">ATTENTION REQUIRED</div>'
        )

        if "maintenance_risk" in risk_df.columns:

            risk_sort = risk_df.copy()

            risk_order = {
                "Critical": 0,
                "High": 1,
                "Medium": 2,
                "Low": 3
            }

            risk_sort["_rank"] = (
                risk_sort["maintenance_risk"]
                .map(risk_order)
                .fillna(4)
            )

            sort_columns = ["_rank"]

            if "predicted_RUL" in risk_sort.columns:
                sort_columns.append("predicted_RUL")

            highest_risk = (
                risk_sort
                .sort_values(sort_columns)
                .drop(columns=["_rank"])
                .head(10)
            )

            # Show only decision-relevant summary fields, not 21 sensor columns.
            display_columns = [
                column for column in [
                    "engine_id",
                    "predicted_RUL",
                    "maintenance_risk",
                    "anomaly_percentage",
                ]
                if column in highest_risk.columns
            ]

            st.dataframe(
                highest_risk[display_columns],
                width="stretch",
                hide_index=True
            )

        # MODEL PERFORMANCE

        st.html(
            '<div class="section-label">MODEL PERFORMANCE</div>'
        )

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Test MAE",
            "14.14 cycles"
        )

        p2.metric(
            "Test RMSE",
            "18.97 cycles"
        )

        p3.metric(
            "Evaluation engines",
            "100"
        )

        st.caption(
            "Capped RUL model evaluated against uncapped actual "
            "RUL values for the 100 FD001 test engines."
        )

        if evaluation_path.exists():

            with st.expander("View model evaluation details"):

                evaluation_df = pd.read_csv(evaluation_path)

                st.dataframe(
                    evaluation_df,
                    width="stretch",
                    hide_index=True
                )

        if graph_path.exists():

            with st.expander("View actual vs predicted RUL chart"):

                st.image(
                    str(graph_path),
                    width="stretch"
                )

    else:

        st.warning(
            "Dashboard report files were not found. "
            "Please check your reports folder."
        )

        st.metric(
            "API status",
            "Online" if api_status else "Offline"
        )


# =========================================================
# 2. ENGINE PREDICTION
# =========================================================

elif page == "Engine Prediction":

    page_header(
        "MODEL INFERENCE / RUL",
        "Remaining Useful Life Prediction",
        "Estimate the remaining operating cycles of an aircraft engine."
    )

    st.html("""
    <div class="info-card">
        <div class="label">PREDICTION MODEL</div>
        <div class="value">HistGradientBoostingRegressor</div>
        <div class="small-muted">
            Predictive model trained using NASA C-MAPSS FD001 data.
        </div>
    </div>
    """)

    st.write("")

    st.info(
        "Enter operating conditions and sensor readings "
        "to estimate the engine's remaining useful life."
    )

    with st.form("rul_prediction_form"):

        st.markdown("### 01 · Operating conditions")

        payload = base_inputs("rul")

        st.markdown("### 02 · Sensor telemetry")

        payload.update(sensor_inputs("rul"))

        submitted = st.form_submit_button(
            "Run RUL prediction  →",
            width="stretch"
        )

    if submitted:

        if not api_status:

            st.error(
                "API is offline. Start FastAPI in another PowerShell window."
            )

        else:

            result = api_post(
                "predict-rul",
                payload
            )

            if result:

                value = result.get("predicted_RUL_cycles")

                if value is not None:

                    st.success(
                        "Remaining useful life prediction completed."
                    )

                    st.html(
                        '<div class="section-label">PREDICTION RESULT</div>'
                    )

                    st.metric(
                        "Predicted remaining useful life",
                        f"{float(value):.2f} cycles"
                    )

                    st.caption(
                        "This is a machine-learning estimate, "
                        "not a certified maintenance decision."
                    )

                else:

                    st.error(
                        "The API response did not contain a predicted RUL value."
                    )


# =========================================================
# 3. ANOMALY DETECTION
# =========================================================

elif page == "Anomaly Detection":

    page_header(
        "MODEL INFERENCE / ANOMALY",
        "Sensor Anomaly Detection",
        "Identify unusual patterns in engine sensor measurements."
    )

    st.html("""
    <div class="info-card">
        <div class="label">ANOMALY DETECTION MODEL</div>
        <div class="value">Isolation Forest</div>
        <div class="small-muted">
            Detects unusual sensor behaviour using machine learning.
        </div>
    </div>
    """)

    st.write("")

    st.info(
        "Enter the engine's operating conditions and sensor readings."
    )

    with st.form("anomaly_detection_form"):

        st.markdown("### 01 · Operating conditions")

        payload = base_inputs("anomaly")

        st.markdown("### 02 · Sensor telemetry")

        payload.update(sensor_inputs("anomaly"))

        submitted = st.form_submit_button(
            "Analyse sensor behaviour  →",
            width="stretch"
        )

    if submitted:

        if not api_status:

            st.error(
                "API is offline. Start FastAPI in another PowerShell window."
            )

        else:

            result = api_post(
                "predict-anomaly",
                payload
            )

            if result:

                anomaly_result = result.get(
                    "anomaly_result",
                    "Unknown"
                )

                anomaly_score = result.get(
                    "anomaly_score",
                    0
                )

                st.html(
                    '<div class="section-label">ANALYSIS RESULT</div>'
                )

                if anomaly_result == "Anomalous":

                    st.error(
                        "⚠️ UNUSUAL SENSOR BEHAVIOUR DETECTED"
                    )

                elif anomaly_result == "Normal":

                    st.success(
                        "✓ NORMAL SENSOR BEHAVIOUR"
                    )

                else:

                    st.warning(
                        "Unknown anomaly classification returned."
                    )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Classification",
                    anomaly_result
                )

                c2.metric(
                    "Anomaly score",
                    f"{float(anomaly_score):.4f}"
                )

                st.info(
                    result.get("message", "")
                )

                st.caption(
                    "The anomaly score is a model-derived score. "
                    "It is not a probability or confidence percentage."
                )


# =========================================================
# 4. MAINTENANCE RISK ASSESSMENT
# =========================================================

elif page == "Maintenance Risk":

    page_header(
        "DECISION SUPPORT / RISK",
        "Maintenance Risk Assessment",
        "Estimate maintenance priority using predicted RUL and sensor anomaly information."
    )

    st.warning(
        "This is a prototype risk assessment. "
        "Its thresholds are experimental and are not validated industrial limits."
    )

    with st.form("maintenance_risk_form"):

        st.markdown("### 01 · Operating conditions")

        payload = base_inputs("risk")

        st.markdown("### 02 · Anomaly information")

        payload["anomaly_percentage"] = st.number_input(
            "Observed anomaly percentage (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.5,
            key="risk_anomaly_percentage"
        )

        st.markdown("### 03 · Sensor telemetry")

        payload.update(sensor_inputs("risk"))

        submitted = st.form_submit_button(
            "Assess maintenance risk  →",
            width="stretch"
        )

    if submitted:

        if not api_status:

            st.error(
                "API is offline. Start FastAPI in another PowerShell window."
            )

        else:

            result = api_post(
                "maintenance-risk",
                payload
            )

            if result:

                st.html(
                    '<div class="section-label">ASSESSMENT RESULT</div>'
                )

                rul, risk_col = st.columns(2)

                rul.metric(
                    "Predicted remaining useful life",
                    f"{float(result.get('predicted_RUL_cycles', 0)):.2f} cycles"
                )

                risk = result.get(
                    "maintenance_risk",
                    "Unknown"
                )

                if risk == "Critical":

                    risk_col.error("🔴 CRITICAL RISK")

                elif risk == "High":

                    risk_col.warning("🟠 HIGH RISK")

                elif risk == "Medium":

                    risk_col.info("🟡 MEDIUM RISK")

                elif risk == "Low":

                    risk_col.success("🟢 LOW RISK")

                else:

                    risk_col.metric(
                        "Maintenance risk",
                        risk
                    )

                st.markdown("### Recommended action")

                recommendation = result.get(
                    "recommendation",
                    "No recommendation returned."
                )

                explanation = result.get(
                    "risk_explanation",
                    ""
                )

                st.html(
                    f"""
                    <div class="info-card">

                        <div class="eyebrow">
                            MAINTENANCE RECOMMENDATION
                        </div>

                        <div class="value">
                            {recommendation}
                        </div>

                        <div class="small-muted" style="margin-top:10px;">
                            {explanation}
                        </div>

                    </div>
                    """
                )

                st.caption(
                    "Prototype risk classification based on experimental "
                    "thresholds. It is not a certified maintenance decision."
                )


# =========================================================
# 5. PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    page_header(
        "RECORDS / AUDIT TRAIL",
        "Prediction History",
        "Review previously saved predictions and maintenance assessments."
    )

    records = get_prediction_history(limit=100)

    total = get_total_predictions()

    st.metric(
        "Total saved predictions",
        total
    )

    if records:

        history_df = pd.DataFrame(records)

        history_df = history_df.rename(
            columns={
                "id": "Record ID",
                "engine_id": "Engine ID",
                "prediction_type": "Prediction Type",
                "predicted_rul": "Predicted RUL",
                "anomaly_percentage": "Anomaly %",
                "maintenance_risk": "Maintenance Risk",
                "recommendation": "Recommendation",
                "risk_explanation": "Explanation",
                "created_at": "Date & Time",
                "anomaly_result": "Anomaly Result",
                "anomaly_score": "Anomaly Score"
            }
        )

        for col in ["Predicted RUL", "Anomaly %"]:

            if col in history_df.columns:

                history_df[col] = pd.to_numeric(
                    history_df[col],
                    errors="coerce"
                ).round(2)

        if "Anomaly Score" in history_df.columns:

            history_df["Anomaly Score"] = pd.to_numeric(
                history_df["Anomaly Score"],
                errors="coerce"
            ).round(4)

        if "Date & Time" in history_df.columns:

            history_df["Date & Time"] = pd.to_datetime(
                history_df["Date & Time"],
                errors="coerce"
            ).dt.strftime("%Y-%m-%d %H:%M")

        st.html(
            '<div class="section-label">SEARCH AND FILTER</div>'
        )

        f1, f2 = st.columns([2, 1])

        with f1:

            search = st.text_input(
                "Search records",
                placeholder="Search prediction type, risk or result..."
            )

        with f2:

            if "Prediction Type" in history_df.columns:

                types = (
                    ["All"]
                    + sorted(
                        history_df["Prediction Type"]
                        .dropna()
                        .unique()
                        .tolist()
                    )
                )

            else:

                types = ["All"]

            selected_type = st.selectbox(
                "Prediction type",
                types
            )

        filtered = history_df.copy()

        if search:

            mask = filtered.astype(str).apply(
                lambda col: col.str.contains(
                    search,
                    case=False,
                    na=False
                )
            ).any(axis=1)

            filtered = filtered[mask]

        if selected_type != "All" and "Prediction Type" in filtered.columns:

            filtered = filtered[
                filtered["Prediction Type"] == selected_type
            ]

        st.caption(
            f"Showing {len(filtered)} of {len(history_df)} recent records."
        )

        st.dataframe(
            filtered,
            width="stretch",
            hide_index=True
        )

        csv = filtered.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download filtered history (CSV)",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No prediction history available yet. "
            "Run a prediction to create your first record."
        )


# =========================================================
# 6. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    page_header(
        "PROJECT INFORMATION",
        "About AERIS AI",
        "An intelligent engine health monitoring and predictive maintenance prototype."
    )

    st.html("""
    <div class="hero">

        <div class="eyebrow">
            PROJECT PURPOSE
        </div>

        <div class="hero-title">
            From engine telemetry to maintenance intelligence.
        </div>

        <div class="hero-subtitle">
            AERIS AI uses machine learning to estimate remaining useful life,
            identify unusual sensor patterns and support maintenance decisions.
        </div>

    </div>
    """)

    st.markdown("### Technology stack")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.html("""
        <div class="info-card">

            <div class="eyebrow">MACHINE LEARNING</div>

            <div class="value">ML Models</div>

            <p class="small-muted">
                Python<br>
                Scikit-learn<br>
                HistGradientBoostingRegressor<br>
                Isolation Forest
            </p>

        </div>
        """)

    with c2:

        st.html("""
        <div class="info-card">

            <div class="eyebrow">APPLICATION</div>

            <div class="value">Backend & UI</div>

            <p class="small-muted">
                FastAPI<br>
                Streamlit<br>
                Requests<br>
                SQLite
            </p>

        </div>
        """)

    with c3:

        st.html("""
        <div class="info-card">

            <div class="eyebrow">DATASET</div>

            <div class="value">NASA C-MAPSS</div>

            <p class="small-muted">
                FD001 dataset<br>
                Test MAE: 14.14 cycles<br>
                Test RMSE: 18.97 cycles
            </p>

        </div>
        """)

    st.write("")

    st.markdown("### Model performance")

    a, b = st.columns(2)

    a.metric(
        "Mean Absolute Error",
        "14.14 cycles"
    )

    b.metric(
        "Root Mean Squared Error",
        "18.97 cycles"
    )

    st.markdown("### Important limitations")

    st.markdown("""
    - This is a research and portfolio prototype, not a certified industrial maintenance system.
    - Evaluation is based on the NASA C-MAPSS FD001 dataset.
    - Model performance may differ under other operating conditions.
    - Maintenance-risk thresholds are experimental rules.
    - Isolation Forest anomaly scores are not probabilities.
    - Predictions should not replace qualified inspections or manufacturer maintenance guidance.
    """)


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.html("""
<div style="
    text-align:center;
    color:#71839e;
    font-size:0.76rem;
    padding:12px;
">

    AERIS AI · Intelligent Predictive Maintenance Platform

    <br>

    Built with Python · Machine Learning · FastAPI · Streamlit

</div>
""")