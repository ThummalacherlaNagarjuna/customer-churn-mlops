
import sys
import json
import tempfile
from pathlib import Path

# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.predict import load_model
from pipeline.retraining_pipeline import run_retraining
from src.preprocessing import DROP_COLUMNS


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Churn MLOps | Control Center",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# PROFESSIONAL UI STYLING
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label {
    color: #cbd5e1;
}

[data-testid="stMetric"] {
    background: #172235;
    border: 1px solid #293a52;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #f8fafc !important;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.65rem 1rem;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
    border: none;
}

.stDownloadButton > button {
    background-color: #172235;
    color: #60a5fa;
    border: 1px solid #3b82f6;
    border-radius: 9px;
    font-weight: 600;
}

[data-testid="stFileUploader"] {
    background-color: #172235;
    border: 1px dashed #3b82f6;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #293a52;
    border-radius: 10px;
}

hr {
    border-color: #293a52;
}

.hero {
    background: linear-gradient(115deg, #172554, #172235 65%, #111827);
    padding: 28px;
    border: 1px solid #293a52;
    border-radius: 16px;
    margin-bottom: 24px;
}

.hero-title {
    color: #ffffff;
    font-size: 30px;
    font-weight: 750;
    margin-bottom: 8px;
}

.hero-subtitle {
    color: #bfdbfe;
    font-size: 15px;
}

.section-card {
    background: #172235;
    border: 1px solid #293a52;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 14px;
}

.small-muted {
    color: #94a3b8;
    font-size: 13px;
}

.status-good {
    color: #4ade80;
    font-weight: 700;
}

.status-warning {
    color: #fbbf24;
    font-weight: 700;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# REUSABLE HELPERS
# --------------------------------------------------

def validate_prediction_data(df):
    required = [
        "gender", "SeniorCitizen", "Partner", "Dependents",
        "tenure", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges"
    ]

    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    if df.empty:
        raise ValueError("Uploaded CSV is empty.")

    features = df.drop(columns=DROP_COLUMNS, errors="ignore").copy()

    numeric_columns = [
        "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"
    ]

    for col in numeric_columns:
        original = features[col]
        converted = pd.to_numeric(original, errors="coerce")

        invalid = original.notna() & converted.isna()

        if invalid.any():
            raise ValueError(f"{col} contains invalid numeric values.")

        features[col] = converted

    if not features["SeniorCitizen"].dropna().isin([0, 1]).all():
        raise ValueError("SeniorCitizen must contain only 0 or 1.")

    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if (features[col].dropna() < 0).any():
            raise ValueError(f"{col} cannot contain negative values.")

    if features["TotalCharges"].notna().sum() == 0:
        raise ValueError("TotalCharges contains no valid numeric values.")

    # The trained preprocessing pipeline handles missing values.
    return features


def generate_predictions(df):
    features = validate_prediction_data(df)

    # Load the current production model each time.
    # This ensures a newly promoted model is used.
    model = load_model()

    probabilities = model.predict_proba(features)[:, 1]

    results = df.copy()

    results["Churn_Probability"] = probabilities
    results["Churn_Prediction"] = [
        "Yes" if probability >= 0.5 else "No"
        for probability in probabilities
    ]

    return results


def show_prediction_results(results):

    total = len(results)
    churn = int((results["Churn_Prediction"] == "Yes").sum())
    non_churn = total - churn
    churn_rate = (churn / total * 100) if total else 0

    st.subheader("Prediction Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Predicted Churn", f"{churn:,}")
    c3.metric("Predicted Non-Churn", f"{non_churn:,}")
    c4.metric("Predicted Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.markdown("#### Prediction Distribution")

        chart_data = pd.DataFrame({
            "Prediction": ["Churn", "Non-Churn"],
            "Customers": [churn, non_churn]
        }).set_index("Prediction")

        st.bar_chart(chart_data)

    with right:
        st.markdown("#### Churn Probability Distribution")

        probability_bins = pd.cut(
            results["Churn_Probability"],
            bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
            include_lowest=True
        )

        distribution = (
            probability_bins.value_counts()
            .sort_index()
        )

        distribution.index = distribution.index.astype(str)

        st.bar_chart(
            distribution.rename("Customers")
        )

    st.divider()

    st.markdown("#### Customer Prediction Records")

    st.dataframe(
        results,
        use_container_width=True,
        height=380
    )

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download Prediction Results",
        data=csv,
        file_name="churn_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )


def save_uploaded_csv(uploaded_file):

    with tempfile.NamedTemporaryFile(
        mode="wb",
        suffix=".csv",
        delete=False
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())

        return Path(temp_file.name)


def run_uploaded_retraining(uploaded_file):

    temp_path = save_uploaded_csv(uploaded_file)

    try:
        return run_retraining(str(temp_path))

    finally:
        temp_path.unlink(missing_ok=True)


def get_model_information():

    version_path = PROJECT_ROOT / "models/production/version.json"
    metrics_path = PROJECT_ROOT / "models/production/model.json"

    version = "Not registered"
    pr_auc = None

    if version_path.exists():
        try:
            version_data = json.loads(version_path.read_text())
            version = version_data.get("version", version)
        except Exception:
            pass

    if metrics_path.exists():
        try:
            metrics_data = json.loads(metrics_path.read_text())
            pr_auc = metrics_data.get("metrics", {}).get("pr_auc")
        except Exception:
            pass

    return version, pr_auc


def show_retraining_result(result):

    drift = result.get("drift", {})
    drift_detected = drift.get("drift_detected", False)
    drifted_columns = drift.get("drifted_columns", [])

    st.subheader("Data Drift Analysis")

    if drift_detected:
        st.warning("Data drift detected in incoming customer data.")
    else:
        st.success("No significant data drift detected.")

    if drifted_columns:
        st.markdown("#### Drifted Features")

        drift_df = pd.DataFrame(drifted_columns)

        st.dataframe(
            drift_df,
            use_container_width=True
        )
    else:
        st.info("No drifted features were reported.")

    if not result.get("retraining_triggered"):
        st.info("Retraining skipped because significant drift was not detected.")
        return

    st.divider()

    st.subheader("Candidate Model Evaluation")

    training = result.get("training", {})
    metrics = training.get("metrics", {})

    if metrics:
        metric_items = list(metrics.items())
        columns = st.columns(min(len(metric_items), 3))

        for index, (name, value) in enumerate(metric_items):
            with columns[index % len(columns)]:
                st.metric(
                    name.replace("_", " ").upper(),
                    f"{value:.4f}"
                )

    st.divider()

    if result.get("promoted"):
        st.success("Candidate model promoted to local production.")

        st.info(
            "The local production model was updated. "
            "Cloud deployment to Render remains controlled by GitHub Actions."
        )
    else:
        st.error("Candidate model rejected.")

        st.info(
            "The candidate did not meet the promotion requirement. "
            "The existing production model remains active."
        )


def show_page_header(title, subtitle):

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 📊 CHURN MLOps")

    st.caption("INTELLIGENT CUSTOMER ANALYTICS")

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Batch Prediction",
            "Drift Monitoring",
            "Complete Analysis"
        ]
    )

    st.divider()

    st.markdown("### System Status")

    try:
        load_model()
        st.markdown(
            '<span class="status-good">● Production model online</span>',
            unsafe_allow_html=True
        )
    except Exception:
        st.markdown(
            '<span class="status-warning">● Production model unavailable</span>',
            unsafe_allow_html=True
        )

    st.caption("MLflow: start local tracking server separately.")
    st.caption("API: FastAPI service")


# --------------------------------------------------
# OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    show_page_header(
        "MLOps Control Center",
        "Monitor, evaluate and manage your customer churn machine learning lifecycle."
    )

    version, pr_auc = get_model_information()

    st.subheader("Production Model")

    c1, c2, c3 = st.columns(3)

    c1.metric("Model Status", "Available" if (PROJECT_ROOT / "models/production/model.joblib").exists() else "Unavailable")

    c2.metric(
        "Production PR-AUC",
        f"{pr_auc:.4f}" if pr_auc is not None else "N/A"
    )

    c3.metric(
        "Model Version",
        str(version)[:18]
    )

    st.divider()

    st.subheader("Platform Capabilities")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="section-card">
            <h3>📁 Batch Prediction</h3>
            <p>Upload customer data and generate churn probabilities for multiple customers.</p>
            <p class="small-muted">CSV upload · Prediction results · Export</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="section-card">
            <h3>🔍 Drift Monitoring</h3>
            <p>Identify changes in incoming customer data and trigger retraining when drift is detected.</p>
            <p class="small-muted">Data validation · Drift detection · Retraining</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="section-card">
            <h3>⚙️ Model Management</h3>
            <p>Evaluate candidate models against production and protect the production model using a quality gate.</p>
            <p class="small-muted">Model evaluation · Promotion · Rejection</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="section-card">
            <h3>📈 Complete Analysis</h3>
            <p>Execute monitoring, conditional retraining and customer predictions in one workflow.</p>
            <p class="small-muted">End-to-end MLOps workflow</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("System Architecture")

    st.code(
        """
Customer CSV
     |
     v
Data Validation
     |
     v
Data Drift Detection
     |
     +---- No Drift ----> Keep Production Model
     |
     +---- Drift Detected
                  |
                  v
             Model Training
                  |
                  v
             Model Evaluation
                  |
                  v
              Model Gate
              /       \\
          Promote    Reject
             |          |
             v          v
       Production    Preserve
          Model      Existing Model
             |
             v
       Churn Prediction
        """,
        language="text"
    )


# --------------------------------------------------
# BATCH PREDICTION PAGE
# --------------------------------------------------

elif page == "Batch Prediction":

    show_page_header(
        "Batch Prediction",
        "Generate customer churn predictions using the current production model."
    )

    st.info(
        "Upload a CSV containing the 19 customer feature columns. "
        "A Churn label is not required."
    )

    uploaded_file = st.file_uploader(
        "Upload customer CSV",
        type=["csv"],
        key="batch_upload"
    )

    if uploaded_file:

        try:
            input_df = pd.read_csv(uploaded_file)

            st.markdown("#### Uploaded Dataset")

            a, b = st.columns(2)
            a.metric("Records", f"{len(input_df):,}")
            b.metric("Columns", len(input_df.columns))

            with st.expander("Preview uploaded data"):
                st.dataframe(input_df.head(10), use_container_width=True)

            if st.button("Generate Predictions", type="primary"):

                with st.spinner("Running production model predictions..."):

                    results = generate_predictions(input_df)

                st.success("Batch prediction completed.")

                show_prediction_results(results)

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


# --------------------------------------------------
# DRIFT MONITORING PAGE
# --------------------------------------------------

elif page == "Drift Monitoring":

    show_page_header(
        "Drift Monitoring & Retraining",
        "Detect incoming data changes and evaluate a new candidate model."
    )

    st.info(
        "Upload labeled data containing customerID, Churn, "
        "and all expected customer feature columns."
    )

    uploaded_file = st.file_uploader(
        "Upload labeled customer CSV",
        type=["csv"],
        key="drift_upload"
    )

    if uploaded_file:

        try:
            input_df = pd.read_csv(uploaded_file)

            a, b = st.columns(2)
            a.metric("Incoming Records", f"{len(input_df):,}")
            b.metric("Dataset Columns", len(input_df.columns))

            with st.expander("Preview uploaded data"):
                st.dataframe(input_df.head(10), use_container_width=True)

            if st.button("Run Drift Monitoring", type="primary"):

                with st.spinner(
                    "Validating data, checking drift and evaluating the candidate model..."
                ):

                    result = run_uploaded_retraining(uploaded_file)

                st.success("Monitoring workflow completed.")

                show_retraining_result(result)

        except Exception as exc:
            st.error(f"Monitoring workflow failed: {exc}")


# --------------------------------------------------
# COMPLETE ANALYSIS PAGE
# --------------------------------------------------

elif page == "Complete Analysis":

    show_page_header(
        "Complete MLOps Analysis",
        "Execute drift monitoring, conditional retraining and customer predictions."
    )

    st.info(
        "Upload labeled customer data containing customerID, Churn, "
        "and all expected customer feature columns."
    )

    uploaded_file = st.file_uploader(
        "Upload labeled customer CSV",
        type=["csv"],
        key="complete_upload"
    )

    if uploaded_file:

        try:
            input_df = pd.read_csv(uploaded_file)

            a, b = st.columns(2)
            a.metric("Incoming Customers", f"{len(input_df):,}")
            b.metric("Dataset Columns", len(input_df.columns))

            with st.expander("Preview uploaded data"):
                st.dataframe(input_df.head(10), use_container_width=True)

            if st.button("Run Complete Analysis", type="primary"):

                with st.spinner(
                    "Running complete MLOps workflow. Please wait..."
                ):

                    # Step 1: Monitor drift and conditionally retrain.
                    retraining_result = run_uploaded_retraining(uploaded_file)

                    # Step 2: Predict using the current production model.
                    # This also loads a newly promoted model if promotion occurred.
                    prediction_results = generate_predictions(input_df)

                st.success("Complete MLOps analysis finished successfully.")

                st.divider()

                st.markdown("## 01 · Drift Monitoring & Retraining")

                show_retraining_result(retraining_result)

                st.divider()

                st.markdown("## 02 · Customer Churn Predictions")

                show_prediction_results(prediction_results)

        except Exception as exc:
            st.error(f"Complete analysis failed: {exc}")
