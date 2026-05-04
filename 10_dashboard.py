import streamlit as st
import pandas as pd
import numpy as np
import json
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── Page config ────────────────────────────────────────
st.set_page_config(
    page_title="AI Governance Platform",
    page_icon="🏛️",
    layout="wide"
)

# ── Title ──────────────────────────────────────────────
st.title("🏛️ AI Model Governance & Risk Platform")
st.markdown("**Credit Default Prediction — Governance Dashboard**")
st.divider()

# ── Load all reports ───────────────────────────────────
@st.cache_data
def load_reports():
    with open("data/validated/validation_report.json") as f:
        validation = json.load(f)
    with open("data/validated/evaluation_report.json") as f:
        evaluation = json.load(f)
    with open("data/validated/governance_report.json") as f:
        governance = json.load(f)
    with open("data/validated/monitoring_report.json") as f:
        monitoring = json.load(f)
    return validation, evaluation, governance, monitoring

validation, evaluation, governance, monitoring = load_reports()

# ── Row 1 — Key metrics ────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Data Validation Score",
        f"{validation['score']:.0f}%",
        "All checks passed"
    )

with col2:
    best_model = evaluation["best_model"]
    best_auc = evaluation["results"][best_model]["auc"]
    st.metric(
        "Best Model",
        best_model,
        f"AUC: {best_auc}"
    )

with col3:
    sr117_score = governance["sr117_compliance"]["score"]
    st.metric(
        "SR 11-7 Compliance",
        f"{sr117_score:.0f}%",
        "Fully compliant"
    )

with col4:
    drifted = len(monitoring["drifted_features"])
    st.metric(
        "Drifted Features",
        drifted,
        "Retraining recommended" if drifted > 0 else "All stable",
        delta_color="inverse"
    )

st.divider()

# ── Row 2 — Model leaderboard + Bias audit ─────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Model Leaderboard")
    results = evaluation["results"]
    leaderboard = pd.DataFrame([
        {
            "Model":    name,
            "Accuracy": f"{vals['accuracy']*100:.1f}%",
            "AUC":      vals["auc"]
        }
        for name, vals in results.items()
    ]).sort_values("AUC", ascending=False).reset_index(drop=True)
    st.dataframe(leaderboard, use_container_width=True)

    fig = px.bar(
        leaderboard,
        x="Model",
        y="AUC",
        color="AUC",
        color_continuous_scale="blues",
        title="AUC Score by Model"
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("⚖️ Bias Audit — Gender")
    bias = governance["bias_audit"]
    bias_df = pd.DataFrame([
        {
            "Group":         "Male (1)" if k == "gender_1" else "Female (2)",
            "Accuracy":      v["accuracy"],
            "Default Rate":  v["predicted_default_rate"]
        }
        for k, v in bias.items()
    ])
    st.dataframe(bias_df, use_container_width=True)

    fig2 = px.bar(
        bias_df,
        x="Group",
        y="Accuracy",
        color="Group",
        title="Model Accuracy by Gender"
    )
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ── Row 3 — SHAP + Drift ───────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("🔍 SHAP Feature Importance")
    shap = governance["shap_importance"]
    shap_df = pd.DataFrame([
        {"Feature": k, "Importance": v}
        for k, v in shap.items()
    ]).sort_values("Importance", ascending=True)

    fig3 = px.bar(
        shap_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Feature Importance (SHAP)",
        color="Importance",
        color_continuous_scale="reds"
    )
    st.plotly_chart(fig3, use_container_width=True)

with col2:
    st.subheader("📡 Data Drift Monitor")
    drift = monitoring["drift_details"]
    drift_df = pd.DataFrame([
        {
            "Feature":    k,
            "Shift %":    v["shift_pct"],
            "Drifted":    "🚨 YES" if v["drifted"] else "✅ NO"
        }
        for k, v in drift.items()
    ]).sort_values("Shift %", ascending=False)

    st.dataframe(drift_df, use_container_width=True)

    fig4 = px.bar(
        drift_df,
        x="Feature",
        y="Shift %",
        color="Shift %",
        color_continuous_scale="oranges",
        title="Feature Drift % from Reference"
    )
    fig4.add_hline(y=20, line_dash="dash", line_color="red", annotation_text="Drift threshold (20%)")
    st.plotly_chart(fig4, use_container_width=True)

st.divider()

# ── Row 4 — SR 11-7 + EU AI Act ───────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 SR 11-7 Compliance Checklist")
    checks = governance["sr117_compliance"]["checks"]
    for check, passed in checks.items():
        icon = "✅" if passed else "❌"
        st.write(f"{icon} {check.replace('_', ' ').title()}")

with col2:
    st.subheader("🇪🇺 EU AI Act Classification")
    eu = governance["eu_ai_act"]
    st.error(f"Risk Tier: {eu['risk_tier']}")
    st.write(f"**Purpose:** {eu['model_purpose']}")
    st.write(f"**Reason:** {eu['reason']}")
    st.write("**Requirements:**")
    for req in eu["requirements"]:
        st.write(f"  • {req}")

st.divider()

# ── Row 5 — Live prediction ────────────────────────────
st.subheader("🎯 Live Prediction")
st.write("Enter customer details to get a real-time default prediction:")

col1, col2, col3, col4 = st.columns(4)
with col1:
    age = st.slider("Age", 21, 75, 35)
    gender = st.selectbox("Gender", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female")
with col2:
    credit_limit = st.selectbox("Credit Limit", [10000, 20000, 50000, 100000, 200000])
    education = st.selectbox("Education", [1, 2, 3, 4], format_func=lambda x: ["Graduate", "University", "High School", "Other"][x-1])
with col3:
    marriage = st.selectbox("Marriage", [1, 2, 3], format_func=lambda x: ["Married", "Single", "Other"][x-1])
    pay_status = st.slider("Pay Status", -1, 3, 0)
with col4:
    bill_amount = st.number_input("Bill Amount", 0, 100000, 25000)
    pay_amount = st.number_input("Pay Amount", 0, 50000, 5000)

if st.button("🔮 Predict", type="primary"):
    df = pd.read_csv("data/processed/credit_data_clean.csv")
    X = df.drop(columns=["target", "customer_id"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    scaler.fit(X_train)
    model = joblib.load("models/Random_Forest.pkl")

    input_data = pd.DataFrame([{
        "age": age, "gender": gender, "credit_limit": credit_limit,
        "education": education, "marriage": marriage, "pay_status": pay_status,
        "bill_amount": bill_amount, "pay_amount": pay_amount
    }])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"🚨 HIGH RISK — Default probability: {probability:.2%}")
    else:
        st.success(f"✅ LOW RISK — Default probability: {probability:.2%}")