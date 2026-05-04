# 🏛️ AI Model Governance & Risk Platform

An end-to-end ML system that trains credit default models and automatically governs, audits, and monitors them for regulatory compliance.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Serving-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

---

## 🏗️ Architecture

---

## 🚀 Quick Start

```bash
# Clone the repo
git clone https://github.com/anishvic/ai-governance-platform.git
cd ai-governance-platform

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python 01_ingest_data.py
python 02_clean_data.py
python 03_validate_data.py
python 04_feature_engineering.py
python 05_train_models.py
python 06_evaluate_models.py
python 07_governance.py
python 09_monitoring.py

# Launch dashboard
streamlit run 10_dashboard.py

# Launch API
python 08_serve_model.py
```

---

## 📊 Model Results

| Model | Accuracy | AUC |
|---|---|---|
| Logistic Regression | 84.5% | 0.6318 |
| Random Forest | 83.9% | 0.6387 ⭐ |
| XGBoost | 80.7% | 0.6037 |
| LightGBM | 82.9% | 0.6331 |

**Winner: Random Forest — AUC 0.6387**

---

## 🛡️ Governance Coverage

- ✅ SR 11-7 Model Risk Management — 100% compliant
- ✅ EU AI Act Risk Classification — High Risk tier identified
- ✅ Bias & Fairness Audit — Gender parity analysis
- ✅ SHAP Explainability — Feature importance for every prediction
- ✅ Data Drift Detection — Automated alerts when data shifts
- ✅ Audit Trail — Full JSON reports for every pipeline run

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| ML Training | Scikit-learn, XGBoost, LightGBM |
| Experiment Tracking | MLflow |
| Explainability | SHAP |
| Drift Detection | Custom statistical drift detection |
| API Serving | FastAPI + Uvicorn |
| Dashboard | Streamlit + Plotly |
| Compliance | SR 11-7, EU AI Act |

---

## 📁 Project Structure

---

## 👤 Author

**Anish** — Data Science Portfolio Project
