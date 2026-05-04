from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import os 
import logging 
import joblib

logging.basicConfig(
    level = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(message)s "
)

log = logging.getLogger(__name__)

def load_prepared_data():
    df = pd.read_csv("data/processed/credit_data_clean.csv")
    X = df.drop(columns=["target", "customer_id"])
    y = df["target"]
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    log.info(f"Data ready — Train: {len(X_train)} rows, Test: {len(X_test)} rows")
    return X_train, X_test, y_train, y_test

def get_models():
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
        "LightGBM": LGBMClassifier(random_state=42, verbose=-1)
    }
    return models

def train_models(X_train, X_test, y_train, y_test, models):
    mlflow.set_experiment("ai-governance-platform")
    results = {}

    for name, model in models.items():
        log.info(f"Training {name}...")

        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            accuracy = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob)

            mlflow.log_param("model_name", name)
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("auc", auc)
            mlflow.sklearn.log_model(model, name)

            os.makedirs("models", exist_ok=True)
            joblib.dump(model, f"models/{name.replace(' ', '_')}.pkl")

            results[name] = {
                "accuracy": accuracy,
                "auc": auc
            }

            log.info(f"{name} — Accuracy: {accuracy:.4f}, AUC: {auc:.4f}")

    return results

if __name__ == "__main__":
    log.info("Starting model training...")
    X_train, X_test, y_train, y_test = load_prepared_data()
    models = get_models()
    results = train_models(X_train, X_test, y_train, y_test, models)
    log.info("Done!")