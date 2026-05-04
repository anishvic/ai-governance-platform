import pandas as pd
import numpy as np
import os
import logging
import joblib
import json
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)


def load_data_and_models():
    df = pd.read_csv("data/processed/credit_data_clean.csv")
    X = df.drop(columns=["target", "customer_id"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model_files = {
        "Logistic Regression": "models/Logistic_Regression.pkl",
        "Random Forest":       "models/Random_Forest.pkl",
        "XGBoost":             "models/XGBoost.pkl",
        "LightGBM":            "models/LightGBM.pkl"
    }

    models = {}
    for name, path in model_files.items():
        models[name] = joblib.load(path)
        log.info(f"Loaded: {name}")

    return X_test, y_test, models


def evaluate_all(X_test, y_test, models):
    results = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        results[name] = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "auc":      round(roc_auc_score(y_test, y_prob), 4),
        }
        log.info(f"{name} — Accuracy: {results[name]['accuracy']}, AUC: {results[name]['auc']}")

    return results


def pick_best_model(results):
    best = max(results, key=lambda x: results[x]["auc"])
    log.info(f"Best model: {best} — AUC: {results[best]['auc']}")
    return best


def save_evaluation_report(results, best_model):
    os.makedirs("data/validated", exist_ok=True)
    report = {
        "best_model": best_model,
        "results": results
    }
    filepath = "data/validated/evaluation_report.json"
    with open(filepath, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"Evaluation report saved to: {filepath}")


if __name__ == "__main__":
    log.info("Starting model evaluation...")
    X_test, y_test, models = load_data_and_models()
    results = evaluate_all(X_test, y_test, models)
    best_model = pick_best_model(results)
    save_evaluation_report(results, best_model)
    log.info("Done!")