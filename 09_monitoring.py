import pandas as pd
import numpy as np
import os
import json
import logging
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)


def load_reference_data():
    df = pd.read_csv("data/processed/credit_data_clean.csv")
    X = df.drop(columns=["target", "customer_id"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    log.info(f"Reference data loaded — {len(X_train)} rows")
    return X_train, X_test, y_train, y_test


def generate_new_data(X_reference):
    """
    Simulate new incoming data with drift.
    In real life this would be today's transactions.
    We inject drift by shifting age and bill_amount.
    """
    np.random.seed(99)
    n = 500
    new_data = pd.DataFrame({
        "age":          np.random.randint(40, 80, n),
        "gender":       np.random.choice([1, 2], n),
        "credit_limit": np.random.choice([10000, 20000, 50000], n),
        "education":    np.random.choice([1, 2, 3, 4], n),
        "marriage":     np.random.choice([1, 2, 3], n),
        "pay_status":   np.random.choice([-1, 0, 1, 2, 3], n),
        "bill_amount":  np.random.randint(30000, 80000, n),
        "pay_amount":   np.random.randint(0, 5000, n),
    })
    log.info(f"New incoming data generated — {len(new_data)} rows")
    return new_data


def detect_drift(reference_data, new_data):
    log.info("Running drift detection...")
    drift_results = {}

    for col in reference_data.columns:
        ref_mean = reference_data[col].mean()
        new_mean = new_data[col].mean()

        if ref_mean == 0:
            shift = 0
        else:
            shift = abs(new_mean - ref_mean) / abs(ref_mean)

        drifted = bool(shift > 0.20)
        drift_results[col] = {
            "reference_mean": round(float(ref_mean), 4),
            "new_mean":       round(float(new_mean), 4),
            "shift_pct":      round(float(shift * 100), 2),
            "drifted":        drifted
        }

        status = "DRIFT DETECTED" if drifted else "OK"
        log.info(f"{col:15} | Ref: {ref_mean:10.2f} | New: {new_mean:10.2f} | Shift: {shift*100:.1f}% | {status}")

    return drift_results


def check_model_performance(X_test, y_test):
    model = joblib.load("models/Random_Forest.pkl")
    scaler = StandardScaler()
    X_test_scaled = scaler.fit_transform(X_test)
    y_pred = model.predict(X_test_scaled)
    accuracy = (y_pred == y_test).mean()
    log.info(f"Current model accuracy: {accuracy:.4f}")
    performance_ok = bool(accuracy >= 0.75)
    log.info(f"Performance status: {'OK' if performance_ok else 'DEGRADED'}")
    return round(float(accuracy), 4), performance_ok


def save_monitoring_report(drift_results, accuracy, performance_ok):
    os.makedirs("data/validated", exist_ok=True)

    drifted_features = [
        col for col, result in drift_results.items()
        if result["drifted"]
    ]

    report = {
        "current_accuracy":  accuracy,
        "performance_ok":    bool(performance_ok),
        "drifted_features":  drifted_features,
        "drift_details":     drift_results,
        "alert":             bool(len(drifted_features) > 0)
    }

    filepath = "data/validated/monitoring_report.json"
    with open(filepath, "w") as f:
        json.dump(report, f, indent=2)

    if len(drifted_features) > 0:
        log.info(f"ALERT — Drift detected in: {drifted_features}")
        log.info("Recommendation: retrain model with new data")
    else:
        log.info("No drift detected — model is healthy")

    log.info(f"Monitoring report saved to: {filepath}")
    return report


if __name__ == "__main__":
    log.info("Starting monitoring...")
    X_train, X_test, y_train, y_test = load_reference_data()
    new_data = generate_new_data(X_train)
    drift_results = detect_drift(X_train, new_data)
    accuracy, performance_ok = check_model_performance(X_test, y_test)
    report = save_monitoring_report(drift_results, accuracy, performance_ok)
    log.info("Done!")