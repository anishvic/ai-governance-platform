import pandas as pd
import numpy as np
import os 
import logging 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

logging.basicConfig(
    level = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger(__name__)

def load_data():
    filepath = "data/processed/credit_data_clean.csv"
    df = pd.read_csv(filepath)
    log.info(f"Data Loaded!, rows - {len(df)} and columns - {df.shape[1]}")
    return df 

def prepare_features(df):
    X = df.drop(columns = ["target", "customer_id"])
    y = df["target"]
    log.info(f"Features : {X.columns.tolist()}")
    log.info(f"Target Columns : {y.value_counts().to_dict()}")
    return X, y

def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )
    log.info(f"Training set: {len(X_train)} rows")
    log.info(f"Testing set: {len(X_test)} rows")
    return X_train, X_test, y_train, y_test

def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    log.info("Features scaled and scaler saved")
    return X_train_scaled, X_test_scaled

if __name__ == "__main__":
    log.info("Starting feature engineering...")
    df = load_data()
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)
    log.info("Done!")
