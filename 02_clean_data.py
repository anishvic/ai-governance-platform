import pandas as pd
import numpy as np
import os 
import logging

logging.basicConfig(
    level = logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)

def load_data():
    filepath = "data/raw/credit_data.csv"
    df = pd.read_csv(filepath)
    log.info(f"Data loaded — {len(df)} rows, {df.shape[1]} columns")
    return df

def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    removed = before - after
    log.info(f"Removed rows {removed}")
    return df

def fix_invalid_values(df):
    before = len(df)
    df = df[df['age'] > 0]
    df = df[df['credit_limit'] > 0]
    df = df[df['bill_amount'] >= 0]
    df = df[df['pay_amount'] >= 0]
    after = len(df)
    log.info(f"Invalid removed rows {before - after}")
    return df 

def fix_data_types(df):
    df["customer_id"] = df["customer_id"].astype(int)
    df["age"] = df["age"].astype(int)
    df["gender"] = df["gender"].astype(int)
    df["education"] = df["education"].astype(int)
    df["marriage"] = df["marriage"].astype(int)
    df["target"] = df["target"].astype(int)
    log.info("Data types fixed")
    return df

def save_clean_data(df):
    os.makedirs("data/processed", exist_ok=True)
    filepath = "data/processed/credit_data_clean.csv"
    df.to_csv(filepath, index=False)
    log.info(f"Clean data saved to: {filepath}")
    return filepath

if __name__ == "__main__":
    log.info("Start cleaning data")
    df = load_data()
    df = remove_duplicates(df)
    df = fix_invalid_values(df)
    df = fix_data_types(df)
    filepath = save_clean_data(df)
    print(df.head())
    log.info("Done!")

