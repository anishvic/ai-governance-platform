import pandas as pd
import numpy as np
import os
import logging 

logging.basicConfig(
    level = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)


# random data generator 
def generate_data():
    np.random.seed(42)
    n = 5000
    df = pd.DataFrame({
        "customer_id" : range(1, n+1),
        "age" : np.random.randint(21,75,n),
        "gender" : np.random.choice([1,2], n),
        "credit_limit" : np.random.choice([10000, 20000, 50000, 100000, 200000], n),
        "education" : np.random.choice([1,2,3,4], n),
        "marriage" : np.random.choice([1,2,3], n),
        "pay_status": np.random.choice([-1, 0, 1, 2, 3], n),
        "bill_amount": np.random.randint(0, 50000, n),
        "pay_amount": np.random.randint(0, 20000, n),
    })

    default_prob = (
        0.05
        + 0.15 * (df["pay_status"] > 0).astype(int)
        + 0.10 * (df["credit_limit"] < 20000).astype(int)
    )

    df["target"] = np.random.binomial(1,default_prob)

    return df

# save function 
def save_data(df):
    os.makedirs("data/raw", exist_ok=True)
    filepath = "data/raw/credit_data.csv"
    df.to_csv(filepath, index=False)
    log.info(f"Data saved to: {filepath}")
    return filepath

if __name__ == "__main__":
    log.info("Start data ingestion...")
    df = generate_data()
    log.info(f"Data generated - {len(df)} rows, {df.shape[1]} columns")
    log.info(f"Default rate: {df['target'].mean():.2%}")
    filepath = save_data(df)
    print(df.head())
    log.info("Done!")