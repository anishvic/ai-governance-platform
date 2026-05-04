import pandas as pd
import numpy as np
import os 
import logging 
import json

logging.basicConfig(
    level = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger(__name__)

def load_data():
    filepath = "data/processed/credit_data_clean.csv"
    df = pd.read_csv(filepath)
    log.info(f"Data loaded {len(df)} rows and {df.shape[1]} columns")
    return df 

class DataValidator:
    def __init__(self, df):
        self.df = df
        self.passed = 0
        self.failed = 0
        self.results = []

    def check(self, name, condition, detail):
        if condition:
            self.passed += 1
            status = "PASS"
        else:
            self.failed += 1
            status = "FAIL"
        self.results.append({
            "check": name,
            "status": status,
            "detail": detail
        })
        log.info(f"{status} | {name} | {detail}")

    def run_all_checks(self):
        df = self.df
        self.check(
            "No missing values",
            df.isnull().sum().sum() == 0,
            f"{df.isnull().sum().sum()} missing values found"
        )
        self.check(
            "Minimum row count",
            len(df) >= 1000,
            f"{len(df)} rows found"
        )
        self.check(
            "Age in valid range",
            df["age"].between(18, 100).all(),
            f"Min age: {df['age'].min()}, Max age: {df['age'].max()}"
        )
        self.check(
            "Credit limit positive",
            (df["credit_limit"] > 0).all(),
            f"Min credit limit: {df['credit_limit'].min()}"
        )
        self.check(
            "Target is binary",
            df["target"].isin([0, 1]).all(),
            f"Unique values: {df['target'].unique().tolist()}"
        )
        self.check(
            "Default rate realistic",
            0.05 <= df["target"].mean() <= 0.50,
            f"Default rate: {df['target'].mean():.2%}"
        )

    def save_report(self):
        os.makedirs("data/validated", exist_ok=True)
        total = self.passed + self.failed
        score = (self.passed / total) * 100
        report = {
            "total_checks": total,
            "passed": self.passed,
            "failed": self.failed,
            "score": score,
            "results": self.results
        }
        filepath = "data/validated/validation_report.json"
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2)
        log.info(f"Validation score: {score:.0f}%")
        log.info(f"Report saved to: {filepath}")
        return score
    
if __name__ == "__main__":
    log.info("Starting validation...")
    df = load_data()
    validator = DataValidator(df)
    validator.run_all_checks()
    validator.save_report()
    log.info("Done!")