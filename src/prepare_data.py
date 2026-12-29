"""Découpe le jeu brut en D1 (70 % du train), D2 (100 % du train) et test fixe.
Le test est identique pour v1/v2/v3 : les métriques sont comparables."""
import argparse, pathlib
import pandas as pd
from sklearn.model_selection import train_test_split
from src.features import clean_dataset
from src.paths import safe_path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/telco_customer_churn.csv")
    p.add_argument("--out", default="data/processed")
    a = p.parse_args()
    df = clean_dataset(pd.read_csv(safe_path(a.raw)))
    train, test = train_test_split(df, test_size=0.2, random_state=42,
                                   stratify=df["Churn"])
    d1, _ = train_test_split(train, train_size=0.7, random_state=42,
                             stratify=train["Churn"])
    out = safe_path(a.out); out.mkdir(parents=True, exist_ok=True)
    d1.to_csv(out/"train_d1.csv", index=False)
    train.to_csv(out/"train_d2.csv", index=False)
    test.to_csv(out/"test.csv", index=False)
    print(f"D1={len(d1)} D2={len(train)} test={len(test)}")

if __name__ == "__main__":
    main()
