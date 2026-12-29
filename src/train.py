"""Entraîne le RandomForest, évalue sur le test fixe, écrit modèle + métadonnées.
Journalise dans MLflow si installé (bonus CT), sinon run_id local déterministe."""
import argparse, hashlib, json, os, pathlib, subprocess, time
import joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from src.features import CATEGORICAL, FEATURES, NUMERIC, clean_dataset
from src.paths import safe_path

def git_commit():
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--test-data", default="data/processed/test.csv")
    p.add_argument("--config", default="config/train.json")
    p.add_argument("--model-version", required=True)
    p.add_argument("--dataset-version", required=True)
    p.add_argument("--output-dir", default="models")
    a = p.parse_args()
    cfg = json.loads(safe_path(a.config).read_text())
    train = clean_dataset(pd.read_csv(safe_path(a.data)))
    test = clean_dataset(pd.read_csv(safe_path(a.test_data)))
    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL))])
    model = Pipeline([("pre", pre),
                      ("clf", RandomForestClassifier(**cfg["params"]))])
    t0 = time.time()
    model.fit(train[FEATURES], (train["Churn"] == "Yes").astype(int))
    train_seconds = round(time.time() - t0, 3)
    y = (test["Churn"] == "Yes").astype(int)
    proba = model.predict_proba(test[FEATURES])[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {"f1_macro": round(float(f1_score(y, pred, average="macro")), 4),
               "accuracy": round(float(accuracy_score(y, pred)), 4),
               "roc_auc": round(float(roc_auc_score(y, proba)), 4)}
    dvc_hash = hashlib.sha256(safe_path(a.data).read_bytes()).hexdigest()
    run_id = f"local-{dvc_hash[:12]}"
    try:
        import mlflow
        mlflow.set_experiment("churn-rf")
        with mlflow.start_run() as run:
            mlflow.log_params(cfg["params"])
            mlflow.log_metrics(metrics)
            mlflow.set_tags({"model_version": a.model_version,
                             "dataset_version": a.dataset_version,
                             "config": cfg["config"]})
            run_id = run.info.run_id
    except ImportError:
        pass
    out = safe_path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out/"model.joblib")
    meta = {"model_version": a.model_version,
            "architecture": "RandomForestClassifier",
            "config": cfg["config"], "params": cfg["params"],
            "dataset_version": a.dataset_version, "dvc_hash": dvc_hash,
            "git_commit": git_commit(), "mlflow_run_id": run_id,
            "metrics": metrics, "train_rows": int(len(train)),
            "test_rows": int(len(test)), "train_seconds": train_seconds}
    (out/"metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
