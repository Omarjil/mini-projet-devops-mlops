from fastapi.testclient import TestClient
from app.main import app
from tests.conftest import VALID

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

def test_predict_valid_returns_version():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["model_version"]

def test_predict_invalid_then_valid():
    r = client.post("/predict", json={})
    assert r.status_code == 422 and "error" in r.json()
    assert client.post("/predict", json=VALID).status_code == 200

def test_model_card_matches_predict_version():
    card = client.get("/model-card").json()
    pred = client.post("/predict", json=VALID).json()
    assert card["model_version"] == pred["model_version"]
    assert card["architecture"] == "RandomForestClassifier"

def test_metrics_exposed():
    r = client.get("/metrics")
    assert r.status_code == 200 and "http_requests_total" in r.text
