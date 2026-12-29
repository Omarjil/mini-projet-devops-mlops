from fastapi.testclient import TestClient
from app.main import app
from tests.conftest import VALID

client = TestClient(app)

def test_page_loads_with_form():
    r = client.get("/")
    assert r.status_code == 200
    assert "Prédiction du risque de départ" in r.text
    assert 'id="f"' in r.text

def test_page_flow_prediction_visible():
    assert client.get("/").status_code == 200
    r = client.post("/predict", json=VALID)
    assert r.json()["prediction"] in ("churn", "fidèle")
