"""API de prédiction du churn : page web, /health, /predict, /model-card, /metrics."""
import json
import os
import pathlib
import time

import joblib
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from src.features import build_frame, validate_payload

MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.joblib")
METADATA_PATH = os.environ.get("METADATA_PATH", "models/metadata.json")

app = FastAPI(title="Prédiction du churn client")
model = joblib.load(MODEL_PATH)
metadata = json.loads(pathlib.Path(METADATA_PATH).read_text())

REQUESTS = Counter("http_requests_total", "Requêtes HTTP", ["method", "path", "status"])
LATENCY = Histogram("http_request_duration_seconds", "Latence HTTP", ["path"])
REJECTIONS = Counter("predict_rejections_total", "Entrées rejetées par /predict")


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    REQUESTS.labels(request.method, request.url.path, str(response.status_code)).inc()
    LATENCY.labels(request.url.path).observe(time.time() - start)
    return response


@app.get("/health")
def health():
    return {"status": "ok", "model_version": metadata["model_version"]}


@app.get("/model-card")
def model_card():
    return metadata


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
async def predict(request: Request):
    try:
        payload = await request.json()
    except Exception:
        payload = None
    try:
        clean = validate_payload(payload)
    except ValueError as exc:
        REJECTIONS.inc()
        return JSONResponse(status_code=422,
                            content={"error": str(exc),
                                     "model_version": metadata["model_version"]})
    proba = float(model.predict_proba(build_frame(clean))[0][1])
    return {"prediction": "churn" if proba >= 0.5 else "fidèle",
            "churn_probability": round(proba, 4),
            "model_version": metadata["model_version"]}


PAGE = """<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<title>Prédiction du churn client</title></head><body>
<h1>Prédiction du risque de départ client (churn)</h1>
<p>Chargé de rétention : décrivez le profil du client, le modèle renvoie
la probabilité de départ et sa version. Modèle en service : <b id="mv">…</b></p>
<form id="f">
<label>Ancienneté (mois) <input name="tenure" type="number" value="2"></label>
<label>Facture mensuelle ($) <input name="MonthlyCharges" type="number" step="0.01" value="95.5"></label>
<label>Total facturé ($) <input name="TotalCharges" type="number" step="0.01" value="191"></label>
<label>Senior (0/1) <input name="SeniorCitizen" type="number" value="0"></label>
<label>Contrat <select name="Contract"><option>Month-to-month</option>
<option>One year</option><option>Two year</option></select></label>
<label>Internet <select name="InternetService"><option>Fiber optic</option>
<option>DSL</option><option>No</option></select></label>
<label>Paiement <select name="PaymentMethod"><option>Electronic check</option>
<option>Mailed check</option><option>Bank transfer (automatic)</option>
<option>Credit card (automatic)</option></select></label>
<button type="submit">Prédire</button></form>
<pre id="out"></pre>
<script>
fetch('/health').then(r=>r.json()).then(d=>mv.textContent=d.model_version);
const defaults={Partner:'No',Dependents:'No',PhoneService:'Yes',MultipleLines:'No',
OnlineSecurity:'No',OnlineBackup:'No',DeviceProtection:'No',TechSupport:'No',
StreamingTV:'Yes',StreamingMovies:'Yes',PaperlessBilling:'Yes'};
f.onsubmit=async e=>{e.preventDefault();
 const data={...defaults,...Object.fromEntries(new FormData(f))};
 for(const k of ['tenure','SeniorCitizen'])data[k]=parseInt(data[k]);
 for(const k of ['MonthlyCharges','TotalCharges'])data[k]=parseFloat(data[k]);
 const r=await fetch('/predict',{method:'POST',
  headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
 out.textContent=JSON.stringify(await r.json(),null,2);};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE
