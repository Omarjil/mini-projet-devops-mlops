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
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prédiction du churn client</title>
<style>
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:#eef2f7;color:#1c2733}
header{background:linear-gradient(120deg,#123c6e,#1b6ca8);color:#fff;padding:34px 20px 28px}
.wrap{max-width:1080px;margin:0 auto;padding:0 18px}
header h1{margin:0 0 8px;font-size:clamp(24px,4vw,36px)}
header p{margin:0;opacity:.92;max-width:720px;line-height:1.5}
.chip{display:inline-block;margin-top:14px;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.45);padding:5px 12px;border-radius:999px;font-size:14px}
main{padding:26px 0 40px}
.grid{display:grid;grid-template-columns:1fr 340px;gap:20px;align-items:start}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.card{background:#fff;border-radius:14px;box-shadow:0 4px 18px rgba(18,60,110,.10);padding:20px 22px;margin-bottom:20px}
.card h2{margin:0 0 4px;font-size:18px;color:#123c6e}
.card .hint{margin:0 0 16px;color:#5b6b7a;font-size:14px}
.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}
label{display:block;font-size:14px;font-weight:600;color:#33475c}
input,select{width:100%;margin-top:6px;padding:10px 12px;border:1px solid #c4d2e0;border-radius:9px;font-size:15px;background:#fbfdff}
input:focus,select:focus{outline:2px solid #1b6ca8;border-color:#1b6ca8}
.actions{display:flex;gap:12px;flex-wrap:wrap;margin-top:4px}
button{border:0;border-radius:10px;padding:13px 22px;font-size:16px;font-weight:700;cursor:pointer}
.primary{background:#1b6ca8;color:#fff}.primary:hover{background:#155a8c}
.ghost{background:#e4edf6;color:#123c6e}.ghost:hover{background:#d3e2f1}
.result{position:sticky;top:18px;text-align:center}
.badge{display:inline-block;padding:6px 16px;border-radius:999px;font-weight:800;font-size:15px;background:#e4edf6;color:#123c6e}
.badge.risk{background:#fde3e3;color:#a11}.badge.safe{background:#dff3e4;color:#14632e}
.proba{font-size:52px;font-weight:800;margin:14px 0 2px;color:#123c6e}
.gauge{height:16px;background:#e4edf6;border-radius:999px;overflow:hidden;margin:14px 0 8px}
.gauge div{height:100%;width:0;background:linear-gradient(90deg,#2e9e5b,#e8b93c,#d64545);transition:width .5s}
.muted{color:#5b6b7a;font-size:14px;line-height:1.5}
pre{text-align:left;background:#0f2233;color:#cfe8ff;border-radius:10px;padding:14px;overflow:auto;font-size:13px;min-height:74px}
footer{color:#5b6b7a;font-size:13px;text-align:center;padding:0 18px 28px}
</style></head><body>
<header><div class="wrap">
<h1>Prédiction du risque de départ client (churn)</h1>
<p>Chargé de rétention : décrivez le profil du client, le modèle renvoie la probabilité de départ et sa version.</p>
<span class="chip">Modèle en service : <b id="mv">…</b></span>
</div></header>
<main><div class="wrap"><div class="grid">
<form id="f">
<section class="card"><h2>1 · Profil du client</h2><p class="hint">Ancienneté et situation personnelle.</p>
<div class="fields">
<label>Ancienneté (mois)<input name="tenure" type="number" min="0" max="100" value="2" required></label>
<label>Senior (0 = non, 1 = oui)<select name="SeniorCitizen"><option value="0">Non</option><option value="1">Oui</option></select></label>
<label>Partenaire<select name="Partner"><option value="No">Non</option><option value="Yes">Oui</option></select></label>
<label>Personnes à charge<select name="Dependents"><option value="No">Non</option><option value="Yes">Oui</option></select></label>
</div></section>
<section class="card"><h2>2 · Contrat et facturation</h2><p class="hint">Engagement, montants et mode de paiement.</p>
<div class="fields">
<label>Type de contrat<select name="Contract"><option>Month-to-month</option><option>One year</option><option>Two year</option></select></label>
<label>Facture mensuelle ($)<input name="MonthlyCharges" type="number" step="0.01" min="0" value="95.5" required></label>
<label>Total facturé ($)<input name="TotalCharges" type="number" step="0.01" min="0" value="191" required></label>
<label>Facturation électronique<select name="PaperlessBilling"><option value="Yes">Oui</option><option value="No">Non</option></select></label>
<label>Mode de paiement<select name="PaymentMethod"><option>Electronic check</option><option>Mailed check</option><option>Bank transfer (automatic)</option><option>Credit card (automatic)</option></select></label>
</div></section>
<section class="card"><h2>3 · Services souscrits</h2><p class="hint">Téléphonie, internet et options.</p>
<div class="fields">
<label>Téléphone<select name="PhoneService"><option value="Yes">Oui</option><option value="No">Non</option></select></label>
<label>Lignes multiples<select name="MultipleLines"><option value="No">Non</option><option value="Yes">Oui</option><option>No phone service</option></select></label>
<label>Internet<select name="InternetService"><option>Fiber optic</option><option>DSL</option><option>No</option></select></label>
<label>Sécurité en ligne<select name="OnlineSecurity"><option value="No">Non</option><option value="Yes">Oui</option><option>No internet service</option></select></label>
<label>Sauvegarde en ligne<select name="OnlineBackup"><option value="No">Non</option><option value="Yes">Oui</option><option>No internet service</option></select></label>
<label>Protection des appareils<select name="DeviceProtection"><option value="No">Non</option><option value="Yes">Oui</option><option>No internet service</option></select></label>
<label>Support technique<select name="TechSupport"><option value="No">Non</option><option value="Yes">Oui</option><option>No internet service</option></select></label>
<label>Streaming TV<select name="StreamingTV"><option value="Yes">Oui</option><option value="No">Non</option><option>No internet service</option></select></label>
<label>Streaming films<select name="StreamingMovies"><option value="Yes">Oui</option><option value="No">Non</option><option>No internet service</option></select></label>
</div></section>
<div class="actions">
<button class="primary" type="submit">Prédire le risque</button>
<button class="ghost" type="button" id="exRisk">Exemple : client à risque</button>
<button class="ghost" type="button" id="exSafe">Exemple : client fidèle</button>
</div>
</form>
<aside class="card result"><h2>Résultat</h2>
<p><span class="badge" id="badge">En attente de prédiction</span></p>
<div class="proba" id="proba">—</div>
<div class="muted">probabilité de départ</div>
<div class="gauge"><div id="bar"></div></div>
<p class="muted" id="advice">Remplissez le profil puis lancez la prédiction.</p>
<pre id="out">{ }</pre>
</aside>
</div></div></main>
<footer>Mini-projet DevOps &amp; MLOps — Omar Jilal · API : /health · /predict · /model-card · /metrics</footer>
<script>
fetch('/health').then(r=>r.json()).then(d=>mv.textContent=d.model_version);
function setForm(v){for(const k in v){const el=f.elements[k];if(el)el.value=v[k];}}
exRisk.onclick=()=>setForm({tenure:2,SeniorCitizen:1,Partner:'No',Dependents:'No',Contract:'Month-to-month',MonthlyCharges:100,TotalCharges:199,PaperlessBilling:'Yes',PaymentMethod:'Electronic check',PhoneService:'Yes',MultipleLines:'No',InternetService:'Fiber optic',OnlineSecurity:'No',OnlineBackup:'No',DeviceProtection:'No',TechSupport:'No',StreamingTV:'Yes',StreamingMovies:'Yes'});
exSafe.onclick=()=>setForm({tenure:72,SeniorCitizen:0,Partner:'Yes',Dependents:'Yes',Contract:'Two year',MonthlyCharges:45,TotalCharges:3200,PaperlessBilling:'No',PaymentMethod:'Credit card (automatic)',PhoneService:'Yes',MultipleLines:'Yes',InternetService:'DSL',OnlineSecurity:'Yes',OnlineBackup:'Yes',DeviceProtection:'Yes',TechSupport:'Yes',StreamingTV:'No',StreamingMovies:'No'});
f.onsubmit=async e=>{e.preventDefault();
 const data=Object.fromEntries(new FormData(f));
 for(const k of ['tenure','SeniorCitizen'])data[k]=parseInt(data[k]);
 for(const k of ['MonthlyCharges','TotalCharges'])data[k]=parseFloat(data[k]);
 const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
 const d=await r.json(); out.textContent=JSON.stringify(d,null,2);
 if(r.ok){const p=Math.round(d.churn_probability*100);
  proba.textContent=p+' %'; bar.style.width=p+'%';
  const risk=d.prediction==='churn';
  badge.textContent=risk?'Risque de départ élevé':'Client probablement fidèle';
  badge.className='badge '+(risk?'risk':'safe');
  advice.textContent=risk?'Action conseillée : contact de rétention prioritaire, offre de fidélisation.':'Action conseillée : suivi habituel, aucune alerte.';
 }else{badge.textContent='Entrée rejetée ('+r.status+')';badge.className='badge risk';
  proba.textContent='—';bar.style.width='0';advice.textContent=d.error||'Vérifiez les champs du formulaire.';}};
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE
