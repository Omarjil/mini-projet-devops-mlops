"""Validation et prétraitement des entrées du modèle de churn."""
import pandas as pd

NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = {
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"],
}
FEATURES = NUMERIC + list(CATEGORICAL)

def validate_payload(payload):
    """Retourne un dict propre ou lève ValueError avec un message explicite."""
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Entrée vide : fournissez le profil du client "
                         "(ancienneté, contrat, facture mensuelle, services).")
    missing = [f for f in FEATURES if f not in payload or payload[f] in ("", None)]
    if missing:
        raise ValueError("Champs manquants : " + ", ".join(missing) +
                         ". Complétez tous les champs du formulaire.")
    clean = {}
    try:
        clean["SeniorCitizen"] = int(payload["SeniorCitizen"])
        clean["tenure"] = int(payload["tenure"])
        clean["MonthlyCharges"] = float(payload["MonthlyCharges"])
        clean["TotalCharges"] = float(payload["TotalCharges"])
    except (TypeError, ValueError):
        raise ValueError("Valeurs numériques invalides : ancienneté en mois "
                         "et montants en dollars, sans texte.")
    if clean["SeniorCitizen"] not in (0, 1):
        raise ValueError("SeniorCitizen doit valoir 0 ou 1.")
    if not 0 <= clean["tenure"] <= 100:
        raise ValueError("tenure doit être entre 0 et 100 mois.")
    if clean["MonthlyCharges"] < 0 or clean["TotalCharges"] < 0:
        raise ValueError("Les montants ne peuvent pas être négatifs.")
    for field, allowed in CATEGORICAL.items():
        value = str(payload[field])
        if value not in allowed:
            raise ValueError(f"{field}='{value}' invalide. "
                             f"Valeurs acceptées : {', '.join(allowed)}.")
        clean[field] = value
    return clean

def build_frame(clean):
    return pd.DataFrame([{f: clean[f] for f in FEATURES}])

def clean_dataset(df):
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])
    return df
