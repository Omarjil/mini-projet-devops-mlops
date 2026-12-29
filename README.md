# Mini-projet DevOps & MLOps — Prédiction du churn client

Application web qui prédit le risque de départ (churn) d'un client télécom
avec un `RandomForestClassifier`, livrée en continu sur Kubernetes (k3s)
hébergé sur une VM Azure provisionnée par Terraform.

- **Utilisateur** : chargé de rétention d'un opérateur télécom.
- **Entrée** : profil du client (ancienneté, contrat, facture mensuelle,
  services souscrits…) via le formulaire web ou `POST /predict`.
- **Sortie** : classe (`churn` / `fidèle`), probabilité de départ et
  `model_version`. Entrée vide/incompatible → erreur 422 explicite qui dit
  quoi corriger ; la requête valide suivante réussit.
- **Données** : IBM Telco Customer Churn (7 043 clients, 21 colonnes,
  cible `Churn`), source Kaggle/IBM. Séparation : test fixe 20 %,
  D1 = 70 % du train (v1), D2 = 100 % du train (v2/v3).
- **Modèle v1** (D1, config C1 `max_depth=5`) : F1 macro 0,696,
  accuracy 0,725, ROC-AUC 0,833 sur le test fixe (1 407 clients),
  entraînement < 1 s, artefact ~0,5 Mo, inférence instantanée.

## Application déployée

- **URL web** : http://9.205.253.147:30080 (formulaire de prédiction)
- **Santé** : `GET http://9.205.253.147:30080/health`
- **Exemple à essayer** : profil à risque (ancienneté 2 mois, fibre,
  95,5 $/mois, contrat mensuel, chèque électronique) → `churn`,
  probabilité ≈ 0,85, `model_version: v1`.
- **Grafana** : http://9.205.253.147:30300 · **Prometheus** :
  http://9.205.253.147:30090

## Prérequis

Python 3.12, Docker, kubectl, Terraform, un compte Azure (crédits
étudiants), un compte GitHub et SonarQube Cloud.

## Tester en local

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
curl -sL -o data/raw/telco_customer_churn.csv \
  https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
python -m src.prepare_data
python -m src.train --data data/processed/train_d1.csv \
  --model-version v1 --dataset-version D1
pytest -q --cov=src --cov=app
uvicorn app.main:app --port 8000   # page sur http://localhost:8000
```

Exemple à essayer :

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
 "SeniorCitizen":0,"tenure":2,"MonthlyCharges":95.5,"TotalCharges":191,
 "Partner":"No","Dependents":"No","PhoneService":"Yes","MultipleLines":"No",
 "InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No",
 "DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes",
 "StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes",
 "PaymentMethod":"Electronic check"}'
curl -s localhost:8000/model-card
```

## Construire et lancer avec Docker (+ Prometheus/Grafana)

```bash
cp .env.example .env   # renseigner GRAFANA_ADMIN_PASSWORD
docker compose up --build
# app :8000, Prometheus :9090, Grafana :3000
```

## Déployer sur Azure (Terraform + k3s)

```bash
cd terraform/azure
cp terraform.tfvars.example terraform.tfvars  # clé publique SSH
terraform init && terraform plan && terraform apply
terraform output app_url
# puis, sur la VM :
sudo k3s kubectl apply -f k8s/namespace.yaml
sudo k3s kubectl -n churn create secret generic churn-secrets \
  --from-literal=grafana-password='...'
sudo k3s kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml \
  -f k8s/monitoring.yaml
```

## Livraison continue

- Branches : `develop` (travail) → pull request → `main` (prod).
- À chaque PR : GitHub Actions lance tests unitaires du prétraitement,
  tests d'intégration API↔modèle, test de bout en bout de la page,
  couverture (seuil 80 %) et analyse SonarQube Cloud. Tout échec bloque.
- Fusion sur `main` : image construite, testée (smoke `/health`), poussée
  sur GHCR avec le tag du SHA du commit, déployée sur k3s, smoke test
  `/health` + `/predict` sur l'URL cloud.
- Secrets GitHub : `SONAR_TOKEN`, `AZURE_VM_HOST`, `AZURE_SSH_PRIVATE_KEY` ;
  variable `APP_URL`. Aucun secret dans Git (voir `.env.example`).

## Réentraînement automatisé (bonus CT)

Données versionnées avec DVC (`dvc.yaml`, `params.yaml`), expériences
suivies dans MLflow. Le workflow `ct.yml` se déclenche sur `main` quand
`data/**`, `config/train.json`, `params.yaml` ou le code du modèle
change — pas pour un README seul.

- Scénario A : D1→D2, config C1 conservée → modèle v2.
- Scénario B : D2 conservé, config C1→C2 (`max_depth` 5→8) → modèle v3.
- Règle de promotion fixée à l'avance (`src/promote.py`) : F1 macro
  ≥ 0,65 et ≥ version en service − 0,01, sinon le candidat est refusé,
  conservé dans MLflow, et la version stable reste en ligne.
- `GET /model-card` expose les métadonnées de l'artefact chargé ;
  `model_version` y est identique à celui de `POST /predict`.

## Monitoring (bonus)

Prometheus scrape `/metrics` (volume, latence, erreurs, rejets),
Grafana visualise, alerte `TropEntreesRejetees` : 5 entrées rejetées
en 1 minute (`monitoring/alerts.yml`).

## Revenir à la version précédente

```bash
sudo k3s kubectl -n churn rollout undo deployment/churn-api
# ou cibler une image précise :
sudo k3s kubectl -n churn set image deployment/churn-api \
  api=ghcr.io/omarjil/mini-projet-devops-mlops:<sha-precedent>
curl -s <APP_URL>/model-card   # vérifier la version servie
```

## Supprimer les ressources (après évaluation)

```bash
cd terraform/azure && terraform destroy
```

## Architecture

Voir `docs/architecture.md` (chemin d'une requête et d'une livraison,
emplacement de l'image, des poids, des paramètres et des secrets).

> Note : la clé SSH de déploiement a été renouvelée le 29 décembre 2026 ; le secret GitHub `AZURE_SSH_PRIVATE_KEY` contient la nouvelle clé.
