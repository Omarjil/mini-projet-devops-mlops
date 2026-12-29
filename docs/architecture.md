# Architecture et choix techniques

## Chemin d'une requête

```mermaid
flowchart LR
  B[Navigateur] -->|HTTP :30080| S[Service NodePort churn-api]
  S --> P1[Pod FastAPI replica 1]
  S --> P2[Pod FastAPI replica 2]
  P1 --> M[RandomForest chargé en mémoire<br/>models/model.joblib + metadata.json]
  PR[Prometheus :30090] -->|scrape /metrics| S
  G[Grafana :30300] --> PR
```

Routes : `GET /` page formulaire, `POST /predict` prédiction + version,
`GET /health` sondes readiness/liveness, `GET /model-card` métadonnées
de l'artefact chargé, `GET /metrics` Prometheus.

## Chemin d'une livraison

```mermaid
flowchart LR
  D[Branche develop] --> PR[Pull request]
  PR --> CI[GitHub Actions CI<br/>tests unitaires + intégration + e2e<br/>couverture + SonarQube Cloud]
  CI -->|checks verts| MAIN[Branche main]
  MAIN --> CD[CD : build image tag SHA<br/>smoke test, push GHCR]
  CD --> K[k3s sur VM Azure<br/>rollout Deployment]
  K --> SM[Smoke test URL cloud<br/>/health + /predict]
  MAIN -->|data/config/code modèle| CT[CT : DVC + entraînement<br/>MLflow + règle de promotion]
  CT -->|promu| CD
  CT -->|refusé| KEEP[Version stable conservée]
```

## Où se trouvent les éléments

| Élément | Emplacement |
|---|---|
| Image | GHCR `ghcr.io/omarjil/mini-projet-devops-mlops:<sha>` |
| Poids du modèle | `models/model.joblib` embarqué dans l'image |
| Métadonnées / fiche | `models/metadata.json`, exposée par `/model-card` |
| Paramètres d'entraînement | `config/train.json` + `params.yaml` (DVC) |
| Données | DVC (`dvc.yaml`) ; source IBM/Kaggle citée au README |
| Secrets | GitHub Secrets + Secret Kubernetes `churn-secrets` ; jamais dans Git |
| Infrastructure | `terraform/azure/` (VM, réseau, NSG, IP publique) |
| Manifestes | `k8s/` (Deployment, Service, sondes, limites, monitoring) |

## Choix et coûts

- **RandomForest tabulaire** : entraînement < 1 s, artefact ~0,5 Mo,
  inférence instantanée, image légère ; le bonus CT (D1→D2, C1→C2
  `max_depth` 5→8) suit exactement les scénarios de l'énoncé.
- **Azure + VM modeste + k3s** plutôt qu'AKS : coût prévisible sur les
  crédits étudiants (100 $), cluster léger suffisant pour la démo,
  destruction complète par `terraform destroy` après évaluation.
  Région `denmarkeast` et taille `Standard_B2s` : combinaison déjà
  validée sur l'abonnement étudiant au TP4.
- **GHCR** comme registre : intégré à GitHub Actions, tag = SHA du
  commit, donc commit ↔ run ↔ image ↔ pod traçables par le digest.
- **FastAPI** : validation explicite des entrées (422 avec message
  correctif), routes health/model-card/metrics natives.
