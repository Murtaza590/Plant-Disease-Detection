# Plant Disease Detection - MLOps Phase 1
![CI/CD](https://github.com/Murtaza590/Plant-Disease-Detection/actions/workflows/ci-cd.yml/badge.svg)

Data versioning + repeatable training pipeline + experiment tracking + model registry
for classifying PlantVillage leaf images (simple CNN baseline vs MobileNetV2 transfer learning).

## What is where

| Requirement | Implementation |
|---|---|
| Dataset versioning | DVC tracks the raw dataset (`data/raw/PlantVillage.dvc`) and the processed splits (stage output in `dvc.yaml`, hash in `dvc.lock`); remote = AWS S3 |
| Pipeline | `dvc.yaml` stages: `prepare` -> `train` -> `evaluate` -> `register`; all settings in `params.yaml` |
| Experiment tracking | MLflow (`src/train.py`, `src/evaluate.py`): params, per-epoch metrics, test metrics, confusion matrix, class names, git commit, dataset version |
| Model registry | `src/register.py`: both models registered with version tags; alias `champion` = best test accuracy |

## Run it

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt

dvc repro                         # runs the whole pipeline (only re-runs what changed)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # open http://127.0.0.1:5000
```

Other useful commands: `dvc dag`, `dvc metrics show`, `dvc params diff`, `dvc pull`, `pytest tests`.


---

# Phase 2 - Productionizing and deployment

**Live demo:** https://plant-disease-detection-cf6c.onrender.com/
(free hosting: if the service is idle, the first request takes about a minute to wake it up)

![Cloud architecture](docs/architecture.png)

## What was added

| Requirement | Implementation |
|---|---|
| Inference server | `app/main.py` - FastAPI: `POST /predict`, `GET /health`, `GET /model-info`, web page at `/`, docs at `/docs`; every prediction is logged to `logs/predictions.jsonl` |
| Model serving | `src/export_model.py` exports the `champion` model from the MLflow Model Registry, converts it to TensorFlow Lite and writes `serving/` |
| Containerization | `Dockerfile` (slim Python, non-root user, health check) and `docker-compose.yml` (api + nginx + MLflow server, named volumes) |
| CI/CD | `.github/workflows/ci-cd.yml` - tests, Compose smoke test, publish image to GHCR, deploy to Render, live test |
| Live endpoint | Render web service running the image from GitHub Container Registry |

## Try the API

```bash
curl https://plant-disease-detection-cf6c.onrender.com/health
curl -F "file=@leaf.jpg;type=image/jpeg" https://plant-disease-detection-cf6c.onrender.com/predict
```

## Run it locally

```bash
python src/export_model.py        # champion model -> serving/ (needs the MLflow registry from Phase 1)
uvicorn app.main:app --port 8000  # http://localhost:8000
docker compose up -d --build      # nginx :8080, MLflow :5000
pytest tests/test_api.py
```

## CI/CD pipeline

On every push to `main`: **unit tests -> build + smoke-test the Docker Compose stack -> publish the image to GHCR -> deploy to Render -> test the live `/predict` endpoint.**