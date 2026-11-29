"""Phase 2 - Inference server (FastAPI).

POST /predict   upload a leaf photo -> predicted disease + confidence
GET  /health    is the service alive and is the model loaded?
GET  /model-info which registry version of the model is being served
GET  /          small web page to try it in the browser
GET  /docs      automatic API documentation (Swagger)
"""
import io
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

try:                                    # small runtime used inside the Docker image
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                     # fallback for machines that have full TensorFlow
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

BASE_DIR = Path(__file__).resolve().parent.parent
SERVING_DIR = Path(os.getenv("SERVING_DIR", BASE_DIR / "serving"))   # model + class names
LOG_DIR = Path(os.getenv("LOG_DIR", BASE_DIR / "logs"))               # prediction log
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024)
LOW_CONFIDENCE = float(os.getenv("LOW_CONFIDENCE", "0.5"))
ALLOWED_TYPES = {"image/jpeg", "image/png"}

state = {}                      # holds the loaded model, class names and metadata
log_lock = threading.Lock()
infer_lock = threading.Lock()   # a TFLite interpreter handles one request at a time


def run_model(x: np.ndarray) -> np.ndarray:
    """Run one image through the model and return the class probabilities."""
    with infer_lock:
        interp = state["interpreter"]
        interp.set_tensor(state["input_index"], x)
        interp.invoke()
        return interp.get_tensor(state["output_index"])[0].copy()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at start-up: load the model so requests are fast."""
    interp = Interpreter(model_path=str(SERVING_DIR / "model.tflite"), num_threads=2)
    interp.allocate_tensors()
    state["interpreter"] = interp
    state["input_index"] = interp.get_input_details()[0]["index"]
    state["output_index"] = interp.get_output_details()[0]["index"]
    state["classes"] = json.loads((SERVING_DIR / "class_names.json").read_text())
    state["meta"] = json.loads((SERVING_DIR / "metadata.json").read_text())
    size = state["meta"]["img_size"]
    run_model(np.zeros((1, size, size, 3), dtype="float32"))  # warm-up
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    yield
    state.clear()


app = FastAPI(title="Plant Disease Detection API", version="1.0.0", lifespan=lifespan)


class Top(BaseModel):
    disease: str
    confidence: float


class PredictionResponse(BaseModel):
    disease: str
    confidence: float
    low_confidence: bool
    top3: list[Top]
    model_version: int
    architecture: str | None = None
    latency_ms: float


def log_prediction(record: dict):
    """Prediction logging: one JSON line per request (no image data is stored)."""
    with log_lock, open(LOG_DIR / "predictions.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")


@app.get("/health")
def health():
    if "interpreter" not in state:
        raise HTTPException(503, "model not loaded")
    return {"status": "ok", "model_loaded": True, "model_version": state["meta"]["model_version"]}


@app.get("/model-info")
def model_info():
    return {**state["meta"], "classes": state["classes"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "Please upload a JPEG or PNG image.")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "The file is not a valid image.")

    # same preprocessing as training: RGB, resized to img_size, raw 0-255 pixels
    size = state["meta"]["img_size"]
    x = np.asarray(img.resize((size, size)), dtype="float32")[None, ...]

    start = time.perf_counter()
    probs = run_model(x)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    order = np.argsort(probs)[::-1]
    top3 = [Top(disease=state["classes"][i], confidence=round(float(probs[i]), 4)) for i in order[:3]]
    best = top3[0]
    result = PredictionResponse(
        disease=best.disease,
        confidence=best.confidence,
        low_confidence=best.confidence < LOW_CONFIDENCE,
        top3=top3,
        model_version=state["meta"]["model_version"],
        architecture=state["meta"].get("architecture"),
        latency_ms=latency_ms,
    )
    log_prediction({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filename": file.filename,
        "predicted": result.disease,
        "confidence": result.confidence,
        "model_version": result.model_version,
        "latency_ms": latency_ms,
    })
    return result


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "app" / "static" / "index.html")