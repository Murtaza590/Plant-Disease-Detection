"""Phase 2 - export the CHAMPION model from the MLflow Model Registry into serving/.

serving/ is a small folder that goes into git and into the Docker image:
    serving/model.keras         the model the registry calls "champion"
    serving/model.tflite        the same model converted to TensorFlow Lite (small + fast, used by the API)
    serving/class_names.json    class index -> disease name
    serving/metadata.json       which registry version / run / dataset it came from
    serving/requirements.txt    packages the API container needs (a tiny runtime, not full TensorFlow)

Usage: python src/export_model.py
"""
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import keras
import mlflow
import numpy as np
import tensorflow as tf
from mlflow.tracking import MlflowClient

from utils import load_params

try:                                    # same small runtime that the Docker image uses
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                     # fallback: the interpreter inside full TensorFlow
    Interpreter = tf.lite.Interpreter


def main():
    mp = load_params()["mlflow"]
    mlflow.set_tracking_uri(mp["tracking_uri"])
    client = MlflowClient()
    name = mp["registered_model_name"]

    mv = client.get_model_version_by_alias(name, "champion")   # which version is "champion"?
    run = client.get_run(mv.run_id)
    print(f"Champion = {name} v{mv.version} (architecture: {mv.tags.get('architecture')})")

    out = Path("serving")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()

    with tempfile.TemporaryDirectory() as tmp:
        # 1) the model file, downloaded from the registry
        local = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{name}@champion", dst_path=tmp
        )
        found = list(Path(local).rglob("*.keras"))
        if found:
            shutil.copy(found[0], out / "model.keras")
        else:  # fallback: load through MLflow and save again
            mlflow.keras.load_model(f"models:/{name}@champion").save(out / "model.keras")

        # 2) class names, logged on the training run
        class_path = client.download_artifacts(mv.run_id, "class_names.json", tmp)
        shutil.copy(class_path, out / "class_names.json")

    # 3) sanity check: the exported model loads and matches the class list
    class_names = json.loads((out / "class_names.json").read_text())
    model = tf.keras.models.load_model(out / "model.keras")
    assert model.output_shape[-1] == len(class_names), "model outputs != number of classes"

    # 4) convert to TensorFlow Lite so the API container only needs a tiny runtime
    tflite_bytes = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    (out / "model.tflite").write_bytes(tflite_bytes)

    # 5) safety check: the TFLite model must give the same answers as the Keras model
    size = int(run.data.params["img_size"])
    x = np.random.default_rng(0).uniform(0, 255, (1, size, size, 3)).astype("float32")
    interp = Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    interp.set_tensor(interp.get_input_details()[0]["index"], x)
    interp.invoke()
    lite_out = interp.get_tensor(interp.get_output_details()[0]["index"])[0]
    keras_out = model(x, training=False).numpy()[0]
    max_diff = float(np.abs(lite_out - keras_out).max())
    assert max_diff < 1e-3, f"TFLite output differs from Keras output (max diff {max_diff})"
    print(f"TFLite check passed (max difference vs Keras: {max_diff:.2e})")

    meta = {
        "registered_model": name,
        "model_version": int(mv.version),
        "alias": "champion",
        "architecture": mv.tags.get("architecture"),
        "test_accuracy": float(mv.tags.get("test_accuracy", "nan")),
        "dataset_version": mv.tags.get("dataset_version"),
        "git_commit": mv.tags.get("git_commit"),
        "run_id": mv.run_id,
        "img_size": size,
        "num_classes": len(class_names),
        "runtime": "tflite",
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))

    (out / "requirements.txt").write_text(
        "ai-edge-litert==2.4.1\n"
        "numpy\n"
        "fastapi>=0.110\n"
        "uvicorn>=0.29\n"
        "python-multipart>=0.0.9\n"
        "pillow>=10.0\n"
    )
    mb = lambda f: (out / f).stat().st_size / 1e6
    print(f"Exported to serving/  (model.keras = {mb('model.keras'):.1f} MB, "
          f"model.tflite = {mb('model.tflite'):.1f} MB, {len(class_names)} classes)")


if __name__ == "__main__":
    main()