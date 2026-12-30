"""Vercel-compatible FastAPI inference endpoint for Casting Defect Inspection."""
import base64
import io
import os
import threading
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image

from model_utils import get_device, load_checkpoint
from predict import predict_image

ROOT = Path(__file__).resolve().parent
CHECKPOINT = Path(os.environ.get("MODEL_PATH", str(ROOT / "models" / "best_model.pt")))
MAX_BYTES = 10 * 1024 * 1024
lock = threading.Lock()

app = FastAPI(
    title="Casting Defect Detection API",
    version="2.1",
    description="Classifies casting images and returns a Grad-CAM explanation.",
)

@lru_cache(maxsize=1)
def get_model():
    if not CHECKPOINT.is_file():
        raise RuntimeError(f"Model checkpoint not found: {CHECKPOINT}")
    device = get_device()
    model, class_names = load_checkpoint(str(CHECKPOINT), device)
    return model, class_names, device

@app.get("/health")
def health():
    # Lightweight liveness check; does not load the ML model.
    return {"status": "ok", "service": "casting-defect-api"}

@app.get("/ready")
def ready():
    try:
        _, classes, device = get_model()
        return {"status": "ready", "classes": classes, "device": str(device)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@app.post("/predict")
def predict(
    file: UploadFile = File(...),
    threshold: float = Query(0.5, ge=0.0, le=1.0),
    heatmap: bool = Query(True),
):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "File is not a valid image")

    try:
        model, class_names, device = get_model()
        with lock:
            result = predict_image(model, class_names, image, device, threshold)
    except Exception as exc:
        raise HTTPException(500, f"Inference failed: {exc}")

    response = {
        "label": result["label"],
        "defect_probability": round(result["defect_probability"], 4),
        "threshold": threshold,
    }
    if heatmap:
        buf = io.BytesIO()
        result["overlay"].save(buf, format="PNG")
        response["heatmap_png_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
    return response
