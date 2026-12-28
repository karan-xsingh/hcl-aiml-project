"""REST API for the defect detector.

Run:   uvicorn api:app --host 0.0.0.0 --port 8000
Docs:  http://localhost:8000/docs
Test:  curl -F "file=@part.jpeg" "http://localhost:8000/predict?threshold=0.5"
"""
import base64
import io
import os
import threading
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image

from model_utils import get_device, load_checkpoint
from predict import predict_image

CHECKPOINT = os.environ.get("MODEL_PATH", "models/best_model.pt")
MAX_BYTES = 10 * 1024 * 1024
lock = threading.Lock()     # Grad-CAM hooks are not thread-safe on a shared model

app = FastAPI(title="Casting Defect Detection API", version="2.0",
              description="Upload a photo of a casting and get OK/DEFECTIVE with a Grad-CAM heatmap.")


@lru_cache(maxsize=1)
def get_model():
    device = get_device()
    model, class_names = load_checkpoint(CHECKPOINT, device)
    return model, class_names, device


@app.get("/health")
def health():
    model, class_names, device = get_model()
    return {"status": "ok", "classes": class_names, "device": str(device)}


@app.post("/predict")
def predict(file: UploadFile = File(...),
            threshold: float = Query(0.5, ge=0.0, le=1.0, description="Reject at or above this probability"),
            heatmap: bool = Query(True, description="Include the Grad-CAM heatmap (base64 PNG)")):
    data = file.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "File is not a valid image")
    model, class_names, device = get_model()
    with lock:
        result = predict_image(model, class_names, image, device, threshold)
    out = {"label": result["label"], "defect_probability": round(result["defect_probability"], 4),
           "threshold": threshold}
    if heatmap:
        buf = io.BytesIO()
        result["overlay"].save(buf, "PNG")
        out["heatmap_png_base64"] = base64.b64encode(buf.getvalue()).decode()
    return out
