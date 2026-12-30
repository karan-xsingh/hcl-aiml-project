# Vercel deployment

This repository keeps the original Streamlit application for local/Streamlit hosting and adds a Vercel-compatible web interface.

## What runs on Vercel

- Static upload dashboard: `public/index.html`
- FastAPI serverless inference: `api.py`
- Existing PyTorch EfficientNet-B0 checkpoint: `models/best_model.pt`
- Grad-CAM heatmap returned as a base64 PNG

The Vercel dashboard reproduces the core inspection workflow (multi-image upload, adjustable rejection threshold, OK/DEFECTIVE result, probability, and Grad-CAM visualization). Streamlit itself is not run on Vercel because Streamlit expects a persistent app server/WebSocket session; Vercel serves the equivalent browser UI and FastAPI inference function instead.

## Deploy

1. In Vercel, import `karan-xsingh/hcl-aiml-project`.
2. Set the Root Directory to the repository root.
3. Use the Python framework/runtime auto-detection; do not set a custom Build Command or Output Directory.
4. Deploy the latest `main` commit.
5. Test `/health`, then `/ready`, then upload an image on the homepage.

## Local development

For the original Streamlit dashboard:

```bash
python -m pip install -r requirements-local.txt
streamlit run app.py
```

For the Vercel web UI/API locally:

```bash
python -m pip install -r requirements.txt
uvicorn api:app --reload
```

Open `http://127.0.0.1:8000`. The Vercel static homepage is in `public/index.html`; for local API-only testing, use `http://127.0.0.1:8000/docs`.

## Important limits

Vercel runs the model on CPU. First inference can be slower because the model is loaded into a serverless instance. The standard Python function bundle limit is 500 MB uncompressed; if Vercel reports a bundle-size error, the next step is to export the checkpoint to ONNX and switch inference to ONNX Runtime rather than trying to include more packages.

The model remains a binary classifier trained on the casting dataset. Grad-CAM is an explanation map, not a validated pixel-level defect segmentation mask. Keep a human inspector in the decision loop.
