# Casting Defect Inspection System

[![CI](https://github.com/karan-xsingh/hcl-aiml-project/actions/workflows/ci.yml/badge.svg)](https://github.com/karan-xsingh/hcl-aiml-project/actions)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](YOUR_APP_URL)
![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-orange)

An AI system that inspects photos of cast metal parts and decides **Pass**, **Review** or **Reject**,
then shows *where* it found the problem using Grad-CAM heatmaps.

### [Live demo: YOUR_APP_URL](YOUR_APP_URL)
(The free host sleeps after inactivity. If the page says the app is asleep, click the wake-up button and wait about a minute.)

![App screenshot](images/app_screenshot.png)

## Features
- **Defect detection** with transfer learning (EfficientNet-B0, PyTorch), 99.58% test accuracy
- **Explainable AI:** Grad-CAM heatmaps highlight the suspect area on every part
- **Human-in-the-loop decisions:** clearly good parts pass, clearly bad parts are rejected, unsure parts go to an inspector
- **Animated inspection dashboard** built with Streamlit: batch upload, summary counters, downloadable CSV log
- **Beyond one accuracy number:** data-leakage check, multi-model comparison, robustness stress test, calibration and cost-based threshold analysis
- **Deployable:** REST API (FastAPI), Docker image, ONNX export, unit tests and GitHub Actions CI

## How it works
```mermaid
flowchart LR
    A[Part photo] --> B[Preprocessing 224x224]
    B --> C[EfficientNet-B0]
    C --> D[Defect probability]
    C --> E[Grad-CAM heatmap]
    D --> F{Decision band}
    F -->|low| G[Pass]
    F -->|middle| H[Human review]
    F -->|high| I[Reject]
    E --> J[Inspector view]
    F --> J
```

## Dataset
[Real-life industrial dataset of casting product](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)
(Kaggle): top-view images of submersible pump impellers, labelled defective or OK.
5,639 images for training, 994 for validation and 715 held-out test images.

## Results (held-out test set, 715 images)
| Metric | Value |
|---|---|
| Accuracy | 99.58% |
| Defect precision | 1.0000 |
| Defect recall | 0.9934 |
| Defect F1 | 0.9967 |
| ROC-AUC | 0.9999 |

Of 453 defective parts, 450 were caught, and none of the 262 good parts were wrongly rejected.

| Confusion matrix | ROC curve |
|---|---|
| ![Confusion matrix](images/confusion_matrix.png) | ![ROC curve](images/roc_curve.png) |

### Explainability
The heatmap marks the region that drove the decision. Red highlights sit on the actual holes and cracks.

![Grad-CAM](images/gradcam.png)

## Tech stack
Python, PyTorch, torchvision, scikit-learn, Streamlit, FastAPI, Docker, ONNX Runtime, pytest, GitHub Actions.

## Run locally
```bash
git clone https://github.com/karan-xsingh/hcl-aiml-project.git
cd hcl-aiml-project
python -m venv venv && source venv/bin/activate      # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
The trained model is included (`models/best_model.pt`) and a few demo images are in `samples/`.

## Reproduce the experiments
```bash
pip install -r requirements-dev.txt
python train.py          --data_dir data/casting_data/casting_data --epochs 15
python evaluate.py       --data_dir data/casting_data/casting_data
python leakage_check.py  --data_dir data/casting_data/casting_data
python compare_models.py --data_dir data/casting_data/casting_data --epochs 6 --seeds 3
python robustness.py     --data_dir data/casting_data/casting_data
python analyze.py        --data_dir data/casting_data/casting_data --cost_fn 50 --cost_fp 1
python export_onnx.py
pytest -q
```

## REST API
```bash
uvicorn api:app --port 8000          # interactive docs at http://localhost:8000/docs
curl -F "file=@samples/def_front/part.jpeg" "http://localhost:8000/predict?threshold=0.5"
docker build -t casting-api . && docker run -p 8000:8000 casting-api
```

## Project structure
| File | Purpose |
|---|---|
| `app.py` | Animated Streamlit inspection app |
| `api.py`, `Dockerfile` | REST API and container |
| `train.py`, `evaluate.py`, `predict.py` | Training, evaluation, single-image prediction |
| `model_utils.py`, `models_zoo.py`, `gradcam.py` | Models, transforms, Grad-CAM |
| `leakage_check.py` | Near-duplicate detection between train and test |
| `compare_models.py` | Multi-model, multi-seed comparison with size and speed |
| `robustness.py`, `perturbations.py` | Blur, noise, lighting, rotation and compression stress test |
| `analyze.py` | Failure cases, calibration, cost-based threshold, human-review curve |
| `export_onnx.py` | ONNX export and CPU benchmark |
| `tests/`, `.github/workflows/ci.yml` | Unit tests and CI |
| `docs/REPORT_AND_VIVA.md` | Report outline and viva preparation |

## Limitations
- Trained on one part type and one camera setup. It will not work on other products without retraining.
- It supports inspectors and does not replace them. Uncertain parts are sent to a human.
- The benchmark images were taken in a controlled setup, so real-factory accuracy may be lower. See the leakage and robustness scripts.

## Future work
- Anomaly detection (PatchCore) trained on good parts only, tested on MVTec AD
- Defect localization with YOLO or segmentation masks
- Temperature scaling for better calibrated probabilities
- Live camera input and a defect-rate dashboard

## Author
Karan Singh Rathore, B.Tech CSE (AI/ML)

