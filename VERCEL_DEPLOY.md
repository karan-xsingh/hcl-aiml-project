# Vercel deployment

The Vercel deployment uses a lightweight FastAPI + ONNX Runtime backend and a browser dashboard. It retains the trained EfficientNet-B0 weights without shipping the large PyTorch runtime.

## One-time model export (run locally)

Install local dependencies, then export the checkpoint:

    python -m pip install -r requirements-local.txt
    python export_onnx.py --checkpoint models/best_model.pt --out models/defect_model.onnx
    git add models/defect_model.onnx
    git commit -m "Add ONNX model for Vercel inference"
    git push origin main

**Do not skip the ONNX file.** Vercel cannot run prediction until models/defect_model.onnx exists in the repository.

The class index defaults to 0 (def_front), matching the ImageFolder alphabetical order def_front, ok_front. If your checkpoint uses a different order, set Vercel environment variable DEFECT_CLASS_INDEX accordingly.

## Deploy on Vercel
1. Import karan-xsingh/hcl-aiml-project.
2. Set Root Directory to the repository root.
3. Do not set a custom Build Command or Output Directory.
4. Deploy the latest main commit.
5. Test /health, then /ready, then upload a casting photo on the homepage.

The dashboard is served at /; the API exposes /health, /ready, and POST /predict.

## Dashboard features
- Multi-image JPG/PNG upload
- Adjustable rejection threshold
- OK / DEFECTIVE classification and defect probability
- Visual explanation image using batched occlusion sensitivity

**Explanation difference:** the original Streamlit application uses Grad-CAM, which requires PyTorch gradients. The lightweight ONNX Vercel version uses an occlusion-sensitivity map instead. It is a different explanation technique and must not be labelled Grad-CAM.

## Keep the original Streamlit app
The original app.py remains available for local or Streamlit-hosted use. Install requirements-local.txt and run:

    streamlit run app.py

Vercel runs CPU inference. The first request can be slower while the ONNX session initializes. Confirm actual bundle size and execution time in Vercel build logs.