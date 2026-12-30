"""Lightweight ONNX Runtime API for Vercel deployment. The explanation is occlusion sensitivity, not Grad-CAM."""
import base64, io, os, threading
from functools import lru_cache
from pathlib import Path
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("ONNX_MODEL_PATH", str(ROOT / "models" / "defect_model.onnx")))
MAX_BYTES, IMG_SIZE = 10 * 1024 * 1024, 224
MEAN = np.array([0.485,0.456,0.406],dtype=np.float32).reshape(1,3,1,1)
STD = np.array([0.229,0.224,0.225],dtype=np.float32).reshape(1,3,1,1)
DEFECT_CLASS_INDEX = int(os.environ.get("DEFECT_CLASS_INDEX","0"))
lock = threading.Lock()
app = FastAPI(title="Casting Defect Inspection", version="3.0")

@app.get("/")
def dashboard(): return FileResponse(ROOT / "public" / "index.html")

@lru_cache(maxsize=1)
def get_session():
    if not MODEL_PATH.is_file():
        raise RuntimeError("ONNX model missing. Run export_onnx.py and commit models/defect_model.onnx.")
    opts=ort.SessionOptions(); opts.intra_op_num_threads=2; opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(MODEL_PATH),sess_options=opts,providers=["CPUExecutionProvider"])
    return session,session.get_inputs()[0].name

def preprocess(image):
    image=image.convert("L").convert("RGB").resize((IMG_SIZE,IMG_SIZE),Image.Resampling.BILINEAR)
    arr=np.asarray(image,dtype=np.float32)/255.0
    arr=np.transpose(arr,(2,0,1))[None,...]
    return ((arr-MEAN)/STD).astype(np.float32),image

def probabilities(session,input_name,batch):
    logits=session.run(None,{input_name:batch})[0].astype(np.float32)
    logits-=logits.max(axis=1,keepdims=True)
    ex=np.exp(logits); return ex/ex.sum(axis=1,keepdims=True)

def make_occlusion_overlay(image,tensor,session,input_name,base_probability):
    grid=8; step=IMG_SIZE//grid
    variants=np.repeat(tensor,grid*grid,axis=0)
    for idx in range(grid*grid):
        row,col=divmod(idx,grid); y0,x0=row*step,col*step
        variants[idx,:,y0:y0+step,x0:x0+step]=0.0
    scores=probabilities(session,input_name,variants)[:,DEFECT_CLASS_INDEX]
    sensitivity=np.maximum(0.0,base_probability-scores).reshape(grid,grid)
    if sensitivity.max()>1e-8: sensitivity/=sensitivity.max()
    heat=Image.fromarray(np.uint8(np.clip(sensitivity*255,0,255))).resize((IMG_SIZE,IMG_SIZE),Image.Resampling.BILINEAR)
    h=np.asarray(heat,dtype=np.float32)/255.0; base=np.asarray(image.convert("RGB"),dtype=np.float32)
    color=np.stack([255*np.ones_like(h),210*(1-h),20*np.ones_like(h)],axis=-1)
    alpha=(0.48*h)[...,None]
    return Image.fromarray(np.clip(base*(1-alpha)+color*alpha,0,255).astype(np.uint8))

@app.get("/health")
def health(): return {"status":"ok","service":"casting-defect-onnx-api"}

@app.get("/ready")
def ready():
    try:
        session,_=get_session()
        return {"status":"ready","providers":session.get_providers(),"model":MODEL_PATH.name}
    except Exception as exc: raise HTTPException(503,detail=str(exc))

@app.post("/predict")
def predict(file:UploadFile=File(...),threshold:float=Query(0.5,ge=0.0,le=1.0),heatmap:bool=Query(True)):
    data=file.file.read(MAX_BYTES+1)
    if len(data)>MAX_BYTES: raise HTTPException(413,"Image is larger than 10 MB")
    try: image=Image.open(io.BytesIO(data)).convert("RGB")
    except Exception: raise HTTPException(400,"File is not a valid image")
    try:
        session,input_name=get_session(); tensor,resized=preprocess(image)
        with lock:
            probs=probabilities(session,input_name,tensor)
            p=float(probs[0,DEFECT_CLASS_INDEX])
            result={"label":"DEFECTIVE" if p>=threshold else "OK","defect_probability":round(p,4),"threshold":threshold,"explanation":"occlusion_sensitivity"}
            if heatmap:
                overlay=make_occlusion_overlay(resized,tensor,session,input_name,p)
                buf=io.BytesIO(); overlay.save(buf,format="PNG")
                result["heatmap_png_base64"]=base64.b64encode(buf.getvalue()).decode("ascii")
        return result
    except Exception as exc: raise HTTPException(500,detail="Inference failed: "+str(exc))
