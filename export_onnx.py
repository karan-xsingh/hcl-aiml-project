"""Export the model to ONNX and compare CPU speed with PyTorch.

Usage:
    python export_onnx.py --checkpoint models/best_model.pt
Needs: pip install onnx onnxruntime
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model_utils import load_checkpoint


def bench(fn, runs=100, warmup=10):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        fn()
        t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/best_model.pt")
    ap.add_argument("--out", default="models/defect_model.onnx")
    args = ap.parse_args()
    import onnxruntime as ort

    model, class_names = load_checkpoint(args.checkpoint, torch.device("cpu"))
    x = torch.randn(1, 3, 224, 224)
    kwargs = dict(input_names=["image"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(model, x, args.out, dynamo=False, **kwargs)
    except TypeError:                       # older PyTorch without the dynamo flag
        torch.onnx.export(model, x, args.out, **kwargs)

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).softmax(1).numpy()
    got = torch.from_numpy(sess.run(None, {"image": x.numpy()})[0]).softmax(1).numpy()
    diff = float(np.abs(ref - got).max())

    with torch.no_grad():
        t_torch = bench(lambda: model(x))
    t_onnx = bench(lambda: sess.run(None, {"image": x.numpy()}))
    result = {"onnx_file": args.out, "size_mb": round(Path(args.out).stat().st_size / 1e6, 2),
              "max_prob_difference_vs_pytorch": diff, "pytorch_cpu_ms": round(t_torch, 2),
              "onnx_cpu_ms": round(t_onnx, 2), "speedup": round(t_torch / t_onnx, 2)}
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/onnx_benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
