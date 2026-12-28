"""Deep-dive analysis of the trained model on the test set.

Creates in outputs/analysis/: predictions.csv, failure_cases.png, calibration.png,
cost_threshold.png, review_curve.png and analysis_summary.json.

Usage:
    python analyze.py --data_dir data/casting_data/casting_data --cost_fn 50 --cost_fp 1
cost_fn = cost of letting a defective part ship, cost_fp = cost of rejecting a good part.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets

from gradcam import GradCAM, overlay_heatmap
from model_utils import defect_index, eval_transforms, get_device, load_checkpoint


def get_predictions(model, ds, device, pos):
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(model(x.to(device)).softmax(1)[:, pos].cpu())
            labels.append(y)
    return torch.cat(probs).numpy(), (torch.cat(labels).numpy() == pos).astype(int)


def failure_figure(model, ds, device, pos, p, y, n, path):
    """Most confident mistakes first; filled up with the least confident correct parts."""
    pred = (p >= 0.5).astype(int)
    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-np.abs(p[wrong] - 0.5))]
    right = np.where(pred == y)[0]
    right = right[np.argsort(np.abs(p[right] - 0.5))]
    chosen = (list(wrong[:n]) + list(right))[:n]

    rows = math.ceil(len(chosen) / 2)
    fig, axes = plt.subplots(rows, 4, figsize=(12, 3.1 * rows))
    axes = np.atleast_2d(axes).reshape(rows, 4)
    for a in axes.flat:
        a.axis("off")
    cam_gen = GradCAM(model)
    for k, i in enumerate(chosen):
        img = Image.open(ds.samples[i][0]).convert("RGB")
        x = eval_transforms()(img).unsqueeze(0).to(device)
        cam, _ = cam_gen(x, class_idx=pos)
        r, c = divmod(k, 2)
        truth = "defective" if y[i] else "ok"
        verdict = "MISTAKE" if pred[i] != y[i] else "correct but unsure"
        axes[r, 2 * c].imshow(img, cmap="gray")
        axes[r, 2 * c].set_title(f"true: {truth}, p(defect)={p[i]:.2f}\n{verdict}", fontsize=9)
        axes[r, 2 * c + 1].imshow(overlay_heatmap(img, cam))
        axes[r, 2 * c + 1].set_title("Grad-CAM", fontsize=9)
    cam_gen.remove()
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()
    return int(len(wrong))


def calibration(p, y, path, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    conf, acc, cnt = [], [], []
    for b in range(bins):
        m = idx == b
        if m.any():
            conf.append(p[m].mean()); acc.append(y[m].mean()); cnt.append(int(m.sum()))
    ece = float(sum(c / len(p) * abs(a - f) for c, a, f in zip(cnt, acc, conf)))
    brier = float(np.mean((p - y) ** 2))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    ax[0].plot(conf, acc, "o-", color="#B42318", label="model")
    ax[0].set(xlabel="predicted defect probability", ylabel="actual defect rate",
              title=f"Reliability diagram (ECE {ece:.3f})")
    ax[0].legend()
    ax[1].hist(p, bins=20, color="#4C5D6A")
    ax[1].set(xlabel="predicted defect probability", ylabel="parts", title="Confidence histogram")
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()
    return ece, brier


def cost_curve(p, y, cost_fn, cost_fp, path):
    ts = np.linspace(0.01, 0.99, 99)
    costs = []
    for t in ts:
        pred = p >= t
        costs.append(((y == 1) & ~pred).sum() * cost_fn + ((y == 0) & pred).sum() * cost_fp)
    costs = np.array(costs)
    tied = np.where(costs == costs.min())[0]
    best_t = float(ts[tied[len(tied) // 2]])          # middle of the cheapest range
    default_cost = float(costs[np.argmin(np.abs(ts - 0.5))])
    plt.figure(figsize=(6, 4))
    plt.plot(ts, costs, color="#1E2932")
    plt.axvline(best_t, color="#C27A12", label=f"best threshold {best_t:.2f}")
    plt.xlabel("reject threshold")
    plt.ylabel(f"total cost (miss = {cost_fn}, false alarm = {cost_fp})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()
    return best_t, float(costs.min()), default_cost


def review_curve(p, y, path):
    order = np.argsort(np.abs(p - 0.5))                # least confident first
    shares, errs = [], []
    for k in range(0, 31):
        keep = order[int(len(p) * k / 100):]
        pred = (p[keep] >= 0.5).astype(int)
        shares.append(k)
        errs.append(100 * float((pred != y[keep]).mean()))
    plt.figure(figsize=(6, 4))
    plt.plot(shares, errs, "o-", color="#B42318")
    plt.xlabel("% of parts sent to a human inspector (least confident first)")
    plt.ylabel("% errors on automatically decided parts")
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()
    return dict(zip(shares, errs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--checkpoint", default="models/best_model.pt")
    ap.add_argument("--out_dir", default="outputs/analysis")
    ap.add_argument("--cost_fn", type=float, default=50.0)
    ap.add_argument("--cost_fp", type=float, default=1.0)
    ap.add_argument("--n_cases", type=int, default=6)
    args = ap.parse_args()

    device = get_device()
    model, class_names = load_checkpoint(args.checkpoint, device)
    ds = datasets.ImageFolder(Path(args.data_dir) / "test", transform=eval_transforms())
    pos = defect_index(class_names)
    p, y = get_predictions(model, ds, device, pos)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"path": [s[0] for s in ds.samples], "true_defective": y, "p_defect": p,
                  "pred_defective@0.5": (p >= 0.5).astype(int)}).to_csv(out / "predictions.csv", index=False)

    n_wrong = failure_figure(model, ds, device, pos, p, y, args.n_cases, out / "failure_cases.png")
    ece, brier = calibration(p, y, out / "calibration.png")
    best_t, best_cost, default_cost = cost_curve(p, y, args.cost_fn, args.cost_fp, out / "cost_threshold.png")
    review = review_curve(p, y, out / "review_curve.png")

    summary = {"test_images": int(len(p)), "errors_at_0.5": n_wrong, "ece": round(ece, 4),
               "brier_score": round(brier, 4), "cost_fn": args.cost_fn, "cost_fp": args.cost_fp,
               "best_threshold": best_t, "cost_at_best_threshold": best_cost,
               "cost_at_0.5": default_cost, "error_pct_vs_review_pct": {str(k): round(v, 3) for k, v in review.items()}}
    (out / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "error_pct_vs_review_pct"}, indent=2))
    print(f"Saved all analysis files to {out}/")


if __name__ == "__main__":
    main()
