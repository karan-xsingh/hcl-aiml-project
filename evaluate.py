"""Evaluate on the held-out test set.

Usage:
    python evaluate.py --data_dir casting_data --checkpoint models/best_model.pt
Writes metrics.json, confusion_matrix.png, roc_curve.png to outputs/.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from torch.utils.data import DataLoader
from torchvision import datasets

from model_utils import eval_transforms, load_checkpoint, get_device, defect_index


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--checkpoint", default="models/best_model.pt")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--out_dir", default="outputs")
    args = p.parse_args()

    device = get_device()
    model, class_names = load_checkpoint(args.checkpoint, device)
    test_ds = datasets.ImageFolder(Path(args.data_dir) / "test", transform=eval_transforms())
    assert test_ds.classes == class_names, f"Class mismatch: {test_ds.classes} vs {class_names}"
    loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    pos = defect_index(class_names)

    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(model(x.to(device)).softmax(1)[:, pos].cpu())
            labels.append(y)
    p_def = torch.cat(probs).numpy()
    y_true = (torch.cat(labels).numpy() == pos).astype(int)   # 1 = defective
    y_pred = (p_def >= args.threshold).astype(int)

    names = ["ok", "defective"]
    report = classification_report(y_true, y_pred, target_names=names, digits=4, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=names, digits=4))
    auc = roc_auc_score(y_true, p_def)
    print(f"ROC-AUC: {auc:.4f}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w") as f:
        json.dump({"threshold": args.threshold, "roc_auc": auc, "report": report}, f, indent=2)

    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=names).plot(cmap="Blues", values_format="d")
    plt.title("Test confusion matrix")
    plt.savefig(out / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    fpr, tpr, _ = roc_curve(y_true, p_def)
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curve (defective = positive)"); plt.legend()
    plt.savefig(out / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved metrics and plots → {out}/")


if __name__ == "__main__":
    main()
