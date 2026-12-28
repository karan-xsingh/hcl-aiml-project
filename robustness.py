"""How much does accuracy drop when images are blurred, noisy, darker, rotated or compressed?

Usage:
    python robustness.py --data_dir data/casting_data/casting_data --checkpoint models/best_model.pt
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from model_utils import defect_index, eval_transforms, get_device, load_checkpoint
from perturbations import PERTURBATIONS


class PerturbedSet(Dataset):
    def __init__(self, samples, fn, level):
        self.samples, self.fn, self.level, self.tf = samples, fn, level, eval_transforms()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        return self.tf(self.fn(img, self.level)), label


def evaluate(model, samples, fn, level, device, pos, workers):
    loader = DataLoader(PerturbedSet(samples, fn, level), batch_size=64, num_workers=workers)
    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(model(x.to(device)).softmax(1)[:, pos].cpu())
            labels.append(y)
    p = torch.cat(probs).numpy()
    y = (torch.cat(labels).numpy() == pos).astype(int)
    pred = (p >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "defect_recall": recall_score(y, pred, zero_division=0),
            "defect_precision": precision_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "auc": roc_auc_score(y, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--checkpoint", default="models/best_model.pt")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = get_device()
    model, class_names = load_checkpoint(args.checkpoint, device)
    test_ds = datasets.ImageFolder(Path(args.data_dir) / "test")
    pos = defect_index(class_names)

    rows = []
    for name, (fn, levels) in PERTURBATIONS.items():
        for lvl in levels:
            m = evaluate(model, test_ds.samples, fn, lvl, device, pos, args.workers)
            rows.append({"perturbation": name, "level": lvl, **m})
            print(f"{name:28s} level {lvl:>5}: acc {m['accuracy']:.4f}  defect recall {m['defect_recall']:.4f}")
    df = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "robustness.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (name, g) in zip(axes.flat, df.groupby("perturbation", sort=False)):
        x = [str(l) for l in g["level"]]
        ax.plot(x, g["accuracy"], "o-", label="accuracy", color="#1E2932")
        ax.plot(x, g["defect_recall"], "s--", label="defect recall", color="#B42318")
        ax.set_title(name, fontsize=10)
        ax.set_ylim(0, 1.03)
        ax.grid(alpha=.3)
    axes[0, 0].legend()
    plt.suptitle("Robustness of the defect detector (test set)")
    plt.tight_layout()
    plt.savefig(out / "robustness.png", dpi=150)
    print(f"Saved robustness.csv and robustness.png to {out}/")


if __name__ == "__main__":
    main()
