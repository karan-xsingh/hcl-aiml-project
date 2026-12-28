"""Compare several architectures under identical conditions.

Usage:
    python compare_models.py --data_dir data/casting_data/casting_data --epochs 6 --seeds 3
Each seed uses a different train/validation split and initialisation; the table reports
mean +/- standard deviation on the held-out test set.
"""
import argparse
import copy
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from model_utils import defect_index, eval_transforms, get_device, train_transforms
from models_zoo import ARCHS, build_arch
from train import run_epoch

LR = {"simple_cnn": 1e-3, "resnet18": 3e-4, "mobilenet_v3_small": 3e-4, "efficientnet_b0": 3e-4}


def make_loaders(data_dir, seed, batch_size, workers, val_split=0.15):
    train_dir, test_dir = Path(data_dir) / "train", Path(data_dir) / "test"
    base = datasets.ImageFolder(train_dir)
    perm = torch.randperm(len(base), generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = int(len(base) * val_split)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    tr = Subset(datasets.ImageFolder(train_dir, transform=train_transforms()), tr_idx)
    va = Subset(datasets.ImageFolder(train_dir, transform=eval_transforms()), val_idx)
    te = datasets.ImageFolder(test_dir, transform=eval_transforms())
    mk = lambda ds, sh: DataLoader(ds, batch_size=batch_size, shuffle=sh, num_workers=workers)
    targets = np.array([base.targets[i] for i in tr_idx])
    return base.classes, mk(tr, True), mk(va, False), mk(te, False), targets


def test_metrics(model, loader, device, pos):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(model(x.to(device)).softmax(1)[:, pos].cpu())
            labels.append(y)
    p = torch.cat(probs).numpy()
    y = (torch.cat(labels).numpy() == pos).astype(int)
    pred = (p >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, p)}


def cpu_latency_ms(model, n=30):
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 3, 224, 224)
    times = []
    with torch.no_grad():
        for _ in range(5):
            m(x)
        for _ in range(n):
            t = time.perf_counter()
            m(x)
            times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def run_one(arch, seed, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    classes, tr, va, te, targets = make_loaders(args.data_dir, seed, args.batch_size, args.workers)
    pos = defect_index(classes)
    counts = np.bincount(targets, minlength=len(classes))
    w = torch.tensor(len(targets) / (len(classes) * counts), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    model = build_arch(arch, len(classes), pretrained=(arch != "simple_cnn")).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR[arch], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_f1, best_state, t0 = -1.0, None, time.time()
    for ep in range(args.epochs):
        run_epoch(model, tr, crit, device, opt)
        _, p, y = run_epoch(model, va, crit, device)
        sched.step()
        f1 = f1_score(y, p, pos_label=pos, average="binary", zero_division=0)
        print(f"  [{arch} seed {seed}] epoch {ep + 1}/{args.epochs} val F1 {f1:.4f}")
        if f1 > best_f1:
            best_f1, best_state = f1, copy.deepcopy(model.state_dict())
    train_min = (time.time() - t0) / 60
    model.load_state_dict(best_state)
    row = {"arch": arch, "seed": seed, **test_metrics(model, te, device, pos)}
    n_params = sum(p.numel() for p in model.parameters())
    row.update({"params_millions": n_params / 1e6, "size_mb": n_params * 4 / 1e6,
                "cpu_ms_per_image": cpu_latency_ms(model), "train_minutes": train_min})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--archs", nargs="+", default=ARCHS, choices=ARCHS)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    device = get_device()
    print(f"Device: {device}")
    rows = []
    for arch in args.archs:
        for seed in range(args.seeds):
            print(f"== {arch}, seed {seed} ==")
            rows.append(run_one(arch, seed, args, device))
    df = pd.DataFrame(rows)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "model_comparison_runs.csv", index=False)
    g = df.groupby("arch", sort=False)
    summary = g.agg(["mean", "std"]).fillna(0.0)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.drop(columns=[c for c in summary.columns if c.startswith("seed_")])
    summary.to_csv(out / "model_comparison_summary.csv")
    print(summary[["accuracy_mean", "recall_mean", "f1_mean", "auc_mean", "params_millions_mean",
                   "cpu_ms_per_image_mean"]].round(4).to_string())

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    names = list(summary.index)
    for a, (m, title) in zip(ax, [("f1", "Defect F1 (test)"), ("recall", "Defect recall (test)"),
                                   ("cpu_ms_per_image", "CPU latency (ms/image)")]):
        a.bar(names, summary[f"{m}_mean"], yerr=summary[f"{m}_std"], color="#4C5D6A", capsize=4)
        a.set_title(title)
        a.tick_params(axis="x", rotation=25)
        if m != "cpu_ms_per_image":
            a.set_ylim(max(0, summary[f"{m}_mean"].min() - 0.05), 1.005)
    plt.tight_layout()
    plt.savefig(out / "model_comparison.png", dpi=150)
    print(f"Saved model_comparison_*.csv and model_comparison.png to {out}/")


if __name__ == "__main__":
    main()
