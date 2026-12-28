"""Train the defect classifier.

Usage:
    python train.py --data_dir casting_data --epochs 15
data_dir must contain train/def_front and train/ok_front.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score, precision_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from tqdm import tqdm

from model_utils import (build_model, train_transforms, eval_transforms,
                         get_device, defect_index, save_checkpoint)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--val_split", type=float, default=0.15)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--out", default="models/best_model.pt")
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args()


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False, desc="train" if training else "val"):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            preds.extend(logits.argmax(1).cpu().tolist())
            labels.extend(y.cpu().tolist())
    return total_loss / len(loader.dataset), np.array(preds), np.array(labels)


def main():
    args = parse_args()
    torch.manual_seed(42)
    device = get_device()
    print(f"Device: {device}")

    train_dir = Path(args.data_dir) / "train"
    base = datasets.ImageFolder(train_dir)
    class_names = base.classes
    pos = defect_index(class_names)
    print(f"Classes: {class_names} (defective = {class_names[pos]})")

    # Fixed random split into train / validation
    n = len(base)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(42)).tolist()
    n_val = int(n * args.val_split)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_ds = Subset(datasets.ImageFolder(train_dir, transform=train_transforms()), train_idx)
    val_ds = Subset(datasets.ImageFolder(train_dir, transform=eval_transforms()), val_idx)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    # Class weights handle the good/defective imbalance
    targets = np.array([base.targets[i] for i in train_idx])
    counts = np.bincount(targets, minlength=len(class_names))
    weights = torch.tensor(len(targets) / (len(class_names) * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    model = build_model(len(class_names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    best_f1, bad_epochs = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_p, tr_y = run_epoch(model, train_dl, criterion, device, optimizer)
        va_loss, va_p, va_y = run_epoch(model, val_dl, criterion, device)
        scheduler.step()

        f1 = f1_score(va_y, va_p, pos_label=pos, average="binary", zero_division=0)
        rec = recall_score(va_y, va_p, pos_label=pos, average="binary", zero_division=0)
        prec = precision_score(va_y, va_p, pos_label=pos, average="binary", zero_division=0)
        acc = (va_p == va_y).mean()
        print(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} | val loss {va_loss:.4f} "
              f"| acc {acc:.4f} | defect P {prec:.4f} R {rec:.4f} F1 {f1:.4f}")

        if f1 > best_f1:
            best_f1, bad_epochs = f1, 0
            save_checkpoint(args.out, model, class_names)
            print(f"  ✓ saved best model (F1 {f1:.4f}) → {args.out}")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping.")
                break

    print(f"Best validation defect F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
