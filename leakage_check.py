"""Check for near-duplicate images between train and test (data leakage).

Uses a 256-bit difference hash (dHash). Test images are also compared after flips and a
180-degree rotation, because augmented copies are a common source of leakage.
No deep learning needed.

Usage:
    python leakage_check.py --data_dir data/casting_data/casting_data
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

HASH_SIZE = 16
THRESHOLDS = [0, 5, 10, 20]          # max differing bits (out of 256)
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash(img, size=HASH_SIZE):
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


def hamming_to_all(h, hashes):
    return POPCOUNT[np.bitwise_xor(hashes, h)].sum(axis=1)


def list_images(folder):
    exts = {".jpg", ".jpeg", ".png"}
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in exts)


def variants(img):
    return [img, ImageOps.mirror(img), ImageOps.flip(img), img.rotate(180)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    train_paths = list_images(Path(args.data_dir) / "train")
    test_paths = list_images(Path(args.data_dir) / "test")
    print(f"Hashing {len(train_paths)} train and {len(test_paths)} test images...")
    H_train = np.stack([dhash(Image.open(p)) for p in train_paths])

    # Test vs train (best match over 4 orientations)
    best_d = np.full(len(test_paths), 999)
    best_j = np.zeros(len(test_paths), dtype=int)
    for i, p in enumerate(test_paths):
        for v in variants(Image.open(p)):
            d = hamming_to_all(dhash(v), H_train)
            j = int(d.argmin())
            if d[j] < best_d[i]:
                best_d[i], best_j[i] = d[j], j

    # Within train: nearest other training image (leaks into a random validation split)
    within = np.empty(len(train_paths), dtype=int)
    for i in range(len(train_paths)):
        d = hamming_to_all(H_train[i], H_train)
        d[i] = 999
        within[i] = d.min()

    def table(d):
        return {f"<= {t} bits": {"count": int((d <= t).sum()), "percent": round(100 * float((d <= t).mean()), 2)}
                for t in THRESHOLDS}

    report = {"n_train": len(train_paths), "n_test": len(test_paths),
              "test_vs_train": table(best_d), "within_train": table(within),
              "median_test_to_train_distance": float(np.median(best_d)),
              "median_within_train_distance": float(np.median(within))}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "leakage_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    share = report["test_vs_train"]["<= 10 bits"]["percent"]
    if share >= 20:
        print(f"\nWARNING: {share}% of test images have a near-duplicate in the training set.")
        print("Headline accuracy is probably optimistic. Report this honestly in your project.")
    elif share > 0:
        print(f"\nNOTE: {share}% of test images have a near-duplicate in training. Small, but mention it.")
    else:
        print("\nNo near-duplicates found between train and test (at this hash resolution).")
    print("This is evidence, not proof: the hash only catches near-identical images.")

    # Closest test/train pairs
    k = min(6, len(test_paths))
    order = np.argsort(best_d)[:k]
    fig, axes = plt.subplots(2, k, figsize=(2.2 * k, 5))
    axes = np.atleast_2d(axes).reshape(2, k)
    for c, i in enumerate(order):
        axes[0, c].imshow(Image.open(test_paths[i]), cmap="gray")
        axes[0, c].set_title(f"test, dist {best_d[i]}", fontsize=8)
        axes[1, c].imshow(Image.open(train_paths[best_j[i]]), cmap="gray")
        axes[1, c].set_title("closest train image", fontsize=8)
        axes[0, c].axis("off"); axes[1, c].axis("off")
    plt.tight_layout()
    plt.savefig(out / "leakage_examples.png", dpi=140)
    plt.close()
    print(f"Saved leakage_report.json and leakage_examples.png to {out}/")


if __name__ == "__main__":
    main()
