"""
evaluate.py - Compare the four models on the test participant (Step 15).

    python evaluate.py

Outputs (in results/):
    results.csv / results.md      accuracy, macro precision/recall/F1,
                                  mean inference time per image
    confusion_M1..M4.png          confusion matrices
    misclassified_M1..M4.png      examples of misclassified silhouettes
"""
import argparse
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, precision_recall_fscore_support)

from features import extract_features
from train import DESCRIPTIONS, MODELS, TEST_PARTICIPANTS, load_features


def timed_predictions(bundle, images):
    """Predict image by image, timing feature extraction + prediction."""
    model, kind = bundle["model"], bundle["feature_kind"]
    preds, start = [], time.perf_counter()
    for img in images:
        f = extract_features(img, kind)
        preds.append(model.predict(f.reshape(1, -1))[0])
    elapsed = time.perf_counter() - start
    return np.array(preds), 1000 * elapsed / len(images)   # ms / image


def save_confusion(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def save_misclassified(images, y_true, y_pred, title, path, n=10):
    wrong = np.where(y_true != y_pred)[0][:n]
    if len(wrong) == 0:
        return
    fig, axes = plt.subplots(1, len(wrong), figsize=(2 * len(wrong), 2.6),
                             squeeze=False)
    for ax, i in zip(axes[0], wrong):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(f"true: {y_true[i]}\npred: {y_pred[i]}", fontsize=7)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features/features.npz")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    d = load_features(args.features)
    test = np.isin(d["participants"], TEST_PARTICIPANTS)
    images, y_true = d["images"][test], d["y"][test]
    print(f"Test images: {len(images)} (participants {TEST_PARTICIPANTS})\n")
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for name in MODELS:
        bundle = joblib.load(os.path.join(args.models, f"{name}.joblib"))
        labels = bundle["labels"]
        y_pred, ms = timed_predictions(bundle, images)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        rows.append((name, DESCRIPTIONS[name], acc, p, r, f1, ms))

        title = f"{name} - {DESCRIPTIONS[name]}"
        save_confusion(y_true, y_pred, labels, title,
                       os.path.join(args.out, f"confusion_{name}.png"))
        save_misclassified(images, y_true, y_pred, title,
                           os.path.join(args.out, f"misclassified_{name}.png"))

    header = "| Model | Config | Accuracy | Precision (macro) | " \
             "Recall (macro) | F1 (macro) | Time / image (ms) |"
    lines = [header, "|" + "---|" * 7]
    for n, desc, acc, p, r, f1, ms in rows:
        lines.append(f"| {n} | {desc} | {acc:.3f} | {p:.3f} | {r:.3f} | "
                     f"{f1:.3f} | {ms:.2f} |")
    table = "\n".join(lines)
    print(table)

    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write(table + "\n")
    with open(os.path.join(args.out, "results.csv"), "w") as f:
        f.write("model,config,accuracy,precision_macro,recall_macro,"
                "f1_macro,ms_per_image\n")
        for n, desc, acc, p, r, f1, ms in rows:
            f.write(f"{n},{desc},{acc:.4f},{p:.4f},{r:.4f},{f1:.4f},{ms:.3f}\n")
    print(f"\n[saved] results in {args.out}/")


if __name__ == "__main__":
    main()
