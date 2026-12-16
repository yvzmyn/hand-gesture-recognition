"""
features.py - Feature extraction (Steps 10-12).

    python features.py            # builds features/features.npz
                                  # + screenshots/hog_per_gesture.png

Produces X_pixels (N, 4096), X_hog (N, 1764), y (N,), participants (N,),
sessions (N,) and the images themselves, all in the SAME order.
"""
import argparse
import glob
import os
import re

import cv2
import numpy as np
from skimage.feature import hog

from preprocessing import GESTURES, IMG_SIZE

HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8),
                  cells_per_block=(2, 2), block_norm="L2-Hys")


def extract_pixels(img):
    """Step 10 - 64x64 silhouette -> 4096 values in [0, 1]."""
    return img.flatten().astype(np.float32) / 255.0


def extract_hog(img, visualize=False, params=HOG_PARAMS):
    """Step 11 - HOG descriptor (1764 values with the default parameters)."""
    return hog(img, visualize=visualize, **params)


def extract_features(img, kind="hog", hog_params=HOG_PARAMS):
    if kind == "pixels":
        return extract_pixels(img)
    if kind == "hog":
        return extract_hog(img, params=hog_params)
    raise ValueError(f"Unknown feature kind: {kind}")


def load_dataset(root="dataset"):
    """Read every PNG of dataset/participant_XX/<gesture>/."""
    images, labels, participants, sessions, paths = [], [], [], [], []
    for pdir in sorted(glob.glob(os.path.join(root, "participant_*"))):
        pid = int(re.search(r"participant_(\d+)", pdir).group(1))
        for gesture in GESTURES:
            for path in sorted(glob.glob(os.path.join(pdir, gesture, "*.png"))):
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None or img.shape != (IMG_SIZE, IMG_SIZE):
                    print(f"[skip] bad image: {path}")
                    continue
                m = re.search(r"_s(\d+)_", os.path.basename(path))
                images.append(img)
                labels.append(gesture)
                participants.append(pid)
                sessions.append(int(m.group(1)) if m else 0)
                paths.append(path)
    return (np.array(images), np.array(labels), np.array(participants),
            np.array(sessions), np.array(paths))


def save_hog_visualization(images, labels, out="screenshots/hog_per_gesture.png"):
    """One silhouette + its HOG image per gesture (for the report)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage import exposure

    fig, axes = plt.subplots(2, len(GESTURES), figsize=(3 * len(GESTURES), 6))
    for i, g in enumerate(GESTURES):
        idx = np.where(labels == g)[0]
        for ax in axes[:, i]:
            ax.axis("off")
        if len(idx) == 0:
            continue
        img = images[idx[0]]
        _, hog_img = extract_hog(img, visualize=True)
        hog_img = exposure.rescale_intensity(hog_img, in_range=(0, 10))
        axes[0, i].imshow(img, cmap="gray")
        axes[0, i].set_title(g)
        axes[1, i].imshow(hog_img, cmap="gray")
        axes[1, i].set_title("HOG")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[saved] {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--out", default="features/features.npz")
    args = ap.parse_args()

    images, y, participants, sessions, paths = load_dataset(args.root)
    if len(images) == 0:
        raise SystemExit(f"No images found in {args.root}/")

    X_pixels = np.array([extract_pixels(im) for im in images])
    X_hog = np.array([extract_hog(im) for im in images])

    print(f"Images:   {len(images)}")
    print(f"X_pixels: {X_pixels.shape}")
    print(f"X_hog:    {X_hog.shape}   (expected 1764 columns)")
    print("Images per participant / gesture:")
    for p in np.unique(participants):
        counts = {g: int(np.sum((participants == p) & (y == g))) for g in GESTURES}
        print(f"  participant_{p:02d}: {counts}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, images=images, X_pixels=X_pixels,
                        X_hog=X_hog, y=y, participants=participants,
                        sessions=sessions, paths=paths)
    print(f"[saved] {args.out}")
    save_hog_visualization(images, y)


if __name__ == "__main__":
    main()
