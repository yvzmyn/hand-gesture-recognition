"""
train.py - Train the four models (Steps 13-14).

    python train.py                       # train M1-M4 on participants 01+02
    python train.py --validate 2          # optional: hold out session 2 of the
                                          # training participants as validation

Participant 03 is NEVER used here (it is the test participant).
Models are saved in models/ with their feature type and parameters.
The final model (M4 by default) is also saved as models/final_model.joblib.
"""
import argparse
import os

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import preprocessing as pp
from features import HOG_PARAMS

TRAIN_PARTICIPANTS = [1, 2]
TEST_PARTICIPANTS = [3]

MODELS = {
    "M1": ("pixels", lambda: KNeighborsClassifier(n_neighbors=5)),
    "M2": ("pixels", lambda: SVC(kernel="rbf", C=10, gamma="scale")),
    "M3": ("hog", lambda: KNeighborsClassifier(n_neighbors=5)),
    "M4": ("hog", lambda: SVC(kernel="rbf", C=10, gamma="scale")),
}
DESCRIPTIONS = {"M1": "raw pixels + k-NN", "M2": "raw pixels + SVM",
                "M3": "HOG + k-NN", "M4": "HOG + SVM"}


def load_features(path="features/features.npz"):
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def make_bundle(name, clf, kind):
    """Everything app.py needs to reproduce the exact same pipeline."""
    return {
        "name": name, "description": DESCRIPTIONS[name], "model": clf,
        "feature_kind": kind,
        "hog_params": HOG_PARAMS if kind == "hog" else None,
        "labels": pp.GESTURES,
        "preprocessing": {"gaussian_ksize": pp.GAUSSIAN_KSIZE,
                          "threshold": pp.THRESHOLD,
                          "morph_ksize": pp.MORPH_KSIZE,
                          "min_area": pp.MIN_HAND_AREA,
                          "img_size": pp.IMG_SIZE},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features/features.npz")
    ap.add_argument("--out", default="models")
    ap.add_argument("--final", default="M4", choices=list(MODELS))
    ap.add_argument("--validate", type=int, default=None,
                    help="session number of the training participants "
                         "to use as validation")
    args = ap.parse_args()

    d = load_features(args.features)
    train_mask = np.isin(d["participants"], TRAIN_PARTICIPANTS)
    print(f"Training images: {train_mask.sum()} "
          f"(participants {TRAIN_PARTICIPANTS})")

    # Optional validation, ONLY inside the training participants
    if args.validate is not None:
        val = train_mask & (d["sessions"] == args.validate)
        tr = train_mask & (d["sessions"] != args.validate)
        print(f"\nValidation on session {args.validate}: "
              f"{tr.sum()} train / {val.sum()} val")
        for name, (kind, factory) in MODELS.items():
            X = d["X_pixels"] if kind == "pixels" else d["X_hog"]
            clf = factory().fit(X[tr], d["y"][tr])
            pred = clf.predict(X[val])
            print(f"  {name} ({DESCRIPTIONS[name]:18s}) "
                  f"acc={accuracy_score(d['y'][val], pred):.3f} "
                  f"F1={f1_score(d['y'][val], pred, average='macro'):.3f}")
        print("-> Choose the final model now (--final), BEFORE looking "
              "at the test participant.\n")

    # Train on the full training set
    os.makedirs(args.out, exist_ok=True)
    for name, (kind, factory) in MODELS.items():
        X = d["X_pixels"] if kind == "pixels" else d["X_hog"]
        clf = factory().fit(X[train_mask], d["y"][train_mask])
        bundle = make_bundle(name, clf, kind)
        path = os.path.join(args.out, f"{name}.joblib")
        joblib.dump(bundle, path)
        print(f"[saved] {path}  ({DESCRIPTIONS[name]})")
        if name == args.final:
            joblib.dump(bundle, os.path.join(args.out, "final_model.joblib"))
            print(f"[saved] {args.out}/final_model.joblib  <- final = {name}")


if __name__ == "__main__":
    main()
