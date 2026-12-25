"""Entraîne M1..M4 sur les participants 01 et 02. M4 est le modèle final."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import config
from features import build_matrices, load_dataset

MODELS = {
    "M1": ("pixels", lambda: KNeighborsClassifier(n_neighbors=5)),
    "M2": ("pixels", lambda: SVC(kernel="rbf", C=10, gamma="scale")),
    "M3": ("hog", lambda: KNeighborsClassifier(n_neighbors=5)),
    "M4": ("hog", lambda: SVC(kernel="rbf", C=10, gamma="scale")),
}
FINAL = "M4"   # fixé avant l'évaluation sur le participant de test


def main():
    images, y, groups, _ = load_dataset(config.TRAIN_PARTICIPANTS)
    X_pixels, X_hog = build_matrices(images)
    X = {"pixels": X_pixels, "hog": X_hog}
    print("X_pixels", X_pixels.shape, "| X_hog", X_hog.shape, "| y", y.shape)
    if len(y) < 500:
        print("ATTENTION : moins de 500 images d'entraînement.")
    missing = set(config.CLASSES) - set(y)
    if missing:
        raise SystemExit(f"Classes sans image : {missing}")

    out = Path(config.MODELS_DIR)
    out.mkdir(exist_ok=True)
    Path(config.OUTPUT_DIR).mkdir(exist_ok=True)
    np.savez_compressed(Path(config.OUTPUT_DIR) / "matrices_train.npz",
                        X_pixels=X_pixels, X_hog=X_hog, y=y, participants=groups)

    for name, (kind, factory) in MODELS.items():
        bundle = {
            "name": name, "model": factory().fit(X[kind], y), "feature_type": kind,
            "hog_params": config.HOG_PARAMS, "seg_params": config.SEG_PARAMS,
            "img_size": config.IMG_SIZE, "classes": config.CLASSES,
        }
        joblib.dump(bundle, out / f"{name}.joblib")
        if name == FINAL:
            joblib.dump(bundle, out / "final_model.joblib")
        print(name, "entraîné")


if __name__ == "__main__":
    main()
