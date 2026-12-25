"""Caractéristiques : pixels bruts et HOG. `python features.py` visualise HOG."""
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog

import config


def pixel_features(image):
    return image.flatten().astype(np.float32) / 255.0


def hog_features(image, params=config.HOG_PARAMS, visualize=False):
    return hog(image.astype(np.float32) / 255.0, visualize=visualize, **params)


def extract(image, kind, hog_params=config.HOG_PARAMS):
    if kind == "pixels":
        return pixel_features(image)
    if kind == "hog":
        return hog_features(image, hog_params)
    raise ValueError(f"Type de caractéristiques inconnu : {kind}")


def load_dataset(participants, root=config.DATASET_DIR):
    """Retourne images, y, identifiants participant, chemins (ordre fixe)."""
    images, y, groups, paths = [], [], [], []
    for participant in participants:
        for cls in config.CLASSES:
            for f in sorted((Path(root) / participant / cls).glob("*.png")):
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if img is None or img.shape != (config.IMG_SIZE, config.IMG_SIZE):
                    print("Image ignorée :", f)
                    continue
                images.append(img)
                y.append(cls)
                groups.append(participant)
                paths.append(str(f))
    if not images:
        raise SystemExit(f"Aucune image trouvée dans '{root}' pour {participants}.")
    return images, np.array(y), np.array(groups), paths


def build_matrices(images):
    X_pixels = np.array([pixel_features(i) for i in images])
    X_hog = np.array([hog_features(i) for i in images])
    assert X_pixels.shape[1] == 4096 and X_hog.shape[1] == 1764
    return X_pixels, X_hog


def show_hog():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images, y, _, _ = load_dataset(config.TRAIN_PARTICIPANTS)
    fig, axes = plt.subplots(2, len(config.CLASSES), figsize=(12, 5))
    for col, cls in enumerate(config.CLASSES):
        for ax in axes[:, col]:
            ax.axis("off")
        idx = np.flatnonzero(y == cls)
        if len(idx) == 0:
            continue
        vector, hog_image = hog_features(images[idx[0]], visualize=True)
        axes[0, col].imshow(images[idx[0]], cmap="gray")
        axes[0, col].set_title(cls)
        axes[1, col].imshow(hog_image, cmap="gray")
        axes[1, col].set_title(f"HOG ({vector.size})")
    fig.tight_layout()
    Path(config.OUTPUT_DIR).mkdir(exist_ok=True)
    fig.savefig(Path(config.OUTPUT_DIR) / "hog_par_geste.png", dpi=150)


if __name__ == "__main__":
    show_hog()
