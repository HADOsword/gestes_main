"""Évalue M1..M4 sur le participant 03.
`python evaluate.py`          : métriques, matrices de confusion, erreurs
`python evaluate.py --essais` : bilan des essais temps réel (outputs/essais.csv)"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

import config
from features import extract, load_dataset

NAMES = ["M1", "M2", "M3", "M4"]


def evaluate():
    images, y, _, paths = load_dataset(config.TEST_PARTICIPANTS)
    if len(y) < 250:
        print("ATTENTION : moins de 250 images de test.")
    out = Path(config.OUTPUT_DIR)
    out.mkdir(exist_ok=True)
    rows, reports = [], []
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))

    for name, ax in zip(NAMES, axes.ravel()):
        b = joblib.load(Path(config.MODELS_DIR) / f"{name}.joblib")

        def predict(img):
            f = extract(img, b["feature_type"], b["hog_params"])
            return b["model"].predict(f.reshape(1, -1))[0]

        predict(images[0])   # échauffement
        start = time.perf_counter()
        pred = np.array([predict(img) for img in images])
        ms = 1000 * (time.perf_counter() - start) / len(images)

        p, r, f1, _ = precision_recall_fscore_support(
            y, pred, labels=config.CLASSES, average="macro", zero_division=0)
        rows.append([name, b["feature_type"], accuracy_score(y, pred), p, r, f1, ms])
        reports.append(f"===== {name} =====\n" + classification_report(
            y, pred, labels=config.CLASSES, zero_division=0))

        cm = confusion_matrix(y, pred, labels=config.CLASSES)
        ConfusionMatrixDisplay(cm, display_labels=config.CLASSES).plot(
            ax=ax, colorbar=False, xticks_rotation=45, cmap="Blues")
        ax.set_title(f"{name} ({b['feature_type']})")
        save_errors(images, y, pred, paths, out / f"erreurs_{name}.png")

    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    header = ["Modèle", "Caractéristiques", "Accuracy", "Précision macro",
              "Rappel macro", "F1 macro", "ms/image"]
    table = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for n, k, a, p, r, f1, ms in rows:
        table.append(f"| {n} | {k} | {a:.3f} | {p:.3f} | {r:.3f} | {f1:.3f} | {ms:.2f} |")
    (out / "resultats.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    (out / "rapports_par_classe.txt").write_text("\n".join(reports), encoding="utf-8")
    print("\n".join(table))


def save_errors(images, y, pred, paths, path, maximum=8):
    wrong = np.flatnonzero(y != pred)
    path.unlink(missing_ok=True)
    if len(wrong) == 0:
        return
    chosen = wrong[np.linspace(0, len(wrong) - 1, min(maximum, len(wrong))).astype(int)]
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), chosen):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(f"vrai: {y[i]}\nprédit: {pred[i]}", fontsize=9)
        print("  erreur :", paths[i], "->", pred[i])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize_trials():
    path = Path(config.OUTPUT_DIR) / "essais.csv"
    if not path.exists():
        raise SystemExit("Aucun essai enregistré (voir app.py).")
    stats, fps = defaultdict(lambda: [0, 0]), []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["participant"], row["condition"])
            stats[key][0] += row["attendu"] == row["reconnu"]
            stats[key][1] += 1
            fps.append(float(row["fps"]))
    for (who, cond), (ok, total) in sorted(stats.items()):
        print(f"{who:8s} {cond:14s} {ok}/{total} ({100 * ok / total:.0f} %)")
    if fps:
        print(f"FPS moyen pendant les essais : {np.mean(fps):.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--essais", action="store_true")
    summarize_trials() if ap.parse_args().essais else evaluate()
