"""Vérifie effectifs, sessions, format des images et produit des planches."""
import re
from pathlib import Path

import cv2
import numpy as np

import config


def main():
    out = Path(config.OUTPUT_DIR) / "planches"
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    for participant in config.TRAIN_PARTICIPANTS + config.TEST_PARTICIPANTS:
        rows = []
        for cls in config.CLASSES:
            files = sorted((Path(config.DATASET_DIR) / participant / cls).glob("*.png"))
            sessions = {m.group(1) for f in files if (m := re.search(r"_s(\d+)_", f.name))}
            print(f"{participant:16s} {cls:12s} {len(files):4d} images, {len(sessions)} session(s)")
            if len(files) < 50:
                problems.append(f"{participant}/{cls} : moins de 50 images")
            if len(sessions) < 2:
                problems.append(f"{participant}/{cls} : moins de 2 sessions")
            images, seen = [], set()
            for f in files:
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if img is None or img.shape != (64, 64) or not set(np.unique(img)) <= {0, 255}:
                    problems.append(f"{f} : image invalide")
                    continue
                if img.tobytes() in seen:
                    problems.append(f"{f} : doublon exact")
                seen.add(img.tobytes())
                images.append(cv2.copyMakeBorder(img, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=128))
            # planche : 10 colonnes, une bande grise entre les classes
            blank = np.zeros((66, 66), np.uint8)
            images += [blank] * ((-len(images)) % 10)
            if images:
                grid = np.vstack([np.hstack(images[i:i + 10]) for i in range(0, len(images), 10)])
                cv2.imwrite(str(out / f"{participant}_{cls}.png"), grid)
                rows.append(cls)
    print(f"\n{len(problems)} problème(s)")
    for p in problems:
        print(" -", p)
    print("Contrôler visuellement les labels dans", out)


if __name__ == "__main__":
    main()
