"""Compare T = 15/30/50 et les noyaux 3/5 sur une même image.
Touches : b = fond vide, s = sauvegarder la comparaison (main présente), q = quitter."""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import preprocessing as pp


def compare(roi, bg_roi):
    combos = [(g, m) for g in (3, 5) for m in (3, 5)]
    fig, axes = plt.subplots(len(combos), 3, figsize=(8, 10))
    for row, (g, m) in enumerate(combos):
        bg = pp.to_gray_blur(bg_roi, g)
        for col, t in enumerate((15, 30, 50)):
            _, raw = pp.segment(pp.to_gray_blur(roi, g), bg, t)
            axes[row, col].imshow(pp.clean_mask(raw, m), cmap="gray")
            axes[row, col].set_title(f"T={t}, gauss={g}, morpho={m}", fontsize=9)
            axes[row, col].axis("off")
    fig.tight_layout()
    Path(config.OUTPUT_DIR).mkdir(exist_ok=True)
    path = Path(config.OUTPUT_DIR) / "comparaison_parametres.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Figure enregistrée :", path)


def main():
    cap = pp.open_camera()
    bg_roi = None
    try:
        while True:
            frame = pp.read_frame(cap)
            if frame is None:
                print("Image non acquise.")
                break
            roi = pp.extract_roi(frame)
            pp.draw_roi(frame)
            pp.put_lines(frame, ["b: fond vide   s: comparer   q: quitter",
                                 "Fond OK" if bg_roi is not None else "Fond non calibre"])
            cv2.imshow("Comparaison", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                bg_roi = roi
            if key == ord("s") and bg_roi is not None:
                compare(roi, bg_roi)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
