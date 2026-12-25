"""Collecte des silhouettes 64x64.
Touches : b fond | 1-5 geste | p participant | n session | espace démarrer/arrêter
          c capture des étapes | q quitter"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import config
import preprocessing as pp
import ui

MIN_INTERVAL = 0.5      # secondes entre deux images
MIN_CHANGE = 0.03       # proportion de pixels différents exigée
WINDOW = "Collecte"
# touches 1-5 d'un clavier français sans Maj
AZERTY = {ord("&"): ord("1"), 233: ord("2"), ord('"'): ord("3"),
          ord("'"): ord("4"), ord("("): ord("5")}


def count_images(folder, session):
    return len(list(folder.glob(f"*_s{session}_*.png")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", type=int, default=1)
    ap.add_argument("--session", type=int, default=1)
    args = ap.parse_args()
    participant, session = args.participant, args.session

    cap = pp.open_camera()
    background, gesture, recording = None, 0, False
    last_time, last_img = 0.0, None
    ui.open_window(WINDOW)
    try:
        while True:
            frame = pp.read_frame(cap)
            if frame is None:
                print("Image non acquise.")
                break
            roi = pp.extract_roi(frame)
            steps = None
            name = config.CLASSES[gesture]
            folder = Path(config.DATASET_DIR) / f"participant_{participant:02d}" / name
            folder.mkdir(parents=True, exist_ok=True)

            if background is not None:
                steps = pp.process(roi, background, config.SEG_PARAMS)
                sil = steps["silhouette"]
                if recording and sil is not None and time.time() - last_time >= MIN_INTERVAL:
                    if last_img is None or np.mean(sil != last_img) >= MIN_CHANGE:
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        fname = f"p{participant:02d}_s{session}_{name}_{stamp}.png"
                        cv2.imwrite(str(folder / fname), sil)
                        last_time, last_img = time.time(), sil

            ui.draw_roi(frame, steps["contour"] if steps else None,
                        steps is not None and steps["silhouette"] is not None)
            root = folder.parent
            cv2.imshow(WINDOW, ui.render_collect(ui.window_size(WINDOW), frame, steps, {
                "participant": participant, "session": session, "gesture": gesture,
                "recording": recording, "calibrated": background is not None,
                "session_count": count_images(folder, session),
                "totals": [len(list((root / c).glob("*.png"))) for c in config.CLASSES],
            }))

            key = cv2.waitKey(1) & 0xFF
            key = AZERTY.get(key, key)
            if key == ord("q"):
                break
            elif key == ord("b"):
                background = pp.to_gray_blur(roi, config.SEG_PARAMS["gauss"])
                recording = False
            elif key == ord(" ") and background is not None:
                recording = not recording
            elif ord("1") <= key <= ord("5"):
                gesture, recording, last_img = key - ord("1"), False, None
            elif key == ord("p"):
                participant, recording, last_img = participant % 3 + 1, False, None
            elif key == ord("n"):
                session, recording, last_img = session % 4 + 1, False, None
            elif key == ord("c") and steps is not None:
                pp.save_captures(steps, f"{name}_{int(time.time())}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
