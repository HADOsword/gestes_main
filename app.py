"""Application temps réel : diaporama piloté par les gestes.
Touches : b fond | q quitter | c capture | t mode essai | k condition | u connu/nouveau
          en mode essai : 1-5 = geste attendu, 0 = aucune main"""
import argparse
import csv
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import numpy as np

import config
import preprocessing as pp
import ui
from features import extract

CONDITIONS = ["normale", "rotation", "distance", "eclairage", "nouveau_fond"]
NO_HAND, UNSURE = "aucune_main", "incertain"
TRIAL_FIELDS = ["participant", "condition", "attendu", "reconnu", "fps"]
# touches 0-5 d'un clavier français sans Maj
AZERTY = {
    224: ord("0"),
    ord("&"): ord("1"),
    233: ord("2"),
    ord('"'): ord("3"),
    ord("'"): ord("4"),
    ord("("): ord("5"),
}


class Stabilizer:
    """Vote sur 5 prédictions ; une commande par nouveau geste confirmé."""

    def __init__(self, size=5, min_votes=3):
        self.history = deque(maxlen=size)
        self.min_votes = min_votes
        self.confirmed = None

    def reset(self):
        self.history.clear()
        self.confirmed = None

    def update(self, label):
        """Retourne le geste à déclencher, sinon None."""
        self.history.append(label)
        if len(self.history) < self.history.maxlen:
            return None
        best, votes = Counter(self.history).most_common(1)[0]
        if votes >= self.min_votes and best != self.confirmed:
            self.confirmed = best
            return best
        return None


def guide_slides():
    """Diapositives par défaut : un mode d'emploi (utilisées si images/ est vide)."""
    pages = [
        ("Bienvenue", ["Pilotez ce diaporama avec la main", "1. Retirez la main du cadre", "2. Appuyez sur B", "3. Montrez un geste dans le cadre"]),
        ("Naviguer", ["2 doigts : diapo suivante", "Main ouverte : lecture automatique", "Poing : pause"]),
        ("Choisir", ["1 doigt : selectionner la diapo", "Pouce leve : valider la selection"]),
        ("Conseils", ["Fond uni, sans contre-jour", "Camera immobile", "Retirez la main entre deux gestes"]),
    ]
    slides = []
    for title, lines in pages:
        img = np.full((363, 720, 3), (90, 55, 30), np.uint8)
        ui.text(img, title, 40, 75, 1.5, ui.WARN, 3)
        for i, line in enumerate(lines):
            ui.text(img, line, 40, 145 + i * 50, 0.9, ui.TEXT, 2)
        slides.append(img)
    return slides


class Slideshow:
    """Visionneuse : images du dossier images/, sinon diapositives générées."""

    def __init__(self, folder=Path(__file__).parent / "images"):
        files = sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        images = [cv2.imread(str(p)) for p in files]
        self.slides = [i for i in images if i is not None]
        if not self.slides:
            self.slides = guide_slides()
        self.index, self.playing = 0, False
        self.selected, self.validated = set(), []
        self.message, self.last_change = "Pret", time.time()

    def command(self, gesture):
        if gesture == "fist":
            self.playing, self.message = False, "Pause"
        elif gesture == "open_hand":
            self.playing, self.message = True, "Lecture"
            self.last_change = time.time()
        elif gesture == "two_fingers":
            self.next()
            self.message = "Suivant"
        elif gesture == "one_finger":
            self.selected.add(self.index)
            self.message = "Selectionnee"
        elif gesture == "thumbs_up":
            self.validated = sorted(self.selected)
            self.message = f"Valide : {[i + 1 for i in self.validated]}"

    def next(self):
        self.index = (self.index + 1) % len(self.slides)
        self.last_change = time.time()

    def previous(self):
        self.index = (self.index - 1) % len(self.slides)
        self.last_change = time.time()

    def render(self):
        if self.playing and time.time() - self.last_change > 2.0:
            self.next()
        return self.slides[self.index]


def save_trial(row):
    path = Path(config.OUTPUT_DIR) / "essais.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    clean_row = {k: row.get(k, "") for k in TRIAL_FIELDS}
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRIAL_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(clean_row)
    print("Essai :", clean_row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"{config.MODELS_DIR}/final_model.joblib")
    args = ap.parse_args()
    if not Path(args.model).exists():
        raise SystemExit("Modèle absent : lancer d'abord train.py")
    bundle = joblib.load(args.model)   # ne charger que vos propres fichiers
    params = bundle["seg_params"]

    cap = pp.open_camera()
    background, steps = None, None
    stabilizer, show = Stabilizer(), Slideshow()
    fps, previous = 0.0, time.perf_counter()
    trial_mode, condition, known = False, 0, True
    ui.open_window()
    try:
        while True:
            frame = pp.read_frame(cap)
            if frame is None:
                print("Image non acquise.")
                break
            roi = pp.extract_roi(frame)
            current = NO_HAND
            raw_prediction = "-"
            text = "Retirer la main puis appuyer sur b"

            if background is not None:
                steps = pp.process(roi, background, params)
                if steps["silhouette"] is None:
                    stabilizer.reset()
                    text = "Aucune main"
                else:
                    f = extract(steps["silhouette"], bundle["feature_type"], bundle["hog_params"])
                    prediction = bundle["model"].predict(f.reshape(1, -1))[0]
                    raw_prediction = prediction
                    command = stabilizer.update(prediction)
                    if command:
                        show.command(command)
                    current = UNSURE
                    if len(stabilizer.history) == stabilizer.history.maxlen:
                        best, votes = Counter(stabilizer.history).most_common(1)[0]
                        if votes >= stabilizer.min_votes:
                            current = best
                    text = f"Geste : {current}"

            now = time.perf_counter()
            instant = 1.0 / max(now - previous, 1e-6)
            fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant
            previous = now

            contour = steps["contour"] if steps is not None else None
            ui.draw_roi(frame, contour, current != NO_HAND)
            trial = ""
            if trial_mode:
                trial = f"ON ({CONDITIONS[condition]} / {'connu' if known else 'nouveau'})"
            help_line = (
                "B fond | D suivante | A precedente | R reinitialiser | C capture | T essai | K condition | U utilisateur | Q quitter"
                + (" | 0-5 attendu" if trial_mode else "")
            )
            screen = ui.render(ui.window_size(), frame, steps, show, {
                "fps": fps,
                "model": bundle.get("name", "-"),
                "gesture": current,
                "text": text,
                "history": stabilizer.history,
                "trial": trial,
                "calibrated": background is not None,
                "raw_prediction": raw_prediction,
                "confirmed": stabilizer.confirmed,
                "help": help_line,
            })
            cv2.imshow(ui.WINDOW, screen)

            key = cv2.waitKey(1) & 0xFF
            key = AZERTY.get(key, key)
            if key == ord("q"):
                break
            elif key == ord("b"):
                background = pp.to_gray_blur(roi, params["gauss"])
                stabilizer.reset()
            elif key == ord("c") and steps is not None:
                stamp = int(time.time())
                pp.save_captures(steps, f"app_{current}_{stamp}")
                cv2.imwrite(f"{config.OUTPUT_DIR}/captures/app_{current}_{stamp}_ecran.png", screen)
            elif key == ord("d"):
                show.next()
            elif key == ord("a"):
                show.previous()
            elif key == ord("r"):
                show = Slideshow()
                stabilizer.reset()
            elif key == ord("t"):
                trial_mode = not trial_mode
            elif key == ord("k"):
                condition = (condition + 1) % len(CONDITIONS)
            elif key == ord("u"):
                known = not known
            elif trial_mode and background is not None and ord("0") <= key <= ord("5"):
                expected = NO_HAND if key == ord("0") else config.CLASSES[key - ord("1")]
                save_trial({"participant": "connu" if known else "nouveau",
                            "condition": CONDITIONS[condition], "attendu": expected,
                            "reconnu": current, "fps": f"{fps:.1f}"})
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()