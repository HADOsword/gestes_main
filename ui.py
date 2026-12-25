"""Interface OpenCV : canevas fixe 1280x720 (la fenêtre le met à l'échelle). Couleurs en BGR."""
from pathlib import Path

import cv2
import numpy as np
import config

WINDOW = "Gestes - Diaporama"
ICONS = Path(__file__).parent / "icons"
W, H = 1280, 720
BG, PANEL, BORDER = (32, 23, 17), (48, 36, 28), (84, 66, 52)
TEXT, MUTED, DARK = (245, 240, 235), (185, 166, 150), (25, 18, 12)
ACCENT, OK, WARN, REC = (50, 165, 245), (125, 215, 85), (60, 205, 255), (70, 65, 225)
GESTURES = [("fist", "Poing", "Pause"), ("one_finger", "1 doigt", "Selectionner"),
            ("two_fingers", "2 doigts", "Suivant"), ("open_hand", "Main ouverte", "Lecture"),
            ("thumbs_up", "Pouce leve", "Valider")]


def open_window(name=WINDOW):
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(name, W, H)


def window_size(name=WINDOW):
    return W, H


def text(img, s, x, y, scale=0.5, color=TEXT, bold=1):
    cv2.putText(img, str(s), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, bold, cv2.LINE_AA)


def box(img, x, y, w, h, fill=PANEL, edge=BORDER, thick=1):
    cv2.rectangle(img, (x, y), (x + w, y + h), fill, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), edge, thick)


def place(canvas, img, x, y, w, h):
    """Affiche img dans la zone sans la déformer."""
    box(canvas, x, y, w, h, DARK)
    if img is None:
        return
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = min(w / img.shape[1], h / img.shape[0])
    nw, nh = int(img.shape[1] * s), int(img.shape[0] * s)
    ox, oy = x + (w - nw) // 2, y + (h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh))


def draw_roi(frame, contour=None, detected=False):
    x1, y1, x2, y2 = config.ROI
    color = OK if detected else WARN
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if contour is not None:
        cv2.drawContours(frame, [contour + np.array([x1, y1])], -1, ACCENT, 2)
    text(frame, "MAIN DETECTEE" if detected else "Placez la main ici", x1, y1 - 8, 0.55, color, 2)


def render(size, frame, steps, show, state):
    c = np.full((H, W, 3), BG, np.uint8)
    text(c, "Diaporama par gestes", 16, 34, 0.85, TEXT, 2)
    text(c, f"Modele {state.get('model', '-')}   FPS {state.get('fps', 0):.1f}", 1000, 33, 0.6, OK)
    if state.get("trial"):
        text(c, f"ESSAI {state['trial']}", 420, 33, 0.6, WARN, 2)

    # Caméra
    box(c, 16, 50, 500, 420)
    place(c, frame, 24, 58, 484, 363)
    ok = state.get("calibrated", False)
    text(c, "Fond calibre" if ok else "Fond non calibre : retirez la main, appuyez sur B",
         28, 450, 0.55, OK if ok else WARN, 2)

    # Diaporama
    box(c, 528, 50, 736, 420)
    place(c, show.render(), 536, 58, 720, 363)
    sel = [i + 1 for i in sorted(show.selected)]
    val = [i + 1 for i in show.validated]
    text(c, f"Diapo {show.index + 1}/{len(show.slides)}   {'Lecture' if show.playing else 'Pause'}"
            f"   Selection {sel}   Validees {val}", 540, 442, 0.55)
    text(c, f"Derniere action : {show.message}", 540, 464, 0.5, ACCENT)

    # Détection
    box(c, 16, 482, 500, 190)
    history = list(state.get("history", []))
    current = state.get("gesture", "-")
    names = {g[0]: g[1] for g in GESTURES}
    votes = history.count(current)
    text(c, state.get("text", ""), 28, 508, 0.55, TEXT, 2)
    text(c, f"Prediction brute : {names.get(state.get('raw_prediction'), '-')}", 28, 536, color=MUTED)
    text(c, f"Confirme : {names.get(state.get('confirmed'), '-')}", 28, 560, color=MUTED)
    text(c, f"Votes : {votes}/5 (3 requis)", 28, 584, color=MUTED)
    cv2.rectangle(c, (28, 594), (268, 604), BORDER, -1)
    if votes:
        cv2.rectangle(c, (28, 594), (28 + 48 * votes, 604), OK if votes >= 3 else WARN, -1)
    contour = steps.get("contour") if steps else None
    area = int(cv2.contourArea(contour)) if contour is not None else 0
    text(c, f"Aire main : {area} px (min {config.SEG_PARAMS['min_area']})", 28, 628, color=MUTED)
    for x, key, label in [(286, "mask", "Masque"), (398, "silhouette", "64x64")]:
        place(c, steps.get(key) if steps else None, x, 530, 104, 104)
        text(c, label, x, 656, color=MUTED)

    # Guide des gestes
    for i, (key, name, action) in enumerate(GESTURES):
        x, on = 528 + i * 148, key == current
        box(c, x, 482, 140, 190, PANEL, OK if on else BORDER, 3 if on else 1)
        draw_icon(c, key, x + 70, 555, OK if on else MUTED)
        text(c, name, x + 10, 640, 0.55, TEXT, 2)
        text(c, action, x + 10, 662, 0.5, ACCENT)

    text(c, state.get("help", ""), 16, 704, 0.5, MUTED)
    return c


def draw_icon(img, key, cx, cy, color):
    """Colle l'image icons/<geste>.png (avec transparence), centrée en (cx, cy)."""
    icon = cv2.imread(str(ICONS / f"{key}.png"), cv2.IMREAD_UNCHANGED)
    if icon is None or icon.ndim != 3 or icon.shape[2] != 4:
        text(img, "image absente", cx - 55, cy, 0.5, color)
        return
    size = 104
    icon = cv2.resize(icon, (size, size), interpolation=cv2.INTER_CUBIC)
    y, x = cy - size // 2, cx - size // 2
    alpha = icon[:, :, 3:] / 255.0
    zone = img[y:y + size, x:x + size]
    zone[:] = (icon[:, :, :3] * alpha + zone * (1 - alpha)).astype(np.uint8)


def render_collect(size, frame, steps, state):
    c = np.full((H, W, 3), BG, np.uint8)
    place(c, frame, 16, 16, 840, 640)
    rec = state.get("recording", False)
    box(c, 872, 16, 392, 50, REC if rec else PANEL)
    text(c, "ENREGISTREMENT" if rec else "EN PAUSE", 890, 49, 0.7, TEXT, 2)
    names = [g[1] for g in GESTURES]
    lines = [f"Participant : {state.get('participant', 1):02d}", f"Session : {state.get('session', 1)}",
             f"Geste : {names[state.get('gesture', 0)]}",
             f"Fond : {'calibre' if state.get('calibrated') else 'non calibre (B)'}",
             f"Images de la session : {state.get('session_count', 0)}", "", "Total par geste :"]
    lines += [f"{i + 1}. {n} : {t}" for i, (n, t) in enumerate(zip(names, state.get("totals", [])))]
    for i, line in enumerate(lines):
        text(c, line, 884, 104 + i * 30, 0.6)
    place(c, steps.get("silhouette") if steps else None, 984, 490, 166, 166)
    text(c, "B fond | 1-5 geste | P participant | N session | Espace enregistrer | C capture | Q quitter",
         16, 696, 0.55, MUTED)
    return c
