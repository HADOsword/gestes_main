"""Chaîne : ROI -> prétraitement -> segmentation -> morphologie -> main -> 64x64."""
import sys
from pathlib import Path

import cv2
import numpy as np

import config


def open_camera(index=config.CAMERA_INDEX):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit("Erreur : impossible d'ouvrir la webcam (voir CAMERA_INDEX).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_H)
    return cap


def read_frame(cap):
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    if frame.shape[1] != config.FRAME_W or frame.shape[0] != config.FRAME_H:
        frame = cv2.resize(frame, (config.FRAME_W, config.FRAME_H))
    return cv2.flip(frame, 1) if config.MIRROR else frame


def extract_roi(frame):
    x1, y1, x2, y2 = config.ROI
    return frame[y1:y2, x1:x2].copy()


def to_gray_blur(roi, gauss):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (gauss, gauss), 0)


def segment(current_gray, background, threshold):
    difference = cv2.absdiff(current_gray, background)
    _, mask = cv2.threshold(difference, threshold, 255, cv2.THRESH_BINARY)
    return difference, mask


def clean_mask(mask, size):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def extract_hand(mask, min_area, max_area_ratio):
    """Retourne (silhouette recadrée, contour) ou (None, None)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < min_area or area > max_area_ratio * mask.size:
        return None, None
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    # le ET conserve les trous internes et exclut les autres régions
    hand = cv2.bitwise_and(mask, filled)
    x, y, w, h = cv2.boundingRect(contour)
    return hand[y:y + h, x:x + w], contour


def normalize(silhouette, size=config.IMG_SIZE):
    """Redimensionne sans déformer puis centre sur un fond noir size x size."""
    h, w = silhouette.shape[:2]
    scale = size / max(h, w)
    new_w = min(size, max(1, round(w * scale)))
    new_h = min(size, max(1, round(h * scale)))
    resized = cv2.resize(silhouette, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    return cv2.copyMakeBorder(resized, top, size - new_h - top, left,
                              size - new_w - left, cv2.BORDER_CONSTANT, value=0)


def process(roi, background, params):
    """Applique toute la chaîne et retourne chaque étape."""
    gray = to_gray_blur(roi, params["gauss"])
    difference, raw = segment(gray, background, params["threshold"])
    cleaned = clean_mask(raw, params["morph"])
    hand, contour = extract_hand(cleaned, params["min_area"], params["max_area_ratio"])
    return {
        "roi": roi, "difference": difference, "mask_raw": raw, "mask": cleaned,
        "contour": contour,
        "silhouette": None if hand is None else normalize(hand),
    }


def debug_view(steps):
    """Grille : ROI, différence, masque brut / masque nettoyé, contour, 64x64."""
    def cell(img, title):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = cv2.resize(img, (240, 240), interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        return img

    contour_img = steps["roi"].copy()
    if steps["contour"] is not None:
        cv2.drawContours(contour_img, [steps["contour"]], -1, (0, 255, 0), 2)
        x, y, w, h = cv2.boundingRect(steps["contour"])
        cv2.rectangle(contour_img, (x, y), (x + w, y + h), (255, 0, 0), 2)
    sil = steps["silhouette"]
    if sil is None:
        sil = np.zeros((config.IMG_SIZE, config.IMG_SIZE), np.uint8)
    top = np.hstack([cell(steps["roi"], "ROI"), cell(steps["difference"], "Difference"),
                     cell(steps["mask_raw"], "Masque brut")])
    bottom = np.hstack([cell(steps["mask"], "Apres morpho"), cell(contour_img, "Contour"),
                        cell(sil, "64x64")])
    return np.vstack([top, bottom])


def save_captures(steps, prefix):
    out = Path(config.OUTPUT_DIR) / "captures"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{prefix}_etapes.png"), debug_view(steps))


def draw_roi(frame, contour=None, detected=False, color=None):
    """Dessine la ROI, le contour détecté et un cadre coloré selon l'état."""
    x1, y1, x2, y2 = config.ROI
    if color is None:
        color = (60, 220, 120) if detected else (0, 215, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if contour is not None:
        shifted = contour.copy()
        shifted[:, :, 0] += x1
        shifted[:, :, 1] += y1
        cv2.drawContours(frame, [shifted], -1, (255, 200, 40), 2)


def put_lines(frame, lines, color=(0, 255, 255)):
    for i, text in enumerate(lines):
        pos = (10, 25 + 25 * i)
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)