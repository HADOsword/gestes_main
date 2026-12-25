"""Paramètres communs à tous les modules."""
CLASSES = ["fist", "one_finger", "two_fingers", "open_hand", "thumbs_up"]
TRAIN_PARTICIPANTS = ["participant_01", "participant_02"]
TEST_PARTICIPANTS = ["participant_03"]

CAMERA_INDEX = 0
FRAME_W, FRAME_H = 640, 480
ROI = (320, 90, 620, 390)          # x1, y1, x2, y2 (300 x 300)
MIRROR = True                      # affichage "miroir", identique partout

# Paramètres de segmentation (à choisir avec compare_params.py,
# puis à ne plus changer pendant la collecte et les tests)
SEG_PARAMS = {
    "threshold": 30,
    "gauss": 5,
    "morph": 3,
    "min_area": 3000,              # aire minimale du contour (pixels)
    "max_area_ratio": 0.90,        # au-delà : fond invalide (lumière, caméra)
}
IMG_SIZE = 64
HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}
DATASET_DIR = "dataset"
MODELS_DIR = "models"
OUTPUT_DIR = "outputs"
