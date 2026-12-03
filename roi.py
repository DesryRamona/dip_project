from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROIS = {
    "forehead": [67, 109, 10, 338, 297, 299, 337, 151, 108, 69],
    "left_cheek": [50, 101, 119, 100, 126, 209, 205, 187, 123, 116, 117],
    "right_cheek": [280, 330, 348, 329, 355, 429, 425, 411, 352, 345, 346],
    "nose": [168, 6, 197, 195, 5, 4, 45, 275],
}

options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
)
landmarker = vision.FaceLandmarker.create_from_options(options)


def get_landmarks(img_bgr):
    rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return None
    h, w = img_bgr.shape[:2]
    return np.array([[l.x * w, l.y * h] for l in res.face_landmarks[0]], dtype=np.int32)


def get_rois(img_bgr):
    pts = get_landmarks(img_bgr)
    if pts is None:
        return None
    h, w = img_bgr.shape[:2]
    out = {}
    for name, idx in ROIS.items():
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [pts[idx]], 255)
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        x, y, bw, bh = cv2.boundingRect(mask)
        out[name] = (img_bgr[y : y + bh, x : x + bw], mask[y : y + bh, x : x + bw])
    return out


# Path("rois").mkdir(exist_ok=True)
# for p in Path("selected").rglob("*.jpg"):
def custom():
    r = get_rois(cv2.imread("muka.jpeg"))
    if r is None:
        print("Roi is None")
        return

    for name, (crop, mask) in r.items():
        cv2.imwrite(f"{name}.png", crop)
        cv2.imwrite(f"{name}_mask.png", mask)


def show_rois():
    img = cv2.imread("muka.jpeg")
    pts = get_landmarks(img)
    print(
        "image size:", img.shape[:2], "| landmarks:", None if pts is None else len(pts)
    )

    vis = img.copy()
    colors = {
        "forehead": (0, 255, 0),
        "left_cheek": (255, 0, 0),
        "right_cheek": (0, 0, 255),
        "nose": (0, 255, 255),
    }
    for name, idx in ROIS.items():
        cv2.polylines(vis, [pts[idx]], True, colors[name], 2)
    cv2.imwrite("debug_rois.png", vis)

custom()
