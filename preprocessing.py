from pathlib import Path

import cv2
import numpy as np

SIZE = 256
LONG_SIDE = 224


def preprocess(path: str | Path) -> np.ndarray:
    """Retourne un masque booléen centré, sans déformer le rapport d'aspect."""
    data = np.fromfile(path, dtype=np.uint8)
    if not data.size:
        raise ValueError(f"Image vide : {path}")
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        raise ValueError(f"Image illisible : {path}")
    if gray.min() == gray.max():
        raise ValueError(f"Image uniforme : {path}")
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Le niveau majoritaire du bord est supposé appartenir au fond.
    border = np.concatenate((mask[0], mask[-1], mask[1:-1, 0], mask[1:-1, -1]))
    if np.mean(border > 0) > 0.5:
        mask = 255 - mask
    # Éliminer uniquement les très petites composantes, conserver trous et détails.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    threshold = max(2, int(np.ceil(np.count_nonzero(mask) * 0.0005)))
    keep = stats[:, cv2.CC_STAT_AREA] >= threshold
    keep[0] = False
    mask = keep[labels].astype(np.uint8)
    yy, xx = np.nonzero(mask)
    if not len(xx):
        raise ValueError(f"Aucune forme détectée : {path}")
    crop = mask[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    h, w = crop.shape
    scale = LONG_SIDE / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((SIZE, SIZE), dtype=bool)
    y, x = (SIZE - nh) // 2, (SIZE - nw) // 2
    canvas[y : y + nh, x : x + nw] = resized > 0
    return canvas
