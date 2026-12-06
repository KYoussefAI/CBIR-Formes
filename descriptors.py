import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from skimage.measure import perimeter_crofton
from skimage.morphology import convex_hull_image, skeletonize

from preprocessing import LONG_SIDE, preprocess

FORME_NAMES = (
    "circularite",
    "solidite",
    "remplissage_rectangle",
    "elongation",
    "aire_relative",
    "hu1",
    "hu2",
    "hu3",
    "hu4",
)
SQUELETTE_NAMES = (
    "longueur_relative",
    "extremites",
    "jonctions",
    "rayon_moyen",
    "rayon_ecart_type",
    "rayon_max",
    "dispersion_radiale",
)


def forme(mask: np.ndarray) -> np.ndarray:
    """5 mesures géométriques + 4 moments de Hu (log de la valeur absolue)."""
    area = float(mask.sum())
    perimeter = perimeter_crofton(mask, directions=4)
    hull_area = convex_hull_image(mask).sum()
    y, x = np.nonzero(mask)
    points = np.column_stack((x, y)).astype(np.float32)
    (_, _), (w, h), _ = cv2.minAreaRect(points)
    # +1 approxime la surface du rectangle en pixels (points aux centres).
    rect_area = (w + 1) * (h + 1)
    cov = np.cov(points.T, bias=True) if len(points) > 1 else np.zeros((2, 2))
    eig = np.maximum(np.linalg.eigvalsh(cov), 0)
    elongation = np.sqrt(eig[0] / max(eig[1], 1e-12))
    hu = cv2.HuMoments(cv2.moments(mask.astype(np.uint8), binaryImage=True)).ravel()
    # Le plancher limite les valeurs extrêmes des moments quasi nuls.
    hu = -np.log10(np.maximum(np.abs(hu[:4]), 1e-12))
    return np.array(
        [
            4 * np.pi * area / max(perimeter**2, 1e-12),
            area / max(hull_area, 1),
            area / max(rect_area, 1),
            elongation,
            area / LONG_SIDE**2,
            *hu,
        ],
        dtype=float,
    )


def skeleton_graph(skel: np.ndarray):
    """Degré et longueur du graphe 8-connexe, sans diagonales redondantes.

    Chaque arête est comptée une seule fois. Une diagonale est ignorée si
    un des deux pixels orthogonaux intermédiaires appartient au squelette.
    """
    h, w = skel.shape
    p = np.pad(skel, 1)
    deg = np.zeros((h, w), dtype=np.uint8)
    length = 0.0
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        other = p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        edges = skel & other
        if dy and dx:
            edges &= ~(
                p[1 + dy : 1 + dy + h, 1 : 1 + w] | p[1 : 1 + h, 1 + dx : 1 + dx + w]
            )
        deg += edges
        yy, xx = np.nonzero(edges)
        deg[yy + dy, xx + dx] += 1
        length += len(yy) * np.hypot(dy, dx)
    return deg, length


def squelette(mask: np.ndarray) -> np.ndarray:
    """7 mesures de la ligne médiane et de l'épaisseur locale."""
    skel = skeletonize(mask)
    degree, length = skeleton_graph(skel)
    endpoints = np.count_nonzero(skel & (degree == 1))
    # Regrouper les pixels de jonction adjacents en une seule région.
    _, junctions = label(skel & (degree >= 3), structure=np.ones((3, 3), int))
    radii = distance_transform_edt(mask)[skel] / LONG_SIDE
    coords = np.argwhere(skel)
    dispersion = (
        np.sqrt(np.mean(np.sum((coords - coords.mean(axis=0)) ** 2, axis=1)))
        / LONG_SIDE
    )
    return np.array(
        [
            length / LONG_SIDE,
            endpoints,
            junctions,
            radii.mean(),
            radii.std(),
            radii.max(),
            dispersion,
        ],
        dtype=float,
    )


def extract(path):
    mask = preprocess(path)
    return forme(mask), squelette(mask)
