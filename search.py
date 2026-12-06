import csv
import re
from pathlib import Path

import numpy as np

from descriptors import FORME_NAMES, SQUELETTE_NAMES, extract

MODES = ("forme", "squelette", "combine")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def category(path):
    """Étiquette utilisée pour l'évaluation uniquement (préfixe du nom)."""
    return re.sub(r"[-_]\d+$", "", Path(path).stem).lower()


class Index:
    """Index en mémoire des deux familles de descripteurs et de leur concaténation."""

    def __init__(self, paths, form, skeleton):
        self.paths = [Path(p).resolve() for p in paths]
        self.labels = np.array([category(p) for p in self.paths])
        self.raw = {
            "forme": np.asarray(form, dtype=float),
            "squelette": np.asarray(skeleton, dtype=float),
        }
        self.mean = {m: a.mean(axis=0) for m, a in self.raw.items()}
        self.std = {}
        self.vectors = {}
        for mode, values in self.raw.items():
            std = values.std(axis=0)
            self.std[mode] = np.where(std > 1e-12, std, 1.0)
            self.vectors[mode] = self.normalize(values, mode)
        # Chaque famille contribue à parts égales à la distance combinée au carré.
        self.vectors["combine"] = np.column_stack(
            (self.vectors["forme"], self.vectors["squelette"])
        ) / np.sqrt(2)

    def normalize(self, values, mode):
        return (values - self.mean[mode]) / self.std[mode] / np.sqrt(values.shape[-1])

    @classmethod
    def build(cls, folder):
        paths = sorted(
            p
            for p in Path(folder).rglob("*")
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )
        if len(paths) < 2:
            raise ValueError("La base doit contenir au moins deux images.")
        vectors = [extract(p) for p in paths]
        f, s = zip(*vectors)
        return cls(paths, f, s)

    def query_vector(self, path, mode):
        """Normalise une image externe avec les statistiques de la base."""
        f, s = extract(path)
        if mode == "combine":
            return np.concatenate(
                (self.normalize(f, "forme"), self.normalize(s, "squelette"))
            ) / np.sqrt(2)
        return self.normalize({"forme": f, "squelette": s}[mode], mode)

    def rank(self, vector, mode, exclude=None):
        """Trie les candidats par distance euclidienne et écarte la requête indexée."""
        distances = np.linalg.norm(self.vectors[mode] - vector, axis=1)
        if exclude is not None:
            distances[exclude] = np.inf
        order = np.argsort(distances, kind="stable")
        order = order[np.isfinite(distances[order])]
        return order, distances[order]

    def search(self, path, mode, k):
        path = Path(path).resolve()
        if k < 1:
            raise ValueError("K doit être positif.")
        exclude = self.paths.index(path) if path in self.paths else None
        vector = (
            self.vectors[mode][exclude]
            if exclude is not None
            else self.query_vector(path, mode)
        )
        order, distances = self.rank(vector, mode, exclude)
        return [(self.paths[i], float(d)) for i, d in zip(order[:k], distances[:k])]

    def export(self, destination):
        names = FORME_NAMES + SQUELETTE_NAMES
        with Path(destination).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                ["image", "classe", *names, *("combine_" + n for n in names)]
            )
            for i, p in enumerate(self.paths):
                writer.writerow(
                    [
                        p.name,
                        self.labels[i],
                        *self.raw["forme"][i],
                        *self.raw["squelette"][i],
                        *self.vectors["combine"][i],
                    ]
                )
