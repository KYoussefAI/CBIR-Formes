import csv
from collections import Counter
from pathlib import Path

import numpy as np

from search import MODES

KS = (1, 5, 10, 20)
DISPLAY = {
    "forme": "Forme / contour",
    "squelette": "Squelette",
    "combine": "Combinaison",
}


def metrics(relevant):
    """Calcule précision, rappel et précision moyenne sur le classement complet."""
    r = np.asarray(relevant, dtype=bool)
    total = int(r.sum())
    if not total:
        raise ValueError("Aucun résultat pertinent possible.")
    cum = np.cumsum(r)
    out = {}
    for k in KS:
        n = min(k, len(r))
        out[f"P@{k}"] = cum[n - 1] / n
        out[f"R@{k}"] = cum[n - 1] / total
    out["AP"] = np.sum((cum / np.arange(1, len(r) + 1)) * r) / total
    return out


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(index, out):
    """Évalue les trois modes sur les requêtes ayant au moins un autre pertinent."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts = Counter(index.labels)
    queries = [i for i, c in enumerate(index.labels) if counts[c] > 1]
    if not queries:
        raise ValueError("Aucune classe avec au moins deux images.")
    rows, rankings = [], []
    for mode in MODES:
        for i in queries:
            order, d = index.rank(index.vectors[mode][i], mode, exclude=i)
            relevant = index.labels[order] == index.labels[i]
            rows.append(
                {
                    "mode": mode,
                    "image": index.paths[i].name,
                    "classe": index.labels[i],
                    **metrics(relevant),
                }
            )
            for rank, (j, dist, rel) in enumerate(
                zip(order[:10], d[:10], relevant[:10]), 1
            ):
                rankings.append(
                    {
                        "mode": mode,
                        "requete": index.paths[i].name,
                        "rang": rank,
                        "resultat": index.paths[j].name,
                        "distance": float(dist),
                        "pertinent": int(rel),
                    }
                )
    keys = [key for k in KS for key in (f"P@{k}", f"R@{k}")] + ["AP"]

    def aggregate(sub):
        return {
            ("mAP" if k == "AP" else k): float(np.mean([r[k] for r in sub]))
            for k in keys
        }

    summary = [
        {
            "mode": m,
            "requetes": len(queries),
            **aggregate([r for r in rows if r["mode"] == m]),
        }
        for m in MODES
    ]
    classes = [
        {
            "mode": m,
            "classe": c,
            "requetes": counts[c],
            **aggregate([r for r in rows if r["mode"] == m and r["classe"] == c]),
        }
        for m in MODES
        for c in sorted(counts)
        if counts[c] > 1
    ]
    write_csv(out / "par_requete.csv", rows)
    write_csv(out / "comparaison.csv", summary)
    write_csv(out / "par_classe.csv", classes)
    write_csv(out / "top10.csv", rankings)
    index.export(out / "descripteurs.csv")
    plot(summary, classes, out)
    print(f"Images : {len(index.paths)} | Requêtes évaluées : {len(queries)}")
    print("Classes : " + ", ".join(f"{c} ({n})" for c, n in sorted(counts.items())))
    print(f"{'Mode':<15} {'P@1':>8} {'P@5':>8} {'P@10':>8} {'R@10':>8} {'mAP':>8}")
    for r in summary:
        print(
            f"{r['mode']:<15} "
            + " ".join(f"{r[k]:8.2%}" for k in ("P@1", "P@5", "P@10", "R@10", "mAP"))
        )
    return summary


def plot(summary, classes, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    keys = ["P@1", "P@5", "P@10", "R@10", "mAP"]
    x = np.arange(len(keys))
    for i, r in enumerate(summary):
        ax.bar(
            x + (i - 1) * 0.25,
            [100 * r[k] for k in keys],
            0.24,
            label=DISPLAY[r["mode"]],
        )
    ax.set(xticks=x, xticklabels=keys, ylim=(0, 105), ylabel="Score (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "comparaison.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
    cats = sorted({r["classe"] for r in classes})
    x = np.arange(len(cats))
    for i, m in enumerate(MODES):
        lookup = {r["classe"]: r["mAP"] for r in classes if r["mode"] == m}
        ax.bar(
            x + (i - 1) * 0.25, [100 * lookup[c] for c in cats], 0.24, label=DISPLAY[m]
        )
    ax.set(xticks=x, xticklabels=cats, ylim=(0, 105), ylabel="mAP par classe (%)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "par_classe.png", dpi=180)
    plt.close(fig)
