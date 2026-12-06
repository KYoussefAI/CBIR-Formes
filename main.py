import argparse
from pathlib import Path

from evaluation import evaluate
from search import MODES, Index

ROOT = Path(__file__).resolve().parent


def display(index, path, mode, k):
    modes = MODES if mode == "all" else (mode,)
    path = Path(path)
    if not path.is_file():
        matches = [p for p in index.paths if p.name == str(path)]
        if len(matches) == 1:
            path = matches[0]
        else:
            raise ValueError(f"Image introuvable ou ambiguë : {path}")
    for m in modes:
        print(f"\nRequête : {path.name} | Vecteur : {m} | Distance euclidienne")
        for rank, (p, d) in enumerate(index.search(path, m, k), 1):
            print(f"{rank:2d}. {p.name:<24} {d:.6f}")


def main():
    parser = argparse.ArgumentParser(
        description="Recherche d’images par descripteurs de forme."
    )
    parser.add_argument(
        "--data", type=Path, default=ROOT / "Formes", help="Dossier des images"
    )
    commands = parser.add_subparsers(dest="command")
    s = commands.add_parser("search", help="Recherche par image")
    s.add_argument("image")
    s.add_argument("--mode", choices=(*MODES, "all"), default="all")
    s.add_argument("-k", type=int, default=10)
    e = commands.add_parser("evaluate", help="Évaluation complète")
    e.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    try:
        print("Construction de l’index…")
        index = Index.build(args.data)
        print(f"{len(index.paths)} images indexées.")
        if args.command == "search":
            display(index, args.image, args.mode, args.k)
        elif args.command == "evaluate":
            evaluate(index, args.out)
        else:
            while True:
                print("\n1. Rechercher  2. Évaluer  0. Quitter")
                choice = input("Choix : ").strip()
                if choice == "0":
                    break
                try:
                    if choice == "1":
                        path = (
                            input("Image (nom dans la base ou chemin externe) : ")
                            .strip()
                            .strip('"')
                        )
                        mode = (
                            input(
                                "Vecteur (forme/squelette/combine/all) [all] : "
                            ).strip()
                            or "all"
                        )
                        if mode not in (*MODES, "all"):
                            raise ValueError("Vecteur inconnu.")
                        k = int(input("Nombre de résultats [10] : ").strip() or "10")
                        display(index, path, mode, k)
                    elif choice == "2":
                        evaluate(index, ROOT / "results")
                    else:
                        print("Choix inconnu.")
                except (ValueError, OSError) as exc:
                    print(f"Erreur : {exc}")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Erreur : {exc}\n")
    except (KeyboardInterrupt, EOFError):
        print("\nFin du programme.")


if __name__ == "__main__":
    main()
