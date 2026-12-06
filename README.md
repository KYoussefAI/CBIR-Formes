# CBIR-Formes

Recherche d’images parmi 180 silhouettes à partir de 9 descripteurs de forme et de 7 descripteurs du squelette. Le classement utilise la distance euclidienne entre vecteurs normalisés.

## Installation

Dans le dossier du dépôt, avec Python 3.10 à 3.14 sous Linux ou WSL :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Utilisation

Lancer `python main.py` pour ouvrir le menu. Pour comparer les cinq premiers résultats des trois modes, puis évaluer toute la base :

```bash
python main.py search apple-1.jpg --mode all -k 5
python main.py evaluate
```

Choisir `forme`, `squelette` ou `combine` pour utiliser un seul vecteur. La requête peut aussi être le chemin d’une image externe.

L’évaluation affiche la précision, le rappel et la mAP, puis écrit les tableaux et figures dans `results/`. Chaque requête est exclue de son classement. La classe `car` contient une seule image, ce qui laisse 179 requêtes évaluables.
