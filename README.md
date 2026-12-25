# Reconnaissance de gestes de la main en temps réel

Méthodes classiques uniquement (OpenCV, scikit-image, scikit-learn). Python 3.9 ou plus.

## Installation
    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Linux / macOS
    pip install -r requirements.txt

## Utilisation (dans cet ordre, depuis ce dossier)
1. `python compare_params.py` : choisir T et les noyaux, puis les reporter dans `config.py`.
   `b` = fond vide, `s` = comparer (main dans le cadre).
2. `python collect_data.py --participant 1 --session 1`
   `b` fond, `1`-`5` geste, espace démarrer/arrêter, `p` participant, `n` session,
   `c` capture des étapes, `q` quitter.
   Objectif : 2 sessions de 25 à 30 images par geste et par participant.
3. `python verify_dataset.py`
4. `python features.py` (visualisation HOG)
5. `python train.py`
6. `python evaluate.py`
7. `python app.py` : `b` fond, `q` quitter, `c` capture, `t` mode essai,
   `k` condition, `u` participant connu/nouveau, `0`-`5` geste attendu.
8. `python evaluate.py --essais`

Cliquer sur une fenêtre OpenCV avant d'utiliser les touches.

## Gestes et commandes
| Touche | Classe | Commande |
|---|---|---|
| 1 | fist | pause |
| 2 | one_finger | sélectionner |
| 3 | two_fingers | suivant |
| 4 | open_hand | lecture |
| 5 | thumbs_up | valider |

Placer des images dans `images/` pour le diaporama (facultatif).

## Conseils
- Caméra fixe, fond uni et contrasté, lumière stable, poignet visible.
- Recalibrer (`b`) après tout déplacement ou changement de lumière.
- Si vous changez `SEG_PARAMS`, refaire la collecte et l'entraînement.
- Le dataset et les modèles ne vont pas dans Git : les partager par un lien privé.
