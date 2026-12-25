# Diaporama piloté par les gestes de la main

Reconnaissance en temps réel avec des méthodes classiques (OpenCV, scikit-image, scikit-learn). Python 3.9 ou plus.

| Touche (collecte) | Geste | Classe | Commande |
|---|---|---|---|
| 1 | Poing | `fist` | Pause |
| 2 | 1 doigt | `one_finger` | Sélectionner la diapo |
| 3 | 2 doigts | `two_fingers` | Diapo suivante |
| 4 | Main ouverte | `open_hand` | Lecture automatique |
| 5 | Pouce levé | `thumbs_up` | Valider la sélection |

## 1. Installation

Ouvrir un terminal dans le dossier du projet.

    python -m venv .venv

Activer l'environnement :

    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Linux / macOS

Installer les bibliothèques :

    pip install -r requirements.txt

Sans `requirements.txt` :

    pip install opencv-python numpy scikit-learn scikit-image matplotlib joblib

Cliquer sur la fenêtre OpenCV avant d'utiliser les touches.

## 2. Préparer la caméra et la segmentation

- Fixer la caméra devant un fond uni et contrasté, sans contre-jour.
- Lancer `python compare_params.py`.
- Sortir la main du cadre, appuyer sur `b`, placer la main, puis appuyer sur `s`.
- Ouvrir `outputs/comparaison_parametres.png`, choisir le masque le plus propre et reporter les valeurs dans `SEG_PARAMS` (`config.py`).
- `q` pour quitter.

## 3. Capturer le dataset

    python collect_data.py --participant 1 --session 1

1. Sortir la main du cadre et appuyer sur `b`.
2. Choisir le geste avec `1` à `5`.
3. Placer la main dans le cadre et vérifier la silhouette.
4. Appuyer sur `Espace` pour démarrer, bouger légèrement la main (position, angle, distance), puis appuyer sur `Espace` pour arrêter.
5. Répéter pour les 5 gestes.

| Touche | Action |
|---|---|
| `b` | Calibrer le fond |
| `p` | Participant suivant (1 à 3) |
| `n` | Session suivante (1 à 4) |
| `c` | Enregistrer les étapes du traitement |
| `q` | Quitter |

Une image est enregistrée au maximum toutes les 0,5 s, et seulement si la silhouette a assez changé.

**Objectif :** 3 participants × 2 sessions × 5 gestes × 25 à 30 images. Les participants 1 et 2 servent à l'entraînement, le participant 3 au test.

Les images sont rangées ainsi :

    dataset/
      participant_01/
        fist/
        one_finger/
        two_fingers/
        open_hand/
        thumbs_up/
      participant_02/
      participant_03/

Vérifier ensuite le dataset :

    python verify_dataset.py

## 4. Entraîner les modèles

    python features.py    # facultatif : visualiser les descripteurs HOG
    python train.py

| Modèle | Caractéristiques | Classifieur |
|---|---|---|
| M1 | Pixels | KNN (k = 5) |
| M2 | Pixels | SVM RBF |
| M3 | HOG | KNN (k = 5) |
| M4 | HOG | SVM RBF |

Les modèles sont enregistrés dans `models/`. M4 est copié dans `final_model.joblib`.

## 5. Évaluer les modèles

    python evaluate.py

Résultats dans `outputs/` : `resultats.md`, `rapports_par_classe.txt`, `confusion_matrices.png` et `erreurs_M*.png`.

## 6. Exécuter l'application

    python app.py

Pour utiliser un autre modèle :

    python app.py --model models/M2.joblib

Retirer la main, appuyer sur `b`, puis montrer un geste dans le cadre. Retirer la main permet de refaire le même geste.

| Touche | Action |
|---|---|
| `b` | Calibrer le fond |
| `d` / `a` | Diapo suivante / précédente |
| `r` | Réinitialiser le diaporama |
| `c` | Capturer l'écran et les étapes |
| `t` | Activer le mode essai |
| `k` | Changer de condition |
| `u` | Participant connu / nouveau |
| `0` à `5` | En mode essai : geste attendu (`0` = aucune main) |
| `q` | Quitter |

Bilan des essais en temps réel :

    python evaluate.py --essais

**Diapos personnelles :** placer des fichiers `.jpg` ou `.png` (`01.png`, `02.png`, ...) dans `images/`. Sinon, un mode d'emploi s'affiche. Le dossier `icons/` contient les images des gestes.

## Dépannage

| Problème | Solution |
|---|---|
| « Modèle absent » | Lancer `python train.py` |
| « Aucune image trouvée » | Capturer le dataset (étape 3) |
| « Impossible d'ouvrir la webcam » | Modifier `CAMERA_INDEX` dans `config.py` |
| Main mal détectée | Améliorer l'éclairage et recalibrer avec `b` |

Si `SEG_PARAMS` change, refaire la collecte et l'entraînement. Ne pas mettre `dataset/` ni `models/` dans Git.
