# Humain ou animal ? Classification d'images avec MobileNetV2

Application Python qui indique si une photo montre un **humain** ou un **animal**, avec MobileNetV2 (TensorFlow/Keras).

> **Avertissement** : projet pédagogique (Master MIB, Université de Dschang). Le modèle n'a que deux réponses possibles :
> une photo qui ne montre ni humain ni animal (objet, paysage) reçoit quand même l'une des deux réponses.

## Deux modes

| Mode | Principe | Fiabilité |
|---|---|---|
| **Modèle entraîné** | MobileNetV2 extrait les caractéristiques de l'image et une petite couche finale est entraînée sur *vos* images `animal/` et `humain/` | Fiable |
| **Démonstration ImageNet** | MobileNetV2 d'origine (1 000 classes) : on additionne les probabilités des classes animales (indices 0 à 397) | Indicative : ImageNet n'a presque aucune classe « humain » |

## Installation

```bash
pip install -r requirements.txt
```

Placer dans le dossier du projet le fichier de poids `mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224.h5`.
S'il est absent, le programme tente de télécharger les poids officiels (connexion internet nécessaire).

## Préparer les images

```
donnees/
    animal/    photo_001.jpg, ...   (chiens, chats, oiseaux, chevaux... variés)
    humain/    photo_001.jpg, ...   (personnes variées : âges, lieux, éclairages)
```

Démarrage rapide (connexion internet) : `python preparer_donnees.py --n 500` remplit `donnees/` avec des images de CIFAR-100 (humains : baby, boy, girl, man, woman ; animaux : 42 classes). Ces images font 32 x 32 pixels et sont floues : ajoutez aussi vos propres photos nettes pour que le modèle fonctionne sur de vraies photos.

Conseils : au moins 100 images par classe ; éviter les photos presque identiques (même personne ou même animal dans la même pose) ; ne pas mettre de photo contenant à la fois un humain et un animal.

## Utilisation

```bash
python humain_animal.py entrainer --donnees donnees --json resultats.json   # entraîne et évalue
python application.py                                                       # lance l'application
python humain_animal.py predire --image photo.jpg --mode entraine           # en ligne de commande
python humain_animal.py predire --image photo.jpg --mode imagenet
```

L'entraînement sépare les images en 70 % entraînement, 15 % validation et 15 % test (graine 42, séparation stratifiée), puis affiche
l'exactitude, la précision, le rappel, la spécificité, le F1 et la matrice de confusion sur le test (classe positive : `humain`).

## Tester un dossier de photos

Dans l'application, le bouton **TESTER UN DOSSIER** (mode « Modèle entraîné ») teste toutes les photos d'un dossier.
Ce dossier doit contenir deux sous-dossiers `humain/` et `animal/`, avec des photos que le modèle n'a pas vues pendant l'entraînement.
Le bilan (exactitude, précision, rappel, spécificité, F1, matrice de confusion) s'affiche, et le détail photo par photo est écrit dans `resultats_test.csv`.

## Fichiers

- `humain_animal.py` : chargement du modèle, entraînement, évaluation, prédiction
- `application.py` : interface graphique (Tkinter)
- `imagenet_class_index.json` : noms des 1 000 classes ImageNet (mode démonstration)
- `preparer_donnees.py` : crée rapidement `donnees/` à partir de CIFAR-100
- `requirements.txt` : bibliothèques nécessaires
- `resultats.json` : résultats de l'entraînement (exemple)
- `modele_humain_animal.keras` : modèle entraîné (créé par l'entraînement)

## Limites

Voir le rapport : photos limitées en nombre et en variété, un seul découpage, modèle à deux classes seulement, projet non validé pour un usage réel.
