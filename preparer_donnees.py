"""
Prépare rapidement un jeu d'images humain / animal à partir de CIFAR-100 (inclus dans Keras).

CIFAR-100 contient 60 000 petites photos couleur (32 x 32 pixels) réparties en 100 classes :
  - humains : baby, boy, girl, man, woman
  - animaux : bear, fox, lion, tiger, wolf, elephant, ... (42 classes retenues ici)
Le programme tire au hasard N images de chaque côté et les range dans donnees/humain et donnees/animal.

Connexion internet nécessaire au premier lancement (téléchargement d'environ 160 Mo).

    python preparer_donnees.py --n 500

ATTENTION : ces images sont minuscules et floues. Elles servent à démarrer et à tester le programme.
Pour un modèle plus fiable sur de vraies photos, ajoutez aussi vos propres photos nettes dans
donnees/humain et donnees/animal (voir README).
"""
import argparse
import os

import numpy as np
from PIL import Image

NOMS = """apple aquarium_fish baby bear beaver bed bee beetle bicycle bottle bowl boy bridge bus butterfly camel can
castle caterpillar cattle chair chimpanzee clock cloud cockroach couch crab crocodile cup dinosaur dolphin elephant
flatfish forest fox girl hamster house kangaroo keyboard lamp lawn_mower leopard lion lizard lobster man maple_tree
motorcycle mountain mouse mushroom oak_tree orange orchid otter palm_tree pear pickup_truck pine_tree plain plate poppy
porcupine possum rabbit raccoon ray road rocket rose sea seal shark shrew skunk skyscraper snail snake spider squirrel
streetcar sunflower sweet_pepper table tank telephone television tiger tractor train trout tulip turtle wardrobe whale
willow_tree wolf woman worm""".split()

HUMAINS = {"baby", "boy", "girl", "man", "woman"}
ANIMAUX = {"bear", "beaver", "bee", "beetle", "butterfly", "camel", "caterpillar", "cattle", "cockroach", "crab",
           "crocodile", "dolphin", "elephant", "flatfish", "fox", "hamster", "kangaroo", "leopard", "lion", "lizard",
           "lobster", "mouse", "otter", "porcupine", "possum", "rabbit", "raccoon", "ray", "seal", "shark", "shrew",
           "skunk", "snail", "snake", "spider", "squirrel", "tiger", "trout", "turtle", "whale", "wolf", "worm"}
# Le chimpanzé est volontairement exclu (trop proche d'un humain pour une première version).


def construire(images, etiquettes, sortie, n, graine=42):
    """images : tableau (N, 32, 32, 3) ; etiquettes : tableau (N,) d'indices CIFAR-100."""
    assert len(NOMS) == 100
    rng = np.random.default_rng(graine)
    etiquettes = np.asarray(etiquettes).reshape(-1)
    resume = {}
    for dossier, groupe in (("humain", HUMAINS), ("animal", ANIMAUX)):
        indices_classes = [i for i, nom in enumerate(NOMS) if nom in groupe]
        candidats = np.flatnonzero(np.isin(etiquettes, indices_classes))
        choisis = rng.choice(candidats, size=min(n, len(candidats)), replace=False)
        cible = os.path.join(sortie, dossier)
        os.makedirs(cible, exist_ok=True)
        for k, i in enumerate(choisis, start=1):
            Image.fromarray(images[i]).save(os.path.join(cible, f"{dossier}_{k:04d}_{NOMS[etiquettes[i]]}.png"))
        resume[dossier] = len(choisis)
    return resume


def main():
    parseur = argparse.ArgumentParser(description="Prépare donnees/humain et donnees/animal depuis CIFAR-100")
    parseur.add_argument("--n", type=int, default=500, help="nombre d'images par classe (humain, animal)")
    parseur.add_argument("--out", default="donnees", help="dossier de sortie")
    args = parseur.parse_args()

    from tensorflow.keras.datasets import cifar100
    (x1, y1), (x2, y2) = cifar100.load_data(label_mode="fine")
    resume = construire(np.concatenate([x1, x2]), np.concatenate([y1, y2]), args.out, args.n)
    print(f"Images enregistrées dans '{args.out}' : {resume}")
    print("Lancez maintenant :\n  python humain_animal.py entrainer --donnees " + args.out + " --json resultats.json")


if __name__ == "__main__":
    main()
