"""
Distinguer un HUMAIN d'un ANIMAL sur une photo, avec MobileNetV2.

Deux modes de reconnaissance :
  1. "imagenet" (démonstration, sans entraînement) : le MobileNetV2 d'origine reconnaît 1 000 classes
     d'ImageNet. Les indices 0 à 397 sont des animaux ; on additionne leurs probabilités. ATTENTION :
     ImageNet n'a presque aucune classe "humain", donc ce mode répond "animal" ou "pas un animal".
  2. "entraine" (fiable) : MobileNetV2 sert d'extracteur de caractéristiques et une petite couche finale
     est entraînée sur VOS images (un sous-dossier par classe : animal/ et humain/).

Structure des données (le nom du sous-dossier sert d'étiquette) :
    donnees/
        animal/    photo_001.jpg, ...
        humain/    photo_001.jpg, ...

Utilisation :
    python humain_animal.py entrainer --donnees donnees
    python humain_animal.py predire --image photo.jpg --mode entraine
    python humain_animal.py predire --image photo.jpg --mode imagenet

Attention : projet pédagogique. Un modèle à deux classes répond toujours "humain" ou "animal",
même pour une photo qui ne montre ni l'un ni l'autre.
"""
import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image, ImageOps

DOSSIER = os.path.dirname(os.path.abspath(__file__))
POIDS_DEFAUT = os.path.join(DOSSIER, "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224.h5")
MODELE_DEFAUT = os.path.join(DOSSIER, "modele_humain_animal.keras")
CLASSES_IMAGENET = os.path.join(DOSSIER, "imagenet_class_index.json")

TAILLE = 224                 # taille d'entrée de MobileNetV2
EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
N_CLASSES_ANIMAUX = 398      # ImageNet : indices 0 à 397 = animaux
GRAINE = 42


# ----------------------------------------------------------------------
# 1. Images et modèle de base
# ----------------------------------------------------------------------
def pretraiter(chemin):
    """Ouvre une image, la met en RGB 224 x 224 et normalise les pixels entre -1 et 1
    (même formule que tf.keras.applications.mobilenet_v2.preprocess_input)."""
    img = ImageOps.exif_transpose(Image.open(chemin)).convert("RGB").resize((TAILLE, TAILLE))
    return np.asarray(img, dtype="float32") / 127.5 - 1.0


def charger_mobilenet(poids=POIDS_DEFAUT):
    """MobileNetV2 complet (1 000 classes ImageNet). Utilise le fichier .h5 s'il est présent,
    sinon tente de télécharger les poids officiels (connexion internet nécessaire)."""
    import tensorflow as tf

    if os.path.exists(poids):
        modele = tf.keras.applications.MobileNetV2(weights=None, include_top=True)
        modele.load_weights(poids)
    else:
        print(f"Fichier de poids introuvable ({poids}) : téléchargement des poids officiels...")
        modele = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=True)
    return modele


def noms_imagenet():
    with open(CLASSES_IMAGENET, encoding="utf-8") as f:
        d = json.load(f)
    return [d[str(i)][1].replace("_", " ") for i in range(1000)]


# ----------------------------------------------------------------------
# 2. Prédictions
# ----------------------------------------------------------------------
def predire_imagenet(modele, x):
    """Mode démonstration. Retourne P(animal) et les 3 classes ImageNet les plus probables."""
    p = modele.predict(x[None], verbose=0)[0]
    noms = noms_imagenet()
    haut = np.argsort(p)[::-1][:3]
    return {
        "p_animal": float(p[:N_CLASSES_ANIMAUX].sum()),
        "top3": [(noms[i], float(p[i])) for i in haut],
    }


def predire_entraine(modele, x):
    """Mode entraîné. La sortie du modèle est P(humain) ; P(animal) = 1 - P(humain)."""
    p_humain = float(modele.predict(x[None], verbose=0)[0][0])
    return {"p_humain": p_humain, "p_animal": 1.0 - p_humain}


# ----------------------------------------------------------------------
# 3. Données et évaluation
# ----------------------------------------------------------------------
def lister_images(dossier):
    classes = sorted(d for d in os.listdir(dossier) if os.path.isdir(os.path.join(dossier, d)))
    if len(classes) != 2:
        raise SystemExit(f"Il faut exactement 2 sous-dossiers dans '{dossier}' (par exemple animal et humain), "
                         f"trouvé : {classes}")
    chemins, etiquettes = [], []
    for indice, classe in enumerate(classes):
        base = os.path.join(dossier, classe)
        for fichier in sorted(os.listdir(base)):
            if fichier.lower().endswith(EXTENSIONS):
                chemins.append(os.path.join(base, fichier))
                etiquettes.append(indice)
    return chemins, np.array(etiquettes), classes


def metriques(y_vrai, proba, seuil=0.5):
    """Classe positive = la 2e classe par ordre alphabétique (ici 'humain')."""
    y_pred = (proba >= seuil).astype(int)
    vp = int(((y_pred == 1) & (y_vrai == 1)).sum())
    vn = int(((y_pred == 0) & (y_vrai == 0)).sum())
    fp = int(((y_pred == 1) & (y_vrai == 0)).sum())
    fn = int(((y_pred == 0) & (y_vrai == 1)).sum())
    n = len(y_vrai)

    def div(a, b):
        return a / b if b else 0.0

    exactitude = (vp + vn) / n
    precision, rappel = div(vp, vp + fp), div(vp, vp + fn)
    return {
        "n_test": n, "VP": vp, "FN": fn, "FP": fp, "VN": vn,
        "accuracy": exactitude, "precision": precision, "rappel": rappel,
        "specificite": div(vn, vn + fp), "f1": div(2 * precision * rappel, precision + rappel),
        "ic95_accuracy": 1.96 * math.sqrt(exactitude * (1 - exactitude) / n),
    }


# ----------------------------------------------------------------------
# 4. Entraînement : MobileNetV2 (gelé) + petite couche finale
# ----------------------------------------------------------------------
def entrainer(donnees, poids, epochs, modele_sortie, json_sortie=None):
    import tensorflow as tf
    from sklearn.model_selection import train_test_split

    debut = time.time()
    chemins, y, classes = lister_images(donnees)
    print(f"{len(chemins)} images, classes : {classes}")
    for i, c in enumerate(classes):
        print(f"  - {c} : {(y == i).sum()} images")
    if min((y == 0).sum(), (y == 1).sum()) < 10:
        raise SystemExit("Il faut au moins 10 images par classe (idéalement 100 ou plus).")

    # Découpage stratifié 70 % entraînement / 15 % validation / 15 % test (graine fixée)
    idx = np.arange(len(chemins))
    idx_tr, idx_te = train_test_split(idx, test_size=0.15, stratify=y, random_state=GRAINE)
    idx_tr, idx_va = train_test_split(idx_tr, test_size=0.15 / 0.85, stratify=y[idx_tr], random_state=GRAINE)

    def images(indices):
        return np.stack([pretraiter(chemins[i]) for i in indices])

    complet = charger_mobilenet(poids)
    base = tf.keras.Model(complet.input, complet.layers[-2].output)   # sortie : 1 280 caractéristiques
    base.trainable = False

    print("Extraction des caractéristiques (une seule fois)...")
    F = {nom: base.predict(images(ind), batch_size=32, verbose=0)
         for nom, ind in (("tr", idx_tr), ("va", idx_va), ("te", idx_te))}

    tete = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(F["tr"].shape[1],)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    tete.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])

    # Poids de classes (utile si une classe a moins d'images)
    n0, n1 = (y[idx_tr] == 0).sum(), (y[idx_tr] == 1).sum()
    poids_classes = {0: len(idx_tr) / (2 * n0), 1: len(idx_tr) / (2 * n1)}
    tf.keras.utils.set_random_seed(GRAINE)
    histo = tete.fit(
        F["tr"], y[idx_tr], validation_data=(F["va"], y[idx_va]), epochs=epochs, batch_size=32,
        class_weight=poids_classes, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
    )

    proba_test = tete.predict(F["te"], verbose=0).ravel()
    m = metriques(y[idx_te], proba_test)
    print(f"\n===== Résultats sur {m['n_test']} images de test (classe positive : {classes[1]}) =====")
    print(f"Exactitude : {100 * m['accuracy']:.1f} % (± {100 * m['ic95_accuracy']:.1f} point, IC 95 %)")
    print(f"Précision : {100 * m['precision']:.1f} %   Rappel : {100 * m['rappel']:.1f} %   "
          f"Spécificité : {100 * m['specificite']:.1f} %   F1 : {100 * m['f1']:.1f} %")
    print(f"Matrice : VP={m['VP']}  FN={m['FN']}  FP={m['FP']}  VN={m['VN']}")

    # Modèle complet (image -> P(humain)), enregistré pour l'application
    entree = tf.keras.Input(shape=(TAILLE, TAILLE, 3))
    final = tf.keras.Model(entree, tete(base(entree)))
    final.save(modele_sortie)
    print(f"Modèle enregistré : {modele_sortie}")

    if json_sortie:
        with open(json_sortie, "w", encoding="utf-8") as f:
            json.dump({"classes": classes, "classe_positive": classes[1],
                       "n_train": int(len(idx_tr)), "n_val": int(len(idx_va)), "n_test": int(len(idx_te)),
                       "epoques_effectuees": len(histo.history["loss"]), "metriques_test": m,
                       "duree_s": round(time.time() - debut, 1)}, f, indent=2, ensure_ascii=False)
    return m


# ----------------------------------------------------------------------
# 5. Programme principal
# ----------------------------------------------------------------------
def main():
    parseur = argparse.ArgumentParser(description="Humain ou animal ? (MobileNetV2)")
    sous = parseur.add_subparsers(dest="commande", required=True)

    e = sous.add_parser("entrainer", help="entraîne la couche finale sur vos images")
    e.add_argument("--donnees", default="donnees", help="dossier avec un sous-dossier par classe")
    e.add_argument("--poids", default=POIDS_DEFAUT, help="fichier .h5 des poids MobileNetV2")
    e.add_argument("--epochs", type=int, default=30)
    e.add_argument("--modele", default=MODELE_DEFAUT, help="fichier du modèle à enregistrer")
    e.add_argument("--json", help="fichier où enregistrer les résultats (JSON)")

    p = sous.add_parser("predire", help="classe une image")
    p.add_argument("--image", required=True)
    p.add_argument("--mode", choices=["imagenet", "entraine"], default="entraine")
    p.add_argument("--poids", default=POIDS_DEFAUT)
    p.add_argument("--modele", default=MODELE_DEFAUT)

    a = parseur.parse_args()
    if a.commande == "entrainer":
        if not os.path.isdir(a.donnees):
            raise SystemExit(f"Dossier '{a.donnees}' introuvable (voir le README).")
        entrainer(a.donnees, a.poids, a.epochs, a.modele, a.json)
        return

    x = pretraiter(a.image)
    if a.mode == "imagenet":
        r = predire_imagenet(charger_mobilenet(a.poids), x)
        verdict = "animal" if r["p_animal"] >= 0.5 else "pas un animal (humain ou autre)"
        print(f"{verdict} - P(animal) = {100 * r['p_animal']:.1f} %")
        for nom, pr in r["top3"]:
            print(f"   {nom} : {100 * pr:.1f} %")
    else:
        import tensorflow as tf
        r = predire_entraine(tf.keras.models.load_model(a.modele), x)
        verdict = "humain" if r["p_humain"] >= 0.5 else "animal"
        print(f"{verdict} - P(humain) = {100 * r['p_humain']:.1f} %, P(animal) = {100 * r['p_animal']:.1f} %")


if __name__ == "__main__":
    main()
