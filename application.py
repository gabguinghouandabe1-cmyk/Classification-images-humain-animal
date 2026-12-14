"""
Application : humain ou animal ? (MobileNetV2)

Lancer depuis le dossier du projet :  python application.py
Fichiers à garder dans le même dossier : humain_animal.py, imagenet_class_index.json,
mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224.h5 et modele_humain_animal.keras.
"""
import csv
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image, ImageOps, ImageTk

import humain_animal as ha

FOND = "#eef2f7"
BLEU = "#17365d"
ROUGE = "#b00020"
# Ordre alphabétique : animal = classe 0, humain = classe 1 (classe positive)
SOUS_DOSSIERS = ("animal", "humain")

fenetre = tk.Tk()
fenetre.title("Humain ou animal ? - MobileNetV2")
fenetre.geometry("820x940")
fenetre.configure(bg=FOND)

etat = {"chemin": None, "photo": None, "imagenet": None, "entraine": None}
messages = queue.Queue()
mode = tk.StringVar(value="entraine" if os.path.exists(ha.MODELE_DEFAUT) else "imagenet")


# ----------------------------------------------------------------------
# Interface (widgets)
# ----------------------------------------------------------------------
tk.Label(fenetre, text="HUMAIN OU ANIMAL ?", font=("Arial", 18, "bold"), bg=FOND, fg=BLEU).pack(pady=(18, 2))
tk.Label(fenetre, text="Classification d'images avec MobileNetV2", font=("Arial", 11), bg=FOND).pack()

cadre_mode = tk.LabelFrame(fenetre, text=" Mode ", bg=FOND, font=("Arial", 10, "bold"))
cadre_mode.pack(pady=12, padx=20, fill="x")
tk.Radiobutton(cadre_mode, text="Modèle entraîné sur mes images (fiable)", variable=mode, value="entraine",
               bg=FOND, anchor="w").pack(fill="x", padx=10)
tk.Radiobutton(cadre_mode, text="Démonstration ImageNet (sans entraînement, peu fiable pour les humains)",
               variable=mode, value="imagenet", bg=FOND, anchor="w").pack(fill="x", padx=10)

zone_image = tk.Label(fenetre, text="Aucune image sélectionnée", width=50, height=15, bg="white", relief="groove")
zone_image.pack(pady=10)

resultats = tk.Label(fenetre, text="Les résultats apparaîtront ici", font=("Arial", 12), bg=FOND,
                     fg=BLEU, justify="left", wraplength=740)
resultats.pack(pady=10)


def afficher(texte, couleur=BLEU, gras=False):
    resultats.config(text=texte, fg=couleur, font=("Arial", 12, "bold" if gras else "normal"))


def charger_entraine():
    """Charge le modèle entraîné une seule fois (il reste en mémoire ensuite)."""
    if etat["entraine"] is None:
        import tensorflow as tf
        etat["entraine"] = tf.keras.models.load_model(ha.MODELE_DEFAUT)
    return etat["entraine"]


def activer(actif):
    """Active ou désactive les boutons pendant un calcul."""
    etat_bouton = "normal" if actif else "disabled"
    for bouton in (bouton_choisir, bouton_analyser, bouton_dossier):
        bouton.config(state=etat_bouton)


# ----------------------------------------------------------------------
# Une seule image
# ----------------------------------------------------------------------
def choisir_image():
    chemin = filedialog.askopenfilename(title="Choisir une image",
                                        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
    if not chemin:
        return
    try:
        image = ImageOps.exif_transpose(Image.open(chemin)).convert("RGB")
    except Exception as erreur:
        messagebox.showerror("Erreur", f"Image illisible : {erreur}")
        return
    image.thumbnail((400, 250))
    etat["chemin"] = chemin
    etat["photo"] = ImageTk.PhotoImage(image)
    zone_image.config(image=etat["photo"], text="", width=400, height=250)
    afficher("Image sélectionnée. Cliquez sur ANALYSER.")


def travail(chemin, choix):
    """Exécuté dans un fil séparé pour ne pas figer la fenêtre."""
    try:
        x = ha.pretraiter(chemin)
        if choix == "imagenet":
            if etat["imagenet"] is None:
                etat["imagenet"] = ha.charger_mobilenet()
            messages.put(("ok", choix, ha.predire_imagenet(etat["imagenet"], x)))
        else:
            if not os.path.exists(ha.MODELE_DEFAUT):
                messages.put(("erreur", choix, "Le modèle entraîné n'existe pas encore : lancez d'abord\n"
                                                "python humain_animal.py entrainer --donnees donnees"))
                return
            messages.put(("ok", choix, ha.predire_entraine(charger_entraine(), x)))
    except Exception as erreur:
        messages.put(("erreur", choix, str(erreur)))


def analyser():
    if etat["chemin"] is None:
        messagebox.showwarning("Attention", "Veuillez sélectionner une image.")
        return
    afficher("Analyse de l'image en cours...", "blue")
    activer(False)
    threading.Thread(target=travail, args=(etat["chemin"], mode.get()), daemon=True).start()


# ----------------------------------------------------------------------
# Un dossier entier (sous-dossiers humain/ et animal/)
# ----------------------------------------------------------------------
def tester_dossier():
    if mode.get() != "entraine":
        messagebox.showwarning("Mode", "Le test de dossier utilise le mode « Modèle entraîné ».\n"
                                       "Sélectionnez ce mode.")
        return
    if not os.path.exists(ha.MODELE_DEFAUT):
        messagebox.showerror("Erreur", "Le modèle entraîné n'existe pas encore.\nLancez d'abord l'entraînement.")
        return
    dossier = filedialog.askdirectory(title="Dossier qui contient les sous-dossiers humain et animal")
    if not dossier:
        return
    manquants = [c for c in SOUS_DOSSIERS if not os.path.isdir(os.path.join(dossier, c))]
    if manquants:
        messagebox.showerror("Structure incorrecte",
                             "Il manque le(s) sous-dossier(s) : " + ", ".join(manquants) +
                             "\n\nLe dossier choisi doit contenir :\n  humain\n  animal")
        return
    afficher("Test du dossier en cours... (cela peut prendre quelques minutes)", "blue")
    activer(False)
    threading.Thread(target=travail_dossier, args=(dossier,), daemon=True).start()


def travail_dossier(dossier):
    """Teste toutes les photos du dossier, calcule les métriques et écrit resultats_test.csv."""
    try:
        modele = charger_entraine()
        fichiers = []
        for indice, classe in enumerate(SOUS_DOSSIERS):
            base = os.path.join(dossier, classe)
            for nom in sorted(os.listdir(base)):
                if nom.lower().endswith(ha.EXTENSIONS):
                    fichiers.append((os.path.join(base, nom), indice))
        if not fichiers:
            raise ValueError("Aucune image trouvée dans les sous-dossiers humain et animal.")

        lignes, y, proba, erreurs = [], [], [], 0
        total = len(fichiers)
        for k, (chemin, vraie) in enumerate(fichiers, start=1):
            try:
                p = ha.predire_entraine(modele, ha.pretraiter(chemin))["p_humain"]
            except Exception:
                erreurs += 1
                continue
            y.append(vraie)
            proba.append(p)
            lignes.append([os.path.relpath(chemin, dossier), SOUS_DOSSIERS[vraie],
                           "humain" if p >= 0.5 else "animal", f"{p:.4f}".replace(".", ",")])
            if k % 5 == 0 or k == total:
                messages.put(("progres", "dossier", f"Test en cours : {k} / {total} photos..."))

        if not y:
            raise ValueError("Aucune image n'a pu être lue.")
        m = ha.metriques(np.array(y), np.array(proba))

        sortie = os.path.join(ha.DOSSIER, "resultats_test.csv")
        with open(sortie, "w", newline="", encoding="utf-8-sig") as f:
            ecrivain = csv.writer(f, delimiter=";")
            ecrivain.writerow(["fichier", "vraie_classe", "prediction", "p_humain"])
            ecrivain.writerows(lignes)

        messages.put(("ok", "dossier", {"m": m, "sortie": sortie, "n_erreurs": erreurs}))
    except Exception as erreur:
        messages.put(("erreur", "dossier", str(erreur)))


def afficher_bilan(r):
    m = r["m"]
    texte = (f"BILAN DU TEST : {m['n_test']} photos\n\n"
             f"Exactitude : {100 * m['accuracy']:.1f} %  (± {100 * m['ic95_accuracy']:.1f} points)\n"
             f"Précision : {100 * m['precision']:.1f} %   Rappel : {100 * m['rappel']:.1f} %\n"
             f"Spécificité : {100 * m['specificite']:.1f} %   F1 : {100 * m['f1']:.1f} %\n\n"
             f"Matrice : VP={m['VP']}  FN={m['FN']}  FP={m['FP']}  VN={m['VN']}\n"
             f"Classe positive : humain")
    if r["n_erreurs"]:
        texte += f"\n\n{r['n_erreurs']} image(s) illisible(s), ignorée(s)."
    texte += f"\n\nDétail photo par photo : {r['sortie']}"
    afficher(texte, gras=True)


# ----------------------------------------------------------------------
# Réception des résultats des fils de calcul
# ----------------------------------------------------------------------
def lire_messages():
    try:
        while True:
            statut, choix, contenu = messages.get_nowait()
            if statut == "progres":
                afficher(contenu, "blue")
                continue
            activer(True)
            if statut == "erreur":
                afficher("Erreur : " + contenu, ROUGE)
            elif choix == "dossier":
                afficher_bilan(contenu)
            elif choix == "entraine":
                ph = contenu["p_humain"]
                verdict = "HUMAIN" if ph >= 0.5 else "ANIMAL"
                sure = max(ph, 1 - ph)
                texte = f"RÉSULTAT : {verdict}\n\nHumain : {100 * ph:.1f} %\nAnimal : {100 * (1 - ph):.1f} %"
                if sure < 0.7:
                    texte += "\n\nRésultat incertain : le modèle hésite."
                texte += ("\n\nLe modèle ne connaît que deux catégories : une photo ni humaine ni animale\n"
                          "reçoit quand même une réponse.")
                afficher(texte, gras=True)
            else:
                pa = contenu["p_animal"]
                verdict = "ANIMAL" if pa >= 0.5 else "PAS UN ANIMAL (humain ou autre)"
                texte = (f"DÉMONSTRATION : {verdict}\n\nProbabilité d'animal : {100 * pa:.1f} %\n\n"
                         "Classes ImageNet les plus probables :\n")
                texte += "\n".join(f"  {i}. {nom} : {100 * p:.1f} %"
                                   for i, (nom, p) in enumerate(contenu["top3"], 1))
                texte += "\n\nImageNet n'a pas de classe « humain » : ce mode est indicatif."
                afficher(texte, gras=True)
    except queue.Empty:
        pass
    fenetre.after(100, lire_messages)


# ----------------------------------------------------------------------
# Boutons
# ----------------------------------------------------------------------
boutons = tk.Frame(fenetre, bg=FOND)
boutons.pack(pady=10)
bouton_choisir = tk.Button(boutons, text="CHOISIR UNE IMAGE", command=choisir_image, bg="#1976d2", fg="white",
                           font=("Arial", 11, "bold"), padx=15, pady=10)
bouton_choisir.pack(side="left", padx=8)
bouton_analyser = tk.Button(boutons, text="ANALYSER", command=analyser, bg="#198754", fg="white",
                            font=("Arial", 11, "bold"), padx=20, pady=10)
bouton_analyser.pack(side="left", padx=8)
bouton_dossier = tk.Button(boutons, text="TESTER UN DOSSIER", command=tester_dossier, bg="#6f42c1", fg="white",
                           font=("Arial", 11, "bold"), padx=15, pady=10)
bouton_dossier.pack(side="left", padx=8)

lire_messages()
fenetre.mainloop()
