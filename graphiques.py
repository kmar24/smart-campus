"""Graphiques communs à l'application et à l'export."""
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score, precision_recall_curve

from modeles import CLASSES

COULEURS = ["#2563eb", "#c2410c", "#047857", "#7e22ce"]


def apprentissage(courbes, metrique, ensemble):
    fig, ax = plt.subplots(figsize=(8, 4))
    selection = courbes[courbes["Ensemble"] == ensemble]
    for (nom, lignes), couleur in zip(selection.groupby("Modèle", sort=False), COULEURS):
        ax.plot(lignes["Mesures"], lignes[metrique], marker="o", label=nom, color=couleur)
    ax.set(xlabel="Nombre de mesures utilisées pour entraîner le modèle",
           ylabel=metrique, title=f"{metrique} · {ensemble}")
    if metrique == "Accuracy":
        ax.set_ylim(0, 1.03)
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    return fig


def precision_rappel(y, probabilites, classe):
    fig, ax = plt.subplots(figsize=(8, 4))
    cible = y == classe
    for (nom, proba), couleur in zip(probabilites.items(), COULEURS):
        precision, rappel, _ = precision_recall_curve(cible, proba[:, classe])
        ap = average_precision_score(cible, proba[:, classe])
        ax.step(rappel, precision, where="post", label=f"{nom} (AP {ap:.3f})", color=couleur)
    ax.axhline(cible.mean(), linestyle=":", color="#64748b", label="Proportion de la classe")
    ax.set(xlabel="Rappel", ylabel="Précision", title=f"Précision–rappel · {classe} personne(s)",
           xlim=(0, 1.02), ylim=(0, 1.04))
    ax.grid(alpha=.2)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def confusion(matrice, nom):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(matrice, display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set(xlabel="Classe prédite", ylabel="Classe réelle", title=nom)
    fig.tight_layout()
    return fig


def loss_mlp(modele):
    fig, ax = plt.subplots(figsize=(8, 4))
    valeurs = modele.named_steps["mlpclassifier"].loss_curve_
    ax.plot(range(1, len(valeurs) + 1), valeurs, color=COULEURS[3])
    ax.set(xlabel="Époque", ylabel="Loss d’entraînement", title="Loss par époque · MLP")
    ax.grid(alpha=.2)
    fig.tight_layout()
    return fig
