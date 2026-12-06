"""Entraînement et évaluation de l'estimation d'occupation."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DOSSIER = Path(__file__).resolve().parent
CIBLE = "Room_Occupancy_Count"
CLASSES = [0, 1, 2, 3]
GRAINE = 42


def charger():
    data = pd.read_csv(DOSSIER / "Occupancy_Estimation.csv")
    data.insert(0, "Horodatage", pd.to_datetime(data["Date"] + " " + data["Time"],
                                             format="%Y/%m/%d %H:%M:%S"))
    data = data.drop(columns=["Date", "Time"])
    return data.sort_values("Horodatage").reset_index(drop=True)


def nouveaux_modeles():
    return {
        "Régression logistique": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=500)),
        "SVM": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", probability=True, random_state=GRAINE)),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=GRAINE, n_jobs=2),
        "MLP": make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16),
                                            max_iter=400, random_state=GRAINE)),
    }


def mettre_en_forme(data):
    return data.drop(columns=["Horodatage", CIBLE]), data[CIBLE]


def score_courbe(modele, x, y):
    return (accuracy_score(y, modele.predict(x)),
            log_loss(y, modele.predict_proba(x), labels=CLASSES))


def experience():
    data = charger()
    train = data[data["Horodatage"] < "2017-12-23"].reset_index(drop=True)
    test = data[data["Horodatage"] >= "2017-12-23"].reset_index(drop=True)
    x_train, y_train = mettre_en_forme(train)
    x_test, y_test = mettre_en_forme(test)

    # Une validation chronologique à l'intérieur du jour d'entraînement.
    limite = int(train["Horodatage"].searchsorted(pd.Timestamp("2017-12-22 16:00")))
    premiere_taille = max(np.flatnonzero(y_train.to_numpy() == c)[0] for c in CLASSES) + 1
    tailles = np.linspace(premiere_taille + 30, limite, 5, dtype=int)
    courbes = []
    validation = y_train.iloc[limite:]
    assert set(validation) == set(CLASSES)

    for taille in tailles:
        x_prefixe, y_prefixe = x_train.iloc[:taille], y_train.iloc[:taille]
        for nom, modele in nouveaux_modeles().items():
            modele.fit(x_prefixe, y_prefixe)
            for ensemble, x, y in [
                ("Entraînement", x_prefixe, y_prefixe),
                ("Validation", x_train.iloc[limite:], validation),
            ]:
                accuracy, loss = score_courbe(modele, x, y)
                courbes.append({"Mesures": int(taille), "Modèle": nom,
                                "Ensemble": ensemble, "Accuracy": accuracy, "Log Loss": loss})

    modeles = nouveaux_modeles()
    mesures, matrices, probabilites = [], {}, {}
    for nom, modele in modeles.items():
        modele.fit(x_train, y_train)
        predictions = modele.predict(x_test)
        proba = modele.predict_proba(x_test)
        probabilites[nom] = proba
        mesures.append({
            "Modèle": nom,
            "Accuracy": accuracy_score(y_test, predictions),
            "Précision macro": precision_score(y_test, predictions, labels=CLASSES,
                                               average="macro", zero_division=0),
            "Rappel macro": recall_score(y_test, predictions, labels=CLASSES,
                                         average="macro", zero_division=0),
            "F1 macro": f1_score(y_test, predictions, labels=CLASSES,
                                average="macro", zero_division=0),
            "Log Loss": log_loss(y_test, proba, labels=CLASSES),
        })
        matrices[nom] = confusion_matrix(y_test, predictions, labels=CLASSES)
    tableau = pd.DataFrame(mesures).set_index("Modèle").sort_values("F1 macro", ascending=False)
    return data, train, test, modeles, tableau, matrices, probabilites, pd.DataFrame(courbes)


if __name__ == "__main__":
    _, train, test, _, tableau, _, _, courbes = experience()
    print(pd.DataFrame({"Entraînement": train[CIBLE].value_counts(),
                        "Test": test[CIBLE].value_counts()}).sort_index())
    print(tableau.round(4).to_string())
    print("Tailles utilisées :", courbes["Mesures"].unique())
