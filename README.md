# Smart Campus

**Estimation de l’occupation d’une salle à partir de capteurs IoT**  
Kmar Kchaou · Faculté des sciences de Sfax

## Objectif

Prédire si une salle contient **0, 1, 2 ou 3 personnes** à partir de 16 variables issues de capteurs de température, de lumière, de bruit, de CO₂ et de présence infrarouge. L’application compare quatre modèles de classification et permet de tester leurs prédictions sur un relevé réel ou sur des valeurs saisies manuellement.

## Résultats

Les modèles sont entraînés sur les **1 462 relevés du 22 décembre 2017** et évalués sur les **8 667 relevés ultérieurs**.

| Modèle | Accuracy | Précision macro | Rappel macro | F1 macro ↑ | Log Loss ↓ |
|---|---:|---:|---:|---:|---:|
| Régression logistique | **97,52 %** | 0,962 | 0,842 | **0,876** | 0,314 |
| SVM | 94,95 % | 0,794 | 0,813 | 0,784 | **0,189** |
| Random Forest | 95,43 % | 0,892 | 0,753 | 0,805 | 0,190 |
| MLP | 91,70 % | 0,719 | 0,785 | 0,709 | 0,381 |

La régression logistique obtient le meilleur F1 macro. Le SVM obtient la Log Loss la plus basse. Le F1 macro donne le même poids aux quatre classes, ce qui aide à interpréter les résultats puisque le test contient surtout des relevés de salle vide.

## Lancer l’application en local

Télécharger le [dépôt GitHub](https://github.com/kmar24/smart-campus), puis ouvrir un terminal dans le dossier qui contient `app.py`. Avec **Python 3.12**, lancer les commandes suivantes.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Ouvrir [http://localhost:8501](http://localhost:8501). Dans **Courbes**, on peut consulter l’accuracy, la Log Loss, la précision–rappel par classe et la loss du MLP par époque. Dans **Prédiction**, sélectionner un relevé du jeu de test pour comparer les quatre prédictions à l’occupation réelle.

## Fichiers

| Fichier | Rôle |
|---|---|
| [app.py](https://github.com/kmar24/smart-campus/blob/main/app.py) | Interface de comparaison et de prédiction |
| `modeles.py` | Découpage chronologique, entraînement et évaluation |
| `graphiques.py` | Courbes et matrices de confusion |
| `Occupancy_Estimation.csv` | Données d’occupation |
| `requirements.txt` | Dépendances Python |

**Source des données**  
Singh, A. et Chaudhari, S. (2018). *Room Occupancy Estimation*. UCI Machine Learning Repository. [DOI 10.24432/C5P605](https://doi.org/10.24432/C5P605) · [Licence CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
