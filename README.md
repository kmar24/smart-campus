# Smart Campus · Estimation de l’occupation d’une salle

Projet de machine learning de kmar kchaou · Faculté des sciences de Sfax.

**Objectif** — prédire si une salle contient 0, 1, 2 ou 3 personnes à partir de 16 variables de capteurs.

## Lancer l’application

1. Extraire le ZIP et ouvrir un terminal dans le dossier `Smart_Campus`.
2. Avec Python 3.12, lancer les commandes suivantes. Le préfixe `py -3.12` peut remplacer `python` sous Windows si nécessaire.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

3. Ouvrir l’adresse locale affichée dans le terminal, généralement http://localhost:8501. Le premier chargement entraîne les modèles et calcule les courbes. Le CSV est déjà inclus. L’installation initiale des bibliothèques nécessite Internet.

Pour recalculer les métriques dans le terminal, lancer `python modeles.py`.

## Démonstration

1. **Données** — présenter les capteurs et le déséquilibre des classes.
2. **Comparaison** — examiner le F1 macro, la Log Loss et la matrice de confusion.
3. **Courbes** — comparer la Log Loss et l’accuracy sur la validation chronologique, puis choisir une classe pour la courbe précision–rappel du test. Le dernier onglet affiche la loss interne du MLP par époque.
4. **Prédiction** — sélectionner par exemple la classe 3 et un relevé du test. Comparer les quatre prédictions au nombre réel. Le mode manuel permet de modifier les mesures de départ et affiche les nouvelles prédictions.

## Organisation

| Fichier | Rôle |
| --- | --- |
| `app.py` | Interface Streamlit |
| `modeles.py` | Chargement, découpage, entraînement et métriques |
| `graphiques.py` | Fonctions de tracé |
| `Occupancy_Estimation.csv` | CSV UCI original |
| `resultats/` | Métriques, points des courbes et figures de référence |

## Protocole

On entraîne les modèles finaux sur les 1 462 mesures du 22 décembre 2017. Les 8 667 mesures ultérieures forment le test final. Le tri et le découpage utilisent l’horodatage. Les modèles utilisent uniquement les variables des capteurs. Le SVM, la régression logistique et le MLP standardisent les données dans leurs pipelines. Random Forest utilise les variables brutes.

Les courbes d’apprentissage utilisent cinq préfixes chronologiques avant 16 h le 22 décembre. Le bloc situé après la coupure du même jour sert à la validation. Les préfixes doivent contenir les quatre classes. Les courbes précision–rappel reposent sur les probabilités du test final, pour une classe contre toutes les autres. Les entraînements du MLP sur les préfixes atteignent la limite de 400 itérations. Les résultats proviennent d’une seule salle et le jeu de test est dominé par la classe vide.

## Source des données

Singh, A. et Chaudhari, S. (2018). *Room Occupancy Estimation* [jeu de données]. UCI Machine Learning Repository. [DOI 10.24432/C5P605](https://doi.org/10.24432/C5P605). [Licence CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Le CSV distribué est celui de l’archive UCI, conservé sans modification.
