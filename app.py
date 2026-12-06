import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from graphiques import apprentissage, confusion, loss_mlp, precision_rappel
from modeles import CIBLE, CLASSES, experience, mettre_en_forme

st.set_page_config(page_title="Smart Campus | Occupation IoT", layout="wide")
st.title("Smart Campus")
st.write("Estimer l’occupation d’une salle à partir de 16 mesures issues de capteurs IoT.")
page = st.sidebar.radio("Navigation", ["Données", "Comparaison", "Courbes", "Prédiction"])
st.sidebar.markdown("[Source des données · UCI](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation)")


@st.cache_resource(show_spinner="Entraînement des quatre modèles et calcul des courbes…")
def resultats():
    return experience()


def afficher_figure(fig):
    st.pyplot(fig)
    plt.close(fig)


data, train, test, modeles, scores, matrices, probabilites, courbes = resultats()
x_test, y_test = mettre_en_forme(test)

if page == "Données":
    chiffres = st.columns(3)
    chiffres[0].metric("Mesures UCI", f"{len(data):,}".replace(",", " "))
    chiffres[1].metric("Entraînement · 22 décembre 2017", len(train))
    chiffres[2].metric("Test · à partir du 23 décembre 2017", len(test))
    st.subheader("Répartition des classes")
    repartition = pd.DataFrame({"Entraînement": train[CIBLE].value_counts(),
                                "Test": y_test.value_counts()}).reindex(CLASSES)
    repartition.index.name = "Personnes"
    st.dataframe(repartition)
    st.bar_chart(repartition, x_label="Personnes", y_label="Nombre de mesures")
    st.caption("La date sert à séparer les relevés. Les modèles utilisent uniquement les variables des capteurs.")
    st.subheader("Aperçu des relevés")
    st.dataframe(data.head(30), hide_index=True)

elif page == "Comparaison":
    st.header("Comparaison sur le test chronologique")
    st.dataframe(scores.style.format("{:.3f}"))
    st.download_button("Télécharger les métriques CSV", scores.to_csv().encode("utf-8-sig"),
                       file_name="metriques_test.csv", mime="text/csv")
    st.write(f"**Meilleur F1 macro sur ce test** · {scores.index[0]} ({scores.iloc[0]['F1 macro']:.3f}).")
    st.caption("Les moyennes macro donnent le même poids aux quatre classes. La Log Loss diminue lorsque les probabilités prédites s’améliorent.")
    nom = st.selectbox("Modèle pour la matrice de confusion", list(modeles))
    afficher_figure(confusion(matrices[nom], nom))

elif page == "Courbes":
    st.header("Courbes des modèles")
    onglets = st.tabs(["Log Loss", "Accuracy", "Précision–rappel", "Loss du MLP"])
    with onglets[0]:
        ensemble = st.radio("Ensemble pour la Log Loss", ["Validation", "Entraînement"], horizontal=True)
        afficher_figure(apprentissage(courbes, "Log Loss", ensemble))
        st.caption("Chaque point correspond à un nouvel entraînement. Le bloc de validation reste fixe.")
    with onglets[1]:
        ensemble = st.radio("Ensemble pour l’accuracy", ["Validation", "Entraînement"], horizontal=True)
        afficher_figure(apprentissage(courbes, "Accuracy", ensemble))
        st.caption("L’accuracy est la proportion de prédictions correctes, toutes classes confondues.")
    with onglets[2]:
        classe = st.selectbox("Nombre réel de personnes à détecter", CLASSES, index=1)
        afficher_figure(precision_rappel(y_test, probabilites, classe))
        st.caption("Une classe contre les trois autres sur le test. AP résume la courbe pour cette classe.")
    with onglets[3]:
        afficher_figure(loss_mlp(modeles["MLP"]))
        st.caption("Évolution de l’erreur interne du MLP sur les données d’entraînement à chaque époque.")

else:
    st.header("Tester un relevé de capteurs")
    classe = st.selectbox("Classe du relevé de démonstration", CLASSES)
    indices = test.index[y_test == classe].tolist()
    index = st.selectbox("Relevé du jeu de test", indices,
                         format_func=lambda i: str(test.loc[i, "Horodatage"]))
    reference = x_test.loc[[index]]
    manuel = st.checkbox("Modifier les valeurs des capteurs")
    entree = reference.copy()
    if manuel:
        with st.form(f"capteurs_{index}"):
            colonnes = st.columns(4)
            for i, variable in enumerate(reference.columns):
                entree[variable] = colonnes[i % 4].number_input(
                    variable, value=float(reference.iloc[0][variable]), format="%.6f")
            soumis = st.form_submit_button("Prédire")
        if not soumis:
            st.stop()
    else:
        st.metric("Nombre réel de personnes", int(y_test.loc[index]))
    with st.expander("Voir les 16 valeurs utilisées"):
        st.dataframe(entree, hide_index=True)
    lignes = []
    for nom, modele in modeles.items():
        ligne = {"Modèle": nom, "Personnes prédites": int(modele.predict(entree)[0])}
        ligne.update({f"P({c})": p for c, p in zip(modele.classes_, modele.predict_proba(entree)[0])})
        lignes.append(ligne)
    st.dataframe(pd.DataFrame(lignes).set_index("Modèle").style.format(
        {f"P({c})": "{:.1%}" for c in CLASSES}))
