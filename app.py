"""Point d'entrée : streamlit run app.py"""
import streamlit as st

import page_autocall
import page_book
import page_strategies
import page_taux

st.set_page_config(page_title="Desk dérivés", layout="wide")


def home():
    st.title("Desk dérivés")
    st.write("Pricing, couverture et structuration de produits dérivés, sur des données de marché réelles.")
    columns = st.columns(2)
    for i, (page, text) in enumerate(PROJECTS):
        with columns[i % 2].container(border=True, height="stretch"):
            st.page_link(page)
            st.write(text)


BOOK = st.Page(page_book.render, title="Book d'options", url_path="book")
STRATEGIES = st.Page(page_strategies.render, title="Stratégies d'options", url_path="strategies")
RATES = st.Page(page_taux.render, title="Options de taux", url_path="taux")
AUTOCALLS = st.Page(page_autocall.render, title="Autocalls", url_path="autocalls")
PROJECTS = [
    (BOOK, "Gérer un portefeuille fictif d'options sur l'Euro Stoxx 50 et cinq actions : grecques, "
           "couverture en delta, gamma et vega, P&L expliqué. Un mode entraînement rejoue des périodes passées."),
    (STRATEGIES, "Construire un straddle, un butterfly ou toute autre combinaison, et lire son résultat, "
                 "ses points morts et ses grecques."),
    (RATES, "Pricer des caps, floors et swaptions, couvrir une option en delta, structurer une note "
            "range accrual et comparer les couvertures d'une entreprise emprunteuse."),
    (AUTOCALLS, "Structurer des notes Athena et Phoenix sur le S&P 500 et l'Euro Stoxx 50 : coupon, grecques, "
                "couverture vue de la banque et test sur l'historique."),
]

st.navigation({
    "": [st.Page(home, title="Accueil", default=True)],
    "Trading": [BOOK, STRATEGIES],
    "Taux": [RATES],
    "Structuration": [AUTOCALLS],
}).run()
