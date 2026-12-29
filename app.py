"""Point d'entrée : streamlit run app.py"""
import streamlit as st

import page_autocall
import page_barrieres
import page_book
import page_forex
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
STRATEGIES = st.Page(page_strategies.render, title="Options et stratégies", url_path="strategies")
BARRIERS = st.Page(page_barrieres.render, title="Barrières et turbos", url_path="barrieres")
FOREX = st.Page(page_forex.render, title="Forex", url_path="forex")
RATES = st.Page(page_taux.render, title="Options de taux", url_path="taux")
AUTOCALLS = st.Page(page_autocall.render, title="Autocalls", url_path="autocalls")
PROJECTS = [
    (BOOK, "Gérer un portefeuille fictif d'options sur l'Euro Stoxx 50 et cinq actions : grecques, "
           "couverture en delta, gamma et vega, P&L expliqué. Un mode entraînement rejoue des périodes passées."),
    (STRATEGIES, "Faire bouger les grecques avec des curseurs, puis construire un straddle, un butterfly "
                 "ou toute autre combinaison."),
    (BARRIERS, "Pricer des options activantes et désactivantes, comprendre leur risque près de la barrière, "
               "et mesurer le levier d'un turbo."),
    (FOREX, "Calculer des termes et des NDF, pricer des options de change et couvrir un exportateur "
            "ou un importateur."),
    (RATES, "Pricer des caps, floors et swaptions, couvrir une option en delta, structurer une note "
            "range accrual et comparer les couvertures d'une entreprise emprunteuse."),
    (AUTOCALLS, "Structurer des notes Athena et Phoenix sur le S&P 500 et l'Euro Stoxx 50 : coupon, grecques, "
                "couverture vue de la banque et test sur l'historique."),
]

st.navigation({
    "": [st.Page(home, title="Accueil", default=True)],
    "Options actions": [BOOK, STRATEGIES, BARRIERS],
    "Taux et change": [RATES, FOREX],
    "Structuration": [AUTOCALLS],
}).run()
