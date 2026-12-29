"""Page Stratégies d'options : construire une position et lire ses grecques."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from book.strategies import PRESETS, breakevens, evaluate
from ui import BLUE, GREY, ORANGE, line, num, show

GREEKS = {"Delta": "delta", "Gamma": "gamma", "Vega": "vega", "Theta": "theta", "Rho": "rho"}


def render():
    st.title("Stratégies d'options")
    st.write("Choisis une stratégie ou modifie ses jambes, puis regarde son résultat et ses grecques.")
    c = st.columns(5)
    name = c[0].selectbox("Stratégie", list(PRESETS), index=2, key="so_name")
    spot = c[1].number_input("Cours", 1.0, None, 100.0, 1.0, key="so_spot")
    vol = c[2].number_input("Volatilité (%)", 1.0, 200.0, 25.0, 1.0, key="so_vol") / 100
    r = c[3].number_input("Taux (%)", -2.0, 20.0, 2.5, 0.25, key="so_rate") / 100
    q = c[4].number_input("Dividende (%)", 0.0, 20.0, 2.0, 0.25, key="so_div") / 100

    left, right = st.columns([1, 1.6])
    with left:
        table = st.data_editor(
            pd.DataFrame(PRESETS[name], columns=["Type", "Strike (%)", "Mois", "Quantité"]),
            num_rows="dynamic", hide_index=True, width="stretch", key=f"so_legs_{name}",
            column_config={
                "Type": st.column_config.SelectboxColumn(options=["Call", "Put", "Action"], required=True),
                "Strike (%)": st.column_config.NumberColumn(min_value=1, max_value=500, required=True),
                "Mois": st.column_config.NumberColumn(min_value=1, max_value=60, required=True),
                "Quantité": st.column_config.NumberColumn(required=True)})
        st.caption("Strike en % du cours. Quantité négative pour vendre. "
                   "Le strike et la durée sont ignorés pour une action.")
    legs = [tuple(x) for x in table.dropna().itertuples(index=False)]
    if not legs:
        st.info("Ajoute au moins une jambe.")
        return

    now = evaluate(legs, spot, spot, vol, r, q)
    options = [leg[2] for leg in legs if leg[0] != "Action"]
    horizon = min(options, default=12) / 12
    S = np.linspace(0.5, 1.5, 501) * spot
    end = evaluate(legs, spot, S, vol, r, q, horizon)["price"] - now["price"]
    today = evaluate(legs, spot, S, vol, r, q)
    with right:
        show(go.Figure([line(S, today["price"] - now["price"], "Aujourd'hui", ORANGE),
                        line(S, end, f"Dans {num(horizon * 12)} mois", BLUE)]),
             "Cours", "Résultat", height=330)

    points = breakevens(S, end)
    cols = st.columns(6)
    cols[0].metric("Prix payé", num(now["price"], 2), help="Négatif : tu encaisses.")
    for col, (label, key) in zip(cols[1:], GREEKS.items()):
        col.metric(label, num(now[key], 4 if key == "gamma" else 3))
    st.write("Point(s) mort(s) à la première échéance : "
             + (", ".join(num(x, 2) for x in points) if len(points) else "aucun entre 50 % et 150 % du cours") + ".")
    st.caption("Pour une unité de sous-jacent. Vega pour 1 point de volatilité, theta pour un jour, "
               "rho pour 1 point de taux. Même volatilité pour toutes les jambes, sans smile.")

    label = st.radio("Grecque selon le cours", list(GREEKS), index=3, horizontal=True, key="so_greek")
    fig = go.Figure([line(S, today[GREEKS[label]], label, BLUE)])
    fig.add_vline(x=spot, line_color=GREY, line_dash="dash", annotation_text="Cours actuel")
    show(fig, "Cours", label, height=300)
