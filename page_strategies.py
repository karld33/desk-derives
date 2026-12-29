"""Page Options : grecques en direct et stratégies, réglées par curseurs."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from book.black_scholes import greeks
from book.strategies import PRESETS, breakevens, build, evaluate
from ui import BLUE, GREY, ORANGE, line, num, show

GREEKS = {"Prix": "price", "Delta": "delta", "Gamma": "gamma", "Vega": "vega",
          "Theta": "theta", "Rho": "rho"}
START = {"S": 100.0, "K": 100.0, "vol": 0.20, "r": 0.025, "q": 0.0, "T": 1.0}
AXES = {"Cours": ("S", np.linspace(1, 200, 400), 1, ""),
        "Volatilité": ("vol", np.linspace(0.01, 1.0, 300), 100, " %"),
        "Durée": ("T", np.linspace(0.005, 3.0, 400), 12, " mois")}


def digits(label):
    return {"Prix": 2, "Gamma": 4}.get(label, 3)


def tab_live():
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        kind = st.segmented_control("Option", ["Call", "Put"], default="Call", key="gv_kind") or "Call"
        p = {"S": st.slider("Cours", 1.0, 200.0, START["S"], 1.0, key="gv_S"),
             "K": st.slider("Strike", 1.0, 200.0, START["K"], 1.0, key="gv_K"),
             "vol": st.slider("Volatilité (%)", 1, 100, 20, key="gv_vol") / 100,
             "T": st.slider("Durée restante (mois)", 0.25, 36.0, 12.0, 0.25, key="gv_T") / 12,
             "r": st.slider("Taux (%)", -2.0, 10.0, 2.5, 0.25, key="gv_r") / 100,
             "q": st.slider("Dividende (%)", 0.0, 10.0, 0.0, 0.25, key="gv_q") / 100}
    sign = 1 if kind == "Call" else -1
    order = ("S", "K", "T", "vol", "r", "q")
    now = greeks(*[p[k] for k in order], sign)
    with right:
        for col, (label, key) in zip(st.columns(6), GREEKS.items()):
            col.metric(label, num(now[key], digits(label)))
        a, b = st.columns([1.6, 1])
        chosen = a.pills("Grecques à tracer (deux au maximum)", list(GREEKS), selection_mode="multi",
                         default=["Delta"], key="gv_greeks")
        axis = b.segmented_control("Axe horizontal", list(AXES), default="Cours", key="gv_axis") or "Cours"
        var, x, scale, unit = AXES[axis]
        for label in chosen[:2] or ["Delta"]:
            curve = lambda base: greeks(*[x if k == var else base[k] for k in order], sign)[GREEKS[label]]
            fig = go.Figure([line(x * scale, curve(START), "Réglages de départ", GREY, dash="dash"),
                             line(x * scale, curve(p), "Tes réglages", BLUE)])
            fig.add_scatter(x=[p[var] * scale], y=[now[GREEKS[label]]], mode="markers", name="Ton option",
                            marker=dict(color=ORANGE, size=11, line=dict(color="white", width=2)))
            show(fig, axis, label, height=420 if len(chosen) < 2 else 300, x_unit=unit)
        if len(chosen) > 2:
            st.caption("Seules les deux premières grecques sont tracées.")
        st.caption("Pour une unité. Vega pour 1 point de volatilité, theta pour un jour, rho pour 1 point de taux.")


def tab_strategies():
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        name = st.selectbox("Stratégie", list(PRESETS), index=2, key="so_name")
        width = st.slider("Écart entre les strikes (% du cours)", 2, 40, 10, key="so_width")
        months = st.slider("Première échéance (mois)", 1, 24, 3, key="so_months")
        vol = st.slider("Volatilité (%)", 5, 100, 25, key="so_vol") / 100
        r = st.slider("Taux (%)", -2.0, 10.0, 2.5, 0.25, key="so_rate") / 100
        q = st.slider("Dividende (%)", 0.0, 10.0, 2.0, 0.25, key="so_div") / 100
        elapsed = st.slider("Temps écoulé (% de la durée)", 0, 100, 0, 5, key="so_time")
        with st.expander("Modifier les jambes"):
            table = st.data_editor(
                pd.DataFrame(build(name, width, months), columns=["Type", "Strike (%)", "Mois", "Quantité"]),
                num_rows="dynamic", hide_index=True, width="stretch", key=f"so_legs_{name}_{width}_{months}",
                column_config={
                    "Type": st.column_config.SelectboxColumn(options=["Call", "Put", "Action"], required=True),
                    "Strike (%)": st.column_config.NumberColumn(min_value=1, max_value=500, required=True),
                    "Mois": st.column_config.NumberColumn(min_value=1, max_value=120, required=True),
                    "Quantité": st.column_config.NumberColumn(required=True)})
            st.caption("Quantité négative pour vendre. Strike et mois sont ignorés pour une action.")
    legs = [tuple(x) for x in table.dropna().itertuples(index=False)]
    if not legs:
        right.info("Ajoute au moins une jambe.")
        return

    spot = 100.0
    paid = evaluate(legs, spot, spot, vol, r, q)["price"]
    horizon = min([leg[2] for leg in legs if leg[0] != "Action"], default=12) / 12
    # On s'arrête juste avant l'échéance : les grecques y sont infinies au strike.
    t = min(elapsed / 100, 0.99) * horizon
    S = np.linspace(0.5, 1.5, 501) * spot
    end = evaluate(legs, spot, S, vol, r, q, horizon)["price"] - paid
    today = evaluate(legs, spot, S, vol, r, q, t)
    now = evaluate(legs, spot, spot, vol, r, q, t)
    with right:
        cols = st.columns(6)
        cols[0].metric("Prix payé", num(paid, 2), help="Négatif : tu encaisses.")
        for col, (label, key) in zip(cols[1:], list(GREEKS.items())[1:]):
            col.metric(label, num(now[key], digits(label)))
        show(go.Figure([line(S, today["price"] - paid, f"Après {num(t * 12, 1)} mois" if elapsed else "Aujourd'hui", ORANGE),
                        line(S, end, "À la première échéance", BLUE)]),
             "Cours (départ : 100)", "Résultat", height=350)
        points = breakevens(S, end)
        st.write("Points morts : " + (" et ".join(num(x, 2) for x in points) if len(points)
                                      else "aucun entre 50 et 150") + ".")
        label = st.segmented_control("Grecque selon le cours", list(GREEKS)[1:], default="Theta",
                                     key="so_greek") or "Theta"
        show(go.Figure([line(S, today[GREEKS[label]], label, BLUE)]), "Cours", label, height=280)
        st.caption("Même volatilité pour toutes les jambes, sans smile. Les grecques sont lues au cours de 100.")


def render():
    st.title("Options et stratégies")
    tabs = st.tabs(["Grecques en direct", "Stratégies"])
    with tabs[0]:
        tab_live()
    with tabs[1]:
        tab_strategies()
