"""Page Barrières et turbos."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from book.barriers import KINDS, barrier_greeks, barrier_price, touch_probability, turbo
from book.black_scholes import greeks
from ui import BLUE, GREY, ORANGE, line, num, pct, show


def tab_barrier():
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        option = st.segmented_control("Option", ["Call", "Put"], default="Call", key="ba_kind") or "Call"
        kind = st.selectbox("Barrière", list(KINDS), key="ba_type")
        side, knock = KINDS[kind]
        K = st.slider("Strike (cours : 100)", 50.0, 150.0, 100.0, 1.0, key="ba_K")
        H = (st.slider("Niveau de la barrière", 40.0, 99.5, 90.0, 0.5, key="ba_down") if side == "down"
             else st.slider("Niveau de la barrière", 100.5, 180.0, 125.0, 0.5, key="ba_up"))
        T = st.slider("Durée (mois)", 1, 36, 12, key="ba_T") / 12
        vol = st.slider("Volatilité (%)", 5, 80, 20, key="ba_vol") / 100
        r = st.slider("Taux (%)", -2.0, 10.0, 2.5, 0.25, key="ba_r") / 100
        q = st.slider("Dividende (%)", 0.0, 10.0, 2.0, 0.25, key="ba_q") / 100
        watch = st.radio("Observation", ["Continue", "Quotidienne"], horizontal=True, key="ba_obs")
    sign = 1 if option == "Call" else -1
    rest = (K, H, T, vol, r, q, sign, side, knock, 1 / 252 if watch == "Quotidienne" else None)
    g = barrier_greeks(100.0, *rest)
    vanilla = greeks(100.0, K, T, vol, r, q, sign)["price"]
    with right:
        cols = st.columns(4)
        cols[0].metric("Prix", num(g["price"], 2))
        cols[1].metric("Option classique", num(vanilla, 2))
        cols[2].metric("Économie", pct(1 - g["price"] / vanilla, 0))
        cols[3].metric("Probabilité de toucher", pct(touch_probability(100.0, H, T, vol, r, q), 0),
                       help="Probabilité risque-neutre, en observation continue.")
        cols = st.columns(4)
        for col, (label, key) in zip(cols, [("Delta", "delta"), ("Gamma", "gamma"),
                                            ("Vega", "vega"), ("Theta", "theta")]):
            col.metric(label, num(g[key], 4 if key == "gamma" else 3))
        S = np.linspace(50, 150, 801)
        classic = greeks(S, K, T, vol, r, q, sign)
        exotic = barrier_greeks(S, *rest)
        what = st.segmented_control("Afficher", ["Prix", "Delta", "Vega"], default="Prix", key="ba_show") or "Prix"
        key = {"Prix": "price", "Delta": "delta", "Vega": "vega"}[what]
        y = exotic[key].copy()
        if what == "Delta":
            # Pas de delta calculable à cheval sur la barrière.
            level = H if watch == "Continue" else H * np.exp((-1 if side == "down" else 1) * 0.5826 * vol / np.sqrt(252))
            y[abs(S / level - 1) < 2e-4] = np.nan
        fig = go.Figure([line(S, classic[key], "Option classique", GREY, dash="dash"),
                         line(S, y, kind, BLUE)])
        fig.add_vline(x=H, line_color=ORANGE, line_dash="dot", annotation_text="Barrière")
        show(fig, "Cours", what, height=380)
        if knock == "out":
            st.info("Le client paie moins cher, mais perd sa protection si la barrière est touchée. "
                    "Pour le trader, le delta peut sauter près de la barrière : c'est le moment le plus dur à couvrir.")
        else:
            st.info("Le client paie moins cher, mais n'a rien tant que la barrière n'est pas touchée. "
                    "Une activante et une désactivante identiques valent ensemble une option classique.")
        st.caption("Volatilité constante, sans smile ni rebate. En pratique, le smile change beaucoup le prix d'une barrière.")


def tab_turbo():
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        way = st.segmented_control("Turbo", ["Call", "Put"], default="Call", key="tu_kind") or "Call"
        sign = 1 if way == "Call" else -1
        S = st.slider("Cours du sous-jacent", 50.0, 150.0, 100.0, 1.0, key="tu_S")
        gap = st.slider("Distance de la barrière (% du cours)", 1.0, 40.0, 10.0, 0.5, key="tu_gap") / 100
        ratio = st.select_slider("Parité", [1, 5, 10, 50, 100], value=10, key="tu_ratio")
        invested = st.slider("Montant investi (EUR)", 100, 10_000, 1_000, 100, key="tu_amount")
        vol = st.slider("Volatilité (%)", 5, 80, 20, key="tu_vol") / 100
        days = st.slider("Horizon (jours)", 1, 180, 30, key="tu_days")
    strike = S * (1 - sign * gap)
    value, leverage = turbo(S, strike, ratio, sign)
    with right:
        cols = st.columns(4)
        cols[0].metric("Prix du turbo", num(value, 2))
        cols[1].metric("Levier", "x" + num(leverage, 1))
        cols[2].metric("Barrière", num(strike, 2))
        cols[3].metric("Risque de tout perdre", pct(touch_probability(S, strike, days / 365, vol, 0.0, 0.0), 0),
                       help="Probabilité de toucher la barrière avant l'horizon, sans tendance de marché.")
        moves = np.linspace(-0.3, 0.3, 301)
        final = turbo(S * (1 + moves), strike, ratio, sign)[0]
        show(go.Figure([line(moves * 100, invested * sign * moves, "Sous-jacent sans levier", GREY, dash="dash"),
                        line(moves * 100, invested * (final / value - 1), "Turbo", BLUE)]),
             "Variation du sous-jacent", "Gain ou perte (EUR)", height=400, x_unit=" %")
        st.info("Un turbo suit le sous-jacent avec un levier, sans presque dépendre de la volatilité. "
                "S'il touche la barrière, même brièvement, tout le montant investi est perdu.")
        st.caption("Modèle simple : la barrière est égale au niveau de financement. "
                   "Frais de financement, écart achat-vente et risque de gap sont ignorés.")


def render():
    st.title("Barrières et turbos")
    tabs = st.tabs(["Options à barrière", "Turbos"])
    with tabs[0]:
        tab_barrier()
    with tabs[1]:
        tab_turbo()
