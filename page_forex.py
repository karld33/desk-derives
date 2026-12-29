"""Page Forex : terme, NDF, options et couverture d'une entreprise."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from book.barriers import KINDS, barrier_greeks
from fx import data
from fx.pricing import continuous, forward, hedges, ndf_settlement, option, outcomes
from ui import BLUE, GREEN, GREY, ORANGE, line, num, pct, show

TENORS = {"1 semaine": 7, "1 mois": 30, "3 mois": 91, "6 mois": 182, "9 mois": 273, "1 an": 365}


def decimals(pair):
    return {"JPY": 2, "KRW": 2}.get(pair[4:], 4)


def pip(pair):
    return 100 if decimals(pair) == 2 else 10_000


def two_rates(rates, pair):
    """Taux de la devise de cotation, puis de la devise de base."""
    return rates[pair[4:]] / 100, rates[pair[:3]] / 100


def spot_slider(pair, last, key):
    d = decimals(pair)
    return st.slider("Cours comptant", float(round(last * 0.8, d)), float(round(last * 1.2, d)),
                     float(round(last, d)), 10.0**-d, format=f"%.{d}f", key=f"{key}_{pair}")


def tab_forward(rates):
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        pair = st.selectbox("Paire", list(data.TICKERS), key="fx_pair")
        series, d = data.history(pair), decimals(pair)
        spot = spot_slider(pair, series.iloc[-1], "fx_spot")
        margin = st.slider("Marge de la banque (% du cours)", 0.0, 2.0, 0.3, 0.05, key="fx_margin") / 100
    base, quote = pair[:3], pair[4:]
    r_quote, r_base = two_rates(rates, pair)
    with right:
        rows = []
        for label, days in TENORS.items():
            F = forward(spot, r_quote, r_base, days / 365)
            rows.append({"Échéance": label, "Cours à terme": num(F, d), "Points": num((F - spot) * pip(pair), 1),
                         f"Le client achète {base}": num(F * (1 + margin), d),
                         f"Le client vend {base}": num(F * (1 - margin), d)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if r_quote == r_base:
            text = "Les deux taux sont égaux : le terme vaut le comptant."
        else:
            text = (f"Le {quote} rapporte {'plus' if r_quote > r_base else 'moins'} que le {base}. "
                    f"Le {base} vaut donc {'plus' if r_quote > r_base else 'moins'} cher à terme qu'au comptant. "
                    "Ce n'est pas une prévision, seulement l'écart de taux.")
        st.info(text)
        show(go.Figure([line(series.index, series, pair, BLUE)]), "", pair, height=300)


def tab_ndf(rates):
    st.write("Un NDF est un terme sans livraison : à l'échéance, on ne règle que la différence, en USD. "
             "Il sert pour les devises dont l'échange est limité.")
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        pair = st.selectbox("Paire", data.NDF, key="ndf_pair")
        d, spot = decimals(pair), data.history(pair).iloc[-1]
        amount = st.slider("Montant (milliers d'USD)", 100, 10_000, 1_000, 100, key="ndf_amount") * 1000
        months = st.slider("Durée (mois)", 1, 12, 3, key="ndf_months")
        way = st.radio("Le client", ["achète des USD", "vend des USD"], key="ndf_way")
        move = st.slider("Cours de fixing par rapport au comptant (%)", -30, 30, 5, key="ndf_move") / 100
    K = forward(spot, *two_rates(rates, pair), months / 12)
    sign = 1 if way.startswith("achète") else -1
    fixing = spot * (1 + move)
    with right:
        cols = st.columns(4)
        cols[0].metric("Comptant", num(spot, d))
        cols[1].metric("Cours du NDF", num(K, d))
        cols[2].metric("Fixing", num(fixing, d))
        cols[3].metric("Règlement (USD)", num(sign * ndf_settlement(amount, K, fixing)),
                       help="Positif : le client reçoit. Négatif : il paie.")
        x = spot * np.linspace(0.7, 1.3, 201)
        fig = go.Figure([line(x, sign * ndf_settlement(amount, K, x), "Règlement", BLUE)])
        fig.add_vline(x=K, line_color=GREY, line_dash="dash", annotation_text="Cours du NDF")
        fig.add_scatter(x=[fixing], y=[sign * ndf_settlement(amount, K, fixing)], mode="markers",
                        name="Fixing choisi", marker=dict(color=ORANGE, size=11, line=dict(color="white", width=2)))
        show(fig, f"Fixing {pair}", "Règlement (USD)", height=360)
        st.caption("Règlement = montant x (fixing - cours du NDF) / fixing. Cours calculé avec les taux directeurs : "
                   "le marché réel des NDF peut s'en écarter nettement.")


def tab_options(rates):
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        pair = st.selectbox("Paire", list(data.TICKERS), key="fo_pair")
        base, quote, d = pair[:3], pair[4:], decimals(pair)
        series = data.history(pair)
        spot = spot_slider(pair, series.iloc[-1], "fo_spot")
        way = st.segmented_control("Option", [f"Call {base}", f"Put {base}"], default=f"Call {base}",
                                   key=f"fo_way_{pair}") or f"Call {base}"
        months = st.slider("Durée (mois)", 1, 24, 6, key="fo_months")
        money = st.slider("Strike (% du cours à terme)", 80.0, 120.0, 100.0, 0.5, key="fo_strike") / 100
        vol = st.slider("Volatilité (%)", 1.0, 40.0, float(np.clip(round(data.realized_vol(series) * 100, 1), 1, 40)),
                        0.1, key=f"fo_vol_{pair}") / 100
        amount = st.slider(f"Montant (milliers de {base})", 100, 10_000, 1_000, 100, key="fo_amount") * 1000
        kind = st.selectbox("Barrière", ["Aucune", *KINDS], key="fo_barrier")
        if kind != "Aucune":
            side, knock = KINDS[kind]
            gap = st.slider("Distance de la barrière (%)", 0.5, 30.0, 8.0, 0.5, key="fo_gap") / 100
    T, sign = months / 12, 1 if way.startswith("Call") else -1
    r_quote, r_base = two_rates(rates, pair)
    F = forward(spot, r_quote, r_base, T)
    K = F * money
    x = spot * np.linspace(0.75, 1.25, 401)
    g = option(spot, K, T, vol, r_quote, r_base, sign)
    curves = [line(x, option(x, K, T, vol, r_quote, r_base, sign)["price"] * amount, "Option classique",
                   BLUE if kind == "Aucune" else GREY, dash="solid" if kind == "Aucune" else "dash")]
    if kind != "Aucune":
        H = spot * (1 - gap if side == "down" else 1 + gap)
        rest = (K, H, T, vol, continuous(r_quote, T), continuous(r_base, T), sign, side, knock)
        g = barrier_greeks(spot, *rest)
        curves.append(line(x, barrier_greeks(x, *rest)["price"] * amount, kind, BLUE))
    with right:
        cols = st.columns(4)
        cols[0].metric("Cours à terme", num(F, d))
        cols[1].metric("Strike", num(K, d))
        cols[2].metric(f"Prime ({base})", num(g["price"] * amount / spot))
        cols[3].metric("Prime (% du montant)", pct(g["price"] / spot))
        cols = st.columns(4)
        cols[0].metric(f"Prime ({quote})", num(g["price"] * amount))
        cols[1].metric(f"Delta ({base})", num(g["delta"] * amount), help="Montant à échanger au comptant pour se couvrir.")
        cols[2].metric(f"Vega ({quote})", num(g["vega"] * amount), help="Pour 1 point de volatilité.")
        cols[3].metric(f"Theta ({quote})", num(g["theta"] * amount), help="Pour un jour.")
        fig = go.Figure(curves)
        fig.add_vline(x=K, line_color=GREY, line_dash="dash", annotation_text="Strike")
        if kind != "Aucune":
            fig.add_vline(x=H, line_color=ORANGE, line_dash="dot", annotation_text="Barrière", annotation_position="bottom right")
        show(fig, f"Cours {pair}", f"Valeur ({quote})", height=360)
        other = "Put" if sign == 1 else "Call"
        st.caption(f"Un {way.lower().replace(base.lower(), base)} est aussi un {other.lower()} {quote}. Modèle de Garman-Kohlhagen. "
                   "La volatilité proposée est celle des 3 derniers mois, pas une volatilité implicite.")


def tab_client(rates):
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        who = st.radio("Entreprise de la zone euro", ["Exportateur (reçoit des devises)", "Importateur (paie en devises)"], key="fc_who")
        exporter = who.startswith("Exp")
        pair = st.selectbox("Paire", data.DELIVERABLE, key="fc_pair")
        quote, d = pair[4:], decimals(pair)
        series = data.history(pair)
        spot = float(series.iloc[-1])
        amount = st.slider(f"Montant (milliers de {quote})", 100, 20_000, 2_000, 100, key="fc_amount") * 1000
        months = st.slider("Échéance (mois)", 1, 18, 6, key="fc_months")
        gap = st.slider("Écart accepté avec le terme (%)", 0.0, 10.0, 2.0, 0.25, key="fc_gap") / 100
        vol = st.slider("Volatilité (%)", 1.0, 30.0, float(np.clip(round(data.realized_vol(series) * 100, 1), 1, 30)),
                        0.1, key=f"fc_vol_{pair}") / 100
        margin = st.slider("Marge de la banque (%)", 0.0, 1.5, 0.3, 0.05, key="fc_margin") / 100
    T, (r_quote, r_base) = months / 12, two_rates(rates, pair)
    F = forward(spot, r_quote, r_base, T)
    protection = F * (1 + gap if exporter else 1 - gap)
    terms = hedges(spot, T, vol, r_quote, r_base, amount, exporter, protection, margin)
    with right:
        st.write(f"Risque : une {'hausse' if exporter else 'baisse'} de {pair} "
                 f"{'réduit les euros reçus' if exporter else 'augmente les euros à payer'}.")
        cols = st.columns(4)
        cols[0].metric("Terme client", num(terms["client_forward"], d))
        cols[1].metric("Prime de l'option (EUR)", num(terms["premium"]))
        cols[2].metric("Tunnel : meilleur cours", num(terms["other"], d) if terms["other"] else "Impossible",
                       help="Sans prime, le client accepte de ne plus profiter du marché au-delà de ce cours.")
        cols[3].metric("Marge de la banque (EUR)", num(terms["margin"]))
        st.write(f"Pire cours garanti par l'option et le tunnel : {num(protection, d)}.")
        if not terms["other"]:
            st.warning("Accepte un écart plus grand avec le terme pour obtenir un tunnel sans prime.")
        x = spot * np.linspace(0.8, 1.2, 201)
        result = outcomes(terms, x, amount, exporter, r_base, T)
        colors = {"Sans couverture": GREY, "Terme": BLUE, "Option": ORANGE, "Tunnel": GREEN}
        fig = go.Figure([line(x, y, name, colors[name], dash="dash" if name == "Sans couverture" else "solid")
                         for name, y in result.items()])
        show(fig, f"{pair} à l'échéance", "Euros reçus" if exporter else "Euros payés", height=380)
        moves = np.array([-0.10, -0.05, 0, 0.05, 0.10])
        table = pd.DataFrame(outcomes(terms, spot * (1 + moves), amount, exporter, r_base, T))
        for c in table:
            table[c] = [num(v) for v in table[c]]
        table.insert(0, f"{pair} final", [num(spot * (1 + m), d) for m in moves])
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Chaque solution rapporte la même marge à la banque. La prime de l'option est comptée, financement compris.")


def render():
    if not data.DB_PATH.exists():
        data.update()
    st.title("Forex : change, options et couverture")
    with st.sidebar:
        st.header("Marché des changes")
        st.write(f"Cours du {data.history('EUR/USD').index[-1]:%d/%m/%Y}")
        if st.button("Actualiser les changes"):
            try:
                data.update()
                st.rerun()
            except Exception as error:
                st.error(f"Téléchargement impossible, données précédentes conservées ({error})")
        with st.expander("Taux par devise (%)"):
            rates = {c: st.number_input(c, -5.0, 100.0, v, 0.25, key=f"fx_rate_{c}")
                     for c, v in data.POLICY_RATES.items()}
        st.caption("Taux directeurs relevés le 29/12/2026, utilisés pour toutes les durées. Modifie-les si besoin.")
    tabs = st.tabs(["Comptant et terme", "NDF", "Options de change", "Couverture d'une entreprise"])
    for tab, content in zip(tabs, (tab_forward, tab_ndf, tab_options, tab_client)):
        with tab:
            content(rates)
