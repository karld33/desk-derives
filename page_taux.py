"""Page Options de taux : pricing, couverture et structuration."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pricer_taux import client, data, hedging
from pricer_taux import range_accrual as ra
from pricer_taux.greeks import bump_greeks
from pricer_taux.options import cap_floor, swaption
from ui import BLUE, GREEN, GREY, ORANGE, line, num, pct, show


def render():
    # ---------- Données ----------
    if not data.DB_PATH.exists():
        data.update()

    with st.sidebar:
        st.header("Marché des taux")
        if st.button("Actualiser les taux"):
            try:
                data.update()
                st.success("Taux actualisés")
            except Exception as error:
                st.error(f"Téléchargement impossible, données précédentes conservées ({error})")
        date, curve = data.load_curve()
        history = data.load_changes(10)
        vol_real = data.realized_vol(history["change"])
        st.write(f"Courbe du {pd.Timestamp(date):%d/%m/%Y}")
        vol = st.number_input("Volatilité normale (pb par an)", 10, 300,
                              int(round(vol_real * 1e4)), 5) * 1e-4
        st.caption(f"Par défaut : volatilité réalisée du 10 ans sur 3 mois, "
                   f"{num(vol_real * 1e4)} pb. Ce n'est pas une volatilité implicite.")
        notional = st.number_input("Nominal (USD)", 100_000, 1_000_000_000, 10_000_000, 1_000_000)

    st.title("Options de taux : pricing, couverture et structuration")
    tabs = st.tabs(["Courbe", "Pricing et grecques", "Couverture en delta",
                    "Range accrual", "Couverture client"])

    # ---------- Courbe ----------
    with tabs[0]:
        st.subheader("Courbe du Trésor américain")
        cols = st.columns(4)
        for col, m, r in zip(cols, ["3 mois", "5 ans", "10 ans", "30 ans"], curve.swap_rates):
            col.metric(m, pct(r))
        t = np.arange(0, 29.8, 0.25)
        years = np.arange(1, 31)
        fig = go.Figure([
            line(years, [curve.swap_rate(0, int(y)) * 100 for y in years], "Taux au pair", BLUE),
            line(t, curve.forward(t, t + 0.25) * 100, "Forward 3 mois", ORANGE)])
        show(fig, "Années", "Taux", x_unit="", y_unit=" %")
        st.caption("Courbe d'État utilisée à la place d'une courbe de swap. Quatre points de marché : entre eux, les taux au pair sont interpolés, "
                   "ce qui crée des paliers dans les forwards.")

    # ---------- Pricing ----------
    with tabs[1]:
        c1, c2, c3, c4 = st.columns(4)
        product = c1.selectbox("Produit", ["Swaption payeuse", "Swaption receveuse", "Cap", "Floor"])
        if "Swaption" in product:
            expiry = c2.number_input("Échéance (années)", 1, 10, 1)
            tenor = c3.number_input("Durée du swap (années)", 1, 20, 5)
            atm = curve.swap_rate(expiry, tenor)

            def price(c, v, age, k=None):
                return swaption(c, strike if k is None else k, expiry, tenor, v, notional,
                                payer=product == "Swaption payeuse", age=age)
        else:
            maturity = c2.number_input("Maturité (années)", 1, 20, 5)
            dfs, fwd, _ = client.quarterly(curve, maturity)
            atm = float(np.sum(dfs[1:] * fwd[1:]) / np.sum(dfs[1:]))

            def price(c, v, age, k=None):
                return cap_floor(c, strike if k is None else k, maturity, v, notional,
                                 cap=product == "Cap", age=age)
        strike = c4.number_input("Strike (%)", 0.0, 15.0, round(atm * 100, 2), 0.05) / 100

        g = bump_greeks(price, curve, vol)
        st.caption(f"Strike à la monnaie : {pct(atm, 3)}. Montants en USD pour un acheteur.")
        cols = st.columns(5)
        cols[0].metric("Prix", num(g["price"]), help=f"{num(g['price'] / notional * 1e4, 1)} pb du nominal")
        cols[1].metric("Delta (BP01)", num(g["delta"]), help="Pour une hausse de 1 pb de la courbe")
        cols[2].metric("Gamma", num(g["gamma"], 1), help="Variation du delta pour 1 pb")
        cols[3].metric("Vega", num(g["vega"]), help="Pour 1 pb de volatilité normale")
        cols[4].metric("Theta", num(g["theta"]), help="Pour un jour qui passe, courbe inchangée")

        shocks = np.arange(-200, 201, 20)
        now = [price(curve.shifted(s * 1e-4), vol, 0.0) - g["price"] for s in shocks]
        linear = shocks * g["delta"]
        fig = go.Figure([line(shocks, now, "Option", BLUE),
                         line(shocks, linear, "Couverture en delta seule", ORANGE)])
        st.subheader("P&L selon le choc de taux")
        show(fig, "Choc parallèle de la courbe (pb)", "P&L (USD)")
        st.caption("L'écart entre les deux courbes est la convexité, donc le gamma.")

    # ---------- Couverture delta ----------
    with tabs[2]:
        st.write("Position : swaption payeuse **vendue** à la monnaie, couverte avec le swap forward.")
        c1, c2, c3, c4, c5 = st.columns(5)
        exp_h = c1.number_input("Échéance de l'option (années)", 1, 5, 1)
        ten_h = c2.number_input("Durée du swap sous-jacent", 1, 20, 5)
        real = c3.number_input("Volatilité réalisée future (pb)", 10, 300,
                               int(round(vol * 1e4)), 5) * 1e-4
        freq = c4.selectbox("Ajustement", ["Quotidien", "Hebdomadaire", "Mensuel"])
        spread = c5.number_input("Coût par ajustement (pb de taux)", 0.0, 2.0, 0.1, 0.1) * 1e-4
        steps = {"Quotidien": 252, "Hebdomadaire": 52, "Mensuel": 12}[freq] * exp_h

        F0 = curve.swap_rate(exp_h, ten_h)
        unit = notional * curve.annuity(exp_h, ten_h)
        paths = hedging.simulate_paths(F0, real, exp_h, steps, 4000)
        res = hedging.delta_hedge(paths, F0, vol, exp_h, half_spread=spread)
        pnl, naked = res["pnl"][:, -1] * unit, res["unhedged"][:, -1] * unit

        cols = st.columns(4)
        cols[0].metric("P&L moyen couvert", num(pnl.mean()))
        cols[1].metric("Écart-type couvert", num(pnl.std()))
        cols[2].metric("Écart-type non couvert", num(naked.std()))
        cols[3].metric("Coûts moyens", num(res["costs"][:, -1].mean() * unit))

        left, right = st.columns(2)
        with left:
            st.subheader("Distribution du P&L final")
            lo, hi = np.percentile(naked, 1), max(naked.max(), pnl.max())
            bins = np.linspace(lo, hi, 41)
            mid = (bins[1:] + bins[:-1]) / 2
            fig = go.Figure()
            for name, x, color in [("Couvert", pnl, BLUE), ("Non couvert", naked, ORANGE)]:
                h = np.histogram(np.clip(x, lo, hi), bins)[0] / len(x) * 100
                fig.add_bar(x=mid, y=h, name=name, marker_color=color, opacity=0.8)
            fig.update_layout(barmode="overlay")
            show(fig, "P&L (USD)", "Part des trajectoires", y_unit=" %")
            st.caption("4 000 trajectoires simulées. Le 1 % des pertes les plus fortes est regroupé à gauche.")
        with right:
            st.subheader("Une trajectoire : d'où vient le P&L")
            n = st.slider("Trajectoire", 1, 50, 1) - 1
            days = np.arange(1, steps + 1) / steps * exp_h * 12
            fig = go.Figure([
                line(days, (res["pnl"][n] + res["costs"][n]) * unit, "P&L avant coûts", BLUE),
                line(days, res["explained"][n] * unit, "Theta moins gamma", ORANGE)])
            show(fig, "Mois", "P&L cumulé (USD)", height=300)

        st.subheader("Test sur les taux réels")
        st.write("Chaque trimestre, vente d'un call à la monnaie sur le 10 ans américain, "
                 "au prix de la volatilité du trimestre précédent, puis couverture quotidienne.")
        bt = hedging.backtest(history["rate"], half_spread=spread)
        cols = st.columns(4)
        cols[0].metric("Trimestres testés", len(bt))
        cols[1].metric("P&L moyen couvert", num(bt["P&L couvert"].mean(), 1) + " pb")
        cols[2].metric("Écart-type couvert", num(bt["P&L couvert"].std(), 1) + " pb")
        cols[3].metric("Écart-type non couvert", num(bt["P&L non couvert"].std(), 1) + " pb")
        fig = go.Figure()
        fig.add_bar(x=bt["fin"].astype(str), y=bt["P&L couvert"], name="Couvert", marker_color=BLUE)
        fig.add_bar(x=bt["fin"].astype(str), y=bt["P&L non couvert"], name="Non couvert", marker_color=ORANGE)
        fig.update_xaxes(type="category")
        show(fig, "Échéance", "P&L (pb de taux)")
        with st.expander("Voir le tableau"):
            st.dataframe(bt.round(1), hide_index=True)
        st.caption("Limites : rendement au comptant utilisé comme taux forward, volatilité passée "
                   "à la place d'une volatilité implicite, peu de trimestres.")

    # ---------- Range accrual ----------
    with tabs[3]:
        st.write("Note dont le coupon s'accumule chaque jour où le taux 3 mois est dans la plage.")
        c1, c2, c3, c4 = st.columns(4)
        mat = c1.number_input("Maturité de la note (années)", 1, 10, 5)
        low = c2.number_input("Borne basse (%)", -2.0, 15.0, 3.0, 0.25) / 100
        high = c3.number_input("Borne haute (%)", -2.0, 15.0, 5.5, 0.25) / 100
        margin = c4.number_input("Marge de la banque (% du nominal)", 0.0, 5.0, 1.0, 0.25) / 100
        if low >= high:
            st.error("La borne basse doit être inférieure à la borne haute.")
        else:
            exact = ra.expected_accrual(curve, low, high, vol, mat)
            sims = ra.simulate_accrual(curve, low, high, vol, mat)
            coupon = ra.fair_coupon(curve, exact, margin)
            plain = curve.swap_rate(0, mat)
            paid = coupon * sims.mean(axis=1)
            price_mc = ra.note_price(curve, coupon, sims.mean(axis=0))
            cols = st.columns(4)
            cols[0].metric("Coupon facial", pct(coupon))
            cols[1].metric("Obligation classique", pct(plain))
            cols[2].metric("Coupon moyen attendu", pct(paid.mean()))
            cols[3].metric("Risque de faire moins bien", pct((paid < plain).mean(), 0),
                           help="Part des trajectoires où le coupon moyen est inférieur à celui de l'obligation")
            st.caption(f"Prix de la note : {pct(1 - margin)} par formule, {pct(price_mc)} par Monte Carlo "
                       f"(10 000 trajectoires).")
            left, right = st.columns(2)
            with left:
                st.subheader("Part des jours dans la plage")
                fig = go.Figure(go.Bar(x=[f"Année {i + 1}" for i in range(mat)], y=exact * 100,
                                       marker_color=BLUE, name="Part attendue"))
                show(fig, "", "Jours dans la plage", y_unit=" %")
            with right:
                st.subheader("Coupon annuel moyen reçu")
                h, edges = np.histogram(paid * 100, 30)
                fig = go.Figure(go.Bar(x=(edges[1:] + edges[:-1]) / 2, y=h / len(paid) * 100,
                                       marker_color=BLUE, name="Trajectoires"))
                fig.add_vline(x=plain * 100, line_color=GREY, line_dash="dash",
                              annotation_text="Obligation classique")
                show(fig, "Coupon", "Part des trajectoires", x_unit=" %", y_unit=" %")
            st.caption("Limites : volatilité constante sans smile, pas de rappel anticipé, "
                       "pas de risque de crédit de l'émetteur.")

    # ---------- Client ----------
    with tabs[4]:
        st.write("Une entreprise emprunte à taux variable (3 mois) et veut limiter le risque de hausse.")
        c1, c2, c3 = st.columns(3)
        mat_c = c1.number_input("Durée de l'emprunt (années)", 1, 15, 5)
        swap_mid = client.quarterly(curve, mat_c)
        default = round((1 - swap_mid[0][-1]) / swap_mid[2] * 100 + 0.5, 1)
        cap_k = c2.number_input("Taux maximum souhaité (%)", 0.0, 15.0, default, 0.1) / 100
        margin_bp = c3.number_input("Marge de la banque (pb par an)", 0, 100, 10, 1)

        terms = client.structure(curve, notional, mat_c, cap_k, vol, margin_bp)
        cols = st.columns(4)
        cols[0].metric("Swap : taux fixe", pct(terms["swap_rate"]))
        cols[1].metric("Cap : prime (USD)", num(terms["cap_premium"]))
        floor_k = terms["floor_strike"]
        cols[2].metric("Collar : taux minimum", pct(floor_k) if floor_k is not None else "Impossible")
        cols[3].metric("Marge de la banque (USD)", num(terms["margin"]))
        if floor_k is None:
            st.warning("Le taux maximum choisi est trop bas pour un collar sans prime.")

        shocks = np.arange(-300, 301, 50)
        table = pd.DataFrame([client.average_cost(curve, terms, notional, mat_c, s * 1e-4)
                              for s in shocks], index=shocks) * 100
        colors = {"Sans couverture": GREY, "Swap": BLUE, "Cap": ORANGE, "Collar": GREEN}
        fig = go.Figure([line(table.index, table[c], c, colors[c],
                              dash="dash" if c == "Sans couverture" else "solid") for c in table])
        st.subheader("Coût moyen annuel selon l'évolution des taux")
        show(fig, "Écart des taux futurs par rapport aux forwards (pb)", "Coût annuel", y_unit=" %")
        with st.expander("Voir le tableau"):
            st.dataframe(table.round(2).rename_axis("Choc (pb)"))
        st.caption("Hors marge de crédit de l'emprunt. La prime du cap est étalée sur la durée.")
