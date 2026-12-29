"""Page Streamlit des autocalls. render() peut être appelée par une autre application."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pricer_autocall import data, pricing
from pricer_autocall.backtest import backtest
from pricer_autocall.hedging import hedge_note
from pricer_autocall.market import Market
from pricer_autocall.pde import GRID, autocall_grid, autocall_price
from pricer_autocall.product import Autocall, annual_return, cash_flows
from pricer_autocall.smile import calibrate, model_smile

BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
SPX, SX5E = data.SPX, data.SX5E


def num(x, digits=0):
    """Nombre au format français."""
    text = f"{x:,.{digits}f}"
    if float(text.replace(",", "")) == 0:
        text = text.replace("-", "")
    return text.replace(",", " ").replace(".", ",")


def pct(x, digits=2):
    return num(x * 100, digits) + " %"


def show(fig, x, y, height=360, x_unit="", y_unit=""):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), separators=", ",
        plot_bgcolor="white", paper_bgcolor="white", bargap=0.15,
        font=dict(color="#666666", size=13),
        legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified")
    fig.update_xaxes(title=x, showgrid=False, linecolor="#cccccc", ticksuffix=x_unit)
    fig.update_yaxes(title=y, gridcolor="#ececec", zerolinecolor="#cccccc", ticksuffix=y_unit)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def line(x, y, name, color, **kwargs):
    return go.Scatter(x=x, y=y, name=name, mode="lines",
                      line=dict(color=color, width=2, **kwargs))


solve = st.cache_data(pricing.fair_coupon)
price_mc = st.cache_data(pricing.monte_carlo)
drivers = st.cache_data(pricing.coupon_drivers)
compute_greeks = st.cache_data(pricing.greeks)
hedge = st.cache_data(hedge_note)
fit = st.cache_data(calibrate)


def render():
    # ---------- Produit et marché ----------
    if not data.DB_PATH.exists():
        data.update()

    with st.sidebar:
        st.header("Produit")
        kind = st.selectbox("Type", ["Athena", "Phoenix"],
                            help="Athena : coupons payés en une fois au rappel. "
                                 "Phoenix : coupons versés en cours de vie.", key="ac_type")
        under = st.selectbox("Sous-jacent", [SPX, SX5E, f"Panier {SX5E} et {SPX}"],
                             help="Panier : le moins bon des deux indices compte.", key="ac_sous_jacent")
        names = (SX5E, SPX) if under.startswith("Panier") else (under,)
        maturity = st.slider("Maturité (années)", 2, 8, 5, key="ac_maturite")
        freq = {"Annuelle": 1, "Semestrielle": 2, "Trimestrielle": 4}[
            st.selectbox("Constatation", ["Annuelle", "Semestrielle", "Trimestrielle"], key="ac_frequence")]
        autocall = st.slider("Barrière de rappel (%)", 80, 110, 100, key="ac_rappel") / 100
        step_down = st.slider("Baisse de la barrière de rappel (% par an)", 0, 10, 0, key="ac_degressif") / 100
        protection = st.slider("Barrière de protection à l'échéance (%)", 40, 90, 60, key="ac_protection") / 100
        coupon_barrier, memory = 0.7, True
        if kind == "Phoenix":
            coupon_barrier = st.slider("Barrière de coupon (%)", 40, 100, 70, key="ac_barriere_coupon") / 100
            memory = st.checkbox("Effet mémoire", True, key="ac_memoire")
        margin = st.number_input("Marge de la banque (% du nominal)", 0.0, 8.0, 2.0, 0.25, key="ac_marge") / 100
        ccy = data.CURRENCY[names[0]]
        notional = st.number_input(f"Nominal ({ccy})", 100_000, 1_000_000_000, 10_000_000, 1_000_000, key="ac_nominal")

        st.header("Marché")
        if st.button("Actualiser les données", key="ac_actualiser"):
            with st.spinner("Téléchargement"):
                failed = data.update()
            for cached in (solve, price_mc, drivers, compute_greeks, hedge, fit):
                cached.clear()
            if failed:
                st.warning("Données précédentes conservées pour : " + ", ".join(failed))
            else:
                st.success("Données actualisées")
        rate0, rate_date = data.load_rate(ccy, maturity)
        rate = st.number_input(f"Taux sans risque {ccy} (%)", -1.0, 15.0,
                               round(rate0 * 100, 2), 0.1, key=f"ac_taux_{ccy}_{maturity}") / 100
        funding = st.number_input("Spread de financement de l'émetteur (%)", 0.0, 5.0, 0.5, 0.1,
                                  help="Hypothèse. Un spread élevé finance un meilleur coupon, "
                                       "en échange d'un risque de crédit plus fort.", key="ac_financement") / 100
        unders, quotes = [], {}
        for name in names:
            with st.expander(name, expanded=len(names) == 1):
                q = data.default_quotes(name, maturity)
                atm = st.number_input("Volatilité à 100 % (%)", 8.0, 60.0, round(q["atm"] * 100, 1),
                                      0.5, key=f"ac_atm_{name}{maturity}") / 100
                low = st.number_input("Volatilité au strike 60 % (%)", 8.0, 80.0,
                                      round(q["low"] * 100, 1), 0.5, key=f"ac_low_{name}{maturity}") / 100
                carry = st.number_input(
                    "Portage annuel (%)", -10.0, 10.0, round(q["carry"] * 100, 2), 0.1,
                    key=f"ac_c_{name}{maturity}",
                    help="Taux de la devise de l'indice moins dividendes. "
                         "Il fixe le prix à terme de l'indice.") / 100
                quotes[name] = (q["T"], carry, atm, low)
        vols, corrs = data.realized(data.load_prices())
        correlation = 1.0
        if len(names) > 1:
            correlation = st.slider("Corrélation", 0.0, 0.99, round(float(corrs.loc[SX5E, SPX]), 2),
                                    help="Par défaut : corrélation réalisée sur 3 ans.", key="ac_correlation")

    try:
        for name, (T, carry, atm, low) in quotes.items():
            unders.append(fit(name, carry, T, atm, low))
    except ValueError as error:
        st.error(f"{error}. Rapproche les deux volatilités dans la barre latérale.")
        return

    market = Market(tuple(unders), rate, funding, correlation)
    draft = Autocall(kind=kind, maturity=maturity, freq=freq, autocall=autocall,
                     step_down=step_down, coupon_barrier=coupon_barrier, memory=memory,
                     protection=protection)
    coupon = float(solve(draft, market, margin))

    st.title("Pricer d'autocalls Athena et Phoenix")
    if coupon <= 0:
        st.error("La note ne peut pas payer de coupon avec ces paramètres. "
                 "Baisse la marge ou la protection.")
        return
    product = draft.with_(coupon=coupon)
    res = price_mc(product, market)
    single = len(names) == 1
    tabs = st.tabs(["Structuration", "Scénarios client", "Test historique",
                    "Grecques", "Couverture en delta", "Modèle"])

    # ---------- Structuration ----------
    with tabs[0]:
        end = res["flows"]["end"]
        called = ~res["flows"]["matured"]
        loss = res["flows"]["capital"].sum(axis=1) < 1
        cols = st.columns(5)
        cols[0].metric("Coupon annuel", pct(coupon))
        cols[1].metric("Prix de la note", pct(res["price"]),
                       help=f"100 % moins la marge. Erreur du Monte Carlo : {pct(res['error'])}")
        cols[2].metric(f"Marge ({ccy})", num(margin * notional))
        cols[3].metric("Durée moyenne", num(product.dates[end].mean(), 1) + " ans")
        cols[4].metric("Probabilité de perte", pct(loss.mean(), 1),
                       help="Probabilité risque-neutre, donc utile au prix. Ce n'est pas une prévision.")

        left, right = st.columns(2)
        with left:
            st.subheader("De quoi est fait le prix")
            labels = ["Capital<br>actualisé", "Coupons", "Put vendu<br>par le client", "Marge", "Total"]
            values = [res["capital"], res["coupons"], -res["put"], margin, 0]
            fig = go.Figure(go.Waterfall(
                x=labels, y=[v * 100 for v in values],
                measure=["relative"] * 4 + ["total"],
                text=[pct(v, 1) for v in values[:4]] + ["100,0 %"], textposition="outside",
                connector=dict(line=dict(color="#cccccc")),
                increasing=dict(marker_color=BLUE), decreasing=dict(marker_color=ORANGE),
                totals=dict(marker_color=GREY)))
            fig.update_yaxes(range=[0, 118])
            show(fig, "", "Part du nominal", y_unit=" %")
            st.caption("Le client prête son capital et vend un put à barrière. "
                       "Les intérêts et la prime du put paient les coupons et la marge.")
        with right:
            st.subheader("Ce qui fait bouger le coupon")
            base, rows = drivers(draft, market, margin)
            s = pd.Series(rows).sort_values() * 100
            fig = go.Figure(go.Bar(x=s, y=s.index, orientation="h",
                                   marker_color=[BLUE if v > 0 else ORANGE for v in s],
                                   text=[("+" if v > 0 else "") + num(v, 2) for v in s],
                                   textposition="outside", cliponaxis=False))
            span = max(abs(s)) * 1.35
            fig.update_xaxes(range=[-span, span])
            show(fig, "Variation du coupon annuel (points)", "")
            st.caption("Un seul paramètre change à la fois, à marge constante.")

        st.subheader("Et si le client veut un autre coupon ?")
        wanted = st.number_input("Coupon annuel souhaité (%)", 0.5, 40.0,
                                 round(coupon * 100 + 0.5, 1), 0.5, key=f"ac_coupon_voulu_{coupon:.4f}") / 100
        level = pricing.fair_protection(draft.with_(coupon=wanted), market, margin)
        if level is None:
            st.warning("Changer la protection, entre 30 % et 100 %, ne suffit pas pour ce coupon. "
                       "Il faut jouer sur la maturité, le sous-jacent ou la marge.")
        else:
            st.write(f"Il faut une protection à **{pct(level, 1)}** au lieu de {pct(protection, 0)}, "
                     "à marge égale.")

    # ---------- Scénarios client ----------
    with tabs[1]:
        m, dates = len(product.dates), product.dates
        st.write("Quelques trajectoires simples de l'indice (ou du moins bon indice du panier).")
        below = max(product.protection - 0.10, 0.05)
        middle = min(product.protection + 0.05, 0.99)
        ramps = {
            "Hausse dès la première année": np.full(m, 1.12),
            "Baisse, puis retour au niveau initial à l'échéance": np.append(np.full(m - 1, 0.75), 1.02),
            f"Baisse finale de {num((1 - middle) * 100)} %, au-dessus de la protection":
                np.linspace(0.95, middle, m),
            f"Baisse finale de {num((1 - below) * 100)} %, sous la protection":
                np.linspace(0.95, below, m),
        }
        paths = np.array(list(ramps.values()))
        f = cash_flows(product, paths)
        total = (f["capital"] + f["coupons"] * coupon / freq).sum(axis=1)
        table = pd.DataFrame({
            "Scénario": list(ramps),
            "Fin de la note": [f"{num(dates[e], 2).rstrip('0').rstrip(',')} an" + ("s" if dates[e] >= 2 else "")
                                for e in f["end"]],
            "Capital rendu": [pct(x, 1) for x in f["capital"].sum(axis=1)],
            "Coupons reçus": [pct(x, 1) for x in f["coupons"].sum(axis=1) * coupon / freq],
            "Total reçu": [f"{num(x * notional)} {ccy}" for x in total],
            "Rendement annuel": [pct(x, 1) for x in annual_return(product, f)],
        })
        st.dataframe(table, hide_index=True, width="stretch")

        left, right = st.columns(2)
        with left:
            st.subheader("Remboursement à l'échéance, sans rappel avant")
            x = np.linspace(0.2, 1.5, 521)
            last = np.full((len(x), m), 0.01)      # aucun coupon ni rappel avant la fin
            last[:, -1] = x
            g = cash_flows(product.with_(memory=False), last)
            note = (g["capital"] + g["coupons"] * coupon / freq).sum(axis=1)
            fig = go.Figure([line(x * 100, note * 100, "Note", BLUE),
                             line(x * 100, x * 100, "Indice", GREY, dash="dash")])
            show(fig, "Niveau final de l'indice", "Reçu à l'échéance", x_unit=" %", y_unit=" %")
            if kind == "Phoenix":
                st.caption("Dernier coupon seulement, hors coupons déjà versés ou rattrapés.")
        with right:
            st.subheader("Quand la note se termine")
            early_p = [(called & (end == i)).mean() * 100 for i in range(m)]
            fig = go.Figure()
            fig.add_bar(x=dates, y=early_p, name="Rappel", marker_color=BLUE)
            fig.add_bar(x=[dates[-1]], y=[(~called & ~loss).mean() * 100],
                        name="Échéance, capital rendu", marker_color=GREEN)
            fig.add_bar(x=[dates[-1]], y=[loss.mean() * 100], name="Échéance, perte",
                        marker_color=ORANGE)
            fig.update_layout(barmode="stack")
            show(fig, "Années", "Probabilité risque-neutre", y_unit=" %")
        st.warning("À dire au client : son gain est plafonné au coupon, il renonce aux dividendes, "
                   "il peut perdre une grande partie de son capital, et il porte le risque de "
                   "défaut de l'émetteur.")

    # ---------- Historique ----------
    with tabs[2]:
        st.write("La note actuelle, avec son coupon d'aujourd'hui, lancée chaque mois dans le passé.")
        prices = data.load_prices()
        choices = [", ".join(names)] + [c for c in (SPX, SX5E, data.CAC) if c != ", ".join(names)]
        pick = st.selectbox("Historique utilisé", choices, key=f"ac_historique_{under}")
        bt = backtest(product, prices[pick.split(", ")])
        if bt.empty:
            st.warning("Historique trop court pour cette maturité.")
        else:
            cols = st.columns(5)
            cols[0].metric("Lancements testés", len(bt))
            cols[1].metric("Rappel avant ou à l'échéance", pct(bt["rappelée"].mean(), 0))
            cols[2].metric("Perte en capital", pct(bt["perte"].mean(), 1))
            cols[3].metric("Rendement de la note", pct(bt["rendement note"].mean(), 1))
            cols[4].metric("Rendement de l'indice", pct(bt["rendement indice"].mean(), 1),
                           help="Par an, sur la même durée que la note, hors dividendes")
            fig = go.Figure([
                line(bt["lancement"], bt["rendement note"] * 100, "Note", BLUE),
                line(bt["lancement"], bt["rendement indice"] * 100, "Indice hors dividendes",
                     ORANGE, dash="dot")])
            show(fig, "Date de lancement", "Rendement annuel", y_unit=" %")
            st.caption(f"Lancements du {bt['lancement'].min():%d/%m/%Y} au {bt['lancement'].max():%d/%m/%Y}. "
                       "Limites : le coupon d'aujourd'hui n'aurait pas été celui de l'époque, "
                       "l'indice est mesuré jusqu'au rappel, donc souvent après une hausse, "
                       "les lancements voisins se recouvrent, et le passé ne prédit pas l'avenir.")
            if bt["perte"].any():
                with st.expander("Voir les lancements perdants"):
                    bad = bt[bt["perte"]]
                    st.dataframe(pd.DataFrame({
                        "Lancement": bad["lancement"].dt.strftime("%d/%m/%Y"),
                        "Capital rendu": [pct(x, 1) for x in bad["remboursement"]],
                    }), hide_index=True)

    # ---------- Grecques ----------
    with tabs[3]:
        st.write("Sensibilités de la note pour l'investisseur. La banque, qui l'a vendue, a les "
                 "signes opposés avant couverture.")
        gk = compute_greeks(product, market)
        cols = st.columns(4)
        cols[0].metric("Delta", num(gk["delta"] * notional),
                       help="Montant d'indice à acheter par la banque pour se couvrir")
        cols[1].metric("Gamma", num(gk["gamma"] * notional), help="Variation du delta si l'indice monte de 1 %")
        cols[2].metric("Vega", num(gk["vega"] * notional), help="Pour 1 point de volatilité en plus")
        cols[3].metric("Rho", num(gk["rho"] * notional), help="Pour 1 pb de taux en plus")
        cols = st.columns(4)
        cols[0].metric("Dividendes", num(gk["dividend"] * notional), help="Pour 0,10 % de dividende en plus")
        cols[1].metric("Financement", num(gk["funding"] * notional), help="Pour 1 pb de spread émetteur en plus")
        cols[2].metric("Skew", num(gk["skew"] * notional),
                       help="Pour une pente de volatilité locale plus forte de 0,01")
        if "correlation" in gk:
            cols[3].metric("Corrélation", num(gk["correlation"] * notional), help="Pour 0,05 de corrélation en plus")
        st.caption(f"Montants en {ccy}.")

        if single:
            st.subheader("Le delta près des barrières")
            ages = {"Au lancement": 0.0,
                    "Une semaine avant la première constatation": dates[0] - 1 / 52,
                    "Un mois avant l'échéance": maturity - 1 / 12}
            spots = np.linspace(0.4, 1.3, 91)
            fig = go.Figure()
            for (label, age), color in zip(ages.items(), [BLUE, GREEN, ORANGE]):
                V = autocall_grid(product, market, age)[:, 0]
                up = np.interp(np.log(spots * 1.005), GRID, V)
                down = np.interp(np.log(spots * 0.995), GRID, V)
                fig.add_scatter(x=spots * 100, y=(up - down) / 0.01 * notional / 1e6, name=label,
                                mode="lines", line=dict(color=color, width=2))
            show(fig, "Niveau de l'indice", f"Delta (millions {ccy})", x_unit=" %")
            st.caption("Le delta peut dépasser plusieurs fois le nominal près d'une barrière, puis "
                       "s'annuler juste après. C'est le principal risque de couverture du trader.")

    # ---------- Couverture ----------
    with tabs[4]:
        if not single:
            st.info("La simulation de couverture est disponible pour un seul sous-jacent.")
        else:
            st.write("La banque a vendu la note. Elle achète le delta d'indice et l'ajuste. "
                     "Résultats hors marge, actualisés au lancement.")
            c1, c2, c3 = st.columns(3)
            shift = c1.slider("Volatilité réalisée moins volatilité du prix (points)", -6, 6, 0, key="ac_vol_realisee") / 100
            per_year = {"Quotidien": 252, "Hebdomadaire": 52, "Mensuel": 12}[
                c2.selectbox("Ajustement", ["Quotidien", "Hebdomadaire", "Mensuel"], key="ac_ajustement")]
            cost = c3.number_input("Coût de transaction (pb du montant échangé)", 0.0, 20.0, 1.0, 0.5, key="ac_cout") / 1e4
            h = hedge(product, market, realized_shift=shift, per_year=per_year, cost=cost)
            pnl, naked = h["hedged"] * notional, h["unhedged"] * notional
            cols = st.columns(4)
            cols[0].metric("P&L moyen couvert", num(pnl.mean()))
            cols[1].metric("Écart-type couvert", num(pnl.std()))
            cols[2].metric("Écart-type non couvert", num(naked.std()))
            cols[3].metric("Coûts moyens", num(h["costs"].mean() * notional))
            lo, hi = np.percentile(naked, 1), np.percentile(naked, 99)
            bins = np.linspace(lo, hi, 46)
            fig = go.Figure()
            for label, x, color in [("Couvert", pnl, BLUE), ("Non couvert", naked, ORANGE)]:
                y = np.histogram(np.clip(x, lo, hi), bins)[0] / len(x) * 100
                fig.add_bar(x=(bins[1:] + bins[:-1]) / 2, y=y, name=label, marker_color=color, opacity=0.8)
            fig.update_layout(barmode="overlay")
            show(fig, f"P&L de la banque ({ccy})", "Part des trajectoires", y_unit=" %")
            st.caption("2 000 trajectoires. En vendant la note, la banque achète de la volatilité : une "
                       "volatilité réalisée plus faible que celle du prix lui coûte. Les valeurs "
                       "extrêmes sont regroupées aux bords.")

    # ---------- Modèle ----------
    with tabs[5]:
        st.write("La volatilité locale dépend du niveau de l'indice. Elle est calée sur deux "
                 "volatilités : à 100 % et au strike 60 %, proche de la protection.")
        smiles = data.load_smiles()
        for u in unders:
            T = quotes[u.name][0]
            strikes = np.arange(0.5, 1.16, 0.05)
            fig = go.Figure(line(strikes * 100, model_smile(u, strikes, T) * 100, "Modèle", BLUE))
            if u.name == SPX:
                s = min(smiles, key=lambda s: abs(s["T"] - T))
                fig.add_scatter(x=s["smile"].index * 100, y=s["smile"] * 100, name="Options cotées",
                                mode="markers", marker=dict(color=ORANGE, size=6))
            else:
                fig.add_scatter(x=[60, 100], y=[quotes[u.name][3] * 100, quotes[u.name][2] * 100],
                                name="Points visés", mode="markers", marker=dict(color=ORANGE, size=9))
            st.subheader(f"{u.name}, échéance {num(T, 1)} ans")
            show(fig, "Strike", "Volatilité implicite", x_unit=" %", y_unit=" %")
        day = pd.Timestamp(smiles[0]["date"])
        st.caption(f"Options S&P 500 du {day:%d/%m/%Y}, taux {ccy} du {pd.Timestamp(rate_date):%d/%m/%Y}. "
                   "Au-delà de 3 ans, les options affichées sont trop peu liquides : la note utilise "
                   "le smile à 3 ans. Pour l'Euro Stoxx 50, faute d'options gratuites, les volatilités "
                   "du S&P 500 sont ajustées par le rapport des volatilités réalisées.")
        if single:
            st.subheader("Deux méthodes, un même prix")
            pde = autocall_price(product, market)
            cols = st.columns(3)
            cols[0].metric("Monte Carlo", pct(res["price"], 3))
            cols[1].metric("EDP", pct(pde, 3))
            cols[2].metric("Erreur type du Monte Carlo", pct(res["error"], 3))
