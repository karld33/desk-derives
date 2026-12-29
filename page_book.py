"""Page Book d'options : risque, entraînement et stratégies de couverture."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from book import desk as dk
from book import market as mk
from book.market import NAMES
from ui import BLUE, GREEN, GREY, ORANGE, line, num, show

COLORS = {"Aucune": GREY, "Delta": ORANGE, "Delta et gamma": GREEN,
          "Delta, gamma et vega": BLUE}
FULL = "Delta, gamma et vega"


@st.cache_resource
def get_market():
    if not mk.DB_PATH.exists():
        mk.update()
    return mk.load()


def signed(x):
    return ("+" if x > 0 else "") + num(x)


def risk_table(desk, spots, risk):
    """Risque en euros. Gamma : variation du cash delta pour +1 % du cours."""
    table = pd.DataFrame({
        "Valeur": NAMES, "Cours": spots,
        "Cash delta": risk["delta"] * spots,
        "Cash gamma (1 %)": risk["gamma"] * spots**2 / 100,
        "Vega (1 pt)": risk["vega"], "Theta (1 jour)": risk["theta"]})
    total = table.sum(numeric_only=True)
    total["Valeur"], total["Cours"] = "Total", np.nan
    return pd.concat([table, total.to_frame().T], ignore_index=True)


def display(table, digits=None):
    out = table.copy()
    for c in out.columns[1:]:
        d = 2 if c == "Cours" else (digits or {}).get(c, 0)
        out[c] = ["" if pd.isna(v) else num(v, d) for v in out[c]]
    right = {c: st.column_config.TextColumn(alignment="right") for c in out.columns[1:]}
    st.dataframe(out, hide_index=True, width="stretch", column_config=right)


def order(k, quantity):
    unit = "futures" if NAMES[k] == "SX5E" else "actions"
    q = quantity / dk.LOT[k]
    if q == 0:
        return "Rien à faire"
    return f"{'Acheter' if q > 0 else 'Vendre'} {num(abs(q))} {unit}"


def orders_table(d_shares, d_options):
    calls = d_options / dk.CONTRACT[:, None]
    return pd.DataFrame({
        "Valeur": NAMES,
        "Sous-jacent": [order(k, d_shares[k]) for k in range(len(NAMES))],
        "Calls 6 mois": [signed(x) for x in calls[:, 0]],
        "Calls 18 mois": [signed(x) for x in calls[:, 1]]})


# ---------- Onglet 1 : le book ----------
def tab_book(market):
    desk = dk.Desk(market, len(market) - 1)
    base = market.spots[-1]
    st.write(f"Portefeuille fictif de {len(dk.BOOK)} options, construit sur les cours réels "
             f"du {market.dates[-1]:%d/%m/%Y}. Modifie un cours ou une volatilité pour voir le risque bouger.")
    left, right = st.columns([1, 2])
    with left:
        edited = st.data_editor(
            pd.DataFrame({"Valeur": NAMES, "Cours (%)": 0.0, "Vol (pts)": 0.0}),
            hide_index=True, disabled=["Valeur"], key="bk_shocks", width="stretch",
            column_config={
                "Cours (%)": st.column_config.NumberColumn(min_value=-50, max_value=100),
                "Vol (pts)": st.column_config.NumberColumn(min_value=-10, max_value=50)})
        ds = edited["Cours (%)"].fillna(0).to_numpy(float) / 100
        dv = edited["Vol (pts)"].fillna(0).to_numpy(float) / 100
    spots = base * (1 + ds)
    risk = desk.risk(spot_shock=ds, vol_shock=dv)
    value = np.sum(desk.options()["price"] * desk.qty)
    shocked = np.sum(desk.options(spot_shock=ds, vol_shock=dv)["price"] * desk.qty)
    with right:
        cols = st.columns(3)
        cols[0].metric("P&L des chocs (EUR)", num(shocked - value))
        cols[1].metric("Vega total (EUR)", num(risk["vega"].sum()))
        cols[2].metric("Theta total (EUR)", num(risk["theta"].sum()))
        st.caption(f"Le book {'gagne' if risk['vega'].sum() > 0 else 'perd'} si la volatilité monte, "
                   f"et {'gagne' if risk['theta'].sum() > 0 else 'perd'} quand le temps passe.")

    table = risk_table(desk, spots, risk)
    # Le delta en quantité, maintenant et après une hausse de 1 % du cours.
    after = risk["delta"] + risk["gamma"] * spots * 0.01
    table["Delta (quantité)"] = [*(risk["delta"] / dk.LOT), np.nan]
    table["Après +1 %"] = [*(after / dk.LOT), np.nan]
    display(table)
    st.caption("Montants en EUR. Quantités en futures pour l'indice, en actions pour les autres. "
               "L'écart entre les deux dernières colonnes montre comment le gamma déplace la couverture.")

    with st.expander("Détail des positions"):
        g = desk.options(spot_shock=ds, vol_shock=dv)
        n = len(dk.BOOK)
        k = desk.name[:n]
        display(pd.DataFrame({
            "Valeur": [NAMES[x] for x in k],
            "Type": ["Call" if s == 1 else "Put" for s in desk.sign[:n]],
            "Strike": desk.strike[:n], "Mois": [b[3] for b in dk.BOOK],
            "Contrats": desk.qty[:n] / dk.CONTRACT[k], "Vol (%)": g["vol"][:n] * 100,
            "Prix unitaire": g["price"][:n], "Cash delta": g["delta"][:n] * desk.qty[:n] * spots[k],
            "Vega": g["vega"][:n] * desk.qty[:n]}).astype({"Type": object}).pipe(
                lambda t: t.assign(Valeur=t["Valeur"] + " " + t["Type"]).drop(columns="Type")),
            {"Strike": 1, "Vol (%)": 1, "Prix unitaire": 2})

    st.subheader("Couvrir le book")
    mode = st.radio("Grecques à annuler", dk.MODES[1:], index=2, horizontal=True, key="bk_mode")
    hedged = dk.Desk(market, len(market) - 1)
    d_shares, d_options = hedged.targets(mode)
    cost = hedged.trade(d_shares, d_options)
    left, right = st.columns(2)
    with left:
        st.dataframe(orders_table(d_shares, d_options), hide_index=True, width="stretch")
        st.caption(f"Calculé sur les cours sans choc. Coût estimé : {num(cost)} EUR. "
                   "Les calls sont à la monnaie, en nombre de contrats.")
    with right:
        moves = np.arange(-20, 21, 1) / 100

        def pnl(d):
            v0 = np.sum(d.options()["price"] * d.qty)
            return [np.sum(d.options(spot_shock=np.full(len(NAMES), m))["price"] * d.qty) - v0
                    + d.shares @ base * m for m in moves]
        show(go.Figure([line(moves * 100, pnl(desk), "Sans couverture", GREY, dash="dash"),
                        line(moves * 100, pnl(hedged), "Avec couverture", BLUE)]),
             "Variation de tous les cours", "P&L immédiat (EUR)", height=330, x_unit=" %")


# ---------- Onglet 2 : entraînement ----------
def new_session(market, length):
    start = int(np.random.default_rng().integers(0, len(market) - length - 1))
    st.session_state["bk_train"] = {
        "start": start, "length": length, "round": 0, "pnl": [], "none": [], "auto": [],
        "desk": dk.Desk(market, start), "ref_none": dk.Desk(market, start),
        "ref_auto": dk.Desk(market, start)}


def tab_training(market):
    st.write("Tu gères le book jour par jour, sur une période passée tirée au hasard. "
             "La date reste cachée jusqu'à la fin.")
    c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
    length = c1.selectbox("Durée (jours de bourse)", [10, 20, 40], key="bk_length")
    if c2.button("Nouvelle séance", type="primary"):
        new_session(market, length)
    t = st.session_state.get("bk_train")
    if t is None:
        st.info("Clique sur « Nouvelle séance » pour commencer.")
        return

    desk, done = t["desk"], len(t["pnl"])
    if done:
        training_results(market, t, done)
    if done >= t["length"]:
        return

    st.subheader(f"Jour {done + 1} sur {t['length']}")
    spots, risk = market.spots[desk.i], desk.risk()
    st.write("**1. Ton risque, couvertures comprises (EUR)**")
    display(risk_table(desk, spots, risk))

    st.write("**2. Ce qu'apporte un contrat de couverture (EUR)**")
    g, h, size = desk.options(), desk.hedge, dk.CONTRACT
    unit = {"Valeur": NAMES}
    for j, label in enumerate(["6 mois", "18 mois"]):
        unit[f"Delta, call {label}"] = g["delta"][h[:, j]] * spots * size
        unit[f"Gamma, call {label}"] = g["gamma"][h[:, j]] * spots**2 / 100 * size
        unit[f"Vega, call {label}"] = g["vega"][h[:, j]] * size
    display(pd.DataFrame(unit), {c: 1 for c in unit})
    st.caption("Un future sur l'indice vaut 10 fois le cours.")

    st.write("**3. Tes ordres (positif pour acheter, négatif pour vendre)**")
    blank = pd.DataFrame({"Valeur": NAMES, "Actions ou futures": 0,
                          "Calls 6 mois": 0, "Calls 18 mois": 0})
    orders = st.data_editor(blank, hide_index=True, disabled=["Valeur"], width="stretch",
                            key=f"bk_orders_{t['start']}_{done}_{t['round']}")
    d_shares = orders["Actions ou futures"].fillna(0).to_numpy(float) * dk.LOT
    d_options = orders[["Calls 6 mois", "Calls 18 mois"]].fillna(0).to_numpy(float) * size[:, None]

    b1, b2, b3 = st.columns(3)
    if b1.button("Passer mes ordres", width="stretch"):
        desk.trade(d_shares, d_options)
        t["round"] += 1
        st.rerun()
    if b2.button("Laisser l'application couvrir", width="stretch"):
        desk.trade(*desk.targets(FULL))
        t["round"] += 1
        st.rerun()
    if b3.button("Jour suivant", type="primary", width="stretch"):
        if np.any(d_shares) or np.any(d_options):
            st.warning("Passe d'abord tes ordres, ou remets-les à zéro.")
        else:
            t["ref_auto"].trade(*t["ref_auto"].targets(FULL if done % 5 == 0 else "Delta"))
            t["pnl"].append(desk.next_day())
            t["none"].append(t["ref_none"].next_day()["Total"])
            t["auto"].append(t["ref_auto"].next_day()["Total"])
            st.rerun()
    if desk.pending_cost:
        st.caption(f"Ordres passés aujourd'hui. Coût : {num(desk.pending_cost)} EUR.")
    with st.expander("Voir la solution pour le risque actuel"):
        mode = st.radio("Grecques à annuler", dk.MODES[1:], index=2, horizontal=True, key="bk_help")
        st.dataframe(orders_table(*desk.targets(mode)), hide_index=True, width="stretch")
        st.caption("Méthode : choisis d'abord les calls pour annuler gamma et vega, "
                   "puis recalcule le delta et annule-le avec le sous-jacent.")


def training_results(market, t, done):
    mine = np.array([p["Total"] for p in t["pnl"]])
    none, auto = np.array(t["none"]), np.array(t["auto"])
    if done >= t["length"]:
        first, last = market.dates[t["start"]], market.dates[t["start"] + done]
        st.success(f"Séance terminée. Tu étais entre le {first:%d/%m/%Y} et le {last:%d/%m/%Y}.")
    cols = st.columns(4)
    cols[0].metric("Ton P&L cumulé (EUR)", num(mine.sum()))
    if done > 1:
        cols[1].metric("Ta variation quotidienne", num(mine.std(ddof=1)), help="Écart-type du P&L par jour. Plus il est bas, mieux le book est couvert.")
        cols[2].metric("Sans couverture", num(none.std(ddof=1)))
        cols[3].metric("Couverture automatique", num(auto.std(ddof=1)))
    left, right = st.columns(2)
    x = np.arange(done + 1)
    with left:
        cum = lambda v: np.concatenate([[0], v.cumsum()])
        show(go.Figure([line(x, cum(none), "Sans couverture", GREY, dash="dash"),
                        line(x, cum(auto), "Automatique", ORANGE),
                        line(x, cum(mine), "Toi", BLUE)]), "Jour", "P&L cumulé (EUR)", height=300)
    with right:
        i = t["desk"].i
        moves = market.spots[i] / market.spots[i - 1] - 1
        st.write("Dernier jour : " + ", ".join(
            f"{n} {'+' if m > 0 else ''}{num(m * 100, 1)} %" for n, m in zip(NAMES, moves)))
        display(pd.DataFrame({
            "Origine du P&L": list(t["pnl"][-1]),
            "Dernier jour": list(t["pnl"][-1].values()),
            "Depuis le début": [sum(p[k] for p in t["pnl"]) for k in t["pnl"][-1]]}))


# ---------- Onglet 3 : comparaison ----------
@st.cache_data(show_spinner="Calcul sur l'historique")
def compare(_market, last_date, days, every):
    result = {}
    for mode in dk.MODES:
        result[mode] = [pd.DataFrame(dk.run(_market, s, days, mode, every))
                        for s in range(0, len(_market) - days, days)]
    return result


def tab_compare(market):
    st.write("Le même book est recréé à chaque début de période, puis couvert automatiquement "
             "sur les cours réels.")
    c1, c2 = st.columns(2)
    days = c1.selectbox("Durée d'une période (jours de bourse)", [20, 40, 60], index=2, key="bk_days")
    freq = c2.selectbox("Ajustement du delta", ["Chaque jour", "Chaque semaine"], key="bk_freq")
    st.caption("Les options de couverture sont ajustées chaque semaine.")
    result = compare(market, str(market.dates[-1]), days, 1 if freq == "Chaque jour" else 5)

    rows = []
    for mode, windows in result.items():
        finals = np.array([w["Total"].sum() for w in windows])
        rows.append({"Couverture": mode,
                     "Écart-type par jour": pd.concat(windows)["Total"].std(),
                     "Écart-type par période": finals.std(ddof=1),
                     "P&L moyen par période": finals.mean(),
                     "Pire période": finals.min(),
                     "Coûts moyens": -np.mean([w["Coûts"].sum() for w in windows])})
    summary = pd.DataFrame(rows)
    left, right = st.columns([1, 2])
    with left:
        fig = go.Figure(go.Bar(y=summary["Couverture"], x=summary["Écart-type par jour"],
                               orientation="h", marker_color=BLUE, name="Écart-type",
                               text=[num(v) for v in summary["Écart-type par jour"]],
                               textposition="auto"))
        fig.update_yaxes(autorange="reversed")
        st.write("**Écart-type du P&L quotidien (EUR)**")
        show(fig, "", "", height=280)
    with right:
        n = len(result["Aucune"])
        k = st.slider(f"Période (sur {n})", 1, n, n, key="bk_window") - 1
        first = market.dates[k * days]
        x = market.dates[k * days:k * days + days + 1]
        fig = go.Figure([line(x, np.concatenate([[0], result[m][k]["Total"].cumsum()]), m, COLORS[m],
                             dash="dash" if m == "Aucune" else "solid") for m in dk.MODES])
        fig.update_xaxes(tickformat="%d/%m/%y")
        show(fig, f"Période commencée le {first:%d/%m/%Y}", "P&L cumulé (EUR)", height=320)
    display(summary)
    st.write("**D'où vient le P&L, en moyenne par période (EUR)**")
    parts = pd.DataFrame({m: pd.DataFrame([w.sum() for w in ws]).mean() for m, ws in result.items()})
    display(parts.rename_axis("Origine").reset_index())
    st.caption("Se couvrir réduit le risque mais coûte des frais et, avec le gamma, une partie du theta. "
               f"Résultats sur {n} périodes seulement, avec un book fictif : ils ne prouvent pas un gain futur.")


def render():
    st.title("Book d'options : couverture dynamique")
    market = get_market()
    with st.sidebar:
        st.header("Marché actions")
        st.write(f"Cours du {market.dates[-1]:%d/%m/%Y}")
        if st.button("Actualiser les cours"):
            try:
                mk.update()
                get_market.clear()
                st.session_state.pop("bk_train", None)
                st.rerun()
            except Exception as error:
                st.error(f"Téléchargement impossible, données précédentes conservées ({error})")
        st.caption("Volatilités estimées à partir des cours passés, plus 1 point. "
                   "Ce ne sont pas des volatilités implicites.")
    tabs = st.tabs(["Le book", "S'entraîner", "Comparer les couvertures"])
    with tabs[0]:
        tab_book(market)
    with tabs[1]:
        tab_training(market)
    with tabs[2]:
        tab_compare(market)
    with st.expander("Hypothèses et limites"):
        st.markdown("""
- Options européennes en Black-Scholes, avec un taux de 2,5 % et un dividende continu par valeur.
- Skew linéaire fictif : la volatilité monte quand le strike baisse.
- Coûts : 2 pb sur le sous-jacent, 0,25 point de volatilité sur les options.
- Les cours ne sont pas corrigés des dividendes : un détachement apparaît comme une baisse.
- Les ordres passent au cours de clôture.
""")
