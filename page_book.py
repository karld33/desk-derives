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
WIDTHS = [2.5, 1.35, 1, 1.3, 0.9, 1.1, 1.1, 1.1, 2.3, 1.1]
HEADERS = ["Valeur · cours · vol", "Cash Δ", "Δ qté", "Cash Γ /1 %", "Γ qté /1 %",
           "Vega", "Theta /jour", "Rho /1 %", "Couverture", "Δ qté · +1 %"]
CSS = """<style>
.bk {text-align: right; white-space: nowrap; font-size: 0.88rem; padding-top: 0.55rem;}
.bk-h {text-align: right; white-space: nowrap; font-size: 0.74rem; color: #666666;}
.bk-n {font-weight: 600; padding-top: 0.45rem; padding-bottom: 0.8rem; white-space: nowrap;}
[class*='st-key-bk_minus'], [class*='st-key-bk_plus'] {margin: 0 0.25rem 0 0;}
[class*='st-key-bk_vol_'] {flex-wrap: nowrap !important;}
[class*='st-key-bk_vol_'] p {white-space: nowrap;}
.bk-l {border-top: 1px solid #ececec; height: 0;}
@media (max-width: 1400px) {.bk {font-size: 0.76rem;} .bk-h {font-size: 0.66rem;}}
.up {color: #00784a;} .down {color: #c8203c;}
</style>"""


def cell(value, digits=0, color=True, bold=False):
    """Nombre aligné à droite, vert s'il est positif et rouge s'il est négatif."""
    text = num(value, digits)
    tone = "" if not color or text == "0" else ("up" if value > 0 else "down")
    return f"<div class='bk {tone}'>{'<b>' + text + '</b>' if bold else text}</div>"


def reset_book(market):
    n = len(NAMES)
    version = st.session_state.get("bk_state", {}).get("version", 0) + 1
    st.session_state["bk_state"] = {
        "date": market.dates[-1], "version": version, "iv": np.zeros(n), "open": set(),
        "shares": np.zeros(n), "options": np.zeros((n, 2)), "cash": 0.0, "costs": 0.0}


def change_vol(k, step):
    iv = st.session_state["bk_state"]["iv"]
    iv[k] = np.clip(iv[k] + step, -10, 50)


def toggle(k):
    st.session_state["bk_state"]["open"] ^= {k}


def execute(desk, shocks, spots, d_shares, d_options):
    """Passe des ordres au marché affiché et garde la trace de l'argent versé."""
    state = st.session_state["bk_state"]
    price = desk.options(**shocks)["price"][desk.hedge]
    cost = desk.trade(d_shares, d_options, **shocks)
    state["shares"] = state["shares"] + d_shares
    state["options"] = state["options"] + d_options
    state["cash"] -= d_shares @ spots + np.sum(d_options * price) + cost
    state["costs"] += cost


def flatten(desk, shocks, spots, k):
    d_shares, d_options = desk.targets("Delta", **shocks)
    execute(desk, shocks, spots, np.where(np.arange(len(NAMES)) == k, d_shares, 0.0), d_options)


def position_lines(desk, g, spots, k):
    """Détail d'une valeur : chaque option, puis la couverture en sous-jacent."""
    rows = []
    months = [b[3] for b in dk.BOOK] + list(dk.HEDGE_MONTHS) * len(NAMES)
    for j in np.flatnonzero((desk.name == k) & (desk.qty != 0)):
        q = desk.qty[j]
        rows.append({
            "Position": f"{'Call' if desk.sign[j] == 1 else 'Put'} {num(desk.strike[j], 1)} · {months[j]} mois"
                        + (" (couverture)" if j >= len(dk.BOOK) else ""),
            "Contrats": q / dk.CONTRACT[k], "Vol (%)": g["vol"][j] * 100, "Prix": g["price"][j],
            "Cash Δ": g["delta"][j] * q * spots[k], "Cash Γ /1 %": g["gamma"][j] * q * spots[k]**2 / 100,
            "Vega": g["vega"][j] * q, "Theta /jour": g["theta"][j] * q, "Rho /1 %": g["rho"][j] * q})
    if desk.shares[k]:
        rows.append({"Position": "Futures (couverture)" if NAMES[k] == "SX5E" else "Actions (couverture)",
                     "Contrats": desk.shares[k] / dk.LOT[k], "Vol (%)": np.nan, "Prix": spots[k],
                     "Cash Δ": desk.shares[k] * spots[k], "Cash Γ /1 %": 0.0, "Vega": 0.0,
                     "Theta /jour": 0.0, "Rho /1 %": 0.0})
    return pd.DataFrame(rows).rename(columns={"Contrats": "Quantité"})


def tab_book(market):
    if st.session_state.get("bk_state", {}).get("date") != market.dates[-1]:
        reset_book(market)
    state, base = st.session_state["bk_state"], market.spots[-1]
    st.markdown(CSS, unsafe_allow_html=True)
    st.write(f"Portefeuille fictif de {len(dk.BOOK)} options, sur les cours réels du "
             f"{market.dates[-1]:%d/%m/%Y}. Change un cours ou une volatilité, fais passer des jours, "
             "puis couvre-toi.")

    top = st.columns([1.2, 1, 1, 1, 1], vertical_alignment="bottom")
    days = top[0].number_input("Jours écoulés", 0, 120, 0, 1, key=f"bk_days_{state['version']}",
                               help="Fait passer le temps à marché constant : c'est le theta.")

    # Les cours saisis sont lus avant le tableau, pour que toutes les lignes soient à jour.
    keys = [f"bk_spot_{k}_{state['version']}" for k in range(len(NAMES))]
    spots = np.array([st.session_state.get(key, round(s, 2)) for key, s in zip(keys, base)], dtype=float)
    shocks = {"spot_shock": spots / base - 1, "vol_shock": state["iv"] / 100, "days": days}

    desk = dk.Desk(market, len(market) - 1)
    start_value = np.sum(desk.options(spot_shock=np.round(base, 2) / base - 1)["price"] * desk.qty)
    desk.shares = state["shares"].copy()
    desk.qty[desk.hedge] = state["options"]
    g, risk = desk.options(**shocks), desk.risk(**shocks)
    pnl = risk["price"].sum() + desk.shares @ spots + state["cash"] - start_value

    top[1].metric("P&L (EUR)", num(pnl), help="Depuis la situation de départ, coûts de couverture compris.")
    top[2].metric("Coûts payés", num(state["costs"]))
    top[3].button("Tout Δ neutre", width="stretch", on_click=lambda: execute(
        desk, shocks, spots, *desk.targets("Delta", **shocks)))
    top[4].button("Réinitialiser", width="stretch", on_click=reset_book, args=(market,))

    delta, gamma = risk["delta"] / dk.LOT, risk["gamma"] * spots * 0.01 / dk.LOT
    cash = {"delta": risk["delta"] * spots, "gamma": risk["gamma"] * spots**2 / 100}
    orders, _ = desk.targets("Delta", **shocks)

    with st.container(border=True, key="bk_table"):
        for col, title in zip(st.columns(WIDTHS), HEADERS):
            col.markdown(f"<div class='bk-h'{' style=text-align:left' if title == HEADERS[0] else ''}>"
                         f"{title}</div>", unsafe_allow_html=True)
        for k, name in enumerate(NAMES):
            st.markdown("<div class='bk-l'></div>", unsafe_allow_html=True)
            c = st.columns(WIDTHS)
            with c[0]:
                a, b = st.columns([1.1, 1.5])
                a.button(f"{'▾' if k in state['open'] else '▸'} {name}", key=f"bk_open_{k}", type="tertiary",
                         on_click=toggle, args=(k,), help="Voir les positions")
                b.number_input("Cours", 0.01, None, round(float(base[k]), 2), key=keys[k],
                               label_visibility="collapsed")
                with st.container(horizontal=True, vertical_alignment="center", gap=None, key=f"bk_vol_{k}"):
                    st.button("−", key=f"bk_minus_{k}", on_click=change_vol, args=(k, -1), help="Volatilité -1 point")
                    st.caption(f"{num((market.vols[-1][k] * 100) + state['iv'][k], 1)} %"
                               + (f" ({signed(state['iv'][k])})" if state["iv"][k] else ""))
                    st.button("\\+", key=f"bk_plus_{k}", on_click=change_vol, args=(k, 1), help="Volatilité +1 point")
            values = [(cash["delta"][k], 1), (delta[k], 1), (cash["gamma"][k], 1), (gamma[k], 1),
                      (risk["vega"][k], 0), (risk["theta"][k], 1), (risk["rho"][k], 1)]
            for col, (v, colored) in zip(c[1:8], values):
                col.markdown(cell(v, color=bool(colored)), unsafe_allow_html=True)
            c[8].markdown(f"<div class='bk'>{order(k, orders[k])}</div>", unsafe_allow_html=True)
            c[8].button("Δ neutre", key=f"bk_flat_{k}", width="stretch", disabled=orders[k] == 0,
                        on_click=flatten, args=(desk, shocks, spots, k))
            c[9].markdown(cell(delta[k] + gamma[k]), unsafe_allow_html=True)
            if k in state["open"]:
                display(position_lines(desk, g, spots, k), {"Vol (%)": 1, "Prix": 2})
        st.markdown("<div class='bk-l'></div>", unsafe_allow_html=True)
        c = st.columns(WIDTHS)
        c[0].markdown("<div class='bk-n'>Total du book</div>", unsafe_allow_html=True)
        totals = [cash["delta"].sum(), None, cash["gamma"].sum(), None, risk["vega"].sum(),
                  risk["theta"].sum(), risk["rho"].sum()]
        for j, (col, v) in enumerate(zip(c[1:8], totals)):
            if v is not None:
                col.markdown(cell(v, color=j != 4, bold=True), unsafe_allow_html=True)
    st.caption("Montants en EUR. Quantités en futures pour l'indice (10 fois le cours), en actions pour le reste. "
               "Cash Γ et Γ qté : variation du delta pour +1 % du cours. « Δ qté · +1 % » : le delta que tu "
               "porterais après cette hausse. Vega : pour 1 point de volatilité.")

    st.subheader("Couvrir aussi le gamma et le vega")
    left, right = st.columns(2)
    with left:
        mode = st.radio("Grecques à annuler", dk.MODES[2:], index=1, horizontal=True, key="bk_mode")
        d_shares, d_options = desk.targets(mode, **shocks)
        st.dataframe(orders_table(d_shares, d_options), hide_index=True, width="stretch")
        st.button("Passer ces ordres", type="primary", on_click=execute,
                  args=(desk, shocks, spots, d_shares, d_options))
        st.caption("Les calls sont en nombre de contrats, à la monnaie au cours de départ.")
    with right:
        moves = np.arange(-20, 21) / 100

        def profile(d):
            v0 = np.sum(d.options(**shocks)["price"] * d.qty)
            shifted = lambda m: {**shocks, "spot_shock": spots * (1 + m) / base - 1}
            return [np.sum(d.options(**shifted(m))["price"] * d.qty) - v0 + d.shares @ spots * m
                    for m in moves]
        show(go.Figure([line(moves * 100, profile(dk.Desk(market, len(market) - 1)),
                             "Book sans couverture", GREY, dash="dash"),
                        line(moves * 100, profile(desk), "Ta position actuelle", BLUE)]),
             "Variation de tous les cours", "P&L immédiat (EUR)", height=360, x_unit=" %")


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
