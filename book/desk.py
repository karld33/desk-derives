"""Le book fictif et sa couverture dynamique, jour par jour.

Trois instruments de couverture par valeur :
- le sous-jacent (actions, ou futures pour l'indice) pour le delta ;
- un call 6 mois et un call 18 mois à la monnaie pour le gamma et le vega.
"""
import numpy as np

from .black_scholes import greeks
from .market import NAMES

RATE = 0.025
DIVIDENDS = np.array([0.028, 0.009, 0.010, 0.060, 0.055, 0.012])
SKEW = np.array([-0.15, -0.10, -0.10, -0.12, -0.10, -0.10])
CONTRACT = np.array([10, 100, 100, 100, 100, 100])   # options : unités par contrat
LOT = np.array([10, 1, 1, 1, 1, 1])                  # couverture : future ou action

SHARE_COST = 0.0002    # 2 pb du montant négocié
VOL_COST = 0.25        # 0,25 point de volatilité par option négociée

# Positions fictives : valeur, type, strike (% du spot), mois, nominal (EUR).
# Nominal négatif = option vendue.
BOOK = [
    ("SX5E", "put", 90, 9, -12e6), ("SX5E", "call", 105, 6, -10e6), ("SX5E", "put", 80, 12, 6e6),
    ("ASML", "call", 110, 6, -4e6), ("ASML", "put", 90, 9, 3e6),
    ("SAP", "call", 100, 9, 4e6), ("SAP", "put", 85, 6, -3e6),
    ("BNP", "put", 90, 9, -4e6), ("BNP", "call", 110, 12, 2e6),
    ("TTE", "call", 105, 6, -3e6), ("TTE", "put", 95, 9, -2e6),
    ("AIR", "call", 100, 6, -4e6), ("AIR", "put", 80, 12, 3e6),
]
HEDGE_MONTHS = (6, 18)
MODES = ["Aucune", "Delta", "Delta et gamma", "Delta, gamma et vega"]


class Desk:
    def __init__(self, market, start, book=BOOK):
        self.market, self.i = market, start
        self.n = len(NAMES)
        spot = market.spots[start]
        rows = [(NAMES.index(b[0]), 1 if b[1] == "call" else -1, b[2] / 100, b[3], b[4])
                for b in book]
        n_book = len(rows)
        rows += [(k, 1, 1.0, m, 0.0) for k in range(self.n) for m in HEDGE_MONTHS]

        name, sign, pct, months, nominal = (np.array(c) for c in zip(*rows))
        self.name, self.sign = name, sign
        self.strike = pct * spot[name]
        self.expiry = market.days[start] + np.round(months * 365 / 12)
        # Nombre d'unités de sous-jacent, arrondi à un nombre entier de contrats.
        size = CONTRACT[name]
        self.qty = np.round(nominal / (spot[name] * size)) * size
        self.hedge = np.arange(n_book, len(rows)).reshape(self.n, 2)
        self.shares = np.zeros(self.n)
        self.pending_cost = 0.0

    # ---------- Valorisation ----------
    def options(self, i=None, spot_shock=0.0, vol_shock=0.0, days=0):
        """Prix et grecques unitaires de chaque option.

        Les chocs (par valeur) et days (jours écoulés) servent à l'onglet interactif.
        """
        i = self.i if i is None else i
        S = (self.market.spots[i] * (1 + spot_shock))[self.name]
        T = (self.expiry - self.market.days[i] - days) / 365
        atm = (self.market.vols[i] + vol_shock)[self.name]
        # Skew : plus le strike est bas, plus la volatilité est élevée.
        vol = np.maximum(atm + SKEW[self.name] * np.log(self.strike / S), 0.05)
        g = greeks(S, self.strike, T, vol, RATE, DIVIDENDS[self.name], self.sign)
        g["vol"] = vol
        return g

    def by_name(self, values):
        return np.bincount(self.name, values * self.qty, minlength=self.n)

    def risk(self, **shocks):
        """Risque par valeur, couvertures comprises. delta et gamma en unités."""
        g = self.options(**shocks)
        out = {k: self.by_name(g[k]) for k in ("price", "delta", "gamma", "vega", "theta", "rho")}
        out["delta"] = out["delta"] + self.shares
        return out

    # ---------- Couverture ----------
    def targets(self, mode, **shocks):
        """Ordres à passer pour annuler les grecques choisies.

        Renvoie (sous-jacent, options), en unités de sous-jacent.
        """
        d_shares, d_options = np.zeros(self.n), np.zeros((self.n, 2))
        if mode == "Aucune":
            return d_shares, d_options
        g, risk = self.options(**shocks), self.risk(**shocks)
        for k in range(self.n):
            h = self.hedge[k]
            if mode == "Delta et gamma":
                x = np.array([-risk["gamma"][k] / g["gamma"][h[0]], 0.0])
            elif mode == "Delta, gamma et vega":
                # Deux équations (gamma, vega), deux inconnues (les deux calls).
                A = np.array([g["gamma"][h], g["vega"][h]])
                x = np.linalg.solve(A, -np.array([risk["gamma"][k], risk["vega"][k]]))
            else:
                x = np.zeros(2)
            d_options[k] = np.round(x / CONTRACT[k]) * CONTRACT[k]
            # Le delta vient en dernier : les calls achetés en ajoutent.
            delta = risk["delta"][k] + d_options[k] @ g["delta"][h]
            d_shares[k] = -np.round(delta / LOT[k]) * LOT[k]
        return d_shares, d_options

    def trade(self, d_shares, d_options=None, **shocks):
        """Passe les ordres au cours du jour et renvoie leur coût."""
        g = self.options(**shocks)
        spots = self.market.spots[self.i] * (1 + shocks.get("spot_shock", 0.0))
        cost = SHARE_COST * np.abs(d_shares) @ spots
        self.shares = self.shares + d_shares
        if d_options is not None:
            cost += VOL_COST * np.sum(np.abs(d_options) * g["vega"][self.hedge])
            self.qty[self.hedge] += d_options
        self.pending_cost += cost
        return cost

    def next_day(self):
        """Passe au jour suivant et décompose le P&L par grecque."""
        before, risk = self.options(), self.risk()
        i, m = self.i, self.market
        after = self.options(i + 1)
        dS = m.spots[i + 1] - m.spots[i]
        days = m.days[i + 1] - m.days[i]

        value = np.sum(before["price"] * self.qty)
        d_value = np.sum((after["price"] - before["price"]) * self.qty)
        stock = self.shares * m.spots[i]
        # Financement des positions, et dividendes reçus sur les titres.
        carry = days / 365 * (DIVIDENDS @ stock - RATE * (value + stock.sum()))
        d_vol = (after["vol"] - before["vol"]) * 100
        pnl = {
            "Delta": risk["delta"] @ dS,
            "Gamma": 0.5 * risk["gamma"] @ dS**2,
            "Vega": np.sum(before["vega"] * self.qty * d_vol),
            "Theta": risk["theta"].sum() * days,
            "Portage": carry,
            "Coûts": -self.pending_cost,
        }
        total = d_value + self.shares @ dS + carry - self.pending_cost
        pnl["Résidu"] = total - sum(pnl.values())
        pnl["Total"] = total
        self.pending_cost = 0.0
        self.i += 1
        return pnl


def run(market, start, days, mode, every=1, options_every=5):
    """Couvre le book automatiquement et renvoie le P&L de chaque jour."""
    desk, rows = Desk(market, start), []
    for t in range(days):
        if t % options_every == 0 or mode == "Delta":
            if t % every == 0:
                desk.trade(*desk.targets(mode))
        elif t % every == 0 and mode != "Aucune":
            desk.trade(*desk.targets("Delta"))
        rows.append(desk.next_day())
    return rows
