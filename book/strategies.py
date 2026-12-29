"""Stratégies d'options : prix, grecques et résultat à l'échéance."""
import numpy as np

from .black_scholes import greeks

# Type, strike (% du cours), mois, quantité (négative = vente).
PRESETS = {
    "Call": [("Call", 100, 3, 1)],
    "Put": [("Put", 100, 3, 1)],
    "Straddle": [("Call", 100, 3, 1), ("Put", 100, 3, 1)],
    "Strangle": [("Call", 110, 3, 1), ("Put", 90, 3, 1)],
    "Call spread": [("Call", 100, 3, 1), ("Call", 110, 3, -1)],
    "Put spread": [("Put", 100, 3, 1), ("Put", 90, 3, -1)],
    "Butterfly": [("Call", 90, 3, 1), ("Call", 100, 3, -2), ("Call", 110, 3, 1)],
    "Iron condor": [("Put", 80, 3, 1), ("Put", 90, 3, -1), ("Call", 110, 3, -1), ("Call", 120, 3, 1)],
    "Risk reversal": [("Call", 110, 3, 1), ("Put", 90, 3, -1)],
    "Calendar spread": [("Call", 100, 3, -1), ("Call", 100, 9, 1)],
    "Covered call": [("Action", 100, 3, 1), ("Call", 110, 3, -1)],
    "Put protecteur": [("Action", 100, 3, 1), ("Put", 90, 3, 1)],
}


def build(name, width=10, months=3):
    """Jambes d'une stratégie, avec l'écart entre strikes et la durée choisis."""
    return [(kind, 100 + (strike - 100) * width / 10, round(m * months / 3), quantity)
            for kind, strike, m, quantity in PRESETS[name]]


NAMES = ("price", "delta", "gamma", "vega", "theta", "rho")


def evaluate(legs, spot, S, vol, r, q, elapsed=0.0):
    """Somme des prix et des grecques au cours S (nombre ou tableau).

    spot : cours de départ, qui fixe les strikes. elapsed : années écoulées.
    """
    S = np.asarray(S, dtype=float)
    total = {k: np.zeros_like(S) for k in NAMES}
    for kind, strike, months, quantity in legs:
        if kind == "Action":
            total["price"] = total["price"] + quantity * S
            total["delta"] = total["delta"] + quantity
            continue
        left = max(months / 12 - elapsed, 1e-10)   # presque zéro à l'échéance
        g = greeks(S, spot * strike / 100, left, vol, r, q, 1 if kind == "Call" else -1)
        for k in NAMES:
            total[k] = total[k] + quantity * g[k]
    return total


def breakevens(S, pnl):
    """Cours où le résultat change de signe."""
    i = np.flatnonzero(np.sign(pnl[:-1]) * np.sign(pnl[1:]) < 0)
    return S[i] - pnl[i] * (S[i + 1] - S[i]) / (pnl[i + 1] - pnl[i])
