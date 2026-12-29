"""Comparer les couvertures d'un emprunteur à taux variable.

L'emprunt est remboursé in fine et paie chaque trimestre le taux 3 mois.
Chaque couverture rapporte la même marge à la banque.
"""
import numpy as np
from scipy.optimize import brentq

from .options import cap_floor


def quarterly(curve, maturity):
    """Dates de paiement, taux forward 3 mois et annuité trimestrielle."""
    t = np.arange(1, 4 * maturity + 1) / 4
    dfs = curve.df(t)
    return dfs, curve.forward(t - 0.25, t), 0.25 * dfs.sum()


def structure(curve, notional, maturity, cap_strike, vol, margin_bp):
    """Calcule les conditions proposées au client."""
    dfs, _, annuity = quarterly(curve, maturity)
    margin = notional * annuity * margin_bp * 1e-4
    cap = cap_floor(curve, cap_strike, maturity, vol, notional)

    # Collar sans prime : le client vend un floor qui paie le cap et la marge.
    def gap(k):
        return cap_floor(curve, k, maturity, vol, notional, cap=False) - cap - margin

    low = cap_strike - 0.20
    floor_strike = brentq(gap, low, cap_strike) if gap(cap_strike) > 0 else None
    return {
        "swap_rate": (1 - dfs[-1]) / annuity + margin_bp * 1e-4,
        "cap_strike": cap_strike,
        "cap_premium": cap + margin,
        "floor_strike": floor_strike,
        "margin": margin,
    }


def average_cost(curve, terms, notional, maturity, shock=0.0):
    """Coût moyen annuel, hors marge de crédit, si les taux futurs bougent de shock.

    Le premier taux est déjà fixé : le choc ne s'applique qu'aux suivants.
    La prime du cap est étalée sur la durée.
    """
    _, F, annuity = quarterly(curve, maturity)
    rates = F + shock
    rates[0] = F[0]
    cap, floor = terms["cap_strike"], terms["floor_strike"]
    capped = np.append(rates[0], np.minimum(rates[1:], cap))
    costs = {
        "Sans couverture": rates.mean(),
        "Swap": terms["swap_rate"],
        "Cap": capped.mean() + terms["cap_premium"] / (notional * annuity),
    }
    if floor is not None:
        collared = np.append(rates[0], np.clip(rates[1:], floor, cap))
        costs["Collar"] = collared.mean()
    return costs
