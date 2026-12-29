"""Note range accrual : le coupon s'accumule les jours où le taux est dans la plage.

Coupon annuel = coupon facial x (jours dans la plage / jours observés).
Le taux 3 mois observé en t suit une loi normale centrée sur son forward.
Un seul facteur aléatoire fait bouger tous les forwards.
"""
import numpy as np
from scipy.stats import norm

DAYS = 252


def observations(curve, year):
    """Dates d'observation de l'année et taux forward 3 mois associés."""
    t = year + np.arange(1, DAYS + 1) / DAYS
    return t, curve.forward(t, t + 0.25)


def expected_accrual(curve, low, high, vol, maturity):
    """Part moyenne des jours dans la plage, par année (formule fermée)."""
    result = []
    for year in range(maturity):
        t, F = observations(curve, year)
        std = vol * np.sqrt(t)
        result.append(np.mean(norm.cdf((high - F) / std) - norm.cdf((low - F) / std)))
    return np.array(result)


def simulate_accrual(curve, low, high, vol, maturity, n_paths=10_000, seed=0):
    """Même quantité par Monte Carlo : tableau (trajectoires, années)."""
    rng = np.random.default_rng(seed)
    level = np.zeros((n_paths, 1))
    result = np.empty((n_paths, maturity))
    for year in range(maturity):
        _, F = observations(curve, year)
        moves = vol / np.sqrt(DAYS) * rng.standard_normal((n_paths, DAYS))
        walk = level + moves.cumsum(axis=1)
        rate = F + walk
        result[:, year] = ((rate >= low) & (rate <= high)).mean(axis=1)
        level = walk[:, [-1]]
    return result


def note_price(curve, coupon, accrual):
    """Prix de la note pour un nominal de 1, sans risque de crédit."""
    dfs = curve.df(np.arange(1, len(accrual) + 1))
    return coupon * np.sum(dfs * accrual) + dfs[-1]


def fair_coupon(curve, accrual, margin=0.0):
    """Coupon facial qui donne un prix de 1 - marge."""
    dfs = curve.df(np.arange(1, len(accrual) + 1))
    return (1 - margin - dfs[-1]) / np.sum(dfs * accrual)
