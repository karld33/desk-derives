"""Couverture en delta d'une option de taux vendue.

On vend l'option, puis on achète delta unités du taux forward sous-jacent.
Tout est exprimé pour une annuité de 1 : multiplier par nominal x annuité
pour obtenir un montant. L'annuité est supposée constante.
"""
import numpy as np
import pandas as pd

from .greeks import bachelier_greeks
from .options import bachelier


def simulate_paths(F0, vol, T, steps, n_paths, seed=0):
    """Trajectoires du taux forward : une ligne par trajectoire."""
    z = np.random.default_rng(seed).standard_normal((n_paths, steps))
    moves = vol * np.sqrt(T / steps) * z
    return F0 + np.concatenate([np.zeros((n_paths, 1)), moves.cumsum(axis=1)], axis=1)


def delta_hedge(paths, K, vol, T, call=True, half_spread=0.0):
    """P&L du vendeur, trajectoire par trajectoire.

    vol : volatilité à laquelle l'option est vendue et couverte.
    half_spread : coût d'un ajustement, en taux (0.1 pb = 0.00001).
    """
    paths = np.atleast_2d(paths)
    steps = paths.shape[1] - 1
    dt = T / steps
    left = T - dt * np.arange(steps + 1)

    value = bachelier(paths, K, vol, left, call)
    delta, gamma, _, _ = bachelier_greeks(paths[:, :-1], K, vol, left[:-1], call)
    moves = np.diff(paths, axis=1)

    hedge = np.cumsum(delta * moves, axis=1)
    # Coûts : mise en place, ajustements, puis débouclage à l'échéance.
    trades = np.abs(np.diff(delta, axis=1, prepend=0.0))
    costs = half_spread * np.cumsum(trades, axis=1)
    costs[:, -1] += half_spread * np.abs(delta[:, -1])

    pnl = value[:, [0]] - value[:, 1:] + hedge - costs
    # Approximation : le vendeur gagne le theta et paie le gamma.
    explained = np.cumsum(0.5 * gamma * (vol**2 * dt - moves**2), axis=1)
    return {"pnl": pnl, "explained": explained, "costs": costs, "delta": delta,
            "unhedged": value[:, [0]] - value[:, 1:]}


def backtest(rates, window=63, half_spread=0.0):
    """Vend un call à la monnaie chaque trimestre et le couvre chaque jour.

    La vol de vente est la vol réalisée du trimestre précédent, faute de
    vol implicite gratuite. Le rendement au comptant sert de taux forward.
    Résultats en points de base, pour une annuité de 1.
    """
    rows = []
    T = window / 252
    for start in range(window, len(rates) - window, window):
        past = rates.iloc[start - window:start + 1].diff().std() * np.sqrt(252)
        path = rates.iloc[start:start + window + 1]
        real = path.diff().std() * np.sqrt(252)
        res = delta_hedge(path.values, path.iloc[0], past, T, half_spread=half_spread)
        rows.append({
            "début": path.index[0].date(), "fin": path.index[-1].date(),
            "vol vendue": past * 1e4, "vol réalisée": real * 1e4,
            "P&L couvert": res["pnl"][0, -1] * 1e4,
            "P&L non couvert": res["unhedged"][0, -1] * 1e4,
        })
    return pd.DataFrame(rows)
