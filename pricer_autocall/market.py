"""Modèle de marché : volatilité locale et simulation des sous-jacents.

La volatilité dépend du niveau de l'indice : elle monte quand il baisse.
    vol(S) = vol0 - skew x ln(S / S0),  bornée entre 5 % et 100 %
Avec skew = 0, on retrouve Black-Scholes.
"""
from dataclasses import dataclass, replace

import numpy as np

STEPS_PER_YEAR = 24


@dataclass(frozen=True)
class Underlying:
    name: str
    vol0: float            # volatilité locale au niveau initial
    skew: float            # pente de la volatilité locale
    carry: float           # taux de la devise de l'indice moins dividendes

    def local_vol(self, x):
        """Volatilité pour x = ln(S / S0)."""
        return np.clip(self.vol0 - self.skew * x, 0.05, 1.0)

    def with_(self, **changes):
        return replace(self, **changes)


@dataclass(frozen=True)
class Market:
    underlyings: tuple
    rate: float                    # taux sans risque continu de la note
    funding: float = 0.0           # spread de financement de l'émetteur
    correlation: float = 1.0       # entre les sous-jacents du panier

    def df(self, t):
        return np.exp(-(self.rate + self.funding) * np.asarray(t))

    def with_(self, **changes):
        return replace(self, **changes)

    def bump(self, **shifts):
        """Décale un paramètre de tous les sous-jacents, par exemple vol0=0.01."""
        return self.with_(underlyings=tuple(
            u.with_(**{k: getattr(u, k) + v for k, v in shifts.items()})
            for u in self.underlyings))


def simulate(market, dates, n_paths=40_000, seed=0, spot=1.0):
    """Niveaux simulés aux dates voulues : (trajectoires, dates, sous-jacents).

    Chaque tirage est utilisé avec son opposé, ce qui réduit l'erreur.
    La graine est fixe : deux prix voisins utilisent les mêmes tirages.
    """
    rng = np.random.default_rng(seed)
    n_assets, half = len(market.underlyings), n_paths // 2
    corr = np.full((n_assets, n_assets), market.correlation)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr) if n_assets > 1 else np.ones((1, 1))

    x = np.full((n_assets, 2 * half), np.log(spot))
    out = np.empty((2 * half, len(dates), n_assets))
    t = 0.0
    for i, date in enumerate(dates):
        steps = max(1, int(np.ceil((date - t) * STEPS_PER_YEAR - 1e-9)))
        dt = (date - t) / steps
        for _ in range(steps):
            z = chol @ rng.standard_normal((n_assets, half))
            z = np.concatenate([z, -z], axis=1)
            for a, u in enumerate(market.underlyings):
                vol = u.local_vol(x[a])
                x[a] += (u.carry - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * z[a]
        out[:, i, :] = np.exp(x).T
        t = date
    return out


def worst(levels):
    """Sous-jacent le plus faible à chaque date."""
    return levels.min(axis=2)
