"""Description d'un autocall et calcul de ses flux.

Tous les niveaux sont en part du niveau initial : 0.60 = 60 %.
Le nominal vaut 1. Pour un panier, on regarde le sous-jacent le plus faible.
"""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Autocall:
    kind: str = "Athena"           # "Athena" ou "Phoenix"
    maturity: int = 5              # années
    freq: int = 1                  # constatations par an
    coupon: float = 0.08           # par an
    autocall: float = 1.0          # barrière de rappel
    step_down: float = 0.0         # baisse de cette barrière, par an
    first_call: float = 1.0        # premier rappel possible (années)
    coupon_barrier: float = 0.70   # Phoenix : niveau qui déclenche le coupon
    memory: bool = True            # Phoenix : les coupons manqués sont rattrapés
    protection: float = 0.60       # barrière de perte en capital, vue à l'échéance

    @property
    def dates(self):
        return np.arange(1, self.maturity * self.freq + 1) / self.freq

    def call_level(self, i):
        """Barrière de rappel à la constatation i (0 = la première)."""
        t = self.dates[i]
        if t < self.first_call - 1e-9:
            return np.inf
        return self.autocall - self.step_down * max(t - self.first_call, 0)

    def with_(self, **changes):
        return replace(self, **changes)


def cash_flows(product, perf):
    """Flux de chaque trajectoire.

    perf : niveau du sous-jacent, une ligne par trajectoire, une colonne par constatation.
    Renvoie le capital remboursé, le nombre de coupons périodiques payés
    et l'indice de la date de remboursement.
    """
    n, m = perf.shape
    capital, coupons = np.zeros((n, m)), np.zeros((n, m))
    end = np.full(n, m - 1)
    alive = np.ones(n, dtype=bool)
    missed = np.zeros(n)

    for i in range(m):
        level = perf[:, i]
        called = alive & (level >= product.call_level(i))

        if product.kind == "Athena":
            # Tous les coupons depuis le départ, payés d'un coup au rappel.
            coupons[called, i] = i + 1
        else:
            paid = alive & (level >= product.coupon_barrier)
            coupons[paid, i] = 1 + (missed[paid] if product.memory else 0)
            missed = np.where(paid, 0, missed + 1)

        capital[called, i] = 1.0
        end[called] = i
        alive &= ~called

    # Échéance sans rappel : capital rendu, sauf sous la barrière de protection.
    last = perf[:, -1]
    capital[alive, -1] = np.where(last >= product.protection, 1.0, last)[alive]
    return {"capital": capital, "coupons": coupons, "end": end, "matured": alive}


def annual_return(product, flows):
    """Rendement annuel (TRI) de chaque trajectoire pour 1 investi."""
    cash = flows["capital"] + flows["coupons"] * product.coupon / product.freq
    low, high = np.full(len(cash), -0.99), np.full(len(cash), 1.0)
    for _ in range(40):            # dichotomie
        mid = (low + high) / 2
        value = np.sum(cash * (1 + mid[:, None]) ** -product.dates, axis=1)
        low, high = np.where(value > 1, mid, low), np.where(value > 1, high, mid)
    return (low + high) / 2
