"""Courbe de taux : facteurs d'actualisation, taux forward et taux de swap.

Hypothèses : une seule courbe pour projeter et actualiser,
swaps à jambe fixe annuelle, temps exprimé en années (mois égaux).
"""
import numpy as np


class Curve:
    def __init__(self, maturities, swap_rates):
        """Construit la courbe à partir de taux au pair (bootstrap)."""
        self.maturities = np.asarray(maturities, dtype=float)
        self.swap_rates = np.asarray(swap_rates, dtype=float)

        # Moins d'un an : taux simple, donc DF = 1 / (1 + taux x durée).
        short = self.maturities < 1
        short_times = self.maturities[short]
        short_dfs = 1 / (1 + self.swap_rates[short] * short_times)

        # Taux annuels manquants (6, 8, 9 ans...) : interpolation linéaire.
        years = np.arange(1, int(self.maturities[-1]) + 1)
        rates = np.interp(years, self.maturities, self.swap_rates)

        # Un swap au pair vérifie : S * somme(DF) = 1 - DF_final.
        # On connaît les DF précédents, on en déduit donc le dernier.
        dfs = []
        for s in rates:
            dfs.append((1 - s * sum(dfs)) / (1 + s))

        self.times = np.concatenate([[0.0], short_times, years])
        self.log_dfs = np.log(np.concatenate([[1.0], short_dfs, dfs]))

    def shifted(self, shift):
        """Même courbe après un choc parallèle (0.0001 = 1 pb)."""
        return Curve(self.maturities, self.swap_rates + shift)

    def df(self, t):
        """Valeur aujourd'hui de 1 euro reçu dans t années."""
        if np.any(np.asarray(t) < 0) or np.any(np.asarray(t) > self.times[-1]):
            raise ValueError("Maturité en dehors de la courbe")
        return np.exp(np.interp(t, self.times, self.log_dfs))

    def forward(self, t1, t2):
        """Taux simple fixé en t1 et payé en t2."""
        return (self.df(t1) / self.df(t2) - 1) / (t2 - t1)

    def annuity(self, start, tenor):
        """Valeur de 1 euro par an payé pendant la vie du swap."""
        return sum(self.df(start + i) for i in range(1, tenor + 1))

    def swap_rate(self, start, tenor):
        """Taux fixe qui donne une valeur nulle au swap."""
        return (self.df(start) - self.df(start + tenor)) / self.annuity(start, tenor)
