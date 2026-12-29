"""Calibrage de la volatilité locale sur les volatilités implicites du marché."""
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

from .market import Underlying
from .pde import vanilla


def black(F, K, vol, T, call=True):
    """Black-Scholes sur le forward, sans actualisation."""
    sign = 1 if call else -1
    std = vol * np.sqrt(T)
    d1 = np.log(F / K) / std + std / 2
    return sign * (F * norm.cdf(sign * d1) - K * norm.cdf(sign * (d1 - std)))


def implied_vol(price, F, K, T, call=True):
    """Volatilité qui redonne le prix. NaN si le prix est incohérent."""
    def gap(v):
        return black(F, K, v, T, call) - price
    if not gap(0.01) < 0 < gap(2.0):
        return np.nan
    return brentq(gap, 0.01, 2.0)


def model_smile(u, strikes, T):
    """Volatilités implicites produites par le modèle, strikes en part de S0."""
    F = np.exp(u.carry * T)
    calls = np.asarray(strikes) >= F
    puts_px = vanilla(u, strikes, T)
    calls_px = vanilla(u, strikes, T, call=True)
    return np.array([implied_vol(c if is_call else p, F, k, T, is_call)
                     for k, p, c, is_call in zip(strikes, puts_px, calls_px, calls)])


def calibrate(name, carry, T, vol_atm, vol_low, low=0.60):
    """Trouve vol0 et skew qui redonnent deux volatilités du marché :
    à la monnaie, et au strike bas proche de la barrière de protection.
    """
    target = np.array([vol_atm, vol_low])

    def gap(p):
        vols = model_smile(Underlying(name, p[0], p[1], carry), [1.0, low], T)
        return np.nan_to_num(vols, nan=1.0) - target

    guess = [vol_atm, 2 * (vol_low - vol_atm) / -np.log(low)]
    fit = least_squares(gap, guess, bounds=([0.03, -0.2], [0.9, 1.0]), xtol=1e-8)
    if np.abs(fit.fun).max() > 0.002:
        raise ValueError("Le modèle ne reproduit pas ces deux volatilités")
    return Underlying(name, float(fit.x[0]), float(fit.x[1]), carry)
