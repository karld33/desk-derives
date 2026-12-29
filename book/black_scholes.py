"""Prix et grecques Black-Scholes d'options européennes, pour une unité."""
import numpy as np
from scipy.stats import norm


def greeks(S, K, T, vol, r, q, sign):
    """sign vaut 1 pour un call, -1 pour un put. Accepte des tableaux.

    delta et gamma : par euro de sous-jacent. vega : pour 1 point de vol.
    theta : pour un jour calendaire. rho : pour 1 point de taux.
    """
    root = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + vol**2 / 2) * T) / (vol * root)
    d2 = d1 - vol * root
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    n1, N1, N2 = norm.pdf(d1), norm.cdf(sign * d1), norm.cdf(sign * d2)
    theta = (-S * dq * n1 * vol / (2 * root)
             - sign * (r * K * dr * N2 - q * S * dq * N1))
    return {
        "price": sign * (S * dq * N1 - K * dr * N2),
        "delta": sign * dq * N1,
        "gamma": dq * n1 / (S * vol * root),
        "vega": S * dq * n1 * root / 100,
        "theta": theta / 365,
        "rho": sign * K * T * dr * N2 / 100,
    }
