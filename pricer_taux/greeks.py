"""Sensibilités : par choc et revalorisation, et formules de Bachelier."""
import numpy as np
from scipy.stats import norm

BP = 0.0001


def bump_greeks(price, curve, vol):
    """Grecques d'un produit quelconque.

    price : fonction (courbe, volatilité, temps écoulé) -> prix.
    La vol est normale : le vega se lit pour 1 pb de volatilité.
    """
    base = price(curve, vol, 0.0)
    up = price(curve.shifted(BP), vol, 0.0)
    down = price(curve.shifted(-BP), vol, 0.0)
    return {
        "price": base,
        "delta": (up - down) / 2,               # pour +1 pb de taux (BP01)
        "gamma": up - 2 * base + down,          # variation du delta pour +1 pb
        "vega": (price(curve, vol + BP, 0.0) - price(curve, vol - BP, 0.0)) / 2,
        "theta": price(curve, vol, 1 / 365) - base,   # un jour passe
    }


def bachelier_greeks(F, K, vol, T, call=True):
    """Delta, gamma, vega et theta (par an) pour une annuité de 1."""
    std = np.maximum(vol * np.sqrt(np.maximum(T, 0)), 1e-12)
    d = (F - K) / std
    delta = norm.cdf(d) if call else norm.cdf(d) - 1
    gamma = norm.pdf(d) / std
    vega = norm.pdf(d) * np.sqrt(np.maximum(T, 0))
    theta = -0.5 * gamma * vol**2
    return delta, gamma, vega, theta
