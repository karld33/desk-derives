"""Options à barrière (formules de Reiner et Rubinstein) et turbos."""
import numpy as np
from scipy.stats import norm

from .black_scholes import greeks

KINDS = {"Désactivante basse": ("down", "out"), "Désactivante haute": ("up", "out"),
         "Activante basse": ("down", "in"), "Activante haute": ("up", "in")}


def barrier_price(S, K, H, T, vol, r, q, sign, side, knock, monitoring=None):
    """Prix sans rebate. sign : 1 pour un call, -1 pour un put.

    side : "down" (barrière sous le cours) ou "up". knock : "in" ou "out".
    monitoring : temps entre deux observations. None = observation continue.
    """
    S = np.asarray(S, dtype=float)
    vanilla = greeks(S, K, T, vol, r, q, sign)["price"]
    eta = 1 if side == "down" else -1
    if monitoring:
        # Observer moins souvent revient à éloigner la barrière (Broadie, Glasserman, Kou).
        H = H * np.exp(-eta * 0.5826 * vol * np.sqrt(monitoring))

    root = vol * np.sqrt(T)
    mu = (r - q) / vol**2 - 0.5
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    shift = (1 + mu) * root

    def block(x, reflected):
        """Terme élémentaire, direct ou réfléchi par rapport à la barrière."""
        way = eta if reflected else sign
        a = (H / S) ** (2 * (mu + 1)) if reflected else 1.0
        b = (H / S) ** (2 * mu) if reflected else 1.0
        return sign * (S * dq * a * norm.cdf(way * x) - K * dr * b * norm.cdf(way * (x - root)))

    A = block(np.log(S / K) / root + shift, False)
    B = block(np.log(S / H) / root + shift, False)
    C = block(np.log(H**2 / (S * K)) / root + shift, True)
    D = block(np.log(H / S) / root + shift, True)

    if sign == 1:
        if side == "down":
            knock_in = C if K >= H else A - B + D
        else:
            knock_in = A if K >= H else B - C + D
    else:
        if side == "down":
            knock_in = B - C + D if K >= H else A
        else:
            knock_in = A - B + D if K >= H else C

    touched = S <= H if side == "down" else S >= H
    knock_in = np.where(touched, vanilla, knock_in)
    return knock_in if knock == "in" else np.maximum(vanilla - knock_in, 0.0)


def barrier_greeks(S, K, H, T, vol, r, q, sign, side, knock, monitoring=None):
    """Grecques par différences finies, mêmes unités que Black-Scholes."""
    def p(S=S, T=T, vol=vol):
        return barrier_price(S, K, H, T, vol, r, q, sign, side, knock, monitoring)
    h, day = np.asarray(S) * 1e-4, min(1 / 365, T / 2)
    base, up, down = p(), p(S=S + h), p(S=S - h)
    return {"price": base, "delta": (up - down) / (2 * h), "gamma": (up - 2 * base + down) / h**2,
            "vega": (p(vol=vol + 0.001) - p(vol=vol - 0.001)) / 0.2,
            "theta": (p(T=T - day) - base) / (day * 365)}


def touch_probability(S, H, T, vol, r, q):
    """Probabilité risque-neutre de toucher la barrière avant l'échéance."""
    side = 1 if H > S else -1
    h, nu, root = np.log(H / S), r - q - vol**2 / 2, vol * np.sqrt(T)
    return (norm.cdf(side * (nu * T - h) / root)
            + np.exp(2 * nu * h / vol**2) * norm.cdf(side * (-h - nu * T) / root))


def turbo(S, strike, ratio, sign):
    """Valeur et levier d'un turbo sans échéance. sign : 1 pour un call, -1 pour un put."""
    value = np.maximum(sign * (np.asarray(S, dtype=float) - strike), 0.0) / ratio
    with np.errstate(divide="ignore"):
        return value, np.where(value > 0, S / (value * ratio), 0.0)
