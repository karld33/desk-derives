"""Caps, floors et swaptions européennes, en modèle normal ou lognormal."""
import numpy as np
from scipy.stats import norm


def bachelier(F, K, vol, T, call=True):
    """Modèle normal. vol est en taux par an : 80 pb s'écrit 0.0080.

    Accepte des tableaux, ce qui sert pour les simulations.
    """
    sign = 1 if call else -1
    # Écart-type du taux à l'échéance. Le plancher évite une division par zéro.
    std = np.maximum(vol * np.sqrt(np.maximum(T, 0)), 1e-12)
    d = sign * (F - K) / std
    return sign * (F - K) * norm.cdf(d) + std * norm.pdf(d)


def black76(F, K, vol, T, call=True):
    """Modèle lognormal. vol est relative : 30 % s'écrit 0.30."""
    sign = 1 if call else -1
    if T <= 0 or vol <= 0:
        return max(sign * (F - K), 0.0)
    if F <= 0 or K <= 0:
        raise ValueError("Black-76 exige un forward et un strike positifs")
    std = vol * np.sqrt(T)
    d1 = np.log(F / K) / std + std / 2
    return sign * (F * norm.cdf(sign * d1) - K * norm.cdf(sign * (d1 - std)))


def cap_floor(curve, K, maturity, vol, notional=1.0, cap=True,
              freq=4, model=bachelier, age=0.0):
    """Somme de caplets ou de floorlets.

    La première période est exclue : son taux est déjà fixé aujourd'hui.
    age : temps écoulé depuis le départ, utilisé pour le theta.
    """
    tau = 1 / freq
    price = 0.0
    for i in range(1, round(maturity * freq)):
        fixing, payment = i * tau - age, (i + 1) * tau - age
        F = curve.forward(fixing, payment)
        price += tau * curve.df(payment) * model(F, K, vol, fixing, call=cap)
    return notional * price


def swaption(curve, K, expiry, tenor, vol, notional=1.0, payer=True,
             model=bachelier, age=0.0):
    """Swaption européenne. Payeuse = droit de payer le taux fixe K."""
    expiry = expiry - age
    F = curve.swap_rate(expiry, tenor)
    return notional * curve.annuity(expiry, tenor) * model(F, K, vol, expiry, call=payer)
