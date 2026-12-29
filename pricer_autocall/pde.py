"""Équation aux dérivées partielles (EDP) pour un seul sous-jacent.

On part de l'échéance, où la valeur est connue, et on remonte le temps.
Cette méthode donne d'un coup le prix pour tous les niveaux de l'indice,
donc des grecques sans bruit. Elle sert aussi à contrôler le Monte Carlo.
"""
import numpy as np
from scipy.linalg import solve_banded

DX = 0.01
GRID = np.arange(-3.0, 1.6 + DX / 2, DX)      # x = ln(S / S0)
SPOTS = np.exp(GRID)
STEPS_PER_YEAR = 48


def above(barrier):
    """1 au-dessus de la barrière, 0 en dessous, et une fraction dans la case qui la contient."""
    if np.isinf(barrier):
        return np.zeros_like(GRID)
    return np.clip((GRID + DX / 2 - np.log(barrier)) / DX, 0, 1)


def step_back(V, u, rate, dt, theta):
    """Un pas de temps en arrière. theta = 1 : implicite, 0.5 : Crank-Nicolson."""
    vol2 = u.local_vol(GRID) ** 2
    drift = u.carry - 0.5 * vol2
    down = 0.5 * vol2 / DX**2 - 0.5 * drift / DX
    up = 0.5 * vol2 / DX**2 + 0.5 * drift / DX
    mid = -vol2 / DX**2 - rate
    # Aux bords : valeur linéaire en S, donc dérivée seconde nulle en S.
    down[0], mid[0], up[0] = 0, -u.carry / DX - rate, u.carry / DX
    down[-1], mid[-1], up[-1] = -u.carry / DX, u.carry / DX - rate, 0

    LV = mid[:, None] * V
    LV[1:] += down[1:, None] * V[:-1]
    LV[:-1] += up[:-1, None] * V[1:]
    rhs = V + (1 - theta) * dt * LV
    A = np.zeros((3, len(GRID)))
    A[0, 1:] = -theta * dt * up[:-1]
    A[1] = 1 - theta * dt * mid
    A[2, :-1] = -theta * dt * down[1:]
    return solve_banded((1, 1), A, rhs)


def roll_back(V, u, rate, duration, keep=None):
    """Remonte le temps sur une durée donnée."""
    if duration < 1e-12:
        return V
    steps = max(4, int(np.ceil(duration * STEPS_PER_YEAR)))
    dt = duration / steps
    # Les premiers pas sont implicites pour lisser les sauts dus aux barrières.
    for i in range(steps):
        V = step_back(V, u, rate, dt, theta=1.0 if i < 3 else 0.5)
        if keep is not None:
            keep.append((duration - (i + 1) * dt, V))
    return V


def vanilla(u, strikes, T, rate=0.0, call=False):
    """Options européennes, une par strike, pour S = S0."""
    sign = 1 if call else -1
    V = np.maximum(sign * (SPOTS[:, None] - np.atleast_1d(strikes)), 0)
    V = roll_back(V, u, rate, T)
    return np.array([np.interp(0.0, GRID, V[:, j]) for j in range(V.shape[1])])


def autocall_grid(product, market, age=0.0, history=False):
    """Valeur de la note pour chaque niveau de l'indice.

    Colonne j : j coupons déjà manqués (Phoenix à mémoire seulement).
    age : temps écoulé depuis le lancement, sans rappel intervenu.
    Avec history, renvoie aussi les valeurs à chaque pas de temps.
    """
    if len(market.underlyings) != 1:
        raise ValueError("L'EDP ne traite qu'un seul sous-jacent")
    u, rate = market.underlyings[0], market.rate + market.funding
    c, dates = product.coupon / product.freq, product.dates
    m = len(dates)
    memory = product.kind == "Phoenix" and product.memory
    states = m + 1 if memory else 1
    slices = []

    safe = above(product.protection)[:, None]
    V = np.repeat(safe + (1 - safe) * SPOTS[:, None], states, axis=1)
    for i in range(m - 1, -1, -1):
        if dates[i] < age - 1e-9:
            break
        called = above(product.call_level(i))[:, None]
        if product.kind == "Athena":
            V = called * (1 + (i + 1) * c) + (1 - called) * V
        else:
            paid = above(product.coupon_barrier)[:, None]
            missed = np.arange(states)[None, :] if memory else 0
            # Coupon payé : le compteur repart de zéro. Sinon il augmente de 1.
            not_paid = np.roll(V, -1, axis=1) if memory else V
            if memory:
                not_paid[:, -1] = V[:, -1]
            stay = paid * V[:, [0]] + (1 - paid) * not_paid
            V = paid * c * (1 + missed) + called + (1 - called) * stay
        start = max(dates[i - 1] if i else 0.0, age)
        keep = [] if history else None
        V = roll_back(V, u, rate, dates[i] - start, keep)
        if history:
            slices.append([(start + s, v) for s, v in keep])
    return (V, slices[::-1]) if history else V


def autocall_price(product, market, spot=1.0, age=0.0):
    V = autocall_grid(product, market, age)
    return float(np.interp(np.log(spot), GRID, V[:, 0]))
