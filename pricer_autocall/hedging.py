"""Couverture en delta de la note, vue de la banque.

La banque a vendu la note. Elle place l'argent reçu et achète delta d'indice.
    P&L = prix reçu + gains de la couverture - flux payés au client
Tout est actualisé au lancement, pour un nominal de 1 et sans marge.
"""
import numpy as np

from .pde import GRID, SPOTS, autocall_grid


def hedge_note(product, market, realized_shift=0.0, n_paths=2000, seed=1,
               per_year=252, cost=0.0):
    """Simule la couverture d'une note sur un seul sous-jacent.

    realized_shift : écart entre la volatilité réalisée et celle du prix.
    cost : coût d'une transaction, en part du montant échangé.
    """
    u = market.underlyings[0]
    real = u.with_(vol0=u.vol0 + realized_shift)
    V, slices = autocall_grid(product, market, history=True)
    price = float(np.interp(0.0, GRID, V[:, 0]))
    c, dates = product.coupon / product.freq, product.dates
    dt, rng = 1 / per_year, np.random.default_rng(seed)

    x = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    missed = np.zeros(n_paths, dtype=int)
    held, gains, costs, paid = (np.zeros(n_paths) for _ in range(4))
    memory = product.kind == "Phoenix" and product.memory

    for i, date in enumerate(dates):
        start = dates[i - 1] if i else 0.0
        times = np.array([t for t, _ in slices[i]])
        deltas = [np.gradient(v, SPOTS, axis=0) for _, v in slices[i]]
        for k in range(round((date - start) * per_year)):
            t = start + k * dt
            grid = deltas[int(np.abs(times - t).argmin())]
            # Lecture du delta sur la grille, selon le niveau et les coupons manqués.
            pos = np.clip((x - GRID[0]) / (GRID[1] - GRID[0]), 0, len(GRID) - 2)
            j = pos.astype(int)
            w = pos - j
            state = missed if memory else 0
            delta = np.where(alive, (1 - w) * grid[j, state] + w * grid[j + 1, state], 0)
            S = np.exp(x)
            costs += market.df(t) * cost * S * np.abs(delta - held)
            held = delta
            vol = real.local_vol(x)
            x = x + (u.carry - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * rng.standard_normal(n_paths)
            gains += market.df(t) * delta * (np.exp(x) - S * np.exp(u.carry * dt))
        # Constatation : la banque paie le client.
        S, df = np.exp(x), market.df(date)
        called = alive & (S >= product.call_level(i))
        if product.kind == "Athena":
            paid += df * called * (i + 1) * c
        else:
            ok = alive & (S >= product.coupon_barrier)
            paid += df * ok * c * (1 + (missed if memory else 0))
            missed = np.where(ok, 0, missed + 1)
        paid += df * called
        alive &= ~called
    paid += df * alive * np.where(S >= product.protection, 1.0, S)
    # Vente de la couverture restante à l'échéance.
    costs += df * cost * np.abs(held) * S
    return {"price": price, "hedged": price + gains - paid - costs,
            "unhedged": price - paid, "costs": costs, "spot": S}
