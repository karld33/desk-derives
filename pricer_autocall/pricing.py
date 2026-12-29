"""Prix, structuration et grecques d'un autocall."""
import numpy as np
from scipy.optimize import brentq

from .market import simulate, worst
from .pde import autocall_price
from .product import cash_flows

N_PATHS = 40_000


def monte_carlo(product, market, n_paths=N_PATHS, seed=0, spot=1.0, perf=None):
    """Prix, erreur statistique et décomposition de la note."""
    if perf is None:
        perf = worst(simulate(market, product.dates, n_paths, seed, spot))
    flows = cash_flows(product, perf)
    df = market.df(product.dates)
    unit = flows["coupons"] @ df / product.freq       # valeur pour un coupon de 100 %
    capital = flows["capital"] @ df
    value = capital + product.coupon * unit
    # Les trajectoires vont par paires opposées : l'erreur se mesure sur les paires.
    half = len(value) // 2
    pairs = (value[:half] + value[half:]) / 2
    redeemed = df[flows["end"]]                       # 1 rendu à la date de fin
    return {
        "price": value.mean(),
        "error": pairs.std() / np.sqrt(half),
        "capital": redeemed.mean(),
        "put": (redeemed - capital).mean(),
        "coupons": product.coupon * unit.mean(),
        "coupon_unit": unit.mean(),
        "flows": flows,
        "perf": perf,
    }


def fair_coupon(product, market, margin=0.0, **kwargs):
    """Coupon qui laisse exactement la marge voulue.

    Le prix est linéaire dans le coupon : une seule simulation suffit.
    """
    res = monte_carlo(product, market, **kwargs)
    return (1 - margin - res["capital"] + res["put"]) / res["coupon_unit"]


def fair_protection(product, market, margin=0.0, **kwargs):
    """Barrière de protection qui finance le coupon demandé. None si impossible."""
    perf = worst(simulate(market, product.dates, **kwargs))

    def gap(level):
        return monte_carlo(product.with_(protection=level), market,
                           perf=perf)["price"] - (1 - margin)

    if gap(0.30) < 0 or gap(0.999) > 0:
        return None
    return brentq(gap, 0.30, 0.999, xtol=1e-4)


def value(product, market, spot=1.0, age=0.0):
    """EDP pour un sous-jacent, Monte Carlo pour un panier."""
    if len(market.underlyings) == 1:
        return autocall_price(product, market, spot, age)
    if age:
        raise ValueError("Panier : grecques au lancement seulement")
    return monte_carlo(product, market, spot=spot)["price"]


def greeks(product, market, spot=1.0, age=0.0):
    """Sensibilités de la note par choc et revalorisation, pour 1 de nominal."""
    # Le Monte Carlo est bruité près des barrières : choc d'indice plus large.
    h = 0.01 if len(market.underlyings) == 1 else 0.05

    def p(m=market, s=spot):
        return value(product, m, s, age)

    base, up, down = p(), p(s=spot * (1 + h)), p(s=spot * (1 - h))
    out = {
        "price": base,
        "delta": (up - down) / (2 * h),                     # exposition en indice
        "gamma": (up - 2 * base + down) / h**2 * 0.01,      # delta gagné pour +1 %
        "vega": (p(market.bump(vol0=0.01)) - p(market.bump(vol0=-0.01))) / 2,
        "skew": p(market.bump(skew=0.01)) - base,           # pente un peu plus forte
        "dividend": p(market.bump(carry=-0.001)) - base,    # +0,10 % de dividende
        # Taux : il change l'actualisation et le forward de l'indice.
        "rho": p(market.with_(rate=market.rate + 1e-4).bump(carry=1e-4)) - base,
        "funding": p(market.with_(funding=market.funding + 1e-4)) - base,
    }
    if len(market.underlyings) > 1:
        rho = market.correlation
        out["correlation"] = p(market.with_(correlation=min(rho + 0.05, 0.999))) - base
    return out


def coupon_drivers(product, market, margin):
    """Coupon obtenu quand on change un seul paramètre à la fois."""
    base = fair_coupon(product, market, margin)
    cases = {
        "Volatilité + 2 points": (product, market.bump(vol0=0.02)),
        "Sans skew": (product, market.with_(underlyings=tuple(
            u.with_(skew=0.0) for u in market.underlyings))),
        "Dividendes + 1 %": (product, market.bump(carry=-0.01)),
        "Taux + 1 %": (product, market.with_(rate=market.rate + 0.01).bump(carry=0.01)),
        "Financement émetteur + 0,50 %": (product, market.with_(funding=market.funding + 0.005)),
        "Protection abaissée de 10 points": (
            product.with_(protection=product.protection - 0.10), market),
        "Rappel abaissé de 5 points": (product.with_(autocall=product.autocall - 0.05), market),
    }
    if product.kind == "Phoenix":
        cases["Barrière de coupon abaissée de 10 points"] = (
            product.with_(coupon_barrier=product.coupon_barrier - 0.10), market)
    if len(market.underlyings) > 1:
        cases["Corrélation - 0,20"] = (
            product, market.with_(correlation=market.correlation - 0.20))
    rows = {name: fair_coupon(p, m, margin) - base for name, (p, m) in cases.items()}
    rows["Marge + 1 %"] = fair_coupon(product, market, margin + 0.01) - base
    return base, rows
