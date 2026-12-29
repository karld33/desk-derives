import numpy as np
import pytest
from book.barriers import KINDS, barrier_price, touch_probability, turbo
from book.black_scholes import greeks
from fx.pricing import forward, hedges, ndf_settlement, option, outcomes


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("K", [80.0, 100.0, 130.0])
@pytest.mark.parametrize("kind", list(KINDS))
def test_barriere_contre_quantlib(kind, K, sign):
    ql = pytest.importorskip("QuantLib")
    side, knock = KINDS[kind]
    S, H, vol, r, q = 100.0, 85.0 if side == "down" else 120.0, 0.25, 0.03, 0.02
    today = ql.Date(15, 1, 2027)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, q, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), vol, dc)))
    barrier_type = getattr(ql.Barrier, f"{side.capitalize()}{knock.capitalize()}")
    opt = ql.BarrierOption(barrier_type, H, 0.0,
                           ql.PlainVanillaPayoff(ql.Option.Call if sign == 1 else ql.Option.Put, K),
                           ql.EuropeanExercise(today + 365))
    opt.setPricingEngine(ql.AnalyticBarrierEngine(process))
    assert barrier_price(S, K, H, 1.0, vol, r, q, sign, side, knock) == pytest.approx(opt.NPV(), abs=1e-8)


def test_observation_quotidienne_et_probabilite_par_monte_carlo():
    S, K, H, T, vol, r, q = 100.0, 100.0, 90.0, 0.5, 0.25, 0.03, 0.01
    n, steps = 40_000, 126
    z = np.random.default_rng(3).standard_normal((n, steps))
    dt = T / steps
    paths = S * np.exp(((r - q - vol**2 / 2) * dt + vol * np.sqrt(dt) * z).cumsum(axis=1))
    alive = paths.min(axis=1) > H
    pay = np.exp(-r * T) * np.maximum(paths[:, -1] - K, 0) * alive
    price = barrier_price(S, K, H, T, vol, r, q, 1, "down", "out", monitoring=dt)
    assert price == pytest.approx(pay.mean(), abs=4 * pay.std() / np.sqrt(n))
    shifted = H * np.exp(-0.5826 * vol * np.sqrt(dt))
    assert touch_probability(S, shifted, T, vol, r, q) == pytest.approx(1 - alive.mean(), abs=0.01)


def test_turbo():
    value, leverage = turbo(100.0, 90.0, 10, 1)
    assert value == pytest.approx(1.0) and leverage == pytest.approx(10.0)
    assert turbo(85.0, 90.0, 10, 1)[0] == 0


def test_change_a_terme_et_parite():
    S, T, rq, rb, K = 1.10, 0.5, 0.04, 0.025, 1.12
    F = forward(S, rq, rb, T)
    call = option(S, K, T, 0.08, rq, rb, 1)["price"]
    put = option(S, K, T, 0.08, rq, rb, -1)["price"]
    assert call - put == pytest.approx((F - K) / (1 + rq * T), abs=1e-12)


def test_ndf():
    # Acheteur de 1 M USD à 5,00, fixing à 5,50 : gain de 500 000 BRL, soit 90 909 USD.
    assert ndf_settlement(1e6, 5.0, 5.5) == pytest.approx(500_000 / 5.5)


@pytest.mark.parametrize("exporter", [True, False])
def test_couverture_entreprise(exporter):
    S, T, vol, rq, rb, N, m = 1.10, 0.5, 0.08, 0.04, 0.025, 1e6, 0.003
    F = forward(S, rq, rb, T)
    K = F * (1.02 if exporter else 0.98)
    terms = hedges(S, T, vol, rq, rb, N, exporter, K, m)
    way = 1 if exporter else -1
    # Le terme client coûte exactement la marge, et le tunnel aussi.
    assert way * (N / F - N / terms["client_forward"]) == pytest.approx(m * N / F)
    value = lambda k, s: option(S, k, T, vol, rq, rb, s)["price"] * N / k / S
    assert value(terms["other"], -way) - value(K, way) == pytest.approx(terms["margin"], abs=1e-3)
    # Option et tunnel protègent dans le mauvais scénario.
    bad = outcomes(terms, S * (1.2 if exporter else 0.8), N, exporter, rb, T)
    for name in ("Terme", "Option", "Tunnel"):
        assert way * (bad[name] - bad["Sans couverture"]) > 0
