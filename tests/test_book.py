import numpy as np
import pandas as pd
import pytest
from book import desk as dk
from book.black_scholes import greeks
from book.market import NAMES, Market


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2024-01-01", periods=250)
    moves = rng.standard_normal((250, len(NAMES))) * 0.012
    return Market(pd.DataFrame(100 * np.exp(moves.cumsum(axis=0)), index=days, columns=NAMES))


@pytest.mark.parametrize("sign", [1, -1])
def test_black_scholes_contre_quantlib(sign):
    ql = pytest.importorskip("QuantLib")
    S, K, T, vol, r, q = 100.0, 110.0, 1.0, 0.25, 0.025, 0.03
    today = ql.Date(15, 1, 2027)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, q, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), vol, dc)))
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call if sign == 1 else ql.Option.Put, K),
                              ql.EuropeanExercise(today + 365))
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    g = greeks(S, K, T, vol, r, q, sign)
    expected = {"price": option.NPV(), "delta": option.delta(), "gamma": option.gamma(),
                "vega": option.vega() / 100, "theta": option.theta() / 365, "rho": option.rho() / 100}
    for k, v in expected.items():
        assert g[k] == pytest.approx(v, rel=1e-8), k


def test_couverture_annule_les_grecques(market):
    desk = dk.Desk(market, 0)
    before = desk.risk()
    desk.trade(*desk.targets("Delta, gamma et vega"))
    after = desk.risk()
    # Reste au plus l'arrondi : une demi-unité de delta, un contrat d'option.
    assert np.all(abs(after["delta"]) <= dk.LOT / 2 + 1e-9)
    g = desk.options()
    for k in ("gamma", "vega"):
        one = (dk.CONTRACT[:, None] * g[k][desk.hedge]).sum(axis=1)
        assert np.all(abs(after[k]) <= one)
        assert abs(after[k]).sum() < 0.01 * abs(before[k]).sum()


def test_pnl_explique(market):
    rows = pd.DataFrame(dk.run(market, 0, 60, "Delta"))
    parts = rows.drop(columns="Total").sum(axis=1)
    assert np.allclose(parts, rows["Total"])
    assert rows["Résidu"].abs().mean() < 0.1 * rows["Total"].abs().mean()


def test_chaque_couverture_reduit_le_risque(market):
    std = [pd.DataFrame(dk.run(market, 0, 60, m))["Total"].std() for m in dk.MODES]
    assert std[0] > std[1] > std[2]
    assert std[3] < std[1]


def test_couts(market):
    desk = dk.Desk(market, 0)
    d = np.zeros(len(NAMES))
    d[1] = 1000
    assert desk.trade(d) == pytest.approx(1000 * market.spots[0][1] * dk.SHARE_COST)
    assert desk.next_day()["Coûts"] < 0 and desk.pending_cost == 0


def test_couverture_sous_chocs(market):
    shocks = {"spot_shock": np.full(len(NAMES), 0.1), "vol_shock": np.full(len(NAMES), 0.03), "days": 30}
    desk = dk.Desk(market, 0)
    desk.trade(*desk.targets("Delta", **shocks), **shocks)
    assert np.all(abs(desk.risk(**shocks)["delta"]) <= dk.LOT / 2 + 1e-9)


def test_strategies():
    from book.strategies import PRESETS, breakevens, evaluate
    S = np.linspace(50, 150, 1001)
    price = evaluate(PRESETS["Straddle"], 100, 100.0, 0.25, 0.025, 0.02)["price"]
    end = evaluate(PRESETS["Straddle"], 100, S, 0.25, 0.025, 0.02, elapsed=0.25)["price"]
    assert np.allclose(end, abs(S - 100), atol=1e-3)
    # Les points morts d'un straddle sont à une prime de part et d'autre du strike.
    assert np.allclose(breakevens(S, end - price), [100 - price, 100 + price], atol=1e-2)
