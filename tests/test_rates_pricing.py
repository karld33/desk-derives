import numpy as np
import pytest
from pricer_taux.curve import Curve
from pricer_taux.options import bachelier, black76, cap_floor, swaption

MATS = [1, 2, 3, 4, 5, 7, 10]
RATES = [0.0210, 0.0220, 0.0230, 0.0240, 0.0248, 0.0262, 0.0278]
VOLS = [(bachelier, 0.0080), (black76, 0.30)]


@pytest.fixture
def curve():
    return Curve(MATS, RATES)


def test_courbe_retrouve_les_taux_de_marche(curve):
    for m, s in zip(MATS, RATES):
        assert curve.swap_rate(0, m) == pytest.approx(s, abs=1e-12)


@pytest.mark.parametrize("model,vol", VOLS)
def test_parite_cap_floor(curve, model, vol):
    K = 0.025
    cap = cap_floor(curve, K, 5, vol, model=model)
    floor = cap_floor(curve, K, 5, vol, cap=False, model=model)
    # Cap - floor = swap qui reçoit le variable et paie K (dès 3 mois).
    swap = sum(0.25 * curve.df((i + 1) / 4) * (curve.forward(i / 4, (i + 1) / 4) - K)
               for i in range(1, 20))
    assert cap - floor == pytest.approx(swap, abs=1e-12)


@pytest.mark.parametrize("model,vol", VOLS)
def test_parite_swaptions(curve, model, vol):
    K = 0.03
    diff = (swaption(curve, K, 2, 5, vol, model=model)
            - swaption(curve, K, 2, 5, vol, payer=False, model=model))
    swap = curve.annuity(2, 5) * (curve.swap_rate(2, 5) - K)
    assert diff == pytest.approx(swap, abs=1e-12)


def test_monte_carlo():
    F, K, vol, T = 0.028, 0.030, 0.0080, 2.0
    z = np.random.default_rng(0).standard_normal(1_000_000)
    payoff = np.maximum(F + vol * np.sqrt(T) * z - K, 0)
    error = payoff.std() / 1000
    assert abs(payoff.mean() - bachelier(F, K, vol, T)) < 4 * error


@pytest.mark.parametrize("model,vol", VOLS)
@pytest.mark.parametrize("up", [True, False])
@pytest.mark.parametrize("K", [0.02, 0.028, 0.035])
def test_quantlib(curve, model, vol, up, K):
    """Même cap et même swaption, repricés par la bibliothèque QuantLib."""
    ql = pytest.importorskip("QuantLib")
    today = ql.Date(15, 1, 2027)
    ql.Settings.instance().evaluationDate = today
    dc, cal = ql.SimpleDayCounter(), ql.NullCalendar()
    dates = [today + ql.Period(i, ql.Years) for i in range(11)]
    h = ql.YieldTermStructureHandle(
        ql.DiscountCurve(dates, [float(curve.df(i)) for i in range(11)], dc, cal))
    index = ql.IborIndex("3M", ql.Period(3, ql.Months), 0, ql.EURCurrency(),
                         cal, ql.Unadjusted, False, dc, h)
    quote = ql.QuoteHandle(ql.SimpleQuote(vol))
    normal = model is bachelier

    def schedule(a, b, months):
        return ql.Schedule(today + ql.Period(a, ql.Months), today + ql.Period(b, ql.Months),
                           ql.Period(months, ql.Months), cal, ql.Unadjusted,
                           ql.Unadjusted, ql.DateGeneration.Forward, False)

    leg = ql.IborLeg([1.0], schedule(3, 60, 3), index, dc)
    capfloor = (ql.Cap if up else ql.Floor)(leg, [K])
    engine = ql.BachelierCapFloorEngine if normal else ql.BlackCapFloorEngine
    # La vol porte la même convention de temps que nous (sinon QuantLib prend Act/365).
    kind = ql.Normal if normal else ql.ShiftedLognormal
    surface = ql.OptionletVolatilityStructureHandle(ql.ConstantOptionletVolatility(
        today, cal, ql.Unadjusted, quote, dc, kind))
    capfloor.setPricingEngine(engine(h, surface))
    assert cap_floor(curve, K, 5, vol, cap=up, model=model) == pytest.approx(
        capfloor.NPV(), abs=1e-9)

    swap = ql.VanillaSwap(ql.Swap.Payer if up else ql.Swap.Receiver, 1.0,
                          schedule(24, 84, 12), K, dc, schedule(24, 84, 3), index, 0.0, dc)
    opt = ql.Swaption(swap, ql.EuropeanExercise(today + ql.Period(2, ql.Years)))
    engine = ql.BachelierSwaptionEngine if normal else ql.BlackSwaptionEngine
    opt.setPricingEngine(engine(h, quote, dc))
    assert swaption(curve, K, 2, 5, vol, payer=up, model=model) == pytest.approx(
        opt.NPV(), abs=1e-9)
