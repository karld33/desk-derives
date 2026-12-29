import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal, norm

from pricer_autocall import data
from pricer_autocall.backtest import backtest
from pricer_autocall.hedging import hedge_note
from pricer_autocall.market import Market, Underlying, simulate, worst
from pricer_autocall.pde import autocall_price, vanilla
from pricer_autocall.pricing import fair_coupon, fair_protection, greeks, monte_carlo
from pricer_autocall.product import Autocall, annual_return, cash_flows
from pricer_autocall.smile import black, calibrate, implied_vol, model_smile

FLAT = Market((Underlying("A", 0.20, 0.0, 0.01),), rate=0.03, funding=0.005)
SKEW = Market((Underlying("A", 0.20, 0.35, 0.01),), rate=0.03, funding=0.005)
PAIR = Market((Underlying("A", 0.20, 0.35, 0.01), Underlying("B", 0.18, 0.30, 0.03)),
              rate=0.03, funding=0.005, correlation=0.6)


# ---------- Flux ----------
def test_flux_athena():
    p = Autocall(maturity=3, coupon=0.08)
    perf = np.array([[1.1, 0.5, 0.5], [0.9, 1.0, 0.2], [0.9, 0.9, 0.7], [0.9, 0.9, 0.5]])
    f = cash_flows(p, perf)
    assert f["end"].tolist() == [0, 1, 2, 2]
    assert f["capital"].sum(axis=1).tolist() == [1, 1, 1, 0.5]
    assert f["coupons"].sum(axis=1).tolist() == [1, 2, 0, 0]
    # Rappel en année 2 : 1,16 reçu, soit racine(1,16) - 1 par an.
    assert annual_return(p, f)[1] == pytest.approx(1.16**0.5 - 1, abs=1e-6)


def test_flux_phoenix_memoire():
    p = Autocall("Phoenix", maturity=3, coupon=0.06, coupon_barrier=0.7)
    perf = np.array([[0.6, 0.8, 0.65], [0.75, 0.75, 1.0]])
    assert cash_flows(p, perf)["coupons"].tolist() == [[0, 2, 0], [1, 1, 1]]
    no_memory = cash_flows(p.with_(memory=False), perf)
    assert no_memory["coupons"].tolist() == [[0, 1, 0], [1, 1, 1]]


def test_barriere_degressive_et_premier_rappel():
    p = Autocall(maturity=4, freq=2, step_down=0.05, first_call=1.0)
    assert np.isinf(p.call_level(0))
    assert p.call_level(1) == 1.0
    assert p.call_level(3) == pytest.approx(0.95)


# ---------- Prix ----------
def test_formule_fermee_athena():
    """Vol constante : probabilités de rappel par loi normale multivariée."""
    p, u = Autocall(maturity=3, coupon=0.08), FLAT.underlyings[0]
    t = p.dates
    mean = (u.carry - u.vol0**2 / 2) * t
    cov = u.vol0**2 * np.minimum.outer(t, t)
    cdf = lambda x: multivariate_normal(mean[:len(x)], cov[:len(x), :len(x)]).cdf(x)
    below = [1.0, norm.cdf(-mean[0] / u.vol0), cdf([0, 0]), cdf([0, 0, 0])]
    price = sum(FLAT.df(t[i]) * (below[i] - below[i + 1]) * (1 + (i + 1) * p.coupon)
                for i in range(3))
    # Sous la protection : S x 1{S<B} se calcule en changeant la dérive de vol² x t.
    b = np.log(p.protection)
    shifted = multivariate_normal(mean + cov[:, 2], cov).cdf([0, 0, b])
    price += FLAT.df(3) * (below[3] - cdf([0, 0, b]) + np.exp(u.carry * 3) * shifted)
    assert autocall_price(p, FLAT) == pytest.approx(price, abs=3e-4)
    res = monte_carlo(p, FLAT, n_paths=200_000)
    assert abs(res["price"] - price) < 4 * res["error"]


@pytest.mark.parametrize("market", [FLAT, SKEW], ids=["plat", "skew"])
@pytest.mark.parametrize("product", [
    Autocall(), Autocall(step_down=0.05, freq=2),
    Autocall("Phoenix", coupon=0.06), Autocall("Phoenix", coupon=0.06, freq=4),
    Autocall("Phoenix", coupon=0.06, freq=4, memory=False)],
    ids=["athena", "degressif", "phoenix", "phoenix_trim", "sans_memoire"])
def test_monte_carlo_contre_edp(product, market):
    res = monte_carlo(product, market, n_paths=100_000)
    assert abs(res["price"] - autocall_price(product, market)) < 4 * res["error"] + 5e-4


def test_edp_contre_black_scholes():
    u, K = FLAT.underlyings[0], np.array([0.6, 0.8, 1.0, 1.2])
    exact = [black(np.exp(0.01 * 3), k, 0.20, 3, call=False) * np.exp(-0.03 * 3) for k in K]
    assert vanilla(u, K, 3, rate=0.03) == pytest.approx(exact, abs=1e-4)


def test_quantlib():
    ql = pytest.importorskip("QuantLib")
    F, K, T = 1.03, 0.6, 3.0
    price = black(F, K, 0.28, T, call=False)
    assert price == pytest.approx(ql.blackFormula(ql.Option.Put, K, F, 0.28 * T**0.5), abs=1e-12)
    assert implied_vol(price, F, K, T, call=False) == pytest.approx(0.28, abs=1e-9)


def test_forward_simule():
    levels = simulate(PAIR, [1.0, 5.0], n_paths=100_000)
    for a, u in enumerate(PAIR.underlyings):
        for i, t in enumerate([1.0, 5.0]):
            x = levels[:, i, a]
            assert abs(x.mean() - np.exp(u.carry * t)) < 4 * x.std() / np.sqrt(len(x))


def test_decomposition():
    res = monte_carlo(Autocall(), SKEW)
    assert res["capital"] + res["coupons"] - res["put"] == pytest.approx(res["price"], abs=1e-12)
    # Sans rappel, sans coupon et sans risque : une obligation zéro-coupon.
    p = Autocall(coupon=0.0, autocall=50.0, protection=1e-6)
    assert monte_carlo(p, SKEW)["price"] == pytest.approx(SKEW.df(5), abs=1e-12)
    assert autocall_price(p, SKEW) == pytest.approx(SKEW.df(5), abs=1e-5)


# ---------- Panier ----------
def test_panier():
    u = SKEW.underlyings[0]
    twin = SKEW.with_(underlyings=(u, u), correlation=0.999999)
    alone = monte_carlo(Autocall(), SKEW)
    same = monte_carlo(Autocall(), twin, seed=1)
    assert abs(alone["price"] - same["price"]) < 4 * np.hypot(alone["error"], same["error"])
    # Moins de corrélation : le moins bon est plus bas, donc le coupon monte.
    low = fair_coupon(Autocall(), PAIR.with_(correlation=0.3))
    assert low > fair_coupon(Autocall(), PAIR.with_(correlation=0.9))


# ---------- Structuration ----------
@pytest.mark.parametrize("kind", ["Athena", "Phoenix"])
def test_coupon_et_protection(kind):
    p = Autocall(kind)
    c = fair_coupon(p, SKEW, margin=0.02)
    q = p.with_(coupon=c)
    assert monte_carlo(q, SKEW)["price"] == pytest.approx(0.98, abs=1e-12)
    assert fair_protection(q, SKEW, 0.02) == pytest.approx(0.60, abs=0.002)
    assert fair_coupon(p, SKEW.bump(vol0=0.02), 0.02) > c
    assert fair_coupon(p.with_(protection=0.5), SKEW, 0.02) < c


def test_calibrage():
    u = calibrate("A", 0.02, 3.0, 0.20, 0.28)
    assert model_smile(u, [1.0, 0.6], 3.0) == pytest.approx([0.20, 0.28], abs=2e-4)
    # Le Monte Carlo redonne aussi le put à 60 %.
    x = worst(simulate(Market((u,), 0.0), [3.0], n_paths=200_000))[:, 0]
    put = np.maximum(0.6 - x, 0)
    exact = black(np.exp(0.06), 0.6, 0.28, 3.0, call=False)
    assert abs(put.mean() - exact) < 4 * put.std() / np.sqrt(len(put)) + 2e-4


# ---------- Risque ----------
def test_grecques():
    p = Autocall()
    p = p.with_(coupon=fair_coupon(p, SKEW))
    g = greeks(p, SKEW)
    assert g["delta"] > 0 and g["vega"] < 0 and g["dividend"] < 0 and g["funding"] < 0
    # Le Monte Carlo, avec les mêmes tirages, retrouve le delta et le vega.
    mc = lambda m=SKEW, s=1.0: monte_carlo(p, m, n_paths=200_000, spot=s)["price"]
    assert (mc(s=1.03) - mc(s=0.97)) / 0.06 == pytest.approx(g["delta"], rel=0.05)
    assert (mc(SKEW.bump(vol0=0.01)) - mc(SKEW.bump(vol0=-0.01))) / 2 == pytest.approx(
        g["vega"], rel=0.05)


@pytest.mark.parametrize("p", [Autocall(coupon=0.10), Autocall("Phoenix", coupon=0.06)],
                         ids=["athena", "phoenix"])
def test_couverture(p):
    def run(shift):
        return hedge_note(p, SKEW, realized_shift=shift)
    fair, low, high = run(0.0), run(-0.04), run(0.04)
    pnl = fair["hedged"]
    assert abs(pnl.mean()) < 4 * pnl.std() / np.sqrt(len(pnl))
    assert pnl.std() < 0.2 * fair["unhedged"].std()
    assert low["hedged"].mean() < 0 < high["hedged"].mean()


# ---------- Historique et données ----------
def test_historique():
    days = pd.bdate_range("2000-01-03", "2012-12-31")
    up = pd.DataFrame({"A": np.exp(0.05 * np.arange(len(days)) / 261)}, index=days)
    bt = backtest(Autocall(coupon=0.08), up)
    assert (bt["durée"] == 1).all() and not bt["perte"].any()
    assert bt["rendement note"].to_numpy() == pytest.approx(0.08, abs=1e-6)
    assert bt["lancement"].max() <= pd.Timestamp("2007-12-31")
    bt = backtest(Autocall(), 1 / up**4)
    assert bt["perte"].all() and (bt["durée"] == 5).all()


def test_base_sql(tmp_path, monkeypatch):
    db, spot, T, r = tmp_path / "t.db", 5000.0, 3.0, np.log1p(0.04)
    F = spot * np.exp(0.03 * T)
    rows = []
    for k in np.arange(2500, 5600, 250.0):
        c, p = (black(F, k, 0.2, T, call) * np.exp(-r * T) for call in (True, False))
        rows.append(("2027-01-01", "2029-12-31", k, spot, c - 1, c + 1, p * 0.99, p * 1.01))
    rows.append(("2027-01-01", "2029-12-31", 2400.0, spot, 0, 0, 1.0, 9.0))   # trop large
    monkeypatch.setattr(data, "_history", lambda t, start=0: pd.Series([4.0], ["2027-01-01"]))
    monkeypatch.setattr(data, "_option_rows", lambda: rows)
    assert data.update(db) == [] and data.update(db) == []       # pas de doublon
    assert data.query("SELECT COUNT(*) AS n FROM options", path=db)["n"][0] == len(rows)
    smile = data.load_smiles(db)[0]
    assert smile["carry"] == pytest.approx(0.03, abs=3e-3)
    assert smile["smile"].index.min() == 0.5
    assert smile["smile"].to_numpy() == pytest.approx(0.2, abs=0.01)


def test_source_en_panne(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError
    monkeypatch.setattr(data, "_history", broken)
    monkeypatch.setattr(data, "_option_rows", broken)
    failed = data.update(tmp_path / "t.db")
    assert len(failed) == 6          # trois indices, deux taux, les options
    assert data.load_rate("EUR", 5, tmp_path / "t.db")[1] == "2026-12-28"
