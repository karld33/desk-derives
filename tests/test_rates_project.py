import numpy as np
import pytest
from pricer_taux import client, data
from pricer_taux import range_accrual as ra
from pricer_taux.curve import Curve
from pricer_taux.greeks import bachelier_greeks, bump_greeks
from pricer_taux.hedging import delta_hedge, simulate_paths
from pricer_taux.options import bachelier, cap_floor, swaption


@pytest.fixture
def curve():
    return Curve([0.25, 5, 10, 30], [0.044, 0.049, 0.051, 0.055])


def test_courbe_courte(curve):
    assert curve.forward(0, 0.25) == pytest.approx(0.044, abs=1e-12)
    assert curve.swap_rate(0, 10) == pytest.approx(0.051, abs=1e-12)


@pytest.mark.parametrize("call", [True, False])
def test_grecques_formules_contre_differences_finies(call):
    F, K, v, T, h = 0.028, 0.030, 0.008, 2.0, 1e-5
    p = lambda F=F, v=v, T=T: bachelier(F, K, v, T, call)
    delta, gamma, vega, theta = bachelier_greeks(F, K, v, T, call)
    assert delta == pytest.approx((p(F + h) - p(F - h)) / (2 * h), rel=1e-5)
    assert gamma == pytest.approx((p(F + h) - 2 * p() + p(F - h)) / h**2, rel=1e-4)
    assert vega == pytest.approx((p(v=v + h) - p(v=v - h)) / (2 * h), rel=1e-5)
    assert theta == pytest.approx(-(p(T=T + h) - p(T=T - h)) / (2 * h), rel=1e-5)


def test_signes_des_grecques(curve):
    g = bump_greeks(lambda c, v, a: swaption(c, 0.05, 2, 5, v, 1e7, age=a), curve, 0.01)
    assert g["delta"] > 0 and g["gamma"] > 0 and g["vega"] > 0 and g["theta"] < 0


def test_couverture_reduit_le_risque_et_pnl_moyen():
    F, T, sold, real = 0.05, 1.0, 0.010, 0.008
    paths = simulate_paths(F, real, T, 252, 20_000)
    res = delta_hedge(paths, F, sold, T)
    pnl = res["pnl"][:, -1]
    edge = bachelier(F, F, sold, T) - bachelier(F, F, real, T)
    # En moyenne, le vendeur garde l'écart de prix entre les deux vols.
    assert pnl.mean() == pytest.approx(edge, abs=4 * pnl.std() / np.sqrt(20_000))
    assert pnl.std() < 0.2 * res["unhedged"][:, -1].std()
    assert np.corrcoef(pnl, res["explained"][:, -1])[0, 1] > 0.95


def test_erreur_de_couverture_baisse_avec_la_frequence():
    def error(steps):
        paths = simulate_paths(0.05, 0.01, 1.0, steps, 20_000)
        return delta_hedge(paths, 0.05, 0.01, 1.0)["pnl"][:, -1].std()
    # Quatre fois plus d'ajustements : erreur divisée par environ deux.
    assert error(50) / error(200) == pytest.approx(2, rel=0.1)


def test_range_accrual(curve):
    exact = ra.expected_accrual(curve, 0.035, 0.055, 0.01, 5)
    mc = ra.simulate_accrual(curve, 0.035, 0.055, 0.01, 5, 20_000)
    assert np.all(abs(mc.mean(axis=0) - exact) < 4 * mc.std(axis=0) / np.sqrt(20_000))
    coupon = ra.fair_coupon(curve, exact, margin=0.01)
    assert ra.note_price(curve, coupon, exact) == pytest.approx(0.99)
    # Plage infinie : on retrouve le coupon d'une obligation au pair.
    full = ra.expected_accrual(curve, -1, 1, 0.01, 5)
    assert ra.fair_coupon(curve, full) == pytest.approx(curve.swap_rate(0, 5))


def test_couvertures_client(curve):
    N, m, vol, margin_bp = 1e7, 5, 0.01, 10
    terms = client.structure(curve, N, m, 0.055, vol, margin_bp)
    cap = cap_floor(curve, 0.055, m, vol, N)
    floor = cap_floor(curve, terms["floor_strike"], m, vol, N, cap=False)
    assert floor - cap == pytest.approx(terms["margin"], abs=0.01)
    dfs, F, annuity = client.quarterly(curve, m)
    # Le swap au taux client vaut exactement la marge pour la banque.
    value = N * np.sum(0.25 * dfs * (terms["swap_rate"] - F))
    assert value == pytest.approx(terms["margin"], abs=0.01)
    up = client.average_cost(curve, terms, N, m, 0.03)
    assert up["Swap"] == terms["swap_rate"]
    assert up["Cap"] < up["Sans couverture"] and up["Collar"] < up["Cap"]


def test_base_sql(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    rows = [("2026-01-05", m, 0.04) for m in (0.25, 5, 10, 30)]
    rows += [("2026-01-06", 10, 0.041)]   # jour incomplet
    monkeypatch.setattr(data, "download", lambda period: rows)
    data.update(db)
    data.update(db)   # relancer ne crée pas de doublon
    assert data.query("SELECT COUNT(*) AS n FROM rates", path=db)["n"][0] == 5
    assert data.load_curve(path=db)[0] == "2026-01-05"
    assert data.load_changes(10, db)["change"].iloc[-1] == pytest.approx(0.001)
