"""Lance chaque page et vérifie qu'aucune erreur ne s'affiche."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent


def page(name):
    code = f"import sys; sys.path.insert(0, {str(ROOT)!r}); import {name}; {name}.render()"
    return AppTest.from_string(code, default_timeout=120).run()


def test_accueil():
    assert not AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run().exception


@pytest.mark.parametrize("name", ["page_book", "page_strategies", "page_barrieres", "page_forex", "page_taux", "page_autocall"])
def test_page(name):
    assert not page(name).exception


def test_seance_entrainement():
    at = page("page_book")

    def click(label):
        next(b for b in at.button if b.label == label).click().run()
        assert not at.exception

    click("Nouvelle séance")
    for _ in range(10):
        click("Laisser l'application couvrir")
        click("Jour suivant")
    assert "Séance terminée" in at.success[0].value


def test_book_interactif():
    at = page("page_book")

    def button(key):
        return next(b for b in at.button if b.key == key)

    # Couvrir une valeur, puis bouger son cours et sa volatilité.
    button("bk_flat_1").click().run()
    assert button("bk_flat_1").disabled
    next(n for n in at.number_input if n.key and n.key.startswith("bk_spot_1_")).set_value(1000.0).run()
    assert not at.exception and not button("bk_flat_1").disabled
    for key in ("bk_plus_1", "bk_open_1"):
        button(key).click().run()
        assert not at.exception
    for label in ("Tout Δ neutre", "Passer ces ordres", "Réinitialiser"):
        next(b for b in at.button if b.label == label).click().run()
        assert not at.exception
    assert next(m for m in at.metric if m.label == "P&L (EUR)").value == "0"


@pytest.mark.parametrize("name", ["Butterfly", "Calendar spread", "Covered call"])
def test_strategies(name):
    at = page("page_strategies")
    at.selectbox(key="so_name").set_value(name).run()
    assert not at.exception


def test_barrieres_et_forex():
    at = page("page_barrieres")
    for kind in at.selectbox(key="ba_type").options:
        at.selectbox(key="ba_type").set_value(kind).run()
        assert not at.exception
    at = page("page_forex")
    for pair in ("EUR/JPY", "USD/KRW"):
        at.selectbox(key="fx_pair").set_value(pair)
        at.selectbox(key="fo_pair").set_value(pair)
        at.selectbox(key="fo_barrier").set_value("Désactivante haute").run()
        assert not at.exception
    at.radio(key="fc_who").set_value("Importateur (paie en devises)").run()
    assert not at.exception
