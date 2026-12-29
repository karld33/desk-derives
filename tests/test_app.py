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


@pytest.mark.parametrize("name", ["page_book", "page_taux", "page_autocall"])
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
