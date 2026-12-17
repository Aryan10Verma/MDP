"""Every page renders without exceptions (Streamlit AppTest)."""
import pytest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"

PAGES = ["views/home.py", "views/simulation.py", "views/laplace.py", "views/heat.py", "views/navier_stokes.py",
         "views/results.py", "views/history.py", "views/documentation.py", "views/about.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.switch_page(page).run()
    assert not at.exception, [e.value for e in at.exception]


def test_invalid_input_disables_run_and_shows_inline_error():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.switch_page("views/heat.py").run()
    at.number_input(key="heat.time.dt").set_value(0.7).run()
    assert any("whole number of steps" in e.value for e in at.error)
    assert at.button(key="run.heat").disabled


def test_form_survives_navigation():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    at.switch_page("views/laplace.py").run()
    at.text_input(key="lap.name").set_value("kept").run()
    at.switch_page("views/heat.py").run()
    at.switch_page("views/laplace.py").run()
    assert at.text_input(key="lap.name").value == "kept"
