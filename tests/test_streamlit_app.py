"""Load each example profile and check the tier it promises."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "streamlit_app.py")


def open_app():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception, app.exception[0].value
    return app


def page_html(app):
    return " ".join(str(e.proto.body) for e in app.get("html"))


def test_app_loads():
    assert "risk," in page_html(open_app())


@pytest.mark.parametrize("button, expected", [
    (0, "High risk, 99.7%"), (1, "Medium risk, 38.3%"), (2, "Low risk, 0.3%"),
])
def test_example_shows_its_result(button, expected):
    app = open_app()
    app.button[button].click().run()
    assert not app.exception, app.exception[0].value
    assert expected in page_html(app)
