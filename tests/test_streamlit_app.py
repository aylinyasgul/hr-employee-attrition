"""Open the Streamlit app and press every button."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "streamlit_app.py")


def test_app_loads_and_every_button_works():
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception, app.exception[0].value

    for i in range(len(app.button)):
        app.button[i].click().run()
        assert not app.exception, app.exception[0].value
        assert app.metric, "no prediction was shown"
