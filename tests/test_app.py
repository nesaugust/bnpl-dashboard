from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_dashboard_runs_and_reacts_to_input():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    app.number_input[3].set_value(4)  # missed payments
    app.run()
    assert not app.exception
