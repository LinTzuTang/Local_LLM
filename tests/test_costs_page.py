"""The Cloud costs page draws its price tables and scenarios from data/lab/cloud_costs.json in both
languages, every row as wide as its header, each scenario with how it was estimated, and no internal
spend on it."""

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
DATA = ROOT / "data" / "lab" / "cloud_costs.json"
SCRIPT = f"""
import runpy, sys
sys.path.insert(0, {str(APP)!r})
runpy.run_path({str(APP / "views" / "costs.py")!r}, run_name="__main__")
"""


def test_rows_match_headers_in_both_languages():
    data = json.loads(DATA.read_text())
    assert data["sections"] and data["scenarios"]
    for sec in data["sections"] + data["scenarios"]:
        for lang in ("zh", "en"):
            width = len(sec["columns"][lang])
            assert all(len(r[lang]) == width for r in sec["rows"]), (sec["title"]["zh"], lang)
        if sec.get("widths"):
            assert len(sec["widths"]) == len(sec["columns"]["zh"]), sec["title"]["zh"]
    for sc in data["scenarios"]:
        assert sc["how"]["zh"] and sc["how"]["en"], sc["title"]["zh"]


def test_no_internal_spend():
    """The repo is public: list prices and scenario estimates only."""
    text = DATA.read_text().lower()
    for word in ("實際花費", "internal"):
        assert word not in text, word


def test_page_draws_in_both_languages():
    scenarios = len(json.loads(DATA.read_text())["scenarios"])
    for lang in ("zh", "en"):
        at = AppTest.from_string(SCRIPT, default_timeout=60)
        at.session_state["lang"] = lang
        at.run()
        assert not at.exception, (lang, at.exception[0].value if at.exception else "")
        assert len(at.expander) == scenarios, lang
