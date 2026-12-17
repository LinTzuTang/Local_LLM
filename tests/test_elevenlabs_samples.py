"""The ElevenLabs page's samples (app/elevenlabs_samples.py): every tab's entry has a prompt, a
price and its files, and a tab shows its price and samples whether or not the media are here."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
SCRIPT = f"""
import sys
sys.path.insert(0, {str(APP)!r})
import elevenlabs_samples as samples
samples.price("video")
samples.show("video", "image")
"""


def test_every_sample_says_what_it_asked_for_and_what_it_costs():
    import sys

    sys.path.insert(0, str(APP))
    import elevenlabs_samples as samples

    got = samples.samples()
    tabs = {"image", "avatar", "video", "clone", "stems", "v2m", "make_scenes", "make_presenter"}
    assert tabs <= set(got)
    for key, s in got.items():
        assert s["prompt"].strip() and s["files"], key
        assert s["price"]["zh"] and s["price"]["en"] and s["source"]["zh"], key
        assert all(f["kind"] in ("image", "video", "audio") for f in s["files"]), key


def test_a_tab_shows_its_price_and_samples():
    at = AppTest.from_string(SCRIPT, default_timeout=30).run()
    assert not at.exception
    assert any("606" in c.value for c in at.caption)  # the price line
    assert len(at.expander) == 1 and len(at.code) == 2  # both samples' prompts
