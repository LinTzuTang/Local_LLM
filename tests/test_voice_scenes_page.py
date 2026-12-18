"""The voice agent scenarios page (views/voice_scenes.py): a business is picked, its role card shown
and the local Gemma is the default model behind it."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
SCRIPT = f"""
import runpy, sys
sys.path.insert(0, {str(APP)!r})
import common, speech_common
asr = {{"voxtral-mini-4b-realtime-4bit": {{"installed": True}}}}
speech_common.gateway_status = lambda url: asr
common.installed_names = lambda: ["gemma4:12b"]
runpy.run_path({str(APP / "views" / "voice_scenes.py")!r}, run_name="__main__")
"""


def test_the_page_draws_the_scenario_with_its_role_card_and_default_model():
    at = AppTest.from_string(SCRIPT, default_timeout=60).run()
    assert not at.exception, at.exception[0].value if at.exception else ""
    assert any("好食堡" in m.value for m in at.markdown)
    assert any("你的角色" in i.value and "雙層起司堡" in i.value for i in at.info)
    assert at.selectbox[0].value == "cascade|gemma4:12b"


def test_without_local_voices_it_says_to_turn_on_cloud_voices():
    none = "from local_llm import tts\ntts.voices = lambda *a, **k: []\nrunpy.run_path"
    script = SCRIPT.replace("runpy.run_path", none)
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception
    assert any("雲端模型" in w.value for w in at.warning)
