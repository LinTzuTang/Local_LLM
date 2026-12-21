"""The voice agent scenarios page (views/voice_scenes.py): a business is picked, the local Gemma is
the default model behind it, only the best of the voice assistant tests are offered, and Fish has to
be started first. The patches are undone after each run (AppTest runs in this process)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
SCRIPT = f"""
import runpy, sys
from unittest import mock
sys.path.insert(0, {str(APP)!r})
import common, speech_common, voice_assistant
from local_llm import tts, voice_cloud, voice_fish
import streamlit as st
asr = {{"voxtral-mini-4b-realtime-4bit": {{"installed": True}}}}
patches = [
    mock.patch.object(speech_common, "gateway_status", lambda url: asr),
    mock.patch.object(common, "installed_names", lambda: ["gemma4:12b"]),
    mock.patch.object(voice_assistant, "component", lambda: (lambda **k: None)),
    mock.patch.object(voice_fish, "running", lambda: False),
    mock.patch.object(voice_fish, "launchable", lambda: False),
]
EXTRA
for p in patches:
    p.start()
try:
    runpy.run_path({str(APP / "views" / "voice_scenes.py")!r}, run_name="__main__")
finally:
    mock.patch.stopall()
"""


def run(extra: str = "") -> AppTest:
    at = AppTest.from_string(SCRIPT.replace("EXTRA", extra), default_timeout=60).run()
    assert not at.exception, at.exception[0].value if at.exception else ""
    return at


def test_the_page_offers_the_local_gemma_first():
    at = run()
    assert at.selectbox[0].value == "cascade|gemma4:12b"
    assert at.selectbox[0].options == ["地端串接・Gemma 4 12B（辨識→模型→語音）"]


def test_with_the_cloud_on_only_the_tested_best_are_offered():
    at = run(
        "patches += [mock.patch.object(common, 'cloud_enabled', lambda: True),\n"
        "            mock.patch.object(voice_cloud, 'available', lambda e: True)]"
    )
    labels = at.selectbox[0].options
    assert len(labels) == 3
    assert any("ElevenLabs" in x for x in labels) and any("gemini-live-2.5" in x for x in labels)
    assert not any("gpt-realtime" in x or "Nova" in x or "gpt-live" in x for x in labels)


def test_fish_has_to_be_started_first():
    at = run(
        "patches += [mock.patch.object(voice_fish, 'launchable', lambda: True),\n"
        "            mock.patch.object(voice_fish, 'control', lambda action: 'down')]\n"
        "st.session_state.vs_model = 'fish-realtime1|'"
    )
    assert any("先在 GPU 主機開起來" in i.value for i in at.info)
    assert any("啟動 Fish" in b.label for b in at.button)  # bare mode counts as the local admin


def test_without_local_voices_it_says_to_turn_on_cloud_voices():
    at = run("patches.append(mock.patch.object(tts, 'voices', lambda *a, **k: []))")
    assert any("雲端模型" in w.value for w in at.warning)
