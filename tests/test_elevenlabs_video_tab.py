"""The ElevenLabs page's make-a-video tab: a storyboard shows its price, "Make the video" runs as a
background job (here with a stand-in for video_maker.make, so nothing is sent), and the finished
video comes back with its downloads; a failed job offers to continue with the clips it sent."""

import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from local_llm import ollama_admin
from local_llm import video_maker as vm

APP = Path(__file__).resolve().parents[1] / "app"
SCRIPT = f"""
import sys
sys.path.insert(0, {str(APP)!r})
import elevenlabs_video
elevenlabs_video.tab_make_video()
"""


def fake_make(storyboard, **kw):
    if kw["ids"] == {} and storyboard["title"] == "boom":
        kw["ids"][0] = "paid"
        raise RuntimeError("ElevenLabs 500")
    return {
        "video": b"MP4",
        "seconds": 7.5,
        "srt": "1\n",
        "minutes": 0.1,
        "subtitles": True,
        "aspect": "16:9",
        "music": True,
        "segments": [{"kind": "scene", "line": "你好", "said_s": 1.0, "length_s": 4.0}],
    }


@pytest.fixture(autouse=True)
def nothing_sent(monkeypatch):
    """The stand-in replaces make() for this file only; Ollama looks unreachable."""
    monkeypatch.setattr(vm, "make", fake_make)
    monkeypatch.setattr(ollama_admin, "installed_names", lambda url: set())


def run_to_end(at: AppTest) -> AppTest:
    for _ in range(40):
        at.run()
        if not any("·" in (p.proto.text or "") for p in at.get("progress")):
            break
        time.sleep(0.2)
    return at


def start(title: str) -> AppTest:
    at = AppTest.from_string(SCRIPT, default_timeout=60)
    at.session_state["el_mv_plan"] = {
        "title": title,
        "style": "",
        "music": "",
        "segments": [{"kind": "scene", "line": "一" * 22, "visual": "a street"}],
    }
    at.session_state["el_mv_title"] = title
    at.run()
    assert not at.exception, at.exception[0].value if at.exception else ""
    assert any("3,600 點" in i.value for i in at.info)  # 22 chars -> a 6 s clip at 606 a second
    [go] = [b for b in at.button if b.label == "開始製作"]
    assert not go.disabled
    go.click()
    return run_to_end(at)


def test_a_video_is_made_in_the_background_and_offered_for_download():
    at = start("夜市")
    assert not at.exception
    assert any("完成：7.5 秒" in s.value for s in at.success)
    assert len(at.get("download_button")) == 2


def test_a_failed_video_can_continue_with_the_clips_already_sent():
    at = start("boom")
    assert any("ElevenLabs 500" in e.value for e in at.error)
    assert any("已經送出的 1 段" in c.value for c in at.caption)
    [again] = [b for b in at.button if b.label == "接著做"]
    again.click()
    at = run_to_end(at)
    assert any("完成" in s.value for s in at.success)
