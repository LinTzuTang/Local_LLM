import io
import json
import shutil
import subprocess
import wave

import pytest

from local_llm import elevenlabs_create as ec
from local_llm import video_maker as vm


def test_kinds_alternate_presenter_and_cutaways_and_scenes_are_about_six_seconds():
    assert vm.kinds_for("scenes", 30) == ["scene"] * 5
    assert vm.kinds_for("scenes", 8) == ["scene"]
    assert vm.kinds_for("presenter", 40, 2) == [
        "presenter",
        "scene",
        "presenter",
        "scene",
        "presenter",
    ]
    assert vm.kinds_for("presenter", 12, 3) == ["presenter"]  # too short for a cutaway
    chars = vm.line_chars(["presenter", "scene", "presenter"], 30)
    assert chars[1] == 22 and chars[0] == chars[2] == 46  # scene 6 s, presenters share the rest


def test_parse_plan_keeps_the_kinds_asked_for_and_drops_visuals_of_presenter_segments():
    reply = "好的：\n" + json.dumps(
        {
            "title": "T",
            "style": "S",
            "music": "M",
            "segments": [
                {"kind": "scene", "line": " 一 ", "visual": "v"},
                {"kind": "scene", "line": "二", "visual": "x"},
            ],
        }
    )
    plan = vm.parse_plan(reply, ["presenter", "scene"])
    assert plan["segments"] == [
        {"kind": "presenter", "line": "一", "visual": ""},
        {"kind": "scene", "line": "二", "visual": "x"},
    ]
    assert (plan["title"], plan["style"], plan["music"]) == ("T", "S", "M")
    with pytest.raises(ValueError):
        vm.parse_plan("no json here", ["scene"])


def test_check_plan_names_what_is_missing():
    plan = {
        "segments": [
            {"kind": "scene", "line": "a", "visual": ""},
            {"kind": "presenter", "line": ""},
        ]
    }
    assert vm.check_plan(plan, picture=False) == [
        "第 1 段（畫面）沒有畫面描述",
        "第 2 段沒有旁白",
        "講者段需要一張人像照片",
    ]
    assert vm.check_plan({"segments": [{"kind": "scene", "line": "a", "visual": "b"}]}, False) == []


def test_clip_length_subtitle_chunks_and_timing():
    # a clip may be slowed down by a quarter, so 4.1 s of speech still fits a 4 s clip
    assert [vm.clip_seconds(x) for x in (2, 4.1, 5.1, 7.9, 12)] == [4, 4, 6, 8, 8]
    assert vm.chunks("今天天氣很好，我們去公園散步吧。好！") == [
        "今天天氣很好",
        "我們去公園散步吧 好",
    ]
    assert all(len(c) <= 16 for c in vm.chunks("一" * 40))
    segs = [
        {"line": "甲乙丙丁戊，己庚辛壬癸子丑", "said_s": 3.0, "length_s": 4.0},
        {"line": "寅", "said_s": 1.0, "length_s": 1.5},
    ]
    assert vm.cues(segs) == [
        ("甲乙丙丁戊", 0.0, 1.25),
        ("己庚辛壬癸子丑", 1.25, 3.0),
        ("寅", 4.0, 5.0),
    ]
    assert vm.srt(vm.cues(segs)).startswith("1\n00:00:00,000 --> 00:00:01,250\n甲乙丙丁戊\n")


def test_reference_pictures_force_eight_second_clips_without_a_first_frame():
    body = ec.video_body(
        "p", seconds=4, first_frame=(b"f", "image/png"), refs=[(b"r", "image/png")], avoid="text"
    )
    assert body["duration_secs"] == 8 and "start_frame" not in body
    assert body["images"][0]["role"] == "style" and body["negative_prompt"] == "text"


def _wav(seconds: float) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x01" * int(24000 * seconds))
    return buf.getvalue()


def _clip(tmp_path, name: str, seconds: float, size: str) -> bytes:
    path = tmp_path / name
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=s={size}:d={seconds}:r=24",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path.read_bytes()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_make_joins_a_scene_and_a_presenter_with_music_and_subtitles(tmp_path, monkeypatch):
    clips = {
        "scene": _clip(tmp_path, "s.mp4", 4, "1280x720"),
        "presenter": _clip(tmp_path, "p.mp4", 3, "480x480"),
    }
    started, polls = [], []
    music = tmp_path / "m.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=d=10", str(music)],
        check=True,
    )

    monkeypatch.setattr(
        vm.el,
        "speak",
        lambda text, voice, model: {"wav": _wav(len(text) * 0.25), "seconds": len(text) * 0.25},
    )
    monkeypatch.setattr(vm.ec, "_http", lambda: None)

    def start(kind, body, http):
        started.append(body)
        return "scene" if "prompt" in body else "presenter"

    def check(kind, gid, http):
        polls.append(gid)
        return None if len(polls) == 1 else {"id": gid, "data": clips[gid], "mime": "video/mp4"}

    monkeypatch.setattr(vm.ec, "start", start)
    monkeypatch.setattr(vm.ec, "check", check)
    monkeypatch.setattr(vm.ec, "video_music", lambda clip, description: music.read_bytes())
    steps = []
    plan = {
        "style": "warm",
        "music": "calm",
        "segments": [
            {"kind": "presenter", "line": "大家好，今天介紹新產品"},  # 11 characters -> 2.75 s
            {"kind": "scene", "line": "這是它的樣子", "visual": "a robot"},
        ],
    }  # 6 characters -> 1.5 s
    out = vm.make(
        plan,
        "v",
        picture=(b"img", "image/png"),
        poll=0,
        workdir=tmp_path / "w",
        report=lambda text, frac: steps.append(text),
    )

    assert (
        started[0]["audio"]["mime_type"] == "audio/wav" and started[1]["prompt"] == "warm. a robot"
    )
    assert started[1]["duration_secs"] == 4 and started[1]["negative_prompt"] == vm.AVOID
    segs = out["segments"]
    assert segs[0]["length_s"] == 3.25 and segs[1]["length_s"] == 4.0  # 2.75 s + gap; the 4 s clip
    assert out["seconds"] == pytest.approx(7.25, abs=0.15)
    assert out["music"] and out["subtitles"] == bool(vm.font_path())
    assert out["srt"].count("-->") == 3 and steps[-1] == "完成"
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height",
            "-of",
            "json",
            str(tmp_path / "w" / "video.mp4"),
        ],
        capture_output=True,
        text=True,
    ).stdout
    streams = json.loads(probe)["streams"]
    assert {s["codec_type"] for s in streams} == {"video", "audio"}
    assert [(s["width"], s["height"]) for s in streams if s["codec_type"] == "video"] == [
        (1280, 720)
    ]


def test_cancel_stops_before_anything_is_sent(monkeypatch):
    monkeypatch.setattr(vm.ec, "start", lambda *a: pytest.fail("sent"))
    plan = {"segments": [{"kind": "scene", "line": "a", "visual": "b"}]}
    with pytest.raises(vm.Cancelled):
        vm.make(plan, "v", cancelled=lambda: True)


def test_estimate_prices_scenes_and_talking_photos_by_the_second():
    plan = {
        "segments": [
            {"kind": "scene", "line": "一" * 22, "visual": "v"},
            {"kind": "presenter", "line": "二" * 38},
        ]
    }
    est = vm.estimate(plan)  # 22 chars -> 6 s said -> a 6 s clip; 38 chars -> 10 s presenter
    assert (est["scene_s"], est["presenter_s"]) == (6, 10)
    assert est["credits"] == round(6 * 606 + 10 * 393, -2)
    assert vm.estimate(plan, refs=True)["scene_s"] == 8
    assert vm.estimate(plan, video_model="veo-3.1-generate-001")["credits"] is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_retry_reuses_sent_clips_and_narration_and_survives_dropped_connections(
    tmp_path, monkeypatch
):
    import httpx

    clip = _clip(tmp_path, "s.mp4", 4, "1280x720")
    spoken, sent, polls = [], [], []
    monkeypatch.setattr(
        vm.el, "speak", lambda text, voice, model: spoken.append(text) or {"wav": _wav(1.0)}
    )
    monkeypatch.setattr(vm.ec, "_http", lambda: None)
    monkeypatch.setattr(vm.ec, "start", lambda kind, body, http: sent.append(body) or "new")

    def check(kind, gid, http):
        polls.append(gid)
        if len(polls) <= 3:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return {"id": gid, "data": clip, "mime": "video/mp4"}

    monkeypatch.setattr(vm.ec, "check", check)
    plan = {
        "segments": [
            {"kind": "scene", "line": "第一段", "visual": "a"},
            {"kind": "scene", "line": "第二段", "visual": "b"},
        ]
    }
    work = tmp_path / "w"
    (work).mkdir()
    (work / "line0.wav").write_bytes(_wav(1.0))
    (work / "line0.txt").write_text("v|eleven_v4|第一段")
    ids = {0: "paid-before"}
    out = vm.make(plan, "v", music=False, subtitles=False, poll=0, workdir=work, ids=ids)

    assert spoken == ["第二段"] and len(sent) == 1  # only the new segment is read and sent
    assert ids == {0: "paid-before", 1: "new"} and [s["id"] for s in out["segments"]] == [
        "paid-before",
        "new",
    ]
    assert out["seconds"] == pytest.approx(8.0, abs=0.15)
