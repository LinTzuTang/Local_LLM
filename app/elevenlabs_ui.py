"""Pieces shared by the ElevenLabs page's tabs (views/elevenlabs.py, elevenlabs_tabs.py)."""

import time

import streamlit as st
from i18n import tr

from local_llm import elevenlabs as el
from local_llm import media_tools

SAMPLES = media_tools.SAMPLES_DIR
SAMPLE_AUDIO = ["meeting_zh.wav", "national_day_2026_zh.wav", "alimeeting_r8009_zh.flac"]
AUDIO_TYPES = ["wav", "mp3", "m4a", "flac", "ogg", "webm"]


def voice_label(name: str) -> str:
    _, zh, en = el.VOICES[name]
    return f"{name}（{tr(zh, en)}）"


def voice_pick(key: str, label: str | None = None, extra: dict[str, str] | None = None) -> str:
    """A Taiwanese-accent library voice, one of `extra` {voice id: name}, or any voice ID typed in;
    returns the voice ID."""
    extra = extra or {}
    names = list(el.VOICES) + [f"__x_{v}" for v in extra] + ["__id__"]

    def label_of(n: str) -> str:
        if n == "__id__":
            return tr("自己輸入聲音 ID…", "Type a voice ID…")
        if n.startswith("__x_"):
            return extra[n[4:]]
        return voice_label(n)

    pick = st.selectbox(label or tr("聲音（聲音庫的台灣口音聲音）", "Voice (Taiwanese-accent library voices)"),
                        names, key=key, format_func=label_of)  # fmt: skip
    if pick == "__id__":
        return st.text_input(tr("聲音 ID", "Voice ID"), key=key + "_id").strip()
    if pick.startswith("__x_"):
        return pick[4:]
    return el.VOICES[pick][0]


def audio_source(key: str, samples: bool = True) -> tuple[bytes | None, str]:
    """A sample recording, an upload or the microphone: (bytes, name)."""
    kinds = {"sample": tr("範例錄音", "Sample"), "upload": tr("上傳", "Upload"),
             "mic": tr("麥克風錄音", "Record")}  # fmt: skip
    if not samples:
        kinds.pop("sample")
    kind = st.segmented_control(tr("聲音來源", "Audio"), list(kinds), format_func=kinds.get,
                                default=next(iter(kinds)), key=key + "_kind")  # fmt: skip
    if kind == "upload":
        f = st.file_uploader(tr("上傳音檔", "Audio file"), type=AUDIO_TYPES, key=key + "_file")
        return (f.getvalue(), f.name) if f else (None, "")
    if kind == "mic":
        f = st.audio_input(tr("按下開始錄音", "Record"), key=key + "_mic")
        return (f.getvalue(), "mic.wav") if f else (None, "")
    if kind != "sample":
        return None, ""
    name = st.selectbox(tr("範例", "Sample"), SAMPLE_AUDIO, key=key + "_sample")
    data = (SAMPLES / name).read_bytes()
    st.audio(data)
    return data, name


def run(key: str, fn, *args, **kwargs):
    """Call ElevenLabs, keep the result and how long it took in the session, show errors."""
    started = time.perf_counter()
    try:
        out = fn(*args, **kwargs)
    except Exception as exc:  # shown, not raised: a missing permission is a normal answer here
        st.session_state[key] = {"error": str(getattr(exc, "body", None) or exc)}
        return
    st.session_state[key] = {"out": out, "seconds": round(time.perf_counter() - started, 2)}


def result(key: str):
    """The kept result of `key` (None when there is none or it failed; the error is shown)."""
    r = st.session_state.get(key)
    if not r:
        return None
    if "error" in r:
        st.error(r["error"][:600], icon=":material/error:")
        return None
    st.caption(tr(f"花了 {r['seconds']} 秒（含上傳與下載）", f"{r['seconds']} s including transfer"))
    return r["out"]


def api(text: str) -> None:
    st.caption(f":material/api: `{text}`")
