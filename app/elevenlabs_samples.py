"""The ElevenLabs page's samples: for each newer tab, what was made on 12-10 / 12-16, what was asked
for (the prompt), and what the feature costs in credits (data/lab/elevenlabs_samples.json; the media
in data/lab/elevenlabs_samples/ are deployed with the platform but not in the public repo)."""

import json
from functools import cache
from pathlib import Path

import streamlit as st
from i18n import pick, tr

DATA = Path(__file__).resolve().parents[1] / "data" / "lab"
MANIFEST = DATA / "elevenlabs_samples.json"
MEDIA = DATA / "elevenlabs_samples"


@cache
def samples() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["samples"] if MANIFEST.exists() else {}


def price(key: str) -> None:
    """One line under a tab's description: about how many credits the feature takes."""
    s = samples().get(key)
    if s:
        st.caption(
            f":material/toll: {tr('大約點數', 'About')}：{pick(s['price'])}（{pick(s['source'])}）"
        )


def show(*keys: str) -> None:
    """The samples of a tab, folded: the media, the prompt, the settings and what it cost."""
    got = [samples()[k] for k in keys if k in samples()]
    if not got:
        return
    with st.expander(tr("範例：做出來的樣子、用的 prompt 和點數", "Samples: the result, its prompt and its credits"),
                     icon=":material/play_circle:"):  # fmt: skip
        for n, s in enumerate(got):
            if n:
                st.divider()
            st.markdown(f"**{pick(s['title'])}**　·　{s['date']}")
            media(s["files"])
            st.code(s["prompt"], language=None, wrap_lines=True)
            cost = (
                (f"{s['credits']:,} " + tr("點", "credits"))
                if s.get("credits") is not None
                else tr("分不出單筆", "not per item")
            )
            note = f"（{pick(s['credits_note'])}）" if s.get("credits_note") else ""
            st.caption(
                f"{pick(s['settings'])}　·　{tr('這一個', 'This one')}：{cost}{note}　·　{pick(s['price'])}"
            )


def media(files: list[dict]) -> None:
    missing = [f["file"] for f in files if not (MEDIA / f["file"]).exists()]
    if missing:  # a checkout without the media (they are not in the repo)
        st.caption(
            tr(
                f"這台機器沒有範例檔：{'、'.join(missing)}",
                f"No sample files here: {', '.join(missing)}",
            )
        )
        return
    cols = st.columns(2)
    for f in files:
        box = cols[0] if f["kind"] != "audio" else st
        if f.get("label"):
            box.caption(pick(f["label"]))
        path = MEDIA / f["file"]
        if f["kind"] == "image":
            box.image(str(path), width=320)
        elif f["kind"] == "video":
            box.video(str(path))
        else:
            box.audio(str(path))


__all__ = ["price", "samples", "show"]
