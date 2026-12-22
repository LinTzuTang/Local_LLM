"""Text helpers of the cascade voice assistant (voice_agent): splitting streamed text into
pieces to speak, joining them back, comparing a recogniser's text with what was committed, and
telling English turns apart."""

from __future__ import annotations

import re

_SENTENCE_END = "。！？!?；;…\n"
REPAIR = "（系統：請直接呼叫工具查詢，不要回覆文字。）"
# It says it will look something up but calls nothing (measured with Gemma 4 E4B: 「我幫你搜尋一下
# 內湖附近的早午餐店。」, 「我需要先幫你查詢一下板橋明天的天氣狀況。」): ask once more for the call.
PROMISE = re.compile(r"(幫你|我來|我先|讓我)?(查|找)(一下|看看|查|找)|(搜尋|查詢|搜)一下|"
                     r"let me (check|look|search|find)", re.I)  # fmt: skip
_CJK = re.compile(r"[一-鿿]")


def split_sentences(buffer: str, final: bool = False, soft: int = 18) -> tuple[list[str], str]:
    """Pieces of streamed text ready to be spoken, and the rest. A piece ends at a sentence
    mark, or at a comma once it is `soft` characters long (so speech starts sooner)."""
    out, start = [], 0
    for i, ch in enumerate(buffer):
        if ch in _SENTENCE_END or (ch in "，,、：:" and i + 1 - start >= soft):
            piece = buffer[start : i + 1].strip()
            if piece.strip(_SENTENCE_END + "，,、：: "):
                out.append(piece)
            start = i + 1
    rest = buffer[start:]
    if final and rest.strip():
        out.append(rest.strip())
        rest = ""
    return out, rest


_PUNCT = " \t\n，,。.！!？?、；;：:…「」\"'"


def join_pieces(said: str, piece: str) -> str:
    """Spoken pieces joined back into the shown text: English needs the space that splitting
    at a comma or full stop stripped ("zero," + "so you" -> "zero, so you")."""
    if said and piece and said[-1].isascii() and piece[0].isascii() and not said[-1].isspace():
        return f"{said} {piece}"
    return said + piece


def after_prefix(text: str, prefix: str) -> str | None:
    """What `text` adds after `prefix`, comparing without spaces and punctuation; None when
    `text` does not start with `prefix`."""
    i = 0
    for ch in prefix:
        if ch in _PUNCT:
            continue
        while i < len(text) and text[i] in _PUNCT:
            i += 1
        if i >= len(text) or text[i] != ch:
            return None
        i += 1
    return text[i:].lstrip(_PUNCT)


def is_english(text: str) -> bool:
    latin = sum(ch.isascii() and ch.isalpha() for ch in text or "")
    return latin >= 6 and not _CJK.search(text or "")
