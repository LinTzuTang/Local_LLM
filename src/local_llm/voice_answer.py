"""The spoken answer after a turn's lookups (voice_agent.VoiceAgent._answer_from_tool): one
note for all of the turn's results, told what the turn already said, and the sentences already
said dropped.

12-21: in the scenarios the filler was often the whole confirmation (「好的，已幫您加入一杯
四季春…」) and the answer said it again word for word; a turn that added a burger and a cola was
confirmed twice.

12-22: told only when it said more than a filler. Told 「你剛才已經說了「好的。」，
只說還沒說的」 after adding two milk teas, Gemma 4 12B asked what ice they wanted instead of
confirming; the caller said it again and the order got four.

12-24: after the filler 「好的。」 the answer still began 「好的，已經幫您加入…」, which sounds
like saying it twice; the answer's opening acknowledgement is dropped once something was said.
"""

from __future__ import annotations

import re
from collections.abc import Callable

# said at most this many characters (punctuation aside; English: 4 words): a filler
FILLER_CHARS = 8


def _bare(text: str) -> str:
    return re.sub(r"[\W_]+", "", text or "").lower()


def unsaid(pieces: list[str], said: str) -> list[str]:
    """The pieces not already said this turn (compared without punctuation or spaces)."""
    done = _bare(said)
    return [p for p in pieces if not (done and len(_bare(p)) >= 2 and _bare(p) in done)]


# an opening acknowledgement, dropped from the answer when the turn already said something
_ACK = re.compile(
    r"^\s*(?:好的|好喔|好|沒問題|了解|收到|ok(?:ay)?|sure|alright|all right)[\s，,、。.!！]+",
    re.IGNORECASE,
)


def drop_ack(pieces: list[str], said: str) -> list[str]:
    """`pieces` (the answer's first sentences) without an opening 「好的，」 when the turn said
    something already; a piece that was only the acknowledgement goes."""
    if not said or not pieces:
        return pieces
    first = _ACK.sub("", pieces[0], count=1)
    return ([first] if _bare(first) else []) + pieces[1:]


def said_in(turn: dict, speeches: dict) -> str:
    """What the assistant has said so far in this turn (its reply or filler)."""
    return "".join(
        speeches[sid]["text"] for sid in turn.get("speech_ids") or [] if sid in speeches
    ).strip()


def compose_note(user: str, calls: list[dict], said: str, english: bool,
                 digest: Callable[[str, dict], str]) -> str:  # fmt: skip
    """The user message asking for the answer from all of `calls`' results."""
    digests = "\n".join(f"{c['name']}: {digest(c['name'], c['result'])}" for c in calls)
    names = "、".join(dict.fromkeys(c["name"] for c in calls))
    if (len(said.split()) <= 4) if english else (len(_bare(said)) <= FILLER_CHARS):
        said = ""  # 「好的。」「好的，我查一下。」, "Sure, one moment.": nothing to repeat
    if english:
        again = f' You already said: "{said}" Say only what is new.' if said else ""
        return (f"(System: the {names} results are below. Answer the user's question "
                f'"{user}" from them, in spoken English.{again})\n{digests}')  # fmt: skip
    again = f"你剛才已經說了「{said}」，不要重複，只說還沒說的。" if said else ""
    ask = f"請據此回答使用者剛才的問題「{user}」。"
    return f"（系統：{names} 的查詢結果如下，{ask}{again}）\n{digests}"
