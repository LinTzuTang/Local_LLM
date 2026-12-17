"""Parts of the live voice assistant's panel (voice_panel.py): the cascade's lookup and barge-in
switches, and the simulated user's goals."""

import streamlit as st
import voice_assistant as va
from common import kept
from i18n import tr

from local_llm import voice_agent


def cascade_switches() -> tuple[bool, bool]:
    """The cascade's lookups switch and barge-in switch: (net, barge)."""
    n1, n2 = st.columns([2.2, 1])
    st.session_state.setdefault("va_net", False)
    net = n1.toggle(
        tr(
            "允許這個場景連網查詢天氣與店家",
            "Allow this scenario to look up weather and places online",
        ),
        help=tr(
            "外部工具平常預設關閉、每次呼叫都要人工核准；語音對話沒辦法停下來等核准，所以這個場景用這個開關"
            "一次授權：開啟後，get_weather（Open-Meteo）與 search_places（OpenStreetMap）兩個唯讀查詢"
            f"不需逐次核准，每個工具每次對話最多 {voice_agent.CALL_LIMIT} 次。",
            "External tools are normally off and need a human approval per call; a voice "
            "conversation cannot stop for that, so this switch grants it once for this "
            "scenario: when on, the two read-only lookups get_weather (Open-Meteo) and "
            f"search_places (OpenStreetMap) run without per-call approval, at most "
            f"{voice_agent.CALL_LIMIT} calls per tool per session.",
        ),  # fmt: skip
        **kept("va_net"),
    )
    st.session_state.setdefault("va_barge", True)
    barge = n2.toggle(tr("允許插話（barge-in）", "Allow barge-in"), **kept("va_barge"),
                      help=tr("助理說話時你一開口就停下來聽你說。",
                              "Stop talking as soon as you start speaking."))  # fmt: skip
    if net:
        st.caption(
            tr(
                f":material/public: **已允許連網**：只會送出地名與店家類型到 Open-Meteo 與 OpenStreetMap，"
                f"不需逐次核准，每個工具每次對話最多 {voice_agent.CALL_LIMIT} 次；其他外部工具仍然關閉。",
                ":material/public: **Online lookups allowed**: only the place name and the kind "
                "of shop go to Open-Meteo and OpenStreetMap, without per-call approval, at most "
                f"{voice_agent.CALL_LIMIT} calls per tool per session; every other external "
                "tool stays off.",
            )
        )
    else:
        st.caption(
            tr(
                ":material/public_off: **未允許連網**：助理不會查天氣或店家，被問到時會說需要先打開上面的開關。"
                "測試腳本要看到工具在背景執行，請先開啟。",
                ":material/public_off: **No online lookups**: the assistant will not look up "
                "weather or places and says the switch above must be on. Turn it on to see the "
                "test scripts' background tools.",
            )
        )
    return net, barge


def sim_goals() -> dict:
    """The simulated user's goals (the test scripts'); the remembered choice falls back to the first."""
    goals = {g["id"]: g for g in va.raw_scripts() if g.get("goal")}
    first = next(iter(goals), "custom")
    st.session_state.setdefault("va_sim_goal", first)
    if st.session_state.va_sim_goal not in (*goals, "custom"):
        st.session_state.va_sim_goal = first
    return goals
