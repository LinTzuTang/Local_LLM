"""The live voice assistant's scenario parts (local_llm/voice_scenarios.py): the scenario picker and
role card, the cascade's switches under a scenario, and the role card as the simulated caller's goal."""

import streamlit as st
import voice_assistant as va
from common import kept
from i18n import tr

from local_llm import voice_agent


def cascade_switches(scenario: str) -> tuple[bool, bool]:
    """The cascade's lookups switch (not for a scenario: its tools are a mock system, always on)
    and barge-in switch: (net, barge)."""
    n1, n2 = st.columns([2.2, 1])
    if scenario:
        st.session_state.setdefault("va_barge", True)
        barge = n2.toggle(tr("允許插話（barge-in）", "Allow barge-in"), **kept("va_barge"))
        n1.caption(tr(":material/storefront: 情境的工具是店家的模擬系統，一律開啟。",
                      ":material/storefront: A scenario's tools are a mock system, always on."))  # fmt: skip
        return True, barge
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


def scenario_picker() -> str:
    """The assistant itself, or the agent of a made-up business (voice_scenarios.py) with the caller's
    role card; returns the scenario id or ""."""
    from local_llm import voice_scenarios

    names = voice_scenarios.names(tr("zh", "en"))
    st.session_state.setdefault("va_scenario", "")
    if st.session_state.va_scenario not in ("", *names):
        st.session_state.va_scenario = ""
    sid = st.selectbox(
        tr("情境", "Scenario"),
        ["", *names],
        format_func=lambda k: names.get(k) or tr("一般語音助理（天氣、找地點）", "The voice assistant (weather, places)"),
        help=tr("選一個虛構店家：助理變成那家店的客服或店員，工具是店家的模擬系統（不會真的下單或掛號）。"
                "照角色卡跟它講，右邊即時顯示系統裡的訂單，結束時對照角色卡看有沒有達成。"
                "Qwen3-Omni、MiniCPM-o 不會呼叫工具，選了情境就不列出。",
                "A made-up business: the assistant becomes its agent, with tools on a mock system "
                "(nothing is really ordered or booked). Talk to it as the role card says; the panel on "
                "the right shows the system live and checks the result against the card. Qwen3-Omni and "
                "MiniCPM-o call no tools and are hidden for scenarios."),
        **kept("va_scenario"),
    )  # fmt: skip
    if sid:
        st.info(
            f"**{tr('你的角色', 'Your part')}**：{voice_scenarios.role_card(sid)}  \n"
            + tr(
                "也可以在下方「測試腳本」選「模擬使用者」→「這個情境的角色卡」，讓 LLM 扮顧客自動打一通。",
                "Or let an LLM play the caller: Test script → Simulated user → This scenario's role card.",
            ),
            icon=":material/badge:",
        )
    return sid


def sim_goals(scenario: str) -> dict:
    """The simulated user's goals: the scenario's role card first (when one is chosen), then the
    test scripts' goals; the remembered choice falls back to the first when it is gone."""
    goals = {g["id"]: g for g in va.raw_scripts() if g.get("goal")}
    if scenario:
        from local_llm import voice_scenarios

        card = voice_scenarios.role_card(scenario)
        goals = {"scenario": {"name": {"zh": "這個情境的角色卡", "en": "This scenario's role card"},
                              "goal": {"zh": card, "en": card}}} | goals  # fmt: skip
    first = next(iter(goals), "custom")
    st.session_state.setdefault("va_sim_goal", first)
    if st.session_state.va_sim_goal not in (*goals, "custom"):
        st.session_state.va_sim_goal = first
    return goals
