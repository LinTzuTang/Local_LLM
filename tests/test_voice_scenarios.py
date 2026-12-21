"""Scenario voice agents (voice_scenarios.py): each made-up business's tools reach the role card's goal,
wrong or incomplete requests are refused with what is missing, and the cascade and a cloud engine run a
scenario's persona and tools instead of the assistant's (weather, places)."""

import json
import time
from datetime import date, datetime

import pytest
from test_voice_cloud import FakeSocket, wait

from local_llm import voice_agent, voice_cloud, voice_scenarios

TODAY, NOW = date(2026, 12, 17), datetime(2026, 12, 17, 15, 0)

HAPPY = {
    "drive_thru": [("add_item", {"item": "雙層起司漢堡", "options": ["不要醬汁"]}),
                   ("add_item", {"item": "可樂", "size": "中杯", "options": ["去冰"]}), ("submit_order", {})],
    "drinks_phone": [("add_item", {"item": "珍奶", "size": "大", "quantity": 2, "options": ["半糖", "少冰"]}),
                     ("add_item", {"item": "四季春", "size": "中", "options": "無糖、去冰"}),
                     ("submit_order", {"name": "陳先生", "phone": "0933-222-111", "pickup_time": "下午三點"})],
    "shop_support": [("lookup_order", {"phone": "0912-000-111"}),
                     ("create_return", {"order_id": "a12345", "items": ["耳機"], "reason": "右耳沒聲音"})],
    "flight_change": [("find_booking", {"booking_ref": "k7q2mx", "last_name": "林"}),
                      ("search_flights", {"date": "12月26日"}),
                      ("change_flight", {"booking_ref": "K7Q2MX", "flight": "FB803", "date": "2026-12-26"})],
    "clinic": [("find_slots", {"department": "耳鼻喉", "date": "明天"}),
               ("book_appointment", {"department": "耳鼻喉科", "date": "2026-12-18", "session": "下午",
                                     "name": "王小明", "phone": "0912-345-678"})],
}  # fmt: skip


@pytest.mark.parametrize("sid", sorted(HAPPY))
def test_every_scenario_reaches_its_role_cards_goal(sid):
    s = voice_scenarios.Session(sid, TODAY, NOW)
    seen = []
    s.notify = seen.append
    assert not s.check()["ok"]
    for name, args in HAPPY[sid]:
        result, summary = s.run_tool(name, args)
        assert "error" not in result, (name, result)
    assert s.check()["ok"], s.check()
    assert len(seen) == len(HAPPY[sid]) and seen[-1]["check"]["ok"]
    assert set(s.tool_names()) >= {n for n, _ in HAPPY[sid]}
    assert s.spec["business"] in s.instructions() and "{day" not in voice_scenarios.role_card(
        sid, TODAY
    )


def test_orders_refuse_what_is_not_on_the_menu_or_incomplete():
    s = voice_scenarios.Session("drinks_phone", TODAY, NOW)
    assert "菜單沒有" in s.run_tool("add_item", {"item": "咖啡拿鐵", "size": "大"})[0]["error"]
    assert (
        "大小"
        in s.run_tool("add_item", {"item": "珍珠奶茶", "options": ["半糖", "少冰"]})[0]["error"]
    )
    assert (
        "還要選"
        in s.run_tool("add_item", {"item": "珍珠奶茶", "size": "大", "options": ["半糖"]})[0][
            "error"
        ]
    )
    assert (
        "訂單是空的"
        in s.run_tool("submit_order", {"name": "陳", "phone": "0933", "pickup_time": "3點"})[0][
            "error"
        ]
    )
    s.run_tool(
        "add_item", {"item": "珍珠奶茶", "size": "大", "quantity": 3, "options": ["半糖", "少冰"]}
    )
    assert "取餐時間" in s.run_tool("submit_order", {"name": "陳"})[0]["error"]
    check = s.check()
    assert not check["ok"] and not check["items"][0]["ok"]  # three, not two


def test_flight_change_shows_fees_and_the_check_catches_a_too_dear_flight():
    s = voice_scenarios.Session("flight_change", TODAY, NOW)
    assert "先" in s.run_tool("search_flights", {"date": "2026-12-26"})[0]["error"]
    s.run_tool("find_booking", {"booking_ref": "K7Q2MX", "last_name": "林"})
    rows = s.run_tool("search_flights", {"date": "2026-12-26"})[0]["flights"]
    assert [r["total_to_pay"] for r in rows] == [1500, 2300, 3900]
    s.run_tool("change_flight", {"booking_ref": "K7Q2MX", "flight": "FB805", "date": "2026-12-26"})
    assert not s.check()["ok"]


def test_dates_and_times_people_say():
    assert voice_scenarios.parse_day("明天", TODAY) == 1
    assert voice_scenarios.parse_day("12/26", TODAY) == 9
    assert voice_scenarios.parse_day("2027-01-02", TODAY) == 16
    assert voice_scenarios.parse_day("1月2日", TODAY) == 16  # next year
    assert (
        voice_scenarios._time("下午三點") == "15:00" and voice_scenarios._time("3點半") == "15:30"
    )
    assert (
        voice_scenarios._time("15:00") == "15:00" and voice_scenarios._time("早上九點") == "09:00"
    )


class OrderLLM:
    """Orders a burger when asked, then speaks the tool's result."""

    def __init__(self):
        self.calls = []

    def __call__(self, base, model, messages, tools, think, max_tokens, cancel=None):
        self.calls.append({"messages": messages, "tools": tools})
        last = messages[-1]["content"]
        if last.startswith("（系統："):
            yield {"content": "好的，雙層起司堡不要醬，還需要什麼嗎？"}
        elif "起司堡" in last:
            yield {"tool_calls": [{"function": {"name": "add_item",
                                                "arguments": {"item": "雙層起司堡", "options": ["不要醬"]}}}]}  # fmt: skip
        else:
            yield {"content": "歡迎光臨好食堡。"}
        yield {"done": True, "load_s": 0.0}


def test_the_cascade_plays_the_scenario_with_its_tools_and_reports_the_order():
    events, llm = [], OrderLLM()

    def emit(e):
        events.append(e)
        if e["type"] == "audio":
            for kind in ("playing", "played"):
                agent.on_client({"type": kind, "speech_id": e["speech_id"], "seq": e["seq"]})

    scene = voice_scenarios.Session("drive_thru", TODAY, NOW)
    agent = voice_agent.VoiceAgent(emit, chat=llm, think=False, speak=lambda t, v, r: (b"RIFF", 0.3),
                                   scenario=scene)  # fmt: skip
    agent.start(warm=False)
    assert events[0]["type"] == "scenario_state" and events[0]["status"] == "還沒點"
    agent.on_asr({"type": "speech_start", "t_audio": 0.0}, agent.t0)
    agent.on_asr({"type": "speech_end", "t_audio": 1.0}, agent.t0)
    agent.on_asr({"type": "final", "text": "我要一個雙層起司堡不要醬"}, agent.t0)
    deadline = time.time() + 5
    while time.time() < deadline and not any(e["type"] == "assistant" and e.get("kind") == "answer" and e.get("final")
                                             for e in events):  # fmt: skip
        time.sleep(0.02)
    decide = llm.calls[0]
    assert (
        "好食堡" in decide["messages"][0]["content"]
        and "天氣" not in decide["messages"][0]["content"]
    )
    assert {t["function"]["name"] for t in decide["tools"]} == set(scene.tool_names())
    states = [e for e in events if e["type"] == "scenario_state"]
    assert states[-1]["lines"][0].startswith("雙層起司堡（不要醬）")
    assert any(
        e["type"] == "audio" and e["text"] == "好的。" for e in events
    )  # the scenario's filler
    summary = agent.close()
    assert (
        summary["scenario"]["scenario"] == "drive_thru"
        and summary["turns"][0]["decision"] == "tool"
    )


def test_a_cloud_engine_gets_the_scenarios_persona_and_tools():
    call = {"type": "function_call", "name": "find_slots", "call_id": "x1",
            "arguments": json.dumps({"department": "耳鼻喉科", "date": "明天"})}  # fmt: skip
    socket = FakeSocket([{"sleep": 0.2}, {"type": "response.created", "response": {"id": "r1"}},
                         {"type": "response.done", "response": {"id": "r1", "output": [call]}}])  # fmt: skip
    events = []

    async def connect(path):
        return socket

    agent = voice_cloud.RealtimeAgent(events.append, connect=connect)
    agent.use_scenario(
        voice_scenarios.Session("clinic", TODAY, NOW)
    )  # before it starts: the set-up carries it
    agent.start()
    wait(lambda: any(e["type"] == "conversation.item.create" for e in socket.sent))
    update = next(e for e in socket.sent if e["type"] == "session.update")["session"]
    assert "安和診所" in update["instructions"]
    assert {t["name"] for t in update["tools"]} == {"find_slots", "book_appointment"}
    output = next(e for e in socket.sent if e["type"] == "conversation.item.create")["item"]
    assert "張醫師" in output["output"]
    agent.close()


def test_fish_full_duplex_is_offered_only_while_its_server_runs(monkeypatch):
    from local_llm import voice_fish

    monkeypatch.setattr(voice_fish, "URL", "ws://127.0.0.1:9/v1/realtime")
    assert not voice_cloud.available("fish-realtime1")
    assert voice_cloud.ENGINES["fish-realtime1"]["cloud"] is False


def test_loose_arguments_models_send_are_understood():
    s = voice_scenarios.Session("drinks_phone", TODAY, NOW)
    got = s.run_tool("add_item", {"item": "中杯四季春青茶", "options": "[無糖, 去冰]"})[0]
    assert got["added"].startswith("中杯四季春青茶")  # the size said with the name, options as one string
    got = s.run_tool("add_item", {"item": "珍奶", "options": ["大杯", "半糖", "少冰"]})[0]
    assert got["added"].startswith("大杯珍珠奶茶")  # the size among the options
    c = voice_scenarios.Session("clinic", TODAY, NOW)
    got = c.run_tool("book_appointment", {"department": "耳鼻喉科", "date": "明天", "session": "14:00-17:00",
                                          "name": "王", "phone": "0912345678"})[0]
    assert got["session"] == "下午"


def test_a_claim_without_a_call_is_caught_but_a_question_is_not():
    p = voice_scenarios.PROMISE
    assert p.search("好的，幫您加入中杯四季春青茶。請問您要什麼時候來取餐呢？")
    assert p.search("已經幫您送出了。")
    assert not p.search("要幫您加入套餐嗎？") and not p.search("請問還需要什麼？")


def test_every_scenario_has_a_mascot_shape_and_its_marks_are_in_the_role():
    from local_llm import voice_scenarios

    for sid, s in voice_scenarios.load().items():
        assert s["mascot"]["shape"] in {"bun", "cup", "box", "cloud", "pill"}, sid
        assert s["mascot"]["tab_icon"], sid
        assert s["marks"] and all(m in voice_scenarios.role_card(sid) for m in s["marks"]), sid
