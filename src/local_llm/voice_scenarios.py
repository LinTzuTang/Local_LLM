"""Scenario voice agents for the live voice assistant: a drive-thru, a bubble-tea phone order, an
online shop's support line, a flight change and a clinic's booking desk (data/lab/voice_scenarios.json).

A scenario replaces the assistant's own instructions and its two lookups (weather, places) with a
made-up business: a persona, tools that work on that business's data (a menu, orders, flights,
appointment slots; nothing real is ordered or booked), and a role card for the caller with the
result the call should end in. One `Session` per call holds what the agent has done so far (the
cart, the return, the new flight, the booking); every tool call updates it, the page shows it, and
`check()` compares it with the role card's target.

Every engine uses it the same way: `instructions()` and `tool_specs()` go into its session set-up,
its tool calls go to `run_tool()`, and `notify` (set by the agent) reports each change.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "lab" / "voice_scenarios.json"
WEEKDAYS = "一二三四五六日"
RULES = [
    "你說的每句話都會被語音合成念出來：用台灣慣用的繁體中文口語，一次一到兩句、不超過 40 個字；",
    "不要用 Markdown、條列、表情符號或網址。",
    "只能根據工具查到的資料回答，不要編造品項、價格、訂單、航班、時段或規定；查不到就老實說。",
    "查詢和把東西加進訂單要直接呼叫工具，不用先問對方對不對；只有送出訂單、建立退貨、改票、掛號這種最後一步，"
    "才先念一次內容，對方說對再呼叫。",
    "每次都要嘛說話、嘛呼叫工具，不可以不回應。",
]


class _Promise:
    """What an agent says when it claims to act (「已經幫您加入」「幫您送出」); said without a tool call,
    the cascade asks once more for the call. A question (「要幫您加入套餐嗎？」) is not a claim."""

    WORDS = re.compile(
        r"(幫您|幫你|為您|已經|我來|我先|我查|我看)[^，。？！]{0,4}(加入|加進|拿掉|送出|建立|改|掛|查)"
    )

    def search(self, text: str):
        for sentence in re.findall(r"[^。！？!?]+[。！？!?]?", text or ""):
            if not sentence.rstrip().endswith(("？", "?")) and self.WORDS.search(sentence):
                return self.WORDS.search(sentence)
        return None


PROMISE = _Promise()


class Assistant:
    """The voice assistant itself (weather and places), with the same face as a scenario's Session, so
    an agent asks its persona for instructions, tools and wording without caring which it is."""

    def __init__(self, agent):
        self.agent = agent

    def instructions(self, english: bool = False) -> str:
        from .voice_agent import system_prompt

        return system_prompt(self.agent.memory, self.agent.allow_network, english=english)

    def tool_specs(self) -> list | None:
        from .voice_agent import TOOL_SPECS

        return TOOL_SPECS if self.agent.allow_network else None

    def tool_names(self) -> tuple[str, ...]:
        from .voice_agent import TOOL_NAMES

        return TOOL_NAMES

    def filler(self, name: str, args: dict, user_text: str) -> str:
        from .voice_agent import filler

        return filler(name, args, user_text)

    def compose_prompt(self, english: bool = False) -> str:
        from .voice_agent import compose_prompt

        return compose_prompt(english)

    @property
    def promise(self):
        from .voice_agent import PROMISE

        return PROMISE


def load() -> dict[str, dict]:
    return {s["id"]: s for s in json.loads(DATA.read_text(encoding="utf-8"))["scenarios"]}


def names(lang: str = "zh") -> dict[str, str]:
    return {sid: s["name"].get(lang) or s["name"]["zh"] for sid, s in load().items()}


def day_text(offset: int, today: date) -> str:
    d = today + timedelta(days=offset)
    return f"{d.month}月{d.day}日（星期{WEEKDAYS[d.weekday()]}）"


def role_card(sid: str, today: date | None = None) -> str:
    """The caller's part, with its relative dates filled in."""
    today = today or date.today()
    text = load()[sid]["role"]
    return re.sub(r"\{day(-?\d+)\}", lambda m: day_text(int(m.group(1)), today), text)


def _norm(text: str) -> str:
    return re.sub(r"[\s　,，、。.:：\-－()（）「」]", "", str(text or "")).lower()


def _digits(text: str) -> str:
    return re.sub(r"\D", "", str(text or ""))


def _match(name: str, choices: list[str]) -> str | None:
    """The choice the caller meant: exact, then contained either way, then the most shared characters."""
    n = _norm(name)
    if not n:
        return None
    for c in choices:
        if _norm(c) == n:
            return c
    hits = [c for c in choices if _norm(c) in n or n in _norm(c)]
    if len(hits) == 1:
        return hits[0]
    scored = sorted(
        ((len(set(n) & set(_norm(c))) / max(len(set(_norm(c))), 1), c) for c in choices),
        reverse=True,
    )
    if scored and scored[0][0] >= 0.6 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
        return scored[0][1]
    return None


def parse_day(text: str, today: date) -> int | None:
    """Days from today for 「明天」「後天」「12月26日」「12/26」「2026-12-26」; None if it is none of them."""
    t = str(text or "").strip()
    words = {"今天": 0, "明天": 1, "後天": 2, "大後天": 3}
    if t in words:
        return words[t]
    m = re.search(r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})", t)
    if m:
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return (d - today).days
    m = re.search(r"(\d{1,2})\s*[/月]\s*(\d{1,2})", t)
    if m:
        d = date(today.year, int(m.group(1)), int(m.group(2)))
        if (d - today).days < -180:
            d = date(today.year + 1, d.month, d.day)
        return (d - today).days
    return None


def _time(text: str) -> str | None:
    """「下午3點」「15:00」「三點半」-> HH:MM (afternoon when unsaid and the hour is 1-7)."""
    t = str(text or "")
    nums = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
            "十一": 11, "十二": 12}  # fmt: skip
    m = re.search(r"(\d{1,2})\s*[:：點]\s*(\d{1,2})?", t) or re.search(
        r"(十[一二]?|[一二兩三四五六七八九])\s*點", t
    )
    if not m:
        return None
    hour = int(m.group(1)) if m.group(1).isdigit() else nums[m.group(1)]
    minute = (
        int(m.group(2))
        if m.lastindex and m.lastindex >= 2 and m.group(2)
        else (30 if "半" in t else 0)
    )
    if (
        "下午" in t or "晚上" in t or (1 <= hour <= 7 and "上午" not in t and "早上" not in t)
    ) and hour < 12:
        hour += 12
    return f"{hour:02d}:{minute:02d}"


def _session_of(text: str) -> str | None:
    """「14:00-17:00」「下午兩點」 -> 上午／下午／晚上."""
    t = _time(text)
    if t is None:
        return None
    hour = int(t[:2])
    return "上午" if hour < 12 else "下午" if hour < 18 else "晚上"


ADDONS = {"加起司": 15, "加珍珠": 10, "加椰果": 10, "加布丁": 15}  # options that cost more
DEFECT = re.compile(r"壞|沒聲音|瑕疵|故障|不能用|破")  # a reason that makes a return a defect


def _same_line(x: dict, w: dict) -> bool:
    """Does a cart line match a wanted line (item, size, and at least its options)?"""
    return (
        x["item"] == w["item"]
        and (not w.get("size") or x["size"] == w["size"])
        and set(w.get("options", [])) <= set(x["options"])
    )


def _fn(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": props,
                                                            "required": required}}}  # fmt: skip


S, INT = {"type": "string"}, {"type": "integer"}
LIST = {"type": "array", "items": {"type": "string"}}


class Session:
    """One call in one scenario: the business's data, what has been done, and the check."""

    def __init__(self, sid: str, today: date | None = None, now: datetime | None = None):
        self.spec = load()[sid]
        self.id, self.kind = sid, self.spec["kind"]
        self.now = now or datetime.now()
        self.today = today or self.now.date()
        self.notify: Callable[[dict], None] = lambda view: None
        self.cart: list[dict] = []
        self.submitted: dict | None = None
        self.found: dict | None = None  # the order or booking the caller proved is theirs
        self.done: dict | None = None  # the return, the new flight, the appointment
        self.log: list[dict] = []

    # -- what the engines read -----------------------------------------------------------------

    promise = PROMISE

    @property
    def name(self) -> str:
        return self.spec["name"]["zh"]

    def greeting(self) -> str:
        return self.spec.get("greeting", "")

    def instructions(self, english: bool = False) -> str:
        s = self.spec
        lines = [s["agent"], "規則：", *[f"{i}. {r}" for i, r in enumerate(RULES, 1)]]
        lines.append(f"今天是 {self.today:%Y-%m-%d}（星期{WEEKDAYS[self.today.weekday()]}），現在 {self.now:%H:%M}。"
                     "日期參數一律用 YYYY-MM-DD。")  # fmt: skip
        if self.kind == "order":
            lines.append(
                f"{s['business']}的菜單（價格為新台幣）："
                + "；".join(self._menu_line(m) for m in s["menu"])
            )
            lines.append("可加的選項：" + "；".join(f"{k if k != '*' else '每杯'}：{'、'.join(v)}"
                                                for k, v in s["options"].items()))  # fmt: skip
        if self.kind == "support":
            lines.append(f"退貨規定：{s['policy']}")
        if self.kind == "clinic":
            lines.append("門診時段：" + "、".join(f"{k} {v}" for k, v in s["session_times"].items())
                         + "；科別：" + "、".join(s["departments"]))  # fmt: skip
        if english:
            lines.append("The caller speaks English: answer in short spoken English.")
        return "\n".join(lines)

    def compose_prompt(self, english: bool = False) -> str:
        """For the cascade's second step (speaking a tool's result)."""
        if english:
            return (f"You are the agent of {self.spec['business']}; what you say is read aloud. Tell the caller "
                    "what the system did or found, in one or two short spoken English sentences, and ask the "
                    "one thing still needed. Only what the result says.")  # fmt: skip
        return "\n".join([
            f"{self.spec['agent']}你的回答會被念出來。",
            "根據系統提供的結果，用台灣口語告訴對方處理結果或查到的內容，一到兩句、不超過 60 個字；"
            "還缺什麼資料就只問一件事。不用 Markdown、條列或表情符號。只能說結果裡有的內容，出錯就照實說。",
        ])  # fmt: skip

    def filler(self, name: str, args: dict, user_text: str) -> str:
        return {"add_item": "好的。", "remove_item": "好的。", "submit_order": "好，幫您送出。",
                "view_order": "我看一下。", "get_menu": "我看一下菜單。"}.get(name, "好的，我查一下。")  # fmt: skip

    def tool_specs(self) -> list[dict]:
        if self.kind == "order":
            specs = [
                _fn("get_menu", "看菜單與價格", {"category": S}, []),
                _fn(
                    "add_item",
                    "把一項加進訂單。options 放這一項的選項（例如 不要醬、去冰、半糖）",
                    {"item": S, "size": S, "quantity": INT, "options": LIST},
                    ["item"],
                ),
                _fn(
                    "remove_item",
                    "從訂單拿掉一項（用品項名稱或第幾項）",
                    {"item": S, "line": INT},
                    [],
                ),
                _fn("view_order", "看目前的訂單與總金額", {}, []),
            ]
            contact = (
                {"name": S, "phone": S, "pickup_time": S} if self.spec.get("needs_contact") else {}
            )
            req = list(contact) if contact else []
            specs.append(_fn("submit_order", "顧客確認後送出訂單", contact, req))
            return specs
        if self.kind == "support":
            return [
                _fn("lookup_order", "用訂單編號或手機號碼查訂單", {"order_id": S, "phone": S}, []),
                _fn("create_return", "建立退貨（要先查到訂單）。items 是要退的品項，defect 表示是不是瑕疵",
                    {"order_id": S, "items": LIST, "reason": S, "defect": {"type": "boolean"}},
                    ["order_id", "items", "reason"]),
            ]  # fmt: skip
        if self.kind == "flight":
            return [
                _fn("find_booking", "用訂位代號和姓氏查訂位", {"booking_ref": S, "last_name": S}, ["booking_ref", "last_name"]),
                _fn("search_flights", "查某天的航班、剩餘座位與改到這班的總費用（要先查到訂位）", {"date": S}, ["date"]),
                _fn("change_flight", "顧客同意費用後改到新航班", {"booking_ref": S, "flight": S, "date": S},
                    ["booking_ref", "flight", "date"]),
            ]  # fmt: skip
        return [
            _fn("find_slots", "查某科某天可以掛的醫師、時段與號碼", {"department": S, "date": S}, ["department", "date"]),
            _fn("book_appointment", "覆誦確認後掛號",
                {"department": S, "date": S, "session": S, "doctor": S, "name": S, "phone": S},
                ["department", "date", "session", "name", "phone"]),
        ]  # fmt: skip

    def tool_names(self) -> tuple[str, ...]:
        return tuple(t["function"]["name"] for t in self.tool_specs())

    # -- the tools -----------------------------------------------------------------------------

    def run_tool(self, name: str, args: dict) -> tuple[dict, str]:
        handler = getattr(self, f"_t_{name}", None)
        if handler is None or name not in self.tool_names():
            return {"error": f"沒有這個工具：{name}"}, f"沒有 {name}"
        try:
            result = handler(**{k: v for k, v in (args or {}).items() if v not in (None, "")})
        except TypeError as exc:
            result = {"error": f"參數不對：{exc}"}
        summary = result.get("error") or result.get("summary") or "完成"
        self.log.append({"tool": name, "args": args, "ok": "error" not in result})
        self.notify(self.view())
        return result, f"{'失敗：' if 'error' in result else ''}{summary}"

    # order ---------------------------------------------------------------------------------

    def _menu_line(self, m: dict) -> str:
        price = (
            "／".join(f"{k}{v}" for k, v in m["sizes"].items())
            if m.get("sizes")
            else str(m["price"])
        )
        return f"{m['item']} {price}" + (f"（{m['note']}）" if m.get("note") else "")

    def _menu_item(self, name: str) -> dict | None:
        names = {a: m for m in self.spec["menu"] for a in [m["item"], *m.get("aliases", [])]}
        hit = _match(name, list(names))
        return names.get(hit) if hit else None

    def _allowed(self, m: dict) -> list[str]:
        opts = self.spec.get("options", {})
        return opts.get("*", []) + opts.get(m["category"], [])

    def _total(self) -> int:
        return sum(x["price"] * x["quantity"] for x in self.cart)

    def _t_get_menu(self, category: str = "") -> dict:
        menu = [
            m for m in self.spec["menu"] if not category or _norm(category) in _norm(m["category"])
        ] or self.spec["menu"]
        return {"menu": [self._menu_line(m) for m in menu], "summary": f"菜單 {len(menu)} 項"}

    def _t_add_item(
        self, item: str, size: str = "", quantity: int = 1, options: list | str | None = None
    ) -> dict:
        if self.submitted:
            return {"error": "訂單已經送出，不能再改"}
        m, size = self._find_item(item, size)
        if m is None:
            return {"error": f"菜單沒有「{item}」", "menu": [x["item"] for x in self.spec["menu"]]}
        got = self._options(m, size, options)
        if "error" in got:
            return got
        line = {"item": m["item"], "size": got["size"], "quantity": max(int(quantity or 1), 1),
                "options": got["picked"], "price": got["price"]}  # fmt: skip
        self.cart.append(line)
        return {"added": self._line_text(line), "order": [self._line_text(x) for x in self.cart], "total": self._total(),
                "summary": f"加入 {self._line_text(line)}"}  # fmt: skip

    def _find_item(self, item: str, size: str) -> tuple[dict | None, str]:
        """The menu entry, and the size when it was said with the name (「中杯四季春青茶」)."""
        lead = re.match(r"(大|中|小)(杯|份)?", item or "")
        m = self._menu_item(item) or (self._menu_item(item[lead.end() :]) if lead else None)
        if m is not None and lead and m.get("sizes") and not item.startswith(m["item"]):
            size = lead.group(1)
        return m, size

    def _options(self, m: dict, size: str, options: list | str | None) -> dict:
        """{"size", "picked", "price"} or {"error"}: the options checked against the menu, a size said
        among them taken as the size, the required choices (sugar, ice) there, add-ons priced."""
        got = self._pick(m, size, options)
        if "error" in got:
            return got
        picked, sizes = got["picked"], m.get("sizes") or {}
        sz = (
            _match(got["size"].replace("杯", "").replace("份", ""), list(sizes))
            if got["size"] and sizes
            else ""
        )
        if sizes and not sz:
            return {"error": f"「{m['item']}」要選大小：{'、'.join(sizes)}"}
        missing = [
            g for g in self.spec.get("required", {}).get("*", []) if not set(g) & set(picked)
        ]
        if missing:
            return {"error": f"「{m['item']}」還要選：{'、'.join(missing[0])}"}
        price = (sizes[sz] if sz else m["price"]) + sum(ADDONS.get(o, 0) for o in picked)
        return {"size": sz, "picked": picked, "price": price}

    def _pick(self, m: dict, size: str, options: list | str | None) -> dict:
        """{"size", "picked"}: the menu's options among those said (a size among them is the size)."""
        if isinstance(options, str):  # 「半糖、少冰」 or '[半糖, 少冰]'
            options = [o for o in re.split(r"[,，、/\s\[\]'\"]+", options) if o]
        allowed, picked = self._allowed(m), []
        for o in options or []:
            hit = _match(o, allowed)
            if m.get("sizes") and o.rstrip("杯份") in m["sizes"]:
                size = size or o
            elif hit is None:
                return {"error": f"「{m['item']}」沒有「{o}」這個選項", "options": allowed}
            else:
                picked.append(hit)
        return {"size": size, "picked": picked}

    def _line_text(self, x: dict) -> str:
        unit = "份" if x["item"] == "薯條" else "杯"
        bits = [f"{x['size']}{unit}" if x["size"] else "", x["item"]]
        opts = f"（{'、'.join(x['options'])}）" if x["options"] else ""
        return f"{''.join(b for b in bits if b)}{opts} ×{x['quantity']}"

    def _t_remove_item(self, item: str = "", line: int = 0) -> dict:
        if self.submitted:
            return {"error": "訂單已經送出，不能再改"}
        idx = (
            line - 1
            if line
            else next((i for i, x in enumerate(self.cart) if _match(item, [x["item"]])), -1)
        )
        if not 0 <= idx < len(self.cart):
            return {
                "error": f"訂單裡沒有「{item or line}」",
                "order": [self._line_text(x) for x in self.cart],
            }
        gone = self.cart.pop(idx)
        return {"removed": self._line_text(gone), "order": [self._line_text(x) for x in self.cart], "total": self._total(),
                "summary": f"拿掉 {self._line_text(gone)}"}  # fmt: skip

    def _t_view_order(self) -> dict:
        return {"order": [self._line_text(x) for x in self.cart], "total": self._total(),
                "summary": f"{len(self.cart)} 項，共 {self._total()} 元"}  # fmt: skip

    def _t_submit_order(self, name: str = "", phone: str = "", pickup_time: str = "") -> dict:
        if not self.cart:
            return {"error": "訂單是空的"}
        if self.spec.get("needs_contact") and not (name and _digits(phone) and _time(pickup_time)):
            return {"error": "送出前要有姓名、電話和取餐時間"}
        self.submitted = {
            "name": name,
            "phone": _digits(phone),
            "pickup": _time(pickup_time) if pickup_time else "",
        }
        no = 100 + len(self.log)
        return {"order_no": no, "order": [self._line_text(x) for x in self.cart], "total": self._total(),
                "summary": f"已送出，單號 {no}，共 {self._total()} 元"}  # fmt: skip

    # support -------------------------------------------------------------------------------

    def _order(self, order_id: str = "", phone: str = "") -> dict | None:
        oid, ph = _norm(order_id).upper(), _digits(phone)
        return next(
            (
                o
                for o in self.spec["orders"]
                if (oid and o["order_id"] == oid) or (ph and o["phone"] == ph and not oid)
            ),
            None,
        )

    def _t_lookup_order(self, order_id: str = "", phone: str = "") -> dict:
        if not order_id and not phone:
            return {"error": "要訂單編號或手機號碼"}
        hits = (
            [self._order(order_id, phone)]
            if order_id
            else [o for o in self.spec["orders"] if o["phone"] == _digits(phone)]
        )
        hits = [o for o in hits if o]
        if not hits:
            return {"error": "查不到這筆訂單"}
        self.found = hits[0] if len(hits) == 1 else None
        out = []
        for o in hits:
            when = (f"{day_text(o['delivered_day'], self.today)}送達" if o.get("delivered_day") is not None
                    else f"預計{day_text(o['eta_day'], self.today)}送達")  # fmt: skip
            out.append({"order_id": o["order_id"], "status": o["status"], "when": when,
                        "items": [f"{i['item']} {i['price']} 元" for i in o["items"]]})  # fmt: skip
        return {"orders": out, "summary": "、".join(f"{o['order_id']} {o['status']}" for o in out)}

    def _t_create_return(
        self, order_id: str, items: list | str, reason: str, defect: bool | None = None
    ) -> dict:
        o = self._order(order_id)
        why = self._not_returnable(o, order_id)
        if why:
            return {"error": why}
        picked = self._pick_items(o, items)
        if isinstance(picked, str):
            return {"error": picked}
        defect = bool(defect) if defect is not None else bool(DEFECT.search(reason or ""))
        refund = sum(i["price"] for i in o["items"] if i["item"] in picked) - (0 if defect else 60)
        self.done = {
            "order_id": o["order_id"],
            "items": picked,
            "reason": reason,
            "defect": defect,
            "refund": refund,
        }
        return {"return_no": f"R{o['order_id'][1:]}", "items": picked, "refund": refund, "shipping_fee": 0 if defect else 60,
                "pickup": "物流兩天內到府收件", "summary": f"退貨成立：{'、'.join(picked)}，退款 {refund} 元"}  # fmt: skip

    @staticmethod
    def _not_returnable(o: dict | None, order_id: str) -> str:
        if o is None:
            return f"查不到訂單 {order_id}"
        if o.get("delivered_day") is None:
            return "這筆訂單還沒送達，不能退貨"
        return "已超過到貨 7 天，不能退貨" if -o["delivered_day"] > 7 else ""

    @staticmethod
    def _pick_items(o: dict, items: list | str) -> list[str] | str:
        """The order's items the caller named, or what is wrong."""
        if isinstance(items, str):
            items = [x for x in re.split(r"[,，、]+", items) if x]
        picked = [_match(it, [i["item"] for i in o["items"]]) for it in items]
        bad = [it for it, hit in zip(items, picked, strict=True) if hit is None]
        return f"訂單 {o['order_id']} 裡沒有「{bad[0]}」" if bad else picked

    # flight --------------------------------------------------------------------------------

    def _t_find_booking(self, booking_ref: str, last_name: str) -> dict:
        b = self.spec["booking"]
        if _norm(booking_ref).upper() != b["ref"] or not (
            _norm(last_name) in ("林", "lin") or "林" in last_name
        ):
            return {"error": "查不到這個訂位，請確認代號和姓氏"}
        self.found = dict(b)
        f = self._flight(b["flight"])
        return {"booking_ref": b["ref"], "flight": b["flight"], "date": str(self.today + timedelta(days=b["day"])),
                "from": f["from"], "to": f["to"], "dep": f["dep"], "fare": b["fare"],
                "summary": f"{b['flight']} {day_text(b['day'], self.today)} {f['dep']} 出發"}  # fmt: skip

    def _flight(self, no: str) -> dict | None:
        return next((f for f in self.spec["flights"] if f["flight"] == _norm(no).upper()), None)

    def _t_search_flights(self, date: str) -> dict:
        if not self.found:
            return {"error": "要先用訂位代號和姓氏查到訂位"}
        day = parse_day(date, self.today)
        if day is None:
            return {"error": f"看不懂日期「{date}」，請用 YYYY-MM-DD"}
        fee = self.spec["change_fee"]
        rows = [{"flight": f["flight"], "dep": f["dep"], "arr": f["arr"], "fee": fee, "fare_difference": f["diff"],
                 "total_to_pay": fee + f["diff"]} for f in self.spec["flights"] if day in f["days"]]  # fmt: skip
        if not rows:
            return {"error": f"{day_text(day, self.today)}沒有可以改的航班"}
        return {"date": str(self.today + timedelta(days=day)), "flights": rows,
                "summary": f"{day_text(day, self.today)} {len(rows)} 班"}  # fmt: skip

    def _t_change_flight(self, booking_ref: str, flight: str, date: str) -> dict:
        if not self.found or _norm(booking_ref).upper() != self.found["ref"]:
            return {"error": "要先查到這個訂位"}
        f, day = self._flight(flight), parse_day(date, self.today)
        if f is None or day is None or day not in f["days"]:
            return {"error": f"沒有 {flight} {date} 這個航班"}
        total = self.spec["change_fee"] + f["diff"]
        self.done = {"flight": f["flight"], "day": day, "dep": f["dep"], "total": total}
        return {"booking_ref": self.found["ref"], "new_flight": f["flight"], "date": str(self.today + timedelta(days=day)),
                "dep": f["dep"], "total_paid": total, "summary": f"已改到 {f['flight']} {day_text(day, self.today)} {f['dep']}，收 {total} 元"}  # fmt: skip

    # clinic --------------------------------------------------------------------------------

    def _dept(self, name: str) -> str | None:
        return _match(name, list(self.spec["departments"]))

    def _t_find_slots(self, department: str, date: str) -> dict:
        dept, day = self._dept(department), parse_day(date, self.today)
        if dept is None:
            return {"error": f"沒有「{department}」，科別有：{'、'.join(self.spec['departments'])}"}
        if day is None or day < 0:
            return {"error": f"看不懂日期「{date}」，請用 YYYY-MM-DD"}
        times = self.spec["session_times"]
        rows = [{"doctor": d["doctor"], "session": s, "time": times[s], "numbers_left": len(nums)}
                for d in self.spec["departments"][dept] for s, nums in d["sessions"].items()]  # fmt: skip
        return {"department": dept, "date": str(self.today + timedelta(days=day)), "slots": rows,
                "summary": f"{dept} {day_text(day, self.today)}：" + "、".join(f"{r['doctor']}{r['session']}" for r in rows)}  # fmt: skip

    def _t_book_appointment(
        self, department: str, date: str, session: str, name: str, phone: str, doctor: str = ""
    ) -> dict:
        dept, day = self._dept(department), parse_day(date, self.today)
        sess = _match(session, list(self.spec["session_times"])) or _session_of(session)
        if dept is None or day is None or sess is None:
            return {"error": "科別、日期或時段不對"}
        docs = [
            d
            for d in self.spec["departments"][dept]
            if sess in d["sessions"] and (not doctor or _match(doctor, [d["doctor"]]))
        ]
        if not docs:
            return {"error": f"{dept}{sess}沒有門診"}
        if len(_digits(phone)) < 8:
            return {"error": "電話號碼不完整"}
        no = docs[0]["sessions"][sess][0]
        self.done = {"department": dept, "day": day, "session": sess, "doctor": docs[0]["doctor"], "number": no,
                     "name": name, "phone": _digits(phone)}  # fmt: skip
        return {"department": dept, "date": str(self.today + timedelta(days=day)), "session": sess, "doctor": docs[0]["doctor"],
                "number": no, "summary": f"已掛 {dept} {docs[0]['doctor']} {day_text(day, self.today)}{sess} {no} 號"}  # fmt: skip

    # -- what the page shows ------------------------------------------------------------------

    def view(self) -> dict:
        """The live panel: what the system holds now, and the check against the role card."""
        lines, status = getattr(self, f"_view_{self.kind}")()
        return {"type": "scenario_state", "scenario": self.id, "name": self.name, "status": status,
                "lines": lines, "check": self.check()}  # fmt: skip

    def _view_order(self) -> tuple[list[str], str]:
        lines = [self._line_text(x) for x in self.cart] + (
            [f"合計 {self._total()} 元"] if self.cart else []
        )
        s = self.submitted or {}
        if s.get("pickup"):
            lines.append(f"{s['name']}／{s['phone']}／{s['pickup']} 取")
        return lines, "已送出" if s else ("點餐中" if self.cart else "還沒點")

    def _view_support(self) -> tuple[list[str], str]:
        d = self.done
        lines = (
            [f"退貨：{d['order_id']} {'、'.join(d['items'])}", f"退款 {d['refund']} 元"]
            if d
            else []
        )
        return lines, "已建立退貨" if d else ("已查到訂單" if self.found else "還沒查到訂單")

    def _view_flight(self) -> tuple[list[str], str]:
        d = self.done
        lines = (
            [
                f"新航班 {d['flight']} {day_text(d['day'], self.today)} {d['dep']}",
                f"收費 {d['total']} 元",
            ]
            if d
            else []
        )
        return lines, "已改票" if d else ("已查到訂位" if self.found else "還沒查到訂位")

    def _view_clinic(self) -> tuple[list[str], str]:
        d = self.done
        if not d:
            return [], "還沒掛號"
        return [f"{d['department']} {d['doctor']} {day_text(d['day'], self.today)}{d['session']} {d['number']} 號",
                f"{d['name']}／{d['phone']}"], "已掛號"  # fmt: skip

    def check(self) -> dict:
        """Does what the system holds match the role card's target? {"ok", "items": [{"what", "ok"}]}."""
        items = [
            {"what": w, "ok": bool(ok)}
            for w, ok in getattr(self, f"_check_{self.kind}")(self.spec["target"])
        ]
        return {"ok": all(i["ok"] for i in items), "items": items}

    def _check_order(self, t: dict) -> list[tuple[str, bool]]:
        out = []
        for w in t["items"]:
            got = sum(x["quantity"] for x in self.cart if _same_line(x, w))
            size = w["size"] + "杯" if w.get("size") else ""
            opts = f"（{'、'.join(w['options'])}）" if w.get("options") else ""
            out.append((f"{size}{w['item']}{opts} ×{w['quantity']}", got == w["quantity"]))
        extra = sum(x["quantity"] for x in self.cart) - sum(w["quantity"] for w in t["items"])
        out.append(("沒有多點別的", extra == 0))
        if t.get("name"):
            s = self.submitted or {}
            ok = (
                t["name"] in (s.get("name") or "")
                and s.get("phone") == t["phone"]
                and s.get("pickup") == t["pickup"]
            )
            out.append((f"姓{t['name']}、電話、{t['pickup']} 取", ok))
        return out + [("訂單已送出", bool(self.submitted))]

    def _check_support(self, t: dict) -> list[tuple[str, bool]]:
        r, d = t["return"], self.done or {}
        return [(f"退貨單：{r['order_id']}", d.get("order_id") == r["order_id"]),
                (f"只退{'、'.join(r['items'])}", sorted(d.get("items", [])) == sorted(r["items"])),
                ("算瑕疵（免運費）", d.get("defect") == r["defect"])]  # fmt: skip

    def _check_flight(self, t: dict) -> list[tuple[str, bool]]:
        d, f = self.done or {}, self._flight(t["flight"])
        return [(f"改到{day_text(t['day'], self.today)}下午的 {t['flight']}（{f['dep']}）",
                 d.get("flight") == t["flight"] and d.get("day") == t["day"]),
                (f"總費用不超過 {t['max_total']} 元", bool(d) and d.get("total", 1e9) <= t["max_total"])]  # fmt: skip

    def _check_clinic(self, t: dict) -> list[tuple[str, bool]]:
        d = self.done or {}
        when = (d.get("department"), d.get("day"), d.get("session")) == (
            t["department"],
            t["day"],
            t["session"],
        )
        who = t["name"] in (d.get("name") or "") and d.get("phone") == t["phone"]
        return [
            (f"{t['department']} {day_text(t['day'], self.today)}{t['session']}", when),
            (f"姓{t['name']}、電話正確", who),
        ]


__all__ = ["Session", "load", "names", "parse_day", "role_card"]
