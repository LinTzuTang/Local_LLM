"""The live voice assistant's evaluation tables, drawn under its page (voice_panel.py).

- Ways of talking: the measured results of every configuration tried, local and cloud
  (data/lab/voice_benchmark.json, from the speech evaluation: 7 test scripts, 23 lines).
- Front LLMs: the cascade's front model compared on the same scripts.
- Your runs: the sessions saved on this machine (runs/voice_agent-*.json) grouped by their
  settings, with median latencies per turn, so streaming and whole-clip recognition, models
  and voices can be compared from what was actually run here.
"""

import json
import statistics
from pathlib import Path

import altair as alt
import pandas as pd
import speech_common as sc
import streamlit as st
import ui
import voice_assistant as va
from common import PROJECT_DIR
from i18n import tr

DATA = PROJECT_DIR / "data" / "lab" / "voice_benchmark.json"
RUNS = PROJECT_DIR / "runs"
KINDS = {"cascade": ("① 串接式（Cascade）", "① Cascade"),
         "turn": ("② 回合式（Turn-based + Barge-in）", "② Turn-based + Barge-in"),
         "duplex": ("③ 全雙工（Full-Duplex）", "③ Full-Duplex")}  # fmt: skip


def load() -> dict | None:
    try:
        return json.loads(DATA.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.0f}%"


def _sec(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f} 秒" if x < 2 else f"{x:.1f} 秒"


def ratio(decisions: str | None) -> float | None:
    """「44/46」 as 0.957; None when the system was not scored on decisions."""
    if not decisions or "/" not in decisions:
        return None
    right, total = decisions.split("/")
    return int(right) / int(total)


def system_rank(s: dict) -> tuple:
    """Best first: systems that look things up by decisions right, then grounded, then the start;
    those without tools after them by grounded, then the start (no grounded score last)."""
    grounded = -(s["grounded"] if s["grounded"] is not None else -1)
    start = s["start_s"] if s["start_s"] is not None else float("inf")
    right = ratio(s["decisions"])
    return (0, -right, grounded, start) if right is not None else (1, 0, grounded, start)


def starred(s: dict) -> str:
    """「＊」 after a start time measured another way (start_note says how; under the table)."""
    return "＊" if s.get("start_note") else ""


def systems_frame(data: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                tr("系統", "System"): tr(s["name"], s["name_en"]),
                tr("對話方式", "Way"): tr(*KINDS[s["kind"]]),
                tr("跑在哪", "Where"): ui.where_names()[s["where"] != "local"],
                tr("有接工具（查資料）", "Tools wired (lookups)"): "✅" if s["tools"] else "—",
                tr("說完到開口", "Starts talking"): _sec(s["start_s"]) + starred(s),
                tr("說出查到的答案", "Says the answer"): _sec(s["answer_s"]),
                tr("判斷正確", "Decisions right"): s["decisions"] or "—",
                tr("繁體", "Traditional"): _pct(s["traditional"]),
                tr("不亂編", "Grounded"): _pct(s["grounded"]),
                tr("自然度", "Natural"): "—" if s["natural"] is None else f"{s['natural']:.2f}",
                tr("一句話", "In short"): tr(s["note"], s["note_en"]),
            }
            for s in ui.best_first(data["systems"], system_rank)
        ]
    )  # fmt: skip


def systems_chart(data: dict) -> alt.Chart:
    """Bars coloured by where the system runs (local blue, cloud orange); the way of talking
    leads the label (①②③)."""
    rows = [{"system": f"{tr(*KINDS[s['kind']])[:1]} {tr(s['name'], s['name_en'])}{starred(s)}",
             "kind": tr(*KINDS[s["kind"]]), "where": ui.where_names()[s["where"] != "local"],
             "start": s["start_s"]} for s in data["systems"] if s["start_s"] is not None]  # fmt: skip
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("system:N", sort="x", title=None, axis=alt.Axis(labelLimit=460)),
            x=alt.X(
                "start:Q",
                title=tr("說完到開口（秒，越短越好）", "Starts talking (s, lower is better)"),
            ),
            color=alt.Color(
                "where:N", scale=ui.where_scale(), title=None, legend=alt.Legend(orient="bottom")
            ),  # fmt: skip
            tooltip=["system", "kind", "where", "start"],
        )
    )


def front_frame(data: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                tr("前台 LLM", "Front LLM"): r["model"],
                tr("判斷正確", "Decisions right"): r["decisions"],
                tr("開始回應", "First token"): _sec(r["first_s"]),
                tr("不亂編", "Grounded"): _pct(r["grounded"]),
                tr("繁體", "Traditional"): _pct(r.get("traditional")),
                tr("自然度", "Natural"): "—" if r["natural"] is None else f"{r['natural']:.2f}",
                tr("大小", "Size"): "—" if r["memory_gb"] is None else f"{r['memory_gb']} GB",
            }
            for r in ui.best_first(data["front_llms"], lambda r: (
                -(ratio(r["decisions"]) or 0), -(r["grounded"] or 0), r["first_s"] or float("inf")))
        ]
    )


# -- your runs ----------------------------------------------------------------------------------


def _median(values: list) -> str:
    """Median seconds as text, "—" when no turn has the figure (e.g. no lookup answered)."""
    values = [v for v in values if isinstance(v, int | float)]
    return f"{statistics.median(values):.2f}" if values else "—"


def asr_kind(asr: str | None) -> str:
    if not asr:
        return tr("模型自己聽", "the model itself")
    if asr in va.PAUSE_MODELS:
        return tr("非串流", "whole-clip")
    return tr("串流", "streaming")


def config_label(settings: dict, names: dict) -> str:
    engine = settings.get("engine") or "cascade"
    asr = settings.get("asr") or ""
    if engine == "cascade":
        hear = settings.get("hear")
        heard = tr("只做字幕", "captions only") if hear else asr_kind(asr)
        llm = (settings.get("llm") or "?") + (
            tr("（直接聽語音）", " (hears the audio)") if hear else ""
        )
        bits = [f"{names.get(asr, asr)}（{heard}）", llm, settings.get("voice") or "?"]
        return tr("① 串接：", "① Cascade: ") + " → ".join(bits)
    kind = tr(*KINDS.get(va_kind(engine), KINDS["turn"]))
    return f"{kind}：{engine}"


def va_kind(engine: str) -> str:
    from local_llm import voice_cloud, voice_omni

    info = voice_omni.ENGINES.get(engine) or voice_cloud.ENGINES.get(engine) or {}
    return info.get("kind", "cascade" if engine == "cascade" else "turn")


@st.cache_data(ttl=60, show_spinner=False)
def runs_frame(lang: str) -> pd.DataFrame:
    """Saved sessions grouped by their settings: count, turns and median latencies."""
    del lang  # part of the cache key: the labels are translated
    names = sc.names("stream") | sc.names("asr")
    groups: dict[str, dict] = {}
    for path in sorted(RUNS.glob("voice_agent-*.json")):
        try:
            run = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        turns = run.get("turns") or []
        if not turns:
            continue
        settings = run.get("settings") or {}
        label = config_label(settings, names)
        g = groups.setdefault(label, {"runs": 0, "turns": 0, "asr": [], "start": [],
                                      "answer": [], "last": ""})  # fmt: skip
        g["runs"] += 1
        g["turns"] += len(turns)
        g["asr"] += [t.get("asr_s") for t in turns]
        g["start"] += [t.get("response_s") for t in turns]
        g["answer"] += [t.get("answer_s") for t in turns]
        g["last"] = max(g["last"], str(run.get("recorded_at") or path.stem[12:]))
    rows = [
        {
            tr("配置", "Configuration"): label,
            tr("次數", "Sessions"): g["runs"],
            tr("輪數", "Turns"): g["turns"],
            tr("辨識（秒）", "ASR (s)"): _median(g["asr"]),
            tr("說完到開口（秒）", "Starts talking (s)"): _median(g["start"]),
            tr("說出答案（秒）", "Says the answer (s)"): _median(g["answer"]),
            tr("最近一次", "Latest"): g["last"][:16].replace("T", " "),
        }
        for label, g in groups.items()
    ]
    df = pd.DataFrame(rows)
    return df.sort_values(df.columns[-1], ascending=False) if len(df) else df


# -- section ------------------------------------------------------------------------------------


CONDITIONS = {
    "clean": ("原音", "Clean"),
    "babble10": ("人聲噪音 10 dB", "Babble 10 dB"),
    "office5": ("辦公室噪音 5 dB", "Office 5 dB"),
    "telephone": ("電話音質", "Telephone"),
}


def noise_view(data: dict | None) -> None:
    """The same conversations with the user's lines under noise or telephone audio
    (data["noise"], scripts/speech_eval/run_voice_noise.py)."""
    noise = (data or {}).get("noise")
    if not noise:
        st.info(tr("還沒有噪音測試的結果。", "No noise results yet."))
        return
    st.caption(tr(*noise["about"]))
    asr = pd.DataFrame([
        {tr("條件", "Condition"): tr(*CONDITIONS[c]), tr("中文錯字率", "Chinese CER"): _pct(v["err_zh"]),
         tr("英文詞錯率", "English WER"): _pct(v["err_en"]), tr("整句全對", "Exact lines"): _pct(v["exact"])}
        for c, v in noise["asr"].items()
    ])  # fmt: skip
    st.markdown(tr(f"**地端串流辨識（{noise['asr_model']}）聽到多少**", f"**What the local streaming recogniser ({noise['asr_model']}) heard**"))
    st.dataframe(asr, hide_index=True, width="stretch")
    # each system's conditions stay together; systems best first by their clean result: decisions
    # right (those not scored on decisions after), then replied, then grounded
    clean = {tuple(r["system"]): r for r in noise["rows"] if r["condition"] == "clean"}

    def rank(r: dict) -> tuple:
        c = clean.get(tuple(r["system"]), r)
        right, replied = ratio(c.get("decisions")), ratio(c.get("replied"))
        return (right is None, -(right or 0), -(replied or 0), -(c.get("grounded") or 0),
                list(CONDITIONS).index(r["condition"]))  # fmt: skip

    rows = pd.DataFrame([
        {tr("系統", "System"): tr(*r["system"]), tr("跑在哪", "Where"): ui.where_names()[r["where"] == "cloud"],
         tr("條件", "Condition"): tr(*CONDITIONS[r["condition"]]), tr("判斷正確", "Decisions"): r.get("decisions") or "—",
         tr("有回應", "Replied"): r.get("replied") or "—", tr("語言正確", "Language"): _pct(r.get("lang_acc")),
         tr("不亂編", "Grounded"): _pct(r.get("grounded")),
         tr("自然度", "Natural"): f"{r['natural']:.2f}" if r.get("natural") else "—"}
        for r in ui.best_first(noise["rows"], rank)
    ])  # fmt: skip
    st.dataframe(ui.where_rows(rows, tr("跑在哪", "Where")), hide_index=True, width="stretch")
    st.caption(ui.best_first_note("原音的判斷正確，同一系統的四種條件排在一起",
                                  "decisions right on clean audio; each system's conditions together"))
    if noise.get("notes"):
        st.markdown(tr(*noise["notes"]))


TURN_KINDS = {  # kind: (Chinese column, English column); what each should do is in the caption
    "backchannel": ("附和（該繼續講）", "Backchannel (go on)"),
    "aside": ("旁人講話（該不理）", "Aside (ignore)"),
    "pause": ("句中停頓（該等）", "Pause (wait)"),
    "correct": ("改口（該停下改查）", "Correction (stop, redo)"),
}


def turn_cell(kind: str, c: dict | None) -> str:
    """「0/6（停 6、回話 5）」: right out of all, then what it did on the lines."""
    if not c:
        return "—"
    head = f"{c['ok']}/{c['n']}"
    if kind in ("backchannel", "aside"):
        s, r = c["stopped"], c["replied"]
        return head + tr(f"（停 {s}、回話 {r}）", f" (stopped {s}, replied {r})")
    if kind == "pause":
        cut, wrong = c["cut_in"], c["wrong"]
        return head + tr(f"（插話 {cut}、查錯 {wrong}）", f" (cut in {cut}, wrong {wrong})")
    missed = c["n"] - c["stopped"]
    extra = tr(f"、沒停 {missed}", f", no stop {missed}") if missed else ""
    return head + tr(f"（查錯 {c['wrong']}{extra}）", f" (wrong {c['wrong']}{extra})")


def turn_view(data: dict | None) -> None:
    """When to stop and when not to (data["turn_taking"], scripts/speech_eval/run_turn_taking.py)."""
    turn = (data or {}).get("turn_taking")
    if not turn:
        st.info(tr("還沒有打斷與輪流的結果。", "No turn-taking results yet."))
        return
    st.caption(tr(*turn["about"]))

    def right(r: dict) -> int:
        return sum((r.get(k) or {}).get("ok", 0) for k in TURN_KINDS)

    stop_col = tr("改口多快停", "Stop time")  # median, from the line's start
    rows = pd.DataFrame([
        {tr("系統", "System"): tr(*r["system"]), tr("跑在哪", "Where"): ui.where_names()[r["where"] == "cloud"],
         **{tr(*TURN_KINDS[k]): turn_cell(k, r.get(k)) for k in TURN_KINDS},
         stop_col: _sec((r.get("correct") or {}).get("stop_median_s"))}
        for r in ui.best_first(turn["rows"], right, higher=True)
    ])  # fmt: skip
    st.dataframe(ui.where_rows(rows, tr("跑在哪", "Where")), hide_index=True, width="stretch")
    st.caption(ui.best_first_note("四種情境做對的句數", "lines right in the four situations"))
    if turn.get("notes"):
        st.markdown(tr(*turn["notes"]))


def section() -> None:
    """The measured results (Scores page): ways of talking, front LLMs, noise and phone, turn-taking."""
    data = load()
    a, b, n, t = st.tabs([tr("各種做法", "Ways of talking"), tr("前台 LLM", "Front LLMs"),
                          tr("噪音與電話音質", "Noise & phone"), tr("打斷與輪流", "Turn-taking")])  # fmt: skip
    with n:
        noise_view(data)
    with t:
        turn_view(data)
    with a:
        if not data:
            st.info(tr("找不到評測結果（data/lab/voice_benchmark.json）。",
                       "No results found (data/lab/voice_benchmark.json)."))  # fmt: skip
        else:
            st.caption(
                tr(
                    "7 段測試對話、23 句台詞（語音助理頁上的測試腳本），以說話速度送入；說完到開口、說出答案取中位數。"
                    "判斷正確只算能查資料的系統；不亂編、自然度由 AI 評審（Azure gpt-5.4）逐句評。"
                    f"（{data.get('date', '')} 更新，在 Mac 上測；雲端各跑 1 次，ElevenLabs Agent 原音跑 2 輪）",
                    "7 test conversations, 23 lines (the voice assistant's test scripts), fed at speaking pace; "
                    "medians of the start and answer times. Decisions count for systems with "
                    "lookups only; grounded and natural come from an AI judge (Azure gpt-5.4). "
                    f"(updated {data.get('date', '')}, measured on the Mac; each cloud system run "
                    "once, ElevenLabs Agent twice on clean audio)",
                )
            )
            st.altair_chart(systems_chart(data), width="stretch")
            frame = systems_frame(data)
            st.dataframe(ui.where_rows(frame, tr("跑在哪", "Where")), hide_index=True,
                         width="stretch")  # fmt: skip
            for s in data["systems"]:
                if s.get("start_note"):
                    st.caption(f"＊{tr(s['name'], s['name_en'])}：{tr(*s['start_note'])}")
            st.caption(
                ui.best_first_note(
                    "判斷正確、不亂編、開口快慢；能查資料的排前面，不能查的接在後面",
                    "decisions right, grounded, then start; systems with lookups first",
                )
                + tr(
                    "② 回合式（Turn-based + Barge-in）與 ③ 全雙工（Full-Duplex）的分法："
                    "Gemini Live、Nova Sonic、gpt-realtime 的連線是雙向同步串流（Bidirectional "
                    "Streaming，可插話），但仍等你講完才回，所以算回合式；全雙工是模型每一刻自己決定要不要說話，"
                    "能邊聽邊附和（gpt-live-1、MiniCPM-o 全雙工）。",
                    "Turn-based + barge-in vs full-duplex: Gemini Live, Nova Sonic and gpt-realtime "
                    "use bidirectional streaming (you can cut in) but still wait until you finish, so they count as "
                    "turn-based; a full-duplex model decides every moment whether to speak and "
                    "can back-channel while listening (gpt-live-1, MiniCPM-o full-duplex).",
                )
            )
            if data.get("not_run"):
                with st.expander(
                    tr("還沒測、不能測的即時語音模型", "Real-time voice models not run")
                ):
                    st.dataframe(
                        pd.DataFrame([
                            {tr("模型", "Model"): tr(zh, en), tr("類型", "Kind"): tr(kz, ke),
                             tr("原因", "Why"): tr(wz, we)}
                            for zh, en, kz, ke, wz, we in data["not_run"]
                        ]),
                        hide_index=True,
                        width="stretch",
                    )  # fmt: skip
    with b:
        if data:
            st.caption(
                tr(
                    f"串接式的前台 LLM：同樣 7 段對話、{len(data['front_llms'])} 個模型（關閉思考）。判斷正確＝該反問、該查、該直接回答有沒有做對"
                    "（23 句 × 2 輪＝46 個）；開始回應＝使用者說完到 LLM 吐出第一個字；不亂編、自然度由 AI 評審評。",
                    f"The cascade's front LLM: the same 7 conversations, {len(data['front_llms'])} models "
                    "(thinking off). "
                    "Decisions = asked back, looked up or answered when it should (23 lines × 2 "
                    "rounds = 46); "
                    "first token = end of the user's speech to the LLM's first token.",
                )
            )
            st.dataframe(front_frame(data), hide_index=True, width="stretch")
            st.caption(ui.best_first_note("判斷正確、不亂編、開始回應快慢",
                                          "decisions right, grounded, then first token"))


def runs_section() -> None:
    """Sessions saved on this machine, grouped by settings (the voice assistant's own page)."""
    st.subheader(tr("你在平台上跑過的配置", "Your runs"))
    df = runs_frame(st.session_state.get("lang", "zh"))
    if df.empty:
        st.info(tr("還沒有儲存的對話。", "No saved sessions yet."))
    else:
        st.caption(
            tr(
                "這台電腦上存下來的對話（執行紀錄），依設定分組，每輪的延遲取中位數：辨識＝說完到定稿文字；"
                "說完到開口＝說完到助理第一個聲音；說出答案＝說完到念出查詢結果。串流與非串流辨識、"
                "不同 LLM 和聲音可以直接對照。測試腳本與麥克風的對話都算在內。",
                "Sessions saved on this machine (run history), grouped by settings, medians "
                "per turn: ASR = end of speech to the final text; starts talking = to the "
                "assistant's first sound; says the answer = to the spoken lookup result. "
                "Compare streaming and whole-clip recognition, LLMs and voices directly. "
                "Test-script and microphone sessions both count.",
            )
        )
        st.dataframe(df, hide_index=True, width="stretch")
