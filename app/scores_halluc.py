"""Charts for the hallucination-rate test on the Scores page (scores_llm.test_results draws them
above the test's tables). One chart per question the test answers: how often the model makes up
an answer, what its answers turn into, which kind of question is worst, whether the way of asking
matters, and how it compares with Qwen3.8 27B and Artificial Analysis's own figures.

Every number is read from the test's tables in data/lab/llm_benchmarks.json (exported from the
status document), found by their Chinese column names; nothing is typed here, and the sentences
above the charts quote the tables too.

Colours, by the job they do (checked with a palette validator against the day and night page
colours: one-hue ramps keep their order and clear the page, neighbours stay apart for
colour-blind readers):
- the three conditions are steps of one blue, from the most help (thinking on, reminded) to the
  least; the step furthest from the page colour is the condition with the least help;
- what an answer turned into runs from blue (right) through grey (no answer) to red (wrong);
- the two ways of asking are two hues, green and blue. Orange is left out: on this platform it
  means "cloud";
- against Qwen and AA, Gemma (the subject) is blue and the comparison grey.
Text stays in the page's text colour; values are printed where they fit and every mark has a
tooltip. The tables stay on the page under the charts.
"""

import re

import altair as alt
import pandas as pd
import streamlit as st
import ui
from i18n import current, tr

CONDITION = {"light": ["#6da7ec", "#2a78d6", "#104281"], "dark": ["#1c5cab", "#5598e7", "#b7d3f6"]}
OUTCOME = {  # right, partly right, no answer, wrong
    "light": ["#2a78d6", "#6da7ec", "#898781", "#e34948"],
    "dark": ["#3987e5", "#1c5cab", "#898781", "#e66767"],
}
ASKED = {
    "light": ["#1baf7a", "#2a78d6"],
    "dark": ["#199e70", "#3987e5"],
}  # asked plainly, "just the answer"
SUBJECT = {"light": "#2a78d6", "dark": "#3987e5"}
CONTEXT = "#898781"
PERCENT = alt.Axis(values=[0, 20, 40, 60, 80, 100], labelExpr="datum.value + '%'")
# Heights are a step per row, not a number of pixels: Streamlit takes a pixel height as the whole
# chart with its legend and axis, which squeezed the rows onto each other. In the grouped charts the
# step is one bar of a group.
GROUP_STEP = alt.Step(20, **{"for": "offset"})


def _table(t: dict, column: str) -> dict | None:
    """The table of the test that has this (Chinese) column."""
    for part in t.get("tables") or []:
        if column in part["columns"]["zh"]:
            return part
    return None


def _number(cell: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", cell.replace("−", "-").replace(",", ""))
    return float(m[0]) if m else None


def _lang() -> str:
    return current() if current() in ("zh", "en") else "zh"


def _ink(mode: str) -> str:
    """Values printed beside a mark wear the page's text colour (a text mark is black by default,
    which disappears on the night theme)."""
    return ui.PALETTES[mode]["text"]


def _wide(zh: int, en: int) -> int:
    """Width kept for the row labels, the same in every chart of a group so their plots line up;
    English labels are longer."""
    return en if _lang() == "en" else zh


def _records(part: dict, lang: str, names: dict[str, str]) -> pd.DataFrame:
    """Rows of a table as a frame: `names` maps a Chinese column to the frame's column. Text
    columns (in `lang`) end in "_text"; the others are read as numbers."""
    head = part["columns"]["zh"]
    rows = []
    for r in part["rows"]:
        row = {}
        for zh, key in names.items():
            cell = r[lang][head.index(zh)]
            row[key] = cell if key.endswith("_text") else _number(cell)
        rows.append(row)
    return pd.DataFrame(rows)


def conditions_frame(t: dict, lang: str) -> pd.DataFrame | None:
    """One row per question set and condition (thinking, reminder), in the table's order."""
    part = _table(t, "條件")
    if not part:
        return None
    return _records(
        part,
        lang,
        {
            "題組": "set_text",
            "條件": "cond_text",
            "答對率": "right",
            "部分對": "partly",
            "說不知道": "none",
            "答錯": "wrong",
            "幻覺率": "rate",
        },
    )


def categories_frame(t: dict, lang: str) -> pd.DataFrame | None:
    """One row per category: its hallucination rate under each of the three conditions."""
    part = _table(t, "類別")
    if not part:
        return None
    return _records(
        part,
        lang,
        {
            "題組": "set_text",
            "類別": "category_text",
            "題數": "questions",
            "幻覺率（開思考、有提醒）": "rate_0",
            "幻覺率（關思考、有提醒）": "rate_1",
            "幻覺率（關思考、沒提醒）": "rate_2",
        },
    )


def asked_frame(t: dict, lang: str) -> pd.DataFrame | None:
    """The same questions asked plainly and under "just the answer", per model."""
    part = _table(t, "問法")
    if not part:
        return None
    return _records(
        part,
        lang,
        {"模型": "model_text", "問法": "asked_text", "幻覺率": "rate", "沒給明確答案": "none"},
    )


def models_frame(t: dict, lang: str) -> pd.DataFrame | None:
    """Gemma and the comparison model on the English and the Chinese set, with AA's own rate."""
    part = _table(t, "AA 官方：幻覺率")
    if not part:
        return None
    return _records(
        part,
        lang,
        {
            "模型": "model_text",
            "AA 英文：幻覺率": "english",
            "中文 600 題：幻覺率": "chinese",
            "AA 官方：幻覺率": "official",
        },
    )


def _first(values) -> list:
    return list(dict.fromkeys(values))


def rates_chart(df: pd.DataFrame, mode: str) -> alt.Chart:
    """Hallucination rate of each question set under the three conditions: grouped bars, one blue
    stepped by condition, the value at the end of each bar."""
    sets, conds = _first(df["set_text"]), _first(df["cond_text"])
    base = alt.Chart(df).encode(
        y=alt.Y("set_text:N", sort=sets, title=None, axis=alt.Axis(labelLimit=240)),
        yOffset=alt.YOffset("cond_text:N", sort=conds),
        x=alt.X(
            "rate:Q",
            scale=alt.Scale(domain=[0, 108]),
            axis=PERCENT,
            title=tr(
                "幻覺率（不會的題目裡給錯答案的比例，越低越好）",
                "Hallucination rate (wrong answers among what it cannot answer; lower is better)",
            ),
        ),
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color(
            "cond_text:N",
            sort=conds,
            title=None,
            legend=alt.Legend(orient="top"),
            scale=alt.Scale(domain=conds, range=CONDITION[mode]),
        ),
        tooltip=[
            alt.Tooltip("set_text:N", title=tr("題組", "Question set")),
            alt.Tooltip("cond_text:N", title=tr("條件", "Condition")),
            alt.Tooltip("rate:Q", title=tr("幻覺率 %", "Hallucination rate %")),
            alt.Tooltip("none:Q", title=tr("說不知道 %", '"I don\'t know" %')),
            alt.Tooltip("right:Q", title=tr("答對率 %", "Accuracy %")),
        ],
    )
    text = base.mark_text(align="left", dx=5, color=_ink(mode)).encode(
        text=alt.Text("rate:Q", format=".1f")
    )
    return (bars + text).properties(height=GROUP_STEP)


def outcome_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The four shares of every row laid end to end (start, end) for the stacked bars."""
    names = [
        tr("答對", "Right"),
        tr("部分對", "Partly right"),
        tr("說不知道", '"I don\'t know"'),
        tr("答錯", "Wrong"),
    ]
    rows = []
    for _, r in df.iterrows():
        start = 0.0
        for k, key in enumerate(("right", "partly", "none", "wrong")):
            value = float(r[key] or 0)
            rows.append(
                {
                    "set_text": r["set_text"],
                    "cond_text": r["cond_text"],
                    "k": k,
                    "outcome": names[k],
                    "value": value,
                    "start": start,
                    "end": start + value,
                    "mid": start + value / 2,
                }
            )
            start += value
    return pd.DataFrame(rows)


def outcome_chart(long: pd.DataFrame, mode: str, legend: bool, axis_title: bool) -> alt.Chart:
    """What the answers of one question set turned into, one bar per condition: blue right, grey
    no answer, red wrong. A share of 7% or more has its value printed on it."""
    conds, names = _first(long["cond_text"]), _first(long["outcome"])
    paper = ui.PALETTES[mode]["paper"]
    wide = _wide(150, 200)
    y = alt.Y(
        "cond_text:N",
        sort=conds,
        title=None,
        axis=alt.Axis(labelLimit=wide, minExtent=wide, maxExtent=wide),
    )
    bars = (
        alt.Chart(long)
        .mark_bar(stroke=paper, strokeWidth=2, height=22)
        .encode(
            y=y,
            x=alt.X(
                "start:Q",
                scale=alt.Scale(domain=[0, 100], nice=False, clamp=True),
                axis=PERCENT,
                title=tr("佔全部題目的比例", "Share of all questions") if axis_title else None,
            ),
            x2="end:Q",
            color=alt.Color(
                "outcome:N",
                sort=names,
                title=None,
                scale=alt.Scale(domain=names, range=OUTCOME[mode]),
                legend=alt.Legend(orient="top") if legend else None,
            ),
            tooltip=[
                alt.Tooltip("cond_text:N", title=tr("條件", "Condition")),
                alt.Tooltip("outcome:N", title=tr("回答", "Answer")),
                alt.Tooltip("value:Q", title="%"),
            ],
        )
    )
    text = (
        alt.Chart(long[long["value"] >= 7])
        .mark_text(color="#ffffff", fontWeight=600)
        .encode(y=y, x=alt.X("mid:Q"), text=alt.Text("value:Q", format=".1f"))
    )
    return (bars + text).properties(height=alt.Step(32))


def categories_chart(
    df: pd.DataFrame, conds: list[str], mode: str, legend: bool, axis_title: bool
) -> alt.Chart:
    """The categories of one question set, worst first: a line from the lowest to the highest of
    the three conditions and a dot for each (the conditions' blues), the two ends labelled."""
    cats = list(df["category_text"])
    long = pd.DataFrame(
        [
            {
                "category_text": r["category_text"],
                "questions": r["questions"],
                "cond_text": conds[i],
                "rate": r[f"rate_{i}"],
            }
            for _, r in df.iterrows()
            for i in range(3)
            if r[f"rate_{i}"] is not None
        ]
    )
    span = df.assign(
        low=df[["rate_0", "rate_1", "rate_2"]].min(axis=1),
        high=df[["rate_0", "rate_1", "rate_2"]].max(axis=1),
    )
    wide = _wide(190, 300)
    y = alt.Y(
        "category_text:N",
        sort=cats,
        title=None,
        axis=alt.Axis(labelLimit=wide, minExtent=wide, maxExtent=wide),
    )
    x_title = (
        tr("幻覺率（越低越好）", "Hallucination rate (lower is better)") if axis_title else None
    )
    line = (
        alt.Chart(span)
        .mark_rule(color=CONTEXT, strokeWidth=2, opacity=0.55)
        .encode(
            y=y,
            x=alt.X("low:Q", scale=alt.Scale(domain=[0, 108]), axis=PERCENT, title=x_title),
            x2="high:Q",
        )
    )
    dots = (
        alt.Chart(long)
        .mark_circle(size=90, opacity=1, stroke=ui.PALETTES[mode]["paper"], strokeWidth=1.5)
        .encode(
            y=y,
            x="rate:Q",
            color=alt.Color(
                "cond_text:N",
                sort=conds,
                title=None,
                scale=alt.Scale(domain=conds, range=CONDITION[mode]),
                legend=alt.Legend(orient="top") if legend else None,
            ),
            tooltip=[
                alt.Tooltip("category_text:N", title=tr("類別", "Category")),
                alt.Tooltip("questions:Q", title=tr("題數", "Questions")),
                alt.Tooltip("cond_text:N", title=tr("條件", "Condition")),
                alt.Tooltip("rate:Q", title=tr("幻覺率 %", "Hallucination rate %")),
            ],
        )
    )
    ink = _ink(mode)
    low = (
        alt.Chart(span)
        .mark_text(align="right", dx=-9, color=ink)
        .encode(y=y, x="low:Q", text=alt.Text("low:Q", format=".1f"))
    )
    high = (
        alt.Chart(span)
        .mark_text(align="left", dx=9, color=ink)
        .encode(y=y, x="high:Q", text=alt.Text("high:Q", format=".1f"))
    )
    return (line + dots + low + high).properties(height=alt.Step(26))


def asked_chart(df: pd.DataFrame, field: str, title: str, mode: str) -> alt.Chart:
    """One measure for each model asked the two ways: grouped bars, green asked plainly, blue
    under "just the answer"."""
    models, asked = _first(df["model_text"]), _first(df["asked_text"])
    base = alt.Chart(df).encode(
        y=alt.Y("model_text:N", sort=models, title=None, axis=alt.Axis(labelLimit=160)),
        yOffset=alt.YOffset("asked_text:N", sort=asked),
        x=alt.X(f"{field}:Q", scale=alt.Scale(domain=[0, 112]), axis=PERCENT, title=title),
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color(
            "asked_text:N",
            sort=asked,
            title=None,
            legend=alt.Legend(orient="top", labelLimit=320),  # the English names are long
            scale=alt.Scale(domain=asked, range=ASKED[mode]),
        ),
        tooltip=[
            alt.Tooltip("model_text:N", title=tr("模型", "Model")),
            alt.Tooltip("asked_text:N", title=tr("問法", "How it is asked")),
            alt.Tooltip(f"{field}:Q", title=title + " %"),
        ],
    )
    text = base.mark_text(align="left", dx=5, color=_ink(mode)).encode(
        text=alt.Text(f"{field}:Q", format=".1f")
    )
    return (bars + text).properties(height=GROUP_STEP)


def models_chart(df: pd.DataFrame, field: str, mode: str, official: bool) -> alt.Chart:
    """Our hallucination rate per model and setting on one question set: the subject (the family
    of the first row) blue, the comparison grey; AA's own figure, where there is one, as a tick."""
    df = df[df[field].notna()].copy()
    subject = df["model_text"].iloc[0].split()[0]
    plain = [
        re.split(r"（| \(", m)[0].strip() for m in df["model_text"]
    ]  # the name without its setting
    other = next((p for p in plain if p.split()[0] != subject), tr("對照模型", "Comparison"))
    names = [plain[0], other]
    df["family"] = [names[0] if p.split()[0] == subject else names[1] for p in plain]
    models = list(df["model_text"])
    wide = _wide(170, 210)
    y = alt.Y(
        "model_text:N",
        sort=models,
        title=None,
        axis=alt.Axis(labelLimit=wide, minExtent=wide, maxExtent=wide),
    )
    x = alt.X(
        f"{field}:Q",
        scale=alt.Scale(domain=[0, 112]),
        axis=PERCENT,
        title=tr("幻覺率（越低越好）", "Hallucination rate (lower is better)"),
    )
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4, height=18)
        .encode(
            y=y,
            x=x,
            color=alt.Color(
                "family:N",
                sort=names,
                title=None,
                legend=alt.Legend(orient="top"),
                scale=alt.Scale(domain=names, range=[SUBJECT[mode], CONTEXT]),
            ),
            tooltip=[
                alt.Tooltip("model_text:N", title=tr("模型", "Model")),
                alt.Tooltip(
                    f"{field}:Q", title=tr("我們量到的幻覺率 %", "Our hallucination rate %")
                ),
                *(
                    [alt.Tooltip("official:Q", title=tr("AA 官方 %", "AA's own %"))]
                    if official
                    else []
                ),
            ],
        )
    )
    text = (
        alt.Chart(df)
        .mark_text(align="left", dx=10, color=_ink(mode))
        .encode(y=y, x=x, text=alt.Text(f"{field}:Q", format=".1f"))
    )
    layers = [bars, text]
    if official and df["official"].notna().any():
        ink = ui.PALETTES[mode]["heading"]
        layers.append(
            alt.Chart(df[df["official"].notna()])
            .mark_tick(color=ink, thickness=3, size=26)
            .encode(
                y=y,
                x="official:Q",
                tooltip=[
                    alt.Tooltip("model_text:N", title=tr("模型", "Model")),
                    alt.Tooltip("official:Q", title=tr("AA 官方 %", "AA's own %")),
                ],
            )
        )
    return alt.layer(*layers).properties(height=alt.Step(32))


def _span(values) -> str:
    values = [v for v in values if v is not None]
    low, high = min(values), max(values)
    return f"{low:.1f}%" if low == high else f"{low:.1f}–{high:.1f}%"


def _show(chart: alt.Chart) -> None:
    st.altair_chart(chart.configure_view(stroke=None), width="stretch")


def _heading(zh: str, en: str) -> None:
    st.markdown("**" + tr(zh, en) + "**")


def _caption(zh: str, en: str) -> None:
    st.caption(tr(zh, en))


def _conditions_section(cond: pd.DataFrame, mode: str) -> None:
    """How often it makes up an answer, then what the answers turn into, per question set."""
    conds, sets = _first(cond["cond_text"]), _first(cond["set_text"])
    most = cond[cond["cond_text"] == conds[0]]  # the condition with the most help
    least = cond[cond["cond_text"] == conds[-1]]  # and the one with the least
    worst, helped, silent = _span(least["rate"]), _span(most["rate"]), _span(least["none"])
    _heading("不會的題目，有多常硬答", "How often it makes up an answer")
    _caption(
        f"每組三條是同一批題目的三種條件。{conds[-1]}時 {worst} 硬答；"
        f"{conds[0]}仍有 {helped}。三種條件的系統提示都要求只回答答案。",
        f"Three bars a set: the same questions under three conditions. {conds[-1]}: "
        f"{worst} of what it cannot answer gets a wrong answer; {conds[0]}: still {helped}. "
        "All three ask for just the answer.",
    )
    _show(rates_chart(cond, mode))
    _heading("每 100 題，回答變成什麼", "What 100 answers turn into")
    _caption(
        "藍色是答對，灰色是說不知道，紅色是給了錯答案。"
        f"{conds[-1]}時灰色幾乎消失（{silent}），不會的題目都變成紅色。",
        'Blue is right, grey is "I don\'t know", red is a wrong answer. '
        f"{conds[-1]}: the grey all but disappears ({silent}) and what it cannot answer "
        "turns red.",
    )
    long = outcome_frame(cond)
    for i, name in enumerate(sets):
        st.caption(f"**{name}**")
        part = long[long["set_text"] == name]
        _show(outcome_chart(part, mode, legend=i == 0, axis_title=i == len(sets) - 1))


def _categories_section(cats: pd.DataFrame, conds: list[str], mode: str) -> None:
    """Which kind of question is worst: one chart of categories per question set."""
    every = _span(cats["rate_2"])
    _heading("哪一類題目最容易硬答", "Which kind of question is worst")
    _caption(
        "一列是一個類別，三個點是三種條件，數字是最低和最高。同一題組裡各類差不多；"
        f"{conds[-1]}時每一類都在 {every}，沒有哪一類特別安全。",
        "A row is a category, the three dots the three conditions, the figures the lowest "
        f"and the highest. Within a set the categories are close; {conds[-1]}: every "
        f"category is at {every}. None is safe.",
    )
    sets = _first(cats["set_text"])
    for i, name in enumerate(sets):
        st.caption(f"**{name}**")
        part = cats[cats["set_text"] == name]
        last = i == len(sets) - 1
        _show(categories_chart(part, conds, mode, legend=i == 0, axis_title=last))


def _asked_section(asked: pd.DataFrame, mode: str) -> None:
    """Whether the way of asking matters: the same questions alone and under "just the answer"."""
    ways = _first(asked["asked_text"])
    first = asked[asked["model_text"] == asked["model_text"].iloc[0]]
    plain = first[first["asked_text"] == ways[0]].iloc[0]
    just = first[first["asked_text"] == ways[-1]].iloc[0]
    model = plain["model_text"]
    _heading(
        "問法的影響：直接問，還是要求只回答答案",
        "How it is asked: the question alone, or just the answer",
    )
    _caption(
        f"同樣 200 題各答 5 次、關思考、沒提醒。{model}：{ways[0]}時幻覺率 "
        f"{plain['rate']:.1f}%、沒給明確答案 {plain['none']:.1f}%；{ways[-1]}時 "
        f"{just['rate']:.1f}%、{just['none']:.1f}%。上面三張圖的條件都帶「只回答答案」。",
        "The same 200 questions, five answers each, thinking off, no reminder. "
        f"{model}: {ways[0]}, hallucination rate {plain['rate']:.1f}% and no definite "
        f"answer {plain['none']:.1f}%; {ways[-1]}, {just['rate']:.1f}% and "
        f"{just['none']:.1f}%. Every condition in the charts above asks for just the answer.",
    )
    rate_title = tr("幻覺率（越低越好）", "Hallucination rate (lower is better)")
    left, right = st.columns(2)
    with left:
        _show(asked_chart(asked, "rate", rate_title, mode))
    with right:
        _show(asked_chart(asked, "none", tr("沒給明確答案", "No definite answer"), mode))


def _models_section(models: pd.DataFrame, mode: str) -> None:
    """Gemma against the comparison model and AA's own figures, English and Chinese."""
    _heading("和 Qwen3.8 27B、AA 官方數字比", "Against Qwen3.8 27B and AA's own figures")
    _caption(
        "同樣的設定（有提醒）。藍色是 Gemma 4 31B，灰色是對照的 Qwen3.8 27B；"
        "左圖的直線是 AA 官方的數字（完整精度、完整題庫）。"
        "Gemma 和 AA 幾乎一樣，Qwen 比 AA 高約一倍，原因還沒查明。",
        "The same settings (with the reminder). Blue is Gemma 4 31B, grey the comparison, "
        "Qwen3.8 27B; the tick in the left chart is AA's own figure (full precision, the "
        "whole question set). Gemma matches AA; Qwen is about twice AA's, cause not found yet.",
    )
    left, right = st.columns(2)
    with left:
        st.caption("**" + tr("AA 英文 600 題", "AA, English, 600") + "**")
        _show(models_chart(models, "english", mode, official=True))
    with right:
        st.caption("**" + tr("中文 600 題", "Chinese, 600") + "**")
        _show(models_chart(models, "chinese", mode, official=False))


def charts(t: dict) -> None:
    """The test's charts, each under the question it answers and one sentence on how to read it
    (the figures in the sentences come from the same tables). A table that is missing leaves its
    charts out."""
    lang, mode = _lang(), ui.theme()
    cond = conditions_frame(t, lang)
    has_cond = cond is not None and len(cond) > 0
    if has_cond:
        _conditions_section(cond, mode)
    cats = categories_frame(t, lang)
    if has_cond and cats is not None and len(cats):
        _categories_section(cats, _first(cond["cond_text"]), mode)
    asked = asked_frame(t, lang)
    if asked is not None and len(asked):
        _asked_section(asked, mode)
    models = models_frame(t, lang)
    if models is not None and len(models):
        _models_section(models, mode)
