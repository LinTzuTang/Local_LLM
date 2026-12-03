"""Cloud costs: the list prices of the cloud models, search services, speech services, plans and the
GPU machine, then a few scenarios priced with different models (how each was estimated behind a
click), from data/lab/cloud_costs.json (written by scripts/llm_eval/export_costs.py from the usage
measured in our tests). Reached from the menu and from the link beside the "Cloud" switch at the top
right. What we actually spent stays in the internal report.
"""

import html
import json
from pathlib import Path

import streamlit as st
import ui
from i18n import pick, tr

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "data" / "lab" / "cloud_costs.json"

ui.page_header(
    "payments",
    tr("雲端費用", "Cloud costs"),
    tr(
        "雲端模型、搜尋服務、語音服務與訂閱的官方價格，以及地端 GPU 主機的費用；最後用幾個情境，"
        "估算同一件事換不同模型每月大概多少錢。打開右上角「雲端模型」後選的模型，就是照這些價格計費。",
        "Official prices of cloud models, search services, speech services and plans, and what the "
        "local GPU machine costs; then a few scenarios estimating the same job with different models "
        "per month. Models picked after turning on Cloud (top right) are billed at these prices.",
    ),
    eyebrow=tr("模型", "Models"),
)


@st.cache_data
def catalog(mtime: float) -> dict:
    return json.loads(CATALOG.read_text())


if not CATALOG.exists():
    st.warning(tr("找不到 data/lab/cloud_costs.json。", "data/lab/cloud_costs.json is missing."))
    st.stop()
cat = catalog(CATALOG.stat().st_mtime)


def cell(text: str, url: str = "") -> str:
    body = html.escape(str(text))
    if url:
        body = f'<a href="{html.escape(url)}" target="_blank" rel="noopener">{body}</a>'
    return body


def draw(sec: dict, link_last: bool) -> None:
    """One table: the first column names the row; the second is coloured local or cloud; the last
    links to the source when the row has one."""
    head = "".join(f"<th>{html.escape(c)}</th>" for c in pick(sec["columns"]))
    body = []
    for row in sec["rows"]:
        cells = pick(row)
        where = row.get("where", "")
        tds = [
            f'<td class="{"key" if j == 0 else (where if j == 1 else "")}">'
            f"{cell(c, row.get('url', '') if link_last and j == len(cells) - 1 else '')}</td>"
            for j, c in enumerate(cells)
        ]
        body.append(f"<tr>{''.join(tds)}</tr>")
    st.markdown(ui.table(head, body, tuple(sec.get("widths", ()))), unsafe_allow_html=True)


n = 0
for n, sec in enumerate(cat["sections"], start=1):
    ui.section(f"{n:02d}", pick(sec["title"]), pick(sec.get("aside", {"zh": "", "en": ""})))
    draw(sec, link_last=True)
    if sec.get("note"):
        st.caption(pick(sec["note"]))

ui.section(f"{n + 1:02d}", pick(cat["scenarios_title"]), pick(cat["scenarios_aside"]))
for sc in cat["scenarios"]:
    with st.container(border=True):
        st.markdown(f"#### {pick(sc['title'])}")
        st.caption(pick(sc["intro"]))
        draw(sc, link_last=False)
        with st.expander(tr("怎麼估的", "How this was estimated"), icon=":material/calculate:"):
            st.markdown(pick(sc["how"]))

st.caption(
    tr(f"價格查於 {cat['checked']}；", f"Prices checked on {cat['checked']}; ")
    + pick(cat["footer"])
)
