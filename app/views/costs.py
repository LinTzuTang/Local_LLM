"""Cloud costs: what a cloud model or service costs per use, worked out from the usage we measured in
our own tests (data/lab/cloud_costs.json, written by scripts/llm_eval/export_costs.py), the official
list prices it rests on, and the GPU machine's hourly price for comparison. Reached from the menu and
from the link beside the "Cloud" switch at the top right. Only list prices and per-use estimates are
shown here; what we actually spent stays in the internal report.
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
        "用雲端模型或服務要花多少錢：依我們實測的用量，換算成每次使用的費用，並列出官方單價與"
        "地端 GPU 主機的每小時費用。打開右上角「雲端模型」後選的模型，就是照這些價格計費。",
        "What a cloud model or service costs: the usage we measured in our tests turned into a cost "
        "per use, with the official list prices and the local GPU machine's hourly price beside them. "
        "Models picked after turning on Cloud (top right) are billed at these prices.",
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


for i, sec in enumerate(cat["sections"], start=1):
    ui.section(f"{i:02d}", pick(sec["title"]), pick(sec.get("aside", {"zh": "", "en": ""})))
    if sec.get("intro"):
        st.markdown(pick(sec["intro"]))
    cols = pick(sec["columns"])
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = []
    for row in sec["rows"]:
        cells = pick(row)
        tds = [
            f'<td class="{"key" if j == 0 else ("cloud" if row.get("where") == "cloud" and j == 1 else "")}">'
            f"{cell(c, row.get('url', '') if j == len(cells) - 1 else '')}</td>"
            for j, c in enumerate(cells)
        ]
        body.append(f"<tr>{''.join(tds)}</tr>")
    st.markdown(ui.table(head, body, tuple(sec.get("widths", ()))), unsafe_allow_html=True)
    if sec.get("note"):
        st.caption(pick(sec["note"]))

st.caption(
    tr(f"價格查於 {cat['checked']}；", f"Prices checked on {cat['checked']}; ")
    + pick(cat["footer"])
)
