"""Local Agent Lab: uv run streamlit run app/main.py"""

from pathlib import Path

import access
import common
import i18n
import jobs
import model_news
import streamlit as st
import theme_switch
import ui
from i18n import tr

from local_llm import request_user

st.set_page_config(page_title="Local Agent Lab", page_icon=":material/science:", layout="wide")
st.logo(str(Path(__file__).parent / "static" / f"logo_{ui.theme()}.svg"), size="large")
ui.inject_css()

i18n.current()
model_news.start_background()  # weekly look for models the catalog does not list yet

# Shared behind the login proxy (LOCAL_LLM_AUTH=1): only the admin sees the coding agent.
who = access.viewer()
request_user.set_user(who and who["user"])  # tags this run's model requests for the request log
request_user.install(common.ollama_url())  # every library's requests to Ollama, not only chat's
if who is None:
    st.error(
        tr(
            "無法確認登入身分，請從平台的 HTTPS 網址重新登入。",
            "Could not tell who you are; sign in again through the platform's HTTPS address.",
        )
    )
    st.stop()


def page(path: str, zh: str, en: str, icon: str, **kw) -> st.Page:
    return st.Page(path, title=tr(zh, en), icon=icon, **kw)


pages = {
    # Pages outside a section show as plain links, always before the section menus.
    "": [
        page("views/home.py", "首頁", "Home", ":material/home:", default=True),
        page("views/history.py", "執行紀錄", "Run history", ":material/history:"),
    ],
    tr("模型", "Models"): [
        page("views/scores.py", "評測分數", "Scores", ":material/leaderboard:"),
        page("views/models.py", "模型庫", "Model library", ":material/apps:"),
        page("views/llm.py", "語言模型比較", "Language models", ":material/balance:"),
        page("views/speech.py", "語音模型比較", "Compare speech models", ":material/graphic_eq:"),
        # views/moe.py (MoE vs dense results and runs) is off the menu for now (2026-11-05); its
        # data stays in data/lab/moe_benchmark.json. Add this line back to show it again:
        # page("views/moe.py", "MoE vs Dense", "MoE vs dense", ":material/account_tree:"),
        page("views/media.py", "其他模型比較", "Other models", ":material/category:"),
        page(
            "views/elevenlabs.py",
            "ElevenLabs（雲端）",
            "ElevenLabs (cloud)",
            ":material/record_voice_over:",
        ),
        page("views/datasets.py", "測試資料集", "Test sets", ":material/dataset:"),
        costs_page := page("views/costs.py", "雲端費用", "Cloud costs", ":material/payments:"),
    ],
    "Agents": [
        page("views/agent.py", "Agent 工作室", "Agent studio", ":material/smart_toy:"),
        page("views/agents_overview.py", "Agents 一覽", "All agents", ":material/groups:"),
        page("views/agent_compare.py", "多 Agent 比較", "Compare agents", ":material/compare:"),
        page("views/tools.py", "工具與技能", "Tools & skills", ":material/build:"),
        page("views/company.py", "公司資料庫", "Company database", ":material/database:"),
    ],
    tr("多 Agent 場景", "Scenarios"): [
        page("views/scenarios.py", "場景展示", "Scenario gallery", ":material/hub:"),
        page(
            "views/voice_assistant.py",
            "即時語音助理",
            "Live voice assistant",
            ":material/support_agent:",
        ),
        page(
            "views/voice_scenes.py",
            "語音客服情境",
            "Voice agent scenarios",
            ":material/storefront:",
        ),
        page("views/knowledge.py", "知識庫 RAG", "Knowledge base", ":material/library_books:"),
    ],
    tr("總控", "Control"): [
        page("views/control.py", "總控 Coding Agent", "Coding agent", ":material/terminal:"),
    ],
    # views/roadmap.py (adoption roadmap) is off the menu for now (2026-11-12). Add it back with:
    # page("views/roadmap.py", "導入路線圖", "Adoption roadmap", ":material/map:"),
}
if who["role"] != "admin":
    pages.pop(tr("總控", "Control"))
current = st.navigation(pages, position="top")

# Top-right corner of every page: background tasks and the language switch (and, when shared,
# who is signed in). A right-aligned row where each control keeps its own width, so no label is
# cut or wrapped when the page is narrow (a sidebar, a small window); it wraps to a second line
# instead.
with st.container(
    key="lab_topbar", horizontal=True, horizontal_alignment="right", vertical_alignment="center"
):
    if who["user"]:
        with st.popover(who["user"], icon=":material/account_circle:"):
            st.caption(tr("管理者", "Admin") if who["role"] == "admin" else tr("使用者", "User"))
            # Both are pages of the login service (auth_server.py): the password never
            # passes through the platform itself.
            st.markdown(f"[{tr('修改密碼', 'Change password')}](/auth/password)")
            st.markdown(f"[{tr('登出', 'Sign out')}](/auth/logout)")
    common.cloud_switch()
    # 12-03 (user): beside the cloud switch, a way to what cloud models cost
    st.page_link(costs_page, label=tr("費用", "Costs"), icon=":material/payments:")
    jobs.header_popover()
    theme_switch.switch()
    i18n.switch()
current.run()
