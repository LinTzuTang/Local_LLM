"""Voice agent scenarios: call a made-up business (a drive-thru, a bubble-tea shop, an online shop's
support, an airline, a clinic) and talk to its voice agent, drawn as one mascot that talks, with the
model behind it chosen here (local_llm/voice_scenarios.py; the call runs in the model gateway like
the live voice assistant's, /v1/voice/agent/ws). The panel beside it shows the business's system as
the agent works and checks it against the caller's role card; an LLM can play the caller instead.
"""

import access
import speech_common as sc
import streamlit as st
import ui
import voice_assistant as va
from common import (
    cloud_enabled,
    cloud_hint,
    gateway_url,
    installed_names,
    kept,
    local_or_allowed,
)
from i18n import pick, tr
from voice_panel import ENGINE_LABELS

from local_llm import tts, user_sim, voice_agent, voice_cloud, voice_fish, voice_scenarios

ui.page_header(
    "storefront",
    tr("語音客服情境", "Voice agent scenarios"),
    tr(
        "打電話給一家虛構的店：漢堡店車道點餐、手搖飲電話訂購、網購客服、航班改簽、診所掛號。"
        "照角色卡跟店家的語音代理講話，它會用店家的模擬系統幫你點餐、退貨、改票或掛號（不會真的下單），"
        "旁邊即時顯示系統裡的內容，對照角色卡看有沒有辦成。背後的模型可以換：地端 Gemma 等 Ollama 模型，"
        "或雲端的 Gemini、ElevenLabs，以及 GPU 主機上的 Fish 全雙工，只列實測最好的幾個。",
        "Call a made-up business: a burger drive-thru, a bubble-tea phone order, an online shop's support, "
        "an airline, a clinic. Talk to its voice agent as your role card says; it orders, returns, rebooks "
        "or books for you on the business's mock system (nothing is real), and the panel shows that system "
        "and whether the card's goal is reached. Pick the model behind it: a local Ollama model such as "
        "Gemma, a cloud one (Gemini, ElevenLabs) or Fish full duplex on the GPU machine: only the best of the tests.",
    ),
    eyebrow=tr("多 Agent 場景", "Scenarios"),
)

scenes = voice_scenarios.load()
ids = list(scenes)
st.session_state.setdefault("vs_scene", ids[0])
# the businesses as one rounded tab bar (the pills restyled), the chosen one white
st.html("""<style>
.st-key-vs_tabs [data-testid="stElementContainer"], .st-key-vs_tabs [data-testid="stButtonGroup"] { width: 100% !important; }
.st-key-vs_tabs [data-testid="stButtonGroup"] > div[data-orientation] { display: flex; flex-wrap: wrap; gap: 4px;
  width: 100%; max-width: none !important; padding: 5px; border-radius: 28px;
  background: color-mix(in srgb, var(--st-text-color, #000) 5%, transparent); }
.st-key-vs_tabs button[data-variant="pills"] { flex: 1 1 0 !important; min-width: 130px; max-width: none !important; border: none;
  border-radius: 999px; background: transparent; padding: 10px 14px; color: inherit; opacity: .65; }
.st-key-vs_tabs button[data-variant="pills"] * { max-width: none !important; overflow: visible !important;
  text-overflow: clip !important; white-space: nowrap; }
.st-key-vs_tabs button[data-variant="pills"][data-selected="true"] { opacity: 1; font-weight: 600;
  background: var(--st-background-color, #fff); box-shadow: 0 1px 3px rgba(0, 0, 0, .10); }
</style>""")
with st.container(key="vs_tabs"):
    sid = st.pills(tr("打給哪一家", "Call"), ids, label_visibility="collapsed",
                   format_func=lambda k: f":material/{scenes[k]['mascot']['tab_icon']}: {pick(scenes[k]['name'])}",
                   **kept("vs_scene")) or ids[0]  # fmt: skip
spec = scenes[sid]
url = gateway_url()
status = sc.gateway_status(url)
if status is None:
    st.stop()
asr = next(
    (m for m in (va.DEFAULT_ASR, va.FALLBACK_ASR) if status.get(m, {}).get("installed")), None
)


def first_voice(names: list[str], wanted: tuple[str, ...]) -> str:
    """The first of `names` that starts with one of `wanted` (in that order), else the first name."""
    return next((n for w in wanted for n in names if n.startswith(w)), names[0] if names else "")


# Only the best of the live-voice tests (docs: the voice assistant's 23 lines, 2 rounds): the local cascade with
# Gemma 4 12B (46/46), ElevenLabs Agent (44/46), Gemini Live 2.5 (22/23) and Fish full duplex (40/46, the only one
# that keeps talking through "mm, right"). gpt-realtime (20/23), Nova (simplified Chinese) and the untested
# engines stay on the voice assistant page.
SCENE_CLOUD = ("elevenlabs-agent", "gemini-live-2.5")


def model_choices() -> dict[str, str]:
    """engine|llm -> label: the tested best (above); the cloud ones while the top bar's switch is on, Fish
    while it runs or where it can be started (the GPU machine)."""
    out = {}
    if asr and voice_agent.DEFAULT_LLM in installed_names():
        out[f"cascade|{voice_agent.DEFAULT_LLM}"] = tr(
            "地端串接・Gemma 4 12B（辨識→模型→語音）",
            "Local cascade · Gemma 4 12B (ASR → model → voice)",
        )
    for e in SCENE_CLOUD:
        if cloud_enabled() and voice_cloud.available(e):
            out[f"{e}|"] = tr(*ENGINE_LABELS.get(e, (e, e)))
    if voice_fish.running() or voice_fish.launchable():
        out["fish-realtime1|"] = tr(*ENGINE_LABELS["fish-realtime1"])
    return out


def fish_gate() -> None:
    """Fish holds most of the GPU, so it runs only on demand: its state, Start / Stop for an admin, and
    st.stop() until it is up."""
    state = (
        voice_fish.control("status")
        if voice_fish.launchable()
        else ("up" if voice_fish.running() else "down")
    )
    admin = access.is_admin()
    if state == "up":
        if admin and voice_fish.launchable() and st.button(tr("關閉 Fish（把顯示卡還給評測）", "Stop Fish (give the card back)"),
                                                          icon=":material/power_settings_new:"):  # fmt: skip
            st.toast(voice_fish.control("down"))
        return
    if state == "starting":
        st.info(tr("Fish 正在 GPU 主機上啟動，約 5–10 分鐘；好了重新整理這頁就能打。",
                   "Fish is starting on the GPU machine (5–10 minutes); reload the page when it is up."),
                icon=":material/hourglass_top:")  # fmt: skip
        st.stop()
    st.info(tr("Fish 全雙工要先在 GPU 主機開起來：會佔掉顯示卡約八成，開著時評測會排隊等，"
               "20 分鐘沒人打就自動關。聲音用 ElevenLabs，會用到平台的 ElevenLabs 點數。",
               "Fish full duplex has to be started on the GPU machine first: it takes about 80% of the card, "
               "the evaluations wait while it is on, and it stops after 20 minutes without a call. Its voice is "
               "ElevenLabs, on the platform's ElevenLabs credits."), icon=":material/memory:")  # fmt: skip
    if not admin:
        st.caption(tr("只有管理者能啟動。", "Only an admin can start it."))
    elif not voice_fish.launchable():
        st.caption(
            tr(
                "這台機器不能啟動 Fish（只在 GPU 主機）。",
                "Fish cannot be started on this machine (GPU machine only).",
            )
        )
    elif st.button(tr("啟動 Fish", "Start Fish"), icon=":material/play_arrow:", type="primary"):
        answer = voice_fish.control("up")
        if answer.startswith("busy"):
            st.warning(
                tr("顯示卡正在跑評測，現在不能開（", "The card is busy with an evaluation (")
                + answer
                + "）"
            )
        else:
            st.rerun()
    st.stop()


choices = model_choices()
if not choices:
    st.warning(tr("沒有可用的模型：地端要有串流辨識模型和 Gemma 4 12B，或打開右上角的「雲端模型」。",
                  "No model to use: the local path needs a streaming ASR and Gemma 4 12B, or turn on "
                  "Cloud models at the top right."))  # fmt: skip
    st.stop()
default = f"cascade|{voice_agent.DEFAULT_LLM}"
st.session_state.setdefault("vs_model", default if default in choices else next(iter(choices)))
if st.session_state.vs_model not in choices:
    st.session_state.vs_model = next(iter(choices))
pick_model, pick_voice, pick_caller = st.columns([3, 2, 2])
with pick_model:
    key = st.selectbox(
        tr(
            "背後的模型（只列語音助理實測最好的幾個）",
            "The model behind it (the best of the voice assistant tests)",
        ),
        list(choices),
        format_func=choices.get,
        **kept("vs_model"),
    )
engine, llm = key.split("|", 1)
voices = [v["name"] for v in tts.voices(("zh_TW", "zh_CN")) if local_or_allowed(v)]
with pick_voice:
    if engine == "cascade" and voices:
        wanted = (va.ASSISTANT_VOICE_TW, va.ASSISTANT_VOICE_FALLBACK, va.ASSISTANT_VOICE)
        st.session_state.setdefault("vs_voice", first_voice(voices, wanted))
        voice = st.selectbox(tr("店員的聲音", "The agent's voice"), voices, **kept("vs_voice"))
    elif engine != "cascade":
        info = voice_cloud.ENGINES[engine]
        llm, voice = info["name"], info["voice"]
        st.caption(tr(f"聲音：模型自己的（{voice}）。" + ("錄音會上傳到雲端。" if info["cloud"] else ""),
                      f"Voice: the model's own ({voice})." + (" The audio goes to the cloud." if info["cloud"] else "")))  # fmt: skip
if not cloud_enabled():
    cloud_hint("語音模型（Gemini、ElevenLabs）", "speech models (Gemini, ElevenLabs)")
if engine == "cascade" and not voices:  # a server without local voices (GCP: cloud ones only)
    st.warning(tr("這台機器沒有本機的語音合成；打開右上角的「雲端模型」就能用雲端聲音（Azure、Google、ElevenLabs）。",
                  "This machine has no local voice; turn on Cloud models at the top right to use a cloud "
                  "voice (Azure, Google, ElevenLabs)."), icon=":material/record_voice_over:")  # fmt: skip
    st.stop()
if engine == "fish-realtime1":
    fish_gate()

user_voices = [
    v["name"] for v in tts.voices(("zh_TW", "zh_CN"), neural="all") if local_or_allowed(v)
]
# the AI caller speaks with another voice than the agent's, so the two sides can be told apart; a cloud
# ElevenLabs voice first when allowed (the local cloned voices drift from line to line)
caller_voices = [v for v in user_voices if v != voice]
CALLER_WANTED = ("ElevenLabs Anna Su", "ElevenLabs", va.USER_VOICE_TW, "Tingting", "Kokoro")
if st.session_state.get("vs_caller") not in caller_voices:
    st.session_state.vs_caller = first_voice(caller_voices, CALLER_WANTED)
with pick_caller:
    caller = st.selectbox(
        tr("AI 顧客的聲音", "The AI caller's voice"), caller_voices, **kept("vs_caller")
    )
sim = {"goal": voice_scenarios.role_card(sid), "voice": caller, "lang": "zh", "max_turns": 8}
labels = (
    va.labels()
    | va.scene_labels()
    | {
        "mic": tr("開始通話", "Call"),
        "demo": tr("讓 AI 扮顧客打一通", "Let an AI make the call"),
        "stop": tr("掛斷", "Hang up"),
        "demo_step": tr("AI 顧客第", "AI caller, line"),
        "sim_thinking": tr("AI 顧客想下一句…", "The AI caller is thinking…"),
        "done": tr("通話結束，紀錄已存到「執行紀錄」。", "Call ended; saved to History."),
        "idle": tr(
            "按「開始通話」用麥克風跟店員說話，或讓 AI 扮顧客打一通。",
            "Press Call to talk with the microphone, or let an AI make the call.",
        ),
    }
)
result = va.component()(
    key="lal_voice_scene",
    data={
        "key": "lal_voice_scene",
        "ws_url": va.ws_url(url),
        "view": "character",
        "mascot": spec["mascot"] | {"name": f"{spec['mascot']['name']}・{spec['business']}"},
        "scene": voice_scenarios.Session(sid).view(),
        "role": {
            "icon": spec["mascot"]["tab_icon"],
            "title": f"{pick(spec['name'])}・{spec['business']}",
            "text": voice_scenarios.role_card(sid),
            "marks": spec.get("marks", []),
        },
        "params": {
            "asr": asr or "",
            "llm": llm,
            "voice": voice,
            "rate": 0,
            "net": True,
            "barge": True,
            "engine": engine,
            "captions": True,
            "hear": False,
            "scenario": sid,
        },  # fmt: skip
        "labels": labels,
        "demo": va.demo_payload([]) | {"sim": sim},
    },
    on_session_change=lambda: None,
)
payload = getattr(result, "session", None) if result is not None else None
if payload and payload.get("id") != st.session_state.get("vs_saved_id"):
    st.session_state.vs_saved_id = payload.get("id")
    va.save(payload)  # shown in History like the voice assistant's sessions
st.caption(tr(f"「讓 AI 扮顧客」：由 LLM（{user_sim.MODEL}）照角色卡扮顧客，用「{caller}」的聲音說話。"
              "店家、菜單、訂單、航班和門診都是虛構的。",
              f"Let an AI make the call: an LLM plays the caller from the role card, speaking with {caller}. "
              "Every business, menu, order, flight and clinic here is made up."))  # fmt: skip
