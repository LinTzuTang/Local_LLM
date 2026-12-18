"""Voice agent scenarios: call a made-up business (a drive-thru, a bubble-tea shop, an online shop's
support, an airline, a clinic) and talk to its voice agent, drawn as one mascot that talks, with the
model behind it chosen here (local_llm/voice_scenarios.py; the call runs in the model gateway like
the live voice assistant's, /v1/voice/agent/ws). The panel beside it shows the business's system as
the agent works and checks it against the caller's role card; an LLM can play the caller instead.
"""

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
    model_options,
)
from i18n import pick, tr
from voice_panel import ENGINE_LABELS, engine_choices

from local_llm import tts, user_sim, voice_agent, voice_cloud, voice_scenarios

ui.page_header(
    "storefront",
    tr("語音客服情境", "Voice agent scenarios"),
    tr(
        "打電話給一家虛構的店：漢堡店車道點餐、手搖飲電話訂購、網購客服、航班改簽、診所掛號。"
        "照角色卡跟店家的語音代理講話，它會用店家的模擬系統幫你點餐、退貨、改票或掛號（不會真的下單），"
        "旁邊即時顯示系統裡的內容，對照角色卡看有沒有辦成。背後的模型可以換：地端 Gemma 等 Ollama 模型，"
        "或雲端的 gpt-realtime、Gemini、ElevenLabs 等。",
        "Call a made-up business: a burger drive-thru, a bubble-tea phone order, an online shop's support, "
        "an airline, a clinic. Talk to its voice agent as your role card says; it orders, returns, rebooks "
        "or books for you on the business's mock system (nothing is real), and the panel shows that system "
        "and whether the card's goal is reached. Pick the model behind it: a local Ollama model such as "
        "Gemma, or a cloud one such as gpt-realtime, Gemini or ElevenLabs.",
    ),
    eyebrow=tr("多 Agent 場景", "Scenarios"),
)

scenes = voice_scenarios.load()
ids = list(scenes)
st.session_state.setdefault("vs_scene", ids[0])
sid = st.pills(tr("打給哪一家", "Call"), ids, format_func=lambda k: f"{scenes[k]['mascot']['icon']} {pick(scenes[k]['name'])}",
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


def model_choices() -> dict[str, str]:
    """engine|llm -> label: the cascade with every installed chat model (the tested ones first), then
    the cloud engines (top bar's switch) and Fish full duplex (while it runs)."""
    installed = set(installed_names())
    tested = [m for m in voice_agent.CANDIDATE_LLMS if m in installed]
    llms = tested + [m for m in model_options(include_catalog=False) if m not in tested]
    out = (
        {
            f"cascade|{m}": tr(f"地端・{m}（辨識→模型→語音）", f"Local · {m} (ASR → model → voice)")
            for m in llms
        }
        if asr
        else {}
    )
    for e in engine_choices(scenario=sid):
        if e != "cascade":
            out[f"{e}|"] = tr(*ENGINE_LABELS.get(e, (e, e)))
    return out


left, right = st.columns([1.2, 1], gap="large")
with left:
    st.markdown(f"#### {spec['mascot']['icon']} {spec['business']}・{pick(spec['name'])}")
    st.info(
        f"**{tr('你的角色', 'Your part')}**：{voice_scenarios.role_card(sid)}",
        icon=":material/badge:",
    )
with right:
    choices = model_choices()
    if not choices:
        st.warning(tr("沒有可用的模型：地端要有串流辨識模型和 Ollama 模型，或打開右上角的「雲端模型」。",
                      "No model to use: the local path needs a streaming ASR and an Ollama model, or turn on "
                      "Cloud models at the top right."))  # fmt: skip
        st.stop()
    default = f"cascade|{voice_agent.DEFAULT_LLM}"
    st.session_state.setdefault("vs_model", default if default in choices else next(iter(choices)))
    if st.session_state.vs_model not in choices:
        st.session_state.vs_model = next(iter(choices))
    key = st.selectbox(
        tr("背後的模型", "The model behind it"),
        list(choices),
        format_func=choices.get,
        **kept("vs_model"),
    )
    engine, llm = key.split("|", 1)
    voices = [v["name"] for v in tts.voices(("zh_TW", "zh_CN")) if local_or_allowed(v)]
    if engine == "cascade" and not voices:  # a server without local voices (GCP: cloud ones only)
        st.warning(tr("這台機器沒有本機的語音合成；打開右上角的「雲端模型」就能用雲端聲音（Azure、Google、ElevenLabs）。",
                      "This machine has no local voice; turn on Cloud models at the top right to use a cloud "
                      "voice (Azure, Google, ElevenLabs)."), icon=":material/record_voice_over:")  # fmt: skip
        st.stop()
    if engine == "cascade":
        wanted = (va.ASSISTANT_VOICE_TW, va.ASSISTANT_VOICE_FALLBACK, va.ASSISTANT_VOICE)
        st.session_state.setdefault("vs_voice", first_voice(voices, wanted))
        voice = st.selectbox(
            tr("店員的聲音", "The agent's voice"), voices or [""], **kept("vs_voice")
        )
    else:
        info = voice_cloud.ENGINES[engine]
        llm, voice = info["name"], info["voice"]
        st.caption(tr(f"聲音：模型自己的（{voice}）。" + ("錄音會上傳到雲端。" if info["cloud"] else ""),
                      f"Voice: the model's own ({voice})." + (" The audio goes to the cloud." if info["cloud"] else "")))  # fmt: skip
    if not cloud_enabled():
        cloud_hint(
            "語音模型（gpt-realtime、Gemini、ElevenLabs）",
            "speech models (gpt-realtime, Gemini, ElevenLabs)",
        )

user_voices = [
    v["name"] for v in tts.voices(("zh_TW", "zh_CN"), neural="all") if local_or_allowed(v)
]
# the AI caller speaks with another voice than the agent's, so the two sides can be told apart
caller = first_voice([v for v in user_voices if v != voice], (va.USER_VOICE_TW, "Tingting", "Kokoro"))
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
