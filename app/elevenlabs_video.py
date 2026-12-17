"""The ElevenLabs page's "做影片" tab (12-16): a topic -> a storyboard written by the local Gemma 4
31B (editable) -> a finished video with narration, music and subtitles (local_llm/video_maker.py).
Making it runs as a background job, so switching pages does not stop it."""

import tempfile

import elevenlabs_samples as samples
import jobs
import pandas as pd
import streamlit as st
from common import ollama_url
from elevenlabs_tabs import picture_source
from elevenlabs_ui import api, voice_pick
from i18n import tr

from local_llm import elevenlabs as el
from local_llm import elevenlabs_create as ec
from local_llm import ollama_admin
from local_llm import video_maker as vm

PAGE = "views/elevenlabs.py"
MODES = {"scenes": ("多鏡頭短片", "Short film"), "presenter": ("人物講解", "Presenter video")}
KINDS = {"scene": ("畫面", "Scene"), "presenter": ("講者", "Presenter")}
TOPIC = "介紹台灣夜市：熱騰騰的小吃、排隊的人潮和夜晚熱鬧的氣氛"


def gemma_ready() -> bool:
    try:
        return vm.PLAN_MODEL in ollama_admin.installed_names(ollama_url())
    except Exception:  # Ollama not running (the GPU machine is off)
        return False


def new_plan(storyboard: dict) -> None:
    """Keep a storyboard; a new editor key so the table shows it instead of the last edits."""
    st.session_state["el_mv_ver"] = st.session_state.get("el_mv_ver", 0) + 1
    st.session_state["el_mv_plan"] = storyboard
    for k in ("title", "style", "music"):
        st.session_state[f"el_mv_{k}"] = storyboard.get(k, "")


def storyboard_input(mode: str) -> dict | None:
    topic = st.text_area(tr("主題", "Topic"), TOPIC, key="el_mv_topic", height=80)
    c1, c2 = st.columns(2)
    seconds = c1.slider(tr("長度（秒）", "Length (s)"), vm.MIN_S, vm.MAX_S, 30, step=2, key="el_mv_len")
    cutaways = 0
    if mode == "presenter":
        cutaways = c2.number_input(tr("中間穿插幾段畫面", "Cutaway scenes"), 0, 3, 1, key="el_mv_cut")
    ready = gemma_ready()
    b1, b2 = st.columns(2)
    if b1.button(tr("用 Gemma 4 31B 寫分鏡", "Write it with Gemma 4 31B"), icon=":material/edit_note:",
                 key="el_mv_plan_go", disabled=not ready or not topic.strip(), width="stretch"):  # fmt: skip
        with st.spinner(tr("Gemma 4 31B 寫分鏡中（約半分鐘）…", "Gemma 4 31B is writing (about 30 s)…")):
            try:
                new_plan(vm.plan(topic, seconds, mode, cutaways, base_url=ollama_url()))
            except Exception as exc:
                st.error(tr(f"寫分鏡失敗：{exc}", f"Could not write it: {exc}"), icon=":material/error:")
    if b2.button(tr("自己寫（空白分鏡）", "Write it myself"), icon=":material/edit:", key="el_mv_blank",
                 width="stretch"):  # fmt: skip
        new_plan({"title": topic[:20], "style": "", "music": "",
                  "segments": [{"kind": k, "line": "", "visual": ""} for k in vm.kinds_for(mode, seconds, cutaways)]})  # fmt: skip
    if not ready:
        st.caption(tr("地端的 Gemma 4 31B 現在連不到（GPU 機沒開時會這樣），可以先自己寫分鏡。",
                      "The local Gemma 4 31B is not reachable now (the GPU machine is off); write it yourself."))  # fmt: skip
    sb = st.session_state.get("el_mv_plan")
    if not sb:
        return None
    st.markdown(tr("**分鏡**（可以直接改；畫面描述用英文較準）", "**Storyboard** (edit freely)"))
    c1, c2, c3 = st.columns(3)
    title = c1.text_input(tr("標題", "Title"), key="el_mv_title")
    style = c2.text_input(tr("共同畫面風格（英文）", "Shared visual style"), key="el_mv_style")
    music = c3.text_input(tr("配樂描述（英文）", "Music"), key="el_mv_music")
    table = st.data_editor(pd.DataFrame(sb["segments"], columns=["kind", "line", "visual"]), num_rows="dynamic",
                           width="stretch", key=f"el_mv_table_{st.session_state.get('el_mv_ver', 0)}",
                           column_config={
                               "kind": st.column_config.SelectboxColumn(tr("類型", "Kind"), options=list(KINDS),
                                                                        format_func=lambda k: tr(*KINDS[k]), required=True),
                               "line": st.column_config.TextColumn(tr("旁白（中文）", "Narration"), width="large"),
                               "visual": st.column_config.TextColumn(tr("畫面描述（英文，畫面段才要）", "Visual (scenes only)"),
                                                                     width="large")})  # fmt: skip
    segments = [{"kind": r.kind or "scene", "line": str(r.line or "").strip(), "visual": str(r.visual or "").strip()}
                for r in table.itertuples()]  # fmt: skip
    return {"title": title, "style": style, "music": music, "segments": segments}


def tab_make_video() -> None:
    st.caption(tr("輸入主題，地端 Gemma 4 31B 寫分鏡（可改），ElevenLabs 做每段畫面、旁白、說話照片和配樂，"
                  "最後加上字幕接成一支 MP4。畫面每段 4–8 秒（Veo 3.1），講者段最長 60 秒。",
                  "A topic becomes a storyboard (local Gemma 4 31B, editable); ElevenLabs makes each scene, the "
                  "narration, the talking photo and the music; subtitles go on and it all joins into one MP4."))  # fmt: skip
    samples.price("make_scenes")
    samples.price("make_presenter")
    samples.show("make_scenes", "make_presenter")
    mode = st.segmented_control(tr("影片類型", "Kind"), list(MODES), format_func=lambda m: tr(*MODES[m]),
                                default="scenes", key="el_mv_mode") or "scenes"  # fmt: skip
    sb = storyboard_input(mode)
    if not sb:
        show_job()
        return
    presenters = any(s["kind"] == "presenter" for s in sb["segments"])
    st.markdown(tr("**怎麼做**", "**Settings**"))
    c1, c2 = st.columns(2)
    with c1:
        voice = voice_pick("el_mv_voice", tr("旁白聲音", "Narrator"))
    tts = c2.selectbox(tr("語音模型", "Speech model"), list(el.TTS_MODELS), key="el_mv_tts",
                       format_func=lambda m: tr(*el.TTS_MODELS[m]))  # fmt: skip
    c1, c2, c3, c4 = st.columns(4)
    video_model = c1.selectbox(tr("畫面模型", "Scene model"), list(ec.VIDEO_MODELS), key="el_mv_vmodel",
                               format_func=lambda m: tr(*ec.VIDEO_MODELS[m]).split("：")[0].split(":")[0])  # fmt: skip
    aspect = c2.selectbox(tr("長寬比", "Aspect"), list(vm.SIZES), key="el_mv_aspect")
    music = c3.toggle(tr("配樂", "Music"), True, key="el_mv_music_on")
    subs = c4.toggle(tr("字幕", "Subtitles"), True, key="el_mv_subs")
    picture = None
    if presenters:
        st.markdown(tr("**講者照片**（正面、臉清楚）", "**Presenter picture** (facing the camera)"))
        picture = picture_source("el_mv_pic")
    refs = []
    if st.toggle(tr("用一張參考圖統一畫面風格（每段畫面會固定 8 秒）", "One picture sets the look (every scene is then 8 s)"),
                 False, key="el_mv_ref_on"):  # fmt: skip
        ref = picture_source("el_mv_ref")
        refs = [ref] if ref else []
    est = vm.estimate(sb, bool(refs), video_model)
    cost = (tr(f"約 {est['credits']:,.0f} 點", f"about {est['credits']:,.0f} credits") if est["credits"]
            else tr("這個畫面模型的點數還沒實測", "this scene model's price is not measured"))  # fmt: skip
    st.info(tr(f"預估：影片約 {est['seconds']} 秒（畫面 {est['scene_s']} 秒、講者 {est['presenter_s']} 秒），{cost}。"
               "Veo 3.1 Fast 每秒 606 點、說話照片每秒約 393 點（12-10、12-16 用量明細），旁白和配樂另外只要幾百點。"
               "實際長度看旁白念多久；一支 30 秒的片大約做 3–6 分鐘。",
               f"Estimate: about {est['seconds']} s ({est['scene_s']} s scenes, {est['presenter_s']} s presenter), {cost}. "
               "Veo 3.1 Fast costs 606 credits a second, a talking photo about 393 (usage breakdown 12-10, 12-16); "
               "narration and music add a few hundred."), icon=":material/payments:")  # fmt: skip
    problems = vm.check_plan(sb, picture is not None)
    if problems:
        shown = problems[:6] + ([tr(f"還有 {len(problems) - 6} 項", f"{len(problems) - 6} more")] if len(problems) > 6 else [])
        st.warning(tr("還不能開始：", "Not ready yet:") + "\n- " + "\n- ".join(shown), icon=":material/warning:")
    api("POST /v1/text-to-speech → POST /v1/flows/video ×N → POST /v1/music/video-to-music → ffmpeg")
    job = jobs.get(st.session_state.get("el_mv_job"))
    busy = bool(job and job.running)
    if st.button(tr("開始製作", "Make the video"), type="primary", icon=":material/movie_edit:", key="el_mv_go",
                 disabled=bool(problems) or busy or not voice):  # fmt: skip
        kwargs = {"voice": voice, "tts_model": tts, "aspect": aspect, "video_model": video_model,
                  "picture": picture, "refs": refs, "music": music, "subtitles": subs,
                  "workdir": tempfile.mkdtemp(prefix="el_video_"), "ids": {}}  # fmt: skip
        launch(sb, kwargs)
    show_job()


def launch(storyboard: dict, kwargs: dict) -> None:
    title = storyboard["title"] or tr("影片", "Video")
    job = jobs.Job("el_video", tr(f"做影片：{title}", f"Video: {title}"), PAGE,
                   state={"plan": storyboard, "kwargs": kwargs})  # fmt: skip
    jobs.start(job, lambda j: work(j, storyboard, kwargs))
    st.session_state["el_mv_job"] = job.id
    st.rerun()


def work(job: jobs.Job, storyboard: dict, kwargs: dict) -> None:
    def report(text: str, frac: float) -> None:
        job.detail, job.progress = text, frac

    try:
        job.state["out"] = vm.make(storyboard, report=report, cancelled=job.cancel.is_set, **kwargs)
    except vm.Cancelled:
        job.status = "cancelled"


@st.fragment(run_every=2)
def running(job: jobs.Job) -> None:
    if not job.running:
        st.rerun()
    st.progress(min(max(job.progress or 0.0, 0.0), 1.0), text=f"{job.detail} · {job.elapsed():.0f}s")
    if st.button(tr("停止", "Stop"), icon=":material/stop:", key="el_mv_stop"):
        job.cancel.set()
        st.caption(tr("已送出的畫面還是會在 ElevenLabs 做完並扣點。", "Clips already sent still finish and are charged."))


def show_job() -> None:
    job = jobs.get(st.session_state.get("el_mv_job"))
    if not job:
        return
    if job.running:
        running(job)
        return
    if job.status == "error":
        st.error(job.error, icon=":material/error:")
        kwargs = job.state.get("kwargs") or {}
        if kwargs.get("ids"):
            st.caption(tr(f"已經送出的 {len(kwargs['ids'])} 段畫面已經扣點，接著做會直接拿它們的結果，不會重做。",
                          f"The {len(kwargs['ids'])} clips already sent are paid for; continuing picks them up instead of making them again."))  # fmt: skip
        if st.button(tr("接著做", "Continue"), icon=":material/replay:", key="el_mv_retry"):
            launch(job.state["plan"], kwargs)
        return
    if job.status == "cancelled":
        st.info(tr("已停止。", "Stopped."), icon=":material/stop_circle:")
        return
    out = job.state.get("out")
    if not out:
        return
    st.success(tr(f"完成：{out['seconds']} 秒的影片，花了 {out['minutes']} 分鐘", f"Done: {out['seconds']} s, made in {out['minutes']} min"),
               icon=":material/check_circle:")  # fmt: skip
    st.columns([3, 2] if out.get("aspect") != "9:16" else [1, 2])[0].video(out["video"])
    if not out["subtitles"]:
        st.caption(tr("這台機器找不到中文字型，影片沒有燒字幕；字幕檔可以下載。", "No Chinese font here: subtitles are in the file below only."))
    c1, c2 = st.columns(2)
    c1.download_button(tr("下載影片（MP4）", "Download the video"), out["video"], "video.mp4", "video/mp4",
                       icon=":material/download:", key="el_mv_dl")  # fmt: skip
    c2.download_button(tr("下載字幕（SRT）", "Download subtitles"), out["srt"], "video.srt", "text/plain",
                       icon=":material/subtitles:", key="el_mv_srt")  # fmt: skip
    with st.expander(tr("每一段", "Segments")):
        rows = [{tr("類型", "Kind"): tr(*KINDS[s["kind"]]), tr("旁白", "Narration"): s["line"],
                 tr("旁白秒數", "Said (s)"): s["said_s"], tr("片段秒數", "Length (s)"): s["length_s"]}
                for s in out["segments"]]  # fmt: skip
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


__all__ = ["tab_make_video"]
