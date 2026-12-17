"""The ElevenLabs page's tabs beyond speech (12-10): voice clone, image, talking photo, video, and
the music tab's stems and music for a video (local_llm/elevenlabs_create.py)."""

import elevenlabs_samples as samples
import streamlit as st
from elevenlabs_ui import api, audio_source, result, run, voice_pick
from i18n import tr

from local_llm import elevenlabs as el
from local_llm import elevenlabs_create as ec

COST = tr("每個分頁上方都有「大約點數」，下面的「範例」可以看做出來的樣子、用的 prompt 和實際花的點數"
          "（點數依 ElevenLabs 按模型的用量；12-10 當時逐筆記錄的數字因扣點延遲入帳不準）。",
          "Each tab says about how many credits it takes; its Samples show a result, the prompt and what it "
          "cost (from ElevenLabs' usage by model; the per-request figures noted on 12-10 were off because "
          "credits post late).")  # fmt: skip
IMAGE_SAMPLE = ("A friendly young Taiwanese woman, customer service assistant, head and shoulders portrait "
                "facing the camera, soft office light, photorealistic")  # fmt: skip
VIDEO_SAMPLE = "A robotic arm in a clean factory assembling a circuit board, slow camera pan"
AVATAR_LINE = "大家好，我是公司的語音助理，今天天氣晴朗，有什麼可以幫您的嗎？"
CLONE_LINE = "這是複製出來的聲音，聽起來和原本像不像？"


def picture_source(key: str) -> tuple[bytes, str] | None:
    """The picture made in the Image tab, an upload or the camera: (bytes, mime)."""
    made = st.session_state.get("el_img", {}).get("out")
    kinds = ({"made": tr("用「圖片」分頁做的圖", "From the Image tab")} if made else {}) | {
        "upload": tr("上傳", "Upload"), "camera": tr("拍照", "Camera")}  # fmt: skip
    # all tabs are drawn on every run: a new key once a picture is made, so it starts on that one
    kind = st.segmented_control(tr("照片", "Picture"), list(kinds), format_func=kinds.get,
                                default=next(iter(kinds)), key=f"{key}_kind_{made['id'] if made else ''}")  # fmt: skip
    if kind == "made":
        st.image(made["data"], width=200)
        return made["data"], made["mime"]
    if kind == "upload":
        f = st.file_uploader(tr("上傳照片", "Picture"), type=list(ec.IMAGE_MIMES), key=key + "_file")
        return (f.getvalue(), ec.image_mime(f.name)) if f else None
    if kind == "camera":
        f = st.camera_input(tr("拍一張", "Take a picture"), key=key + "_cam")
        return (f.getvalue(), "image/jpeg") if f else None
    return None


def tab_clone() -> None:
    st.caption(tr("錄一段或上傳一段聲音（30 秒到 2 分鐘最好），立刻複製成新聲音，再用它念任何文字。",
                  "Record or upload 30 s to 2 min of a voice, clone it instantly, then have it say anything."))  # fmt: skip
    samples.price("clone")
    samples.show("clone")
    st.warning(tr("只能複製你自己的聲音，或已取得本人同意的聲音。複製的聲音存在公司的 ElevenLabs 帳號，用完請刪掉。",
                  "Clone only your own voice or one you have permission for. Clones live in the shared "
                  "ElevenLabs account; delete them when done."), icon=":material/gpp_maybe:")  # fmt: skip
    data, name = audio_source("el_clone", samples=False)
    c1, c2 = st.columns(2)
    label = c1.text_input(tr("聲音名稱", "Name"), "my-voice", key="el_clone_name")
    clean = c2.toggle(tr("先去背景音", "Remove background noise"), False, key="el_clone_clean")
    agreed = st.checkbox(tr("這是我的聲音，或我已取得本人同意", "This is my voice, or I have the speaker's permission"),
                         key="el_clone_ok")  # fmt: skip
    api("POST /v1/voices/add  (Instant Voice Cloning)")
    if st.button(tr("複製聲音", "Clone"), type="primary", icon=":material/content_copy:", key="el_clone_go",
                 disabled=not data or not agreed or not label.strip()):  # fmt: skip
        run("el_clone", ec.clone, label.strip(), [(name or "voice.wav", data)], clean)
    if result("el_clone"):
        st.success(tr("複製好了，下面選它來念。", "Cloned; pick it below to hear it."), icon=":material/check:")
    try:
        mine = {v["id"]: f"{v['name']} · {tr('複製', 'clone')}" for v in ec.cloned_voices()}
    except Exception:  # the list is a convenience
        mine = {}
    if not mine:
        return
    st.divider()
    voice = voice_pick("el_clone_voice", tr("用哪個聲音念", "Voice"), extra=mine)
    text = st.text_area(tr("要念的文字", "Text"), CLONE_LINE, key="el_clone_text")
    if st.button(tr("念出來", "Speak"), icon=":material/play_arrow:", key="el_clone_say", disabled=not text.strip()):
        run("el_clone_tts", el.speak, text, voice, "eleven_v4")
    out = result("el_clone_tts")
    if out:
        st.audio(out["wav"], format="audio/wav")
    with st.expander(tr(f"帳號裡的複製聲音（{len(mine)} 個）", f"Cloned voices in the account ({len(mine)})"),
                     icon=":material/delete:"):  # fmt: skip
        for vid, label in mine.items():
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"{label} · `{vid}`")
            if c2.button(tr("刪除", "Delete"), key=f"el_del_{vid}"):
                ec.delete_voice(vid)
                st.rerun()


def tab_image() -> None:
    st.caption(tr("用文字產生圖片，也可以附參考圖叫它改。ElevenLabs 轉接 Google、OpenAI 的模型（ByteDance 的模型要另外申請才能用）。",
                  "Pictures from a description, or edits of a picture you add. ElevenLabs runs Google's and "
                  "OpenAI's models (ByteDance's need ElevenLabs to switch them on)."))  # fmt: skip
    samples.price("image")
    samples.show("image")
    model = st.selectbox(tr("模型", "Model"), list(ec.IMAGE_MODELS), key="el_img_model",
                         format_func=lambda m: tr(*ec.IMAGE_MODELS[m][:2]))  # fmt: skip
    prompt = st.text_area(tr("描述圖片（英文較準）", "Describe the picture"), IMAGE_SAMPLE, key="el_img_prompt")
    c1, c2 = st.columns(2)
    aspect = c1.selectbox(tr("長寬比", "Aspect ratio"), ec.IMAGE_ASPECTS, key="el_img_aspect")
    ref = c2.file_uploader(tr("參考圖（選填）", "Reference picture (optional)"), type=list(ec.IMAGE_MIMES),
                           key="el_img_ref")  # fmt: skip
    refs = [(ref.getvalue(), ec.image_mime(ref.name))] if ref else []
    api(f"POST /v1/flows/image  model_id={model}  (→ GET /v1/flows/image/{{id}})")
    if st.button(tr("產生圖片", "Make the picture"), type="primary", icon=":material/image:", key="el_img_go",
                 disabled=not prompt.strip()):  # fmt: skip
        run("el_img", ec.image, prompt, model, aspect, refs)
    out = result("el_img")
    if out:
        st.image(out["data"], width=480)
        st.caption(tr("這張圖可以在「說話照片」和「影片」分頁直接拿來用。",
                      "This picture can be used in the Talking photo and Video tabs."))  # fmt: skip


def avatar_speech() -> tuple | None:
    """The line the photo says: (bytes, mime) of a recording, or ("tts", text, voice id) to be
    spoken when the button is pressed."""
    kinds = {"tts": tr("打字，用 ElevenLabs 聲音念", "Type it, an ElevenLabs voice says it"),
             "audio": tr("錄音或上傳", "Record or upload")}  # fmt: skip
    kind = st.segmented_control(tr("說的話", "What it says"), list(kinds), format_func=kinds.get,
                                default="tts", key="el_av_say")  # fmt: skip
    if kind == "audio":
        data, name = audio_source("el_av_audio", samples=False)
        return (data, "audio/mpeg" if name.endswith(".mp3") else "audio/wav") if data else None
    voice = voice_pick("el_av_voice")
    text = st.text_area(tr("台詞", "Line"), AVATAR_LINE, key="el_av_text")
    if not text.strip():
        return None
    return ("tts", text, voice)  # spoken when the button is pressed


def make_avatar(picture, speech, model) -> dict:
    if speech[0] == "tts":
        said = el.speak(speech[1], speech[2])
        if said["seconds"] > ec.AVATAR_MAX_S:
            raise ValueError(tr(f"台詞念完 {said['seconds']} 秒，超過 {ec.AVATAR_MAX_S} 秒上限",
                                f"The line takes {said['seconds']} s, over the {ec.AVATAR_MAX_S} s limit"))  # fmt: skip
        speech = (said["wav"], "audio/wav")
    return ec.avatar(picture, speech, model)


def tab_avatar() -> None:
    st.caption(tr("一張臉部照片加一段話，做成嘴型對上的說話影片（最長約 60 秒，480p）。",
                  "A face picture and a line become a video of it talking with matching lips (up to about 60 s, 480p)."))  # fmt: skip
    samples.price("avatar")
    samples.show("avatar")
    model = st.selectbox(tr("模型", "Model"), list(ec.AVATAR_MODELS), key="el_av_model",
                         format_func=lambda m: tr(*ec.AVATAR_MODELS[m]))  # fmt: skip
    picture = picture_source("el_av_pic")
    speech = avatar_speech()
    api(f"POST /v1/flows/video  model_id={model} resolution=480p")
    if st.button(tr("做說話影片", "Make it talk"), type="primary", icon=":material/face:", key="el_av_go",
                 disabled=not picture or not speech):  # fmt: skip
        run("el_av", make_avatar, picture, speech, model)
    out = result("el_av")
    if out:
        st.columns(2)[0].video(out["data"])  # half the page, not full width


def tab_video() -> None:
    st.caption(tr("用文字（可加第一格畫面）產生 4–8 秒、720p 的短影片。", "A 4-8 s 720p clip from a description, optionally from a first frame."))
    samples.price("video")
    samples.show("video")
    model = st.selectbox(tr("模型", "Model"), list(ec.VIDEO_MODELS), key="el_vid_model",
                         format_func=lambda m: tr(*ec.VIDEO_MODELS[m]))  # fmt: skip
    prompt = st.text_area(tr("描述影片（英文較準）", "Describe the video"), VIDEO_SAMPLE, key="el_vid_prompt")
    c1, c2, c3 = st.columns(3)
    seconds = c1.selectbox(tr("長度（秒）", "Length (s)"), ec.VIDEO_SECONDS, key="el_vid_len")
    aspect = c2.selectbox(tr("長寬比", "Aspect ratio"), ec.VIDEO_ASPECTS, key="el_vid_aspect")
    sound = c3.toggle(tr("一起產生聲音", "With sound"), False, key="el_vid_sound")
    first = None
    if st.toggle(tr("從一張圖開始", "Start from a picture"), False, key="el_vid_from"):
        first = picture_source("el_vid_pic")
    api(f"POST /v1/flows/video  model_id={model} resolution=720p")
    if st.button(tr("產生影片", "Make the video"), type="primary", icon=":material/movie:", key="el_vid_go",
                 disabled=not prompt.strip()):  # fmt: skip
        run("el_vid", ec.video, prompt, model, seconds, aspect, sound, first)
    out = result("el_vid")
    if out:
        st.columns(2)[0].video(out["data"])  # half the page, not full width
        st.caption(tr("可以到「音樂」分頁的「影片配樂」幫它配音樂。", "The Music tab's Music for a video can score it."))


def music_stems() -> None:
    st.caption(tr("把一首歌拆成人聲、鼓、貝斯、吉他、鋼琴和其他。", "Splits a song into vocals, drums, bass, guitar, piano and the rest."))
    samples.price("stems")
    samples.show("stems")
    made = st.session_state.get("el_music", {}).get("out")
    use_made = made is not None and st.toggle(tr("用上面剛做的音樂", "Use the music just made"), True, key="el_st_made")
    data, name = (made, "music.mp3") if use_made else audio_source("el_st", samples=False)
    api("POST /v1/music/stem-separation")
    if st.button(tr("拆音軌", "Split"), icon=":material/call_split:", key="el_st_go", disabled=not data):
        run("el_st", ec.stems, data, name or "audio.mp3")
    out = result("el_st")
    for track, mp3 in (out or {}).items():
        st.markdown(f"**{track}**")
        st.audio(mp3, format="audio/mpeg")


def music_for_video() -> None:
    st.caption(tr("依影片內容自動配背景音樂。", "Background music made for a video."))
    samples.price("v2m")
    samples.show("v2m")
    made = st.session_state.get("el_vid", {}).get("out")
    if made and st.toggle(tr("用「影片」分頁做的影片", "Use the video from the Video tab"), True, key="el_v2m_made"):
        clip = made["data"]
    else:
        f = st.file_uploader(tr("上傳影片", "Video"), type=["mp4", "mov", "webm"], key="el_v2m_file")
        clip = f.getvalue() if f else None
    desc = st.text_input(tr("音樂描述（選填）", "Description (optional)"), "calm industrial background music",
                         key="el_v2m_desc")  # fmt: skip
    api("POST /v1/music/video-to-music")
    if st.button(tr("配音樂", "Score it"), icon=":material/music_video:", key="el_v2m_go", disabled=not clip):
        run("el_v2m", ec.video_music, clip, desc or None)
    out = result("el_v2m")
    if out:
        st.audio(out, format="audio/mpeg")


__all__ = ["COST", "music_for_video", "music_stems", "tab_avatar", "tab_clone", "tab_image", "tab_video"]
