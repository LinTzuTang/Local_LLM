"""ElevenLabs (cloud) beyond speech, for the platform's ElevenLabs page: images, videos and talking
photos (its "flows", which run other companies' models), instant voice clones, stem separation and
music for a video.

Measured 2026-12-10 (scripts/speech_eval/run_el_create_smoke.py, one call each):
- Image: Gemini 3.1 Flash Image at 1K, 14 s.
- Talking photo: Creatify Aurora 2 at 480p from a 5.8 s line, 49 s.
- Video: Veo 3.1 Fast, 4 s at 720p without sound, 36 s.
- ByteDance models (Seedream, Seedance) answer 403 model_access_denied: they need ElevenLabs
  support to switch them on, so they are not offered here.
- Instant voice clone from 17.5 s of audio, 11 s, including a line in the new voice.
- Stems: 6 tracks from a 10 s song, 3 s. Music for a 4 s video, 9 s.
- All of it together: 5,465 credits (credits post late, so not per item).

The SDK (2.76) sends labels with every voice clone and gets 400 invalid_labels, so clones go
through plain HTTP. Generations are polled until done; their files are signed URLs that expire
in about an hour, so the bytes are downloaded at once (without the key).
"""

import base64
import io
import time
import zipfile

import httpx

from .elevenlabs import api_key, client

API = "https://api.elevenlabs.io"

# model id -> (Chinese note, English note, takes a resolution); first = default
IMAGE_MODELS = {
    "gemini-3.1-flash-image": ("Gemini 3.1 Flash Image：快，實測 1K 約 14 秒",
                               "Gemini 3.1 Flash Image: fast, about 14 s at 1K", True),
    "gemini-3.1-flash-lite-image": ("Gemini 3.1 Flash Lite Image：最便宜",
                                    "Gemini 3.1 Flash Lite Image: cheapest", True),
    "gemini-3-pro-image": ("Gemini 3 Pro Image：細節與文字較好",
                           "Gemini 3 Pro Image: better detail and text", True),
    "gpt-image-2": ("GPT Image 2（OpenAI）", "GPT Image 2 (OpenAI)", True),
    "gpt-image-1.5": ("GPT Image 1.5（OpenAI）", "GPT Image 1.5 (OpenAI)", False),
}  # fmt: skip
IMAGE_ASPECTS = ["1:1", "3:2", "2:3"]  # the ones every model above takes
VIDEO_MODELS = {
    "veo-3.1-fast-generate-001": ("Veo 3.1 Fast（Google）：實測 4 秒 720p 約 36 秒做好",
                                  "Veo 3.1 Fast (Google): 4 s at 720p took 36 s"),
    "veo-3.1-generate-001": ("Veo 3.1（Google）：品質較好、較貴",
                             "Veo 3.1 (Google): better, dearer"),
}  # fmt: skip
VIDEO_SECONDS = [4, 6, 8]
VIDEO_ASPECTS = ["16:9", "9:16"]
AVATAR_MODELS = {
    "creatify-aurora-2": ("Creatify Aurora 2：實測 6 秒 480p 約 49 秒做好",
                          "Creatify Aurora 2: 6 s at 480p took 49 s"),
    "creatify-aurora": ("Creatify Aurora（上一代）", "Creatify Aurora (previous)"),
}  # fmt: skip
AVATAR_MAX_S = 59.7  # longest line the talking photo takes
IMAGE_MIMES = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}


def _http() -> httpx.Client:
    return httpx.Client(base_url=API, headers={"xi-api-key": api_key() or ""}, timeout=120)


def inline(data: bytes, mime: str) -> dict:
    """A file sent inside the request (up to 25 MB)."""
    encoded = base64.b64encode(data).decode()
    return {"type": "inline_base64", "content_base64": encoded, "mime_type": mime}


def image_mime(name: str) -> str:
    return IMAGE_MIMES.get(name.rsplit(".", 1)[-1].lower(), "image/png")


def start(kind: str, body: dict, http=None) -> str:
    """Start an image or video generation: its id."""
    r = (http or _http()).post(f"/v1/flows/{kind}", json=body)
    if r.status_code >= 300:
        raise RuntimeError(f"ElevenLabs {r.status_code}: {r.text[:400]}")
    return r.json()["id"]


def check(kind: str, gid: str, http=None) -> dict | None:
    """None while the generation runs; {"id", "data", "mime"} once done; raises if it failed."""
    g = (http or _http()).get(f"/v1/flows/{kind}/{gid}").json()
    if g["status"] == "completed":
        data = httpx.get(g["content_url"], timeout=120).content  # a signed URL: no key sent
        return {"id": gid, "data": data, "mime": g["content_mime_type"]}
    if g["status"] == "failed":  # failed generations are not charged
        raise RuntimeError(f"ElevenLabs: {g.get('failure_reason')}: {g.get('error_message')}")
    return None


def generate(kind: str, body: dict, timeout: float = 900, poll: float = 3.0, http=None) -> dict:
    """Start an image or video generation and wait for it: {"id", "data", "mime"}."""
    c = http or _http()
    gid = start(kind, body, c)
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if done := check(kind, gid, c):
            return done
        time.sleep(poll)
    raise TimeoutError(f"ElevenLabs generation {gid} did not finish")


def image(prompt: str, model: str = "gemini-3.1-flash-image", aspect: str = "1:1",
          refs: list[tuple[bytes, str]] = (), http=None) -> dict:  # fmt: skip
    """A picture from a description; `refs` [(bytes, mime)] are pictures to edit or draw from."""
    body = {"model_id": model, "prompt": prompt, "aspect_ratio": aspect}
    if IMAGE_MODELS.get(model, ("", "", False))[2]:
        body["resolution"] = "1K"
    if refs:
        body["images"] = [inline(data, mime) for data, mime in refs]
    return generate("image", body, http=http)


def video_body(prompt: str, model: str = "veo-3.1-fast-generate-001", seconds: int = 4,
               aspect: str = "16:9", sound: bool = False,
               first_frame: tuple[bytes, str] | None = None,
               refs: list[tuple[bytes, str]] = (), avoid: str = "") -> dict:  # fmt: skip
    """The request for a 720p clip. `refs` [(bytes, mime)] are up to 3 pictures whose look every
    clip copies; Veo takes them only for 8-second clips and not with a first frame."""
    body = {"model_id": model, "prompt": prompt, "duration_secs": seconds, "aspect_ratio": aspect,
            "resolution": "720p", "generate_audio": sound}  # fmt: skip
    if refs:
        body["duration_secs"] = 8
        body["images"] = [{"image": inline(*ref), "role": "style"} for ref in refs[:3]]
    elif first_frame:
        body["start_frame"] = inline(*first_frame)
    if avoid:
        body["negative_prompt"] = avoid
    return body


def video(prompt: str, model: str = "veo-3.1-fast-generate-001", seconds: int = 4,
          aspect: str = "16:9", sound: bool = False, first_frame: tuple[bytes, str] | None = None,
          http=None) -> dict:  # fmt: skip
    """A short 720p video from a description, optionally starting from a picture."""
    body = video_body(prompt, model, seconds, aspect, sound, first_frame)
    return generate("video", body, http=http)


def avatar_body(picture: tuple[bytes, str], speech: tuple[bytes, str],
                model: str = "creatify-aurora-2", resolution: str = "480p") -> dict:
    return {"model_id": model, "resolution": resolution, "image": inline(*picture),
            "audio": inline(*speech)}  # fmt: skip


def avatar(picture: tuple[bytes, str], speech: tuple[bytes, str],
           model: str = "creatify-aurora-2", resolution: str = "480p",
           http=None) -> dict:  # fmt: skip
    """A talking photo: the face in `picture` says `speech` (audio/mpeg or audio/wav, at most
    AVATAR_MAX_S) with matching lips."""
    return generate("video", avatar_body(picture, speech, model, resolution), http=http)


# -- voices ----------------------------------------------------------------------------------------


def clone(name: str, recordings: list[tuple[str, bytes]], remove_noise: bool = False,
          http=None) -> str:  # fmt: skip
    """Instant voice clone from one or more recordings [(file name, bytes)]: the new voice id."""
    c = http or _http()
    files = [("files", (fname, data, "application/octet-stream")) for fname, data in recordings]
    data = {"name": name, "remove_background_noise": str(remove_noise).lower()}
    r = c.post("/v1/voices/add", data=data, files=files)
    if r.status_code >= 300:
        raise RuntimeError(f"ElevenLabs {r.status_code}: {r.text[:400]}")
    return r.json()["voice_id"]


def cloned_voices() -> list[dict]:
    """The account's own cloned voices: [{"id", "name"}]."""
    voices = client().voices.get_all().voices
    return [{"id": v.voice_id, "name": v.name} for v in voices if v.category == "cloned"]


def delete_voice(voice_id: str) -> None:
    client().voices.delete(voice_id)


# -- music -----------------------------------------------------------------------------------------


def stems(audio: bytes, name: str = "audio.mp3") -> dict[str, bytes]:
    """Stem separation: {"vocals", "drums", "bass", "guitar", "piano", "other"} -> MP3."""
    z = b"".join(client().music.separate_stems(file=(name, audio)))
    with zipfile.ZipFile(io.BytesIO(z)) as f:
        return {n.rsplit(".", 1)[0]: f.read(n) for n in f.namelist() if not n.endswith("/")}


def video_music(clip: bytes, description: str | None = None, name: str = "video.mp4") -> bytes:
    """Background music made for a video -> MP3."""
    kwargs = {"description": description} if description else {}
    return b"".join(client().music.video_to_music(videos=[(name, clip)], **kwargs))


__all__ = ["AVATAR_MODELS", "IMAGE_MODELS", "VIDEO_MODELS", "avatar", "avatar_body", "check",
           "clone", "cloned_voices", "delete_voice", "generate", "image", "start", "stems", "video",
           "video_body", "video_music"]  # fmt: skip
