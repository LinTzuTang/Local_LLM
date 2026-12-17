"""Making a short video with ElevenLabs, for the platform's ElevenLabs page ("做影片" tab).

A topic becomes a storyboard (a local model writes it; people can edit it), and the storyboard a
video. A storyboard is a list of segments of two kinds:
- scene: a Veo clip (4-8 s; ElevenLabs runs it) with the segment's narration read over it;
- presenter: a talking photo (Creatify Aurora on ElevenLabs) saying the narration.
A "short film" is all scenes; a "presenter video" alternates presenter segments with scenes.

Steps: every line is read by an ElevenLabs voice (its length sets the clip length: the shortest of
4/6/8 s that holds it), every clip starts on ElevenLabs at once and is polled, ffmpeg evens them to
one size and frame rate and joins them, ElevenLabs writes music for the joined video, and the
subtitles (drawn with Pillow, as Homebrew's ffmpeg has no subtitle filter) go on top.

Measured 2026-12-16 (scripts/speech_eval/run_el_video_sample.py): a 13.3 s presenter video
(talking photo, a 4 s Veo 3.1 Fast scene, talking photo; storyboard by Gemma 4 31B in 8 s) took
1.7 minutes and 5,710 credits. Gemma writes lines longer than asked unless told "at most N
characters"; Eleven v4 reads Mandarin at 4.2-5.6 characters a second. Veo draws made-up Chinese on
signs even when told to avoid text.
"""

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from . import elevenlabs as el
from . import elevenlabs_create as ec

PLAN_MODEL = "gemma4:31b"
MIN_S, MAX_S = 8, 60  # the length people can ask for
SCENE_SECONDS = ec.VIDEO_SECONDS  # 4, 6, 8
GAP = 0.5  # quiet after each line before the next segment
CHARS_PER_S = 4.0  # Mandarin narration, for planning only (measured 4.2 with v4 Turbo, 12-16)
SLOW_MAX = 1.4  # a scene shorter than its line is slowed down up to this much, then held
SLOW_PICK = 1.25  # ...and a shorter (cheaper) clip is chosen when this much slowing covers the line
# credits per second of video, from ElevenLabs' usage breakdown by model (12-10 and 12-16):
# Veo 3.1 Fast 720p 2,424 for 4 s, 4,848 for 8 s; Creatify Aurora 2 480p 3,054 for 4.4 + 3.4 s.
# Other models are not measured.
CREDITS_PER_S = {"veo-3.1-fast-generate-001": 606, "creatify-aurora-2": 393}
NETWORK_TRIES = 10  # dropped connections while polling before giving up
SIZES = {"16:9": (1280, 720), "9:16": (720, 1280)}
FPS = 24
MUSIC_VOLUME = 0.18
SUB_MAX = 16  # characters per subtitle
FONTS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]
AVOID = "on-screen text, captions, watermark, logo"


class Cancelled(Exception):
    pass


# -- storyboard ------------------------------------------------------------------------------------


def kinds_for(mode: str, seconds: int, cutaways: int = 1) -> list[str]:
    """The segment kinds in order: scenes about 6 s each, or presenter segments with `cutaways`
    scenes between them (starting and ending on the presenter)."""
    if mode == "scenes":
        return ["scene"] * max(1, round(seconds / 6))
    cutaways = max(0, min(cutaways, (seconds - 8) // 10))
    out = ["presenter"]
    for _ in range(cutaways):
        out += ["scene", "presenter"]
    return out


def line_chars(kinds: list[str], seconds: int) -> list[int]:
    """How many characters each segment's narration should have."""
    scenes = kinds.count("scene")
    presenters = len(kinds) - scenes
    if presenters:
        scene_s = 6
        presenter_s = max(4, (seconds - scenes * scene_s) / presenters)
    else:
        scene_s = presenter_s = seconds / len(kinds)
    scene_s = min(scene_s, 8) - GAP
    return [round(CHARS_PER_S * (scene_s if k == "scene" else presenter_s - GAP)) for k in kinds]


def plan_prompt(topic: str, kinds: list[str], chars: list[int], seconds: int) -> str:
    rows = "\n".join(
        f"{i + 1}. {'scene（畫面＋旁白）' if k == 'scene' else 'presenter（講者對鏡頭說話）'}，旁白不超過 {c} 字"
        for i, (k, c) in enumerate(zip(kinds, chars, strict=True))
    )
    return f"""主題：{topic}
總長約 {seconds} 秒，共 {len(kinds)} 段，依序：
{rows}

每段給：
- kind：照上面的順序
- line：這段的旁白，繁體中文、台灣用語、口語；字數一定不能超過上面寫的（中文旁白每秒約 4 字，scene 的畫面最長只有 8 秒，寫太長會念不完）
- visual：只有 scene 段要，給影片模型的英文畫面描述，一到兩句，具體寫主體、動作、場景和鏡頭運動；不要出現文字、招牌、商標或真實名人
另外給：
- title：繁體中文標題
- style：所有畫面共用的英文視覺風格，例如 "warm cinematic look, soft daylight, shallow depth of field"
- music：英文的背景音樂描述，例如 "light acoustic guitar, hopeful, medium tempo"

只輸出一個 JSON 物件，格式：
{{"title": "…", "style": "…", "music": "…", "segments": [{{"kind": "scene", "line": "…", "visual": "…"}}]}}"""


SYSTEM = "你是短影片編劇，寫給台灣觀眾看的短片。只輸出 JSON，不要其他文字。"


def parse_plan(text: str, kinds: list[str]) -> dict:
    """{"title", "style", "music", "segments": [{"kind", "line", "visual"}]} out of the model's
    reply; the kinds asked for win over what the model wrote when the counts match."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("模型沒有回 JSON")
    data = json.loads(match.group(0))
    segments = []
    for i, s in enumerate(data.get("segments") or []):
        kind = kinds[i] if len(data["segments"]) == len(kinds) else s.get("kind")
        kind = "presenter" if kind == "presenter" else "scene"
        segments.append(
            {
                "kind": kind,
                "line": str(s.get("line") or "").strip(),
                "visual": str(s.get("visual") or "").strip() if kind == "scene" else "",
            }
        )
    if not segments:
        raise ValueError("模型回的分鏡是空的")
    return {
        "title": str(data.get("title") or "").strip(),
        "style": str(data.get("style") or "").strip(),
        "music": str(data.get("music") or "").strip(),
        "segments": segments,
    }


def plan(
    topic: str,
    seconds: int = 30,
    mode: str = "scenes",
    cutaways: int = 1,
    base_url: str = "http://127.0.0.1:11434",
    model: str = PLAN_MODEL,
) -> dict:
    """A storyboard for `topic` written by a local model through Ollama."""
    kinds = kinds_for(mode, seconds, cutaways)
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {"num_predict": 3000},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": plan_prompt(topic, kinds, line_chars(kinds, seconds), seconds),
            },
        ],
    }
    with httpx.Client(timeout=600, trust_env=False) as c:
        r = c.post(base_url.rstrip("/") + "/api/chat", json=body)
        r.raise_for_status()
    return parse_plan((r.json().get("message") or {}).get("content") or "", kinds)


def check_plan(storyboard: dict, picture: bool) -> list[str]:
    """What stops the storyboard from being made (empty when it can be)."""
    problems = []
    segs = storyboard.get("segments") or []
    if not segs:
        problems.append("沒有任何一段")
    for i, s in enumerate(segs, 1):
        if not s.get("line", "").strip():
            problems.append(f"第 {i} 段沒有旁白")
        if s.get("kind") == "scene" and not s.get("visual", "").strip():
            problems.append(f"第 {i} 段（畫面）沒有畫面描述")
        if s.get("kind") == "presenter" and len(s.get("line", "")) / CHARS_PER_S > ec.AVATAR_MAX_S:
            problems.append(f"第 {i} 段（講者）旁白太長，說話照片一段最長 {ec.AVATAR_MAX_S:.0f} 秒")
    if any(s.get("kind") == "presenter" for s in segs) and not picture:
        problems.append("講者段需要一張人像照片")
    return problems


def estimate(
    storyboard: dict,
    refs: bool = False,
    video_model: str = "veo-3.1-fast-generate-001",
    avatar_model: str = "creatify-aurora-2",
) -> dict:
    """Rough lengths and credits before anything is made: {"seconds", "scene_s", "presenter_s",
    "credits"} (credits None when a model's price is not measured)."""
    scene_s = presenter_s = 0.0
    for s in storyboard.get("segments") or []:
        said = len(s.get("line", "")) / CHARS_PER_S + GAP
        if s.get("kind") == "scene":
            scene_s += 8 if refs else clip_seconds(said)  # what is paid for
        else:
            presenter_s += said
    rates = [
        CREDITS_PER_S.get(video_model) if scene_s else 0,
        CREDITS_PER_S.get(avatar_model) if presenter_s else 0,
    ]
    credits = None if None in rates else round(scene_s * rates[0] + presenter_s * rates[1], -2)
    return {
        "seconds": round(scene_s + presenter_s),
        "scene_s": round(scene_s),
        "presenter_s": round(presenter_s),
        "credits": credits,
    }


# -- timing and subtitles --------------------------------------------------------------------------


def clip_seconds(said: float, slack: float = SLOW_PICK) -> int:
    """The shortest clip that holds a line of `said` seconds when slowed down by up to `slack`
    (8 when none does: it is then slowed more and its last frame held)."""
    return next((c for c in SCENE_SECONDS if c * slack >= said), SCENE_SECONDS[-1])


def chunks(line: str, limit: int = SUB_MAX) -> list[str]:
    """A line cut at its punctuation into subtitles of at most `limit` characters."""
    pieces = [p.strip() for p in re.split(r"[，。！？、；：,.!?;:…\n]+", line) if p.strip()]
    out = []
    for p in pieces:
        while len(p) > limit:  # no punctuation for a long way: cut evenly
            n = math.ceil(len(p) / math.ceil(len(p) / limit))
            out.append(p[:n])
            p = p[n:]
        if out and len(out[-1]) + len(p) + 1 <= limit and len(p) < 5:
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def cues(segments: list[dict]) -> list[tuple[str, float, float]]:
    """(text, start, end) for every subtitle; each line's time is shared by character count."""
    out, t = [], 0.0
    for s in segments:
        parts = chunks(s["line"])
        total = sum(len(p) for p in parts) or 1
        at = t
        for p in parts:
            d = s["said_s"] * len(p) / total
            out.append((p, round(at, 2), round(at + d, 2)))
            at += d
        t += s["length_s"]
    return out


def srt(cue_list: list[tuple[str, float, float]]) -> str:
    def stamp(x: float) -> str:
        ms = round(x * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    return "\n".join(
        f"{i}\n{stamp(a)} --> {stamp(b)}\n{text}\n" for i, (text, a, b) in enumerate(cue_list, 1)
    )


def font_path() -> str | None:
    """A font with Traditional Chinese: LOCAL_LLM_VIDEO_FONT, a known file, or fc-match."""
    for path in [os.getenv("LOCAL_LLM_VIDEO_FONT", ""), *FONTS]:
        if path and Path(path).exists():
            return path
    if shutil.which("fc-match"):
        out = subprocess.run(
            ["fc-match", "-f", "%{file}", ":lang=zh-tw"], capture_output=True, text=True
        )
        if out.returncode == 0 and Path(out.stdout.strip()).exists():
            return out.stdout.strip()
    return None


def _font(path: str, size: int):
    from PIL import ImageFont

    if path.endswith(".ttc"):  # pick the Traditional Chinese face of a collection when it has one
        for i in range(10):
            try:
                f = ImageFont.truetype(path, size, index=i)
            except OSError:
                break
            if "TC" in " ".join(f.getname()):
                return f
    return ImageFont.truetype(path, size)


def subtitle_png(text: str, width: int, font, path: Path) -> None:
    from PIL import Image, ImageDraw

    size = font.size
    img = Image.new("RGBA", (width, int(size * 1.8)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    w = d.textlength(text, font=font)
    d.text(
        ((width - w) / 2, size * 0.35),
        text,
        font=font,
        fill="white",
        stroke_width=max(2, size // 12),
        stroke_fill="black",
    )
    img.save(path)


# -- ffmpeg ----------------------------------------------------------------------------------------


def _ff(args: list[str]) -> None:
    r = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
    )
    if r.returncode:
        raise RuntimeError(f"ffmpeg: {r.stderr[-800:]}")


def duration(path: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    return float(r.stdout.strip() or 0)


def fit_video(size: tuple[int, int], hold: float, slow: float = 1.0) -> str:
    """Any picture to `size`: fitted over a blurred fill of itself, even frame rate, played
    `slow` times slower, the last frame held `hold` seconds longer."""
    w, h = size
    return (
        f"[0:v]setpts={slow:.3f}*PTS,split[a][b];[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
        f"boxblur=20:2[bg];[b]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={FPS},format=yuv420p,"
        f"tpad=stop_mode=clone:stop_duration={hold:.2f}[v];"
        "[1:a]aresample=48000,aformat=channel_layouts=stereo,apad[a]"
    )


def segment_file(
    clip: Path,
    narration: Path,
    length: float,
    size: tuple[int, int],
    out: Path,
    stretch: bool = False,
) -> None:
    """A clip with its narration, exactly `length` seconds. A clip shorter than that is slowed
    down (when `stretch`, up to SLOW_MAX) and then its last frame held."""
    clip_s = duration(clip)
    slow = min(max(length / clip_s, 1.0), SLOW_MAX) if stretch and clip_s else 1.0
    hold = max(0.0, length - clip_s * slow) + 0.2
    _ff(
        [
            "-i",
            str(clip),
            "-i",
            str(narration),
            "-filter_complex",
            fit_video(size, hold, slow),
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-t",
            f"{length:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "48000",
            str(out),
        ]
    )


def join(parts: list[Path], out: Path) -> None:
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    _ff(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(out)])


def finish(
    body: Path,
    music: Path | None,
    subs: list[tuple[Path, float, float]],
    size: tuple[int, int],
    out: Path,
) -> None:
    """Music under the narration and subtitles on top, in one pass."""
    args, graph = ["-i", str(body)], []
    length = duration(body)
    if music:
        args += ["-i", str(music)]
        fade = max(0.0, length - 2)
        graph.append(
            f"[1:a]volume={MUSIC_VOLUME},afade=t=out:st={fade:.2f}:d=2[m];"
            "[0:a][m]amix=inputs=2:duration=first:normalize=0[a]"
        )
    first = len(args) // 2
    v = "0:v"
    for i, (png, a, b) in enumerate(subs):
        args += ["-i", str(png)]
        margin = int(size[1] * 0.06)
        graph.append(
            f"[{v}][{first + i}:v]overlay=0:H-h-{margin}:enable='between(t,{a},{b})'[s{i}]"
        )
        v = f"s{i}"
    if not graph:
        shutil.copy(body, out)
        return
    maps = ["-map", f"[{v}]" if subs else "0:v", "-map", "[a]" if music else "0:a"]
    video = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"] if subs else ["-c:v", "copy"]
    _ff(
        [
            *args,
            "-filter_complex",
            ";".join(graph),
            *maps,
            *video,
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )


# -- making it -------------------------------------------------------------------------------------


Step = Callable[[str, float], None]


def narrate(segs: list[dict], voice: str, tts_model: str, work: Path, ids: dict, step: Step) -> None:
    """Every line read aloud (kept in `work` and reused while voice, model and line stay the same);
    its length sets the clip's length."""
    for i, s in enumerate(segs):
        step(f"旁白 {i + 1}/{len(segs)}", 0.02 + 0.08 * i / len(segs))
        s["narration"], said_by = work / f"line{i}.wav", work / f"line{i}.txt"
        key = f"{voice}|{tts_model}|{s['line']}"
        if not (s["narration"].exists() and said_by.exists() and said_by.read_text() == key):
            s["narration"].write_bytes(el.speak(s["line"], voice, tts_model)["wav"])
            said_by.write_text(key)
            if s["kind"] == "presenter":  # a talking photo's lips follow the narration
                ids.pop(i, None)
        s["said_s"] = round(duration(s["narration"]), 2)
        if s["kind"] == "presenter" and s["said_s"] > ec.AVATAR_MAX_S:
            raise ValueError(f"第 {i + 1} 段旁白 {s['said_s']:.0f} 秒，說話照片最長 {ec.AVATAR_MAX_S:.0f} 秒")


def send(segs: list[dict], opts: dict, ids: dict, http, step: Step) -> dict:
    """Start every clip not sent before: {segment index: generation id}."""
    style = opts["style"]
    for i, s in enumerate(segs):
        step(f"送出畫面 {i + 1}/{len(segs)}", 0.1)
        if s["kind"] == "scene":
            prompt = f"{style}. {s['visual']}" if style else s["visual"]
            body = ec.video_body(prompt, opts["video_model"], clip_seconds(s["said_s"] + GAP), opts["aspect"],
                                 refs=list(opts["refs"]), avoid=AVOID)  # fmt: skip
            s["clip_s"] = body["duration_secs"]
        else:
            speech = (s["narration"].read_bytes(), "audio/wav")
            body = ec.avatar_body(opts["picture"], speech, opts["avatar_model"])
        if i not in ids:
            ids[i] = ec.start("video", body, http)
        s["id"] = ids[i]
    return {i: s["id"] for i, s in enumerate(segs)}


def collect(segs: list[dict], pending: dict, work: Path, http, poll: float, step: Step) -> None:
    """Poll until every clip is made, riding out dropped connections."""
    dropped = 0
    while pending:
        done = len(segs) - len(pending)
        step(f"等 ElevenLabs 做畫面（{done}/{len(segs)} 段好了）", 0.12 + 0.6 * done / len(segs))
        for i, gid in list(pending.items()):
            try:
                got = ec.check("video", gid, http)
                dropped = 0
            except httpx.TransportError:  # a dropped connection: the clip is still being made
                dropped += 1
                if dropped >= NETWORK_TRIES:
                    raise
                http = ec._http()
                continue
            if got:
                segs[i]["clip"] = work / f"clip{i}.mp4"
                segs[i]["clip"].write_bytes(got["data"])
                del pending[i]
        if pending:
            time.sleep(poll)


def assemble(segs: list[dict], size: tuple[int, int], work: Path, step: Step) -> Path:
    """Every clip to one size with its narration, joined."""
    parts = []
    for i, s in enumerate(segs):
        step(f"剪接 {i + 1}/{len(segs)}", 0.74 + 0.08 * i / len(segs))
        clip_s = duration(s["clip"]) if s["kind"] == "scene" else 0
        s["length_s"] = round(max(clip_s, s["said_s"] + GAP), 2)
        part = work / f"part{i}.mp4"
        segment_file(s["clip"], s["narration"], s["length_s"], size, part, stretch=s["kind"] == "scene")
        parts.append(part)
    body = work / "body.mp4"
    join(parts, body)
    return body


def subtitle_files(cue_list: list, size: tuple[int, int], work: Path, step: Step) -> list:
    """[(png, start, end)], or [] when no font with Chinese is found."""
    font = font_path()
    if not font:
        return []
    step("字幕", 0.92)
    f = _font(font, int(min(size) * 0.055))
    subs = []
    for i, (text, a, b) in enumerate(cue_list):
        png = work / f"sub{i}.png"
        subtitle_png(text, size[0], f, png)
        subs.append((png, a, b))
    return subs


def make(
    storyboard: dict,
    voice: str,
    *,
    tts_model: str = "eleven_v4",
    aspect: str = "16:9",
    video_model: str = "veo-3.1-fast-generate-001",
    picture: tuple[bytes, str] | None = None,
    avatar_model: str = "creatify-aurora-2",
    refs: list[tuple[bytes, str]] = (),
    music: bool = True,
    subtitles: bool = True,
    report: Step = lambda text, frac: None,
    cancelled: Callable[[], bool] = lambda: False,
    poll: float = 4.0,
    workdir: Path | None = None,
    ids: dict | None = None,
) -> dict:
    """Make the video. `ids` {segment index: generation id} is filled as clips are sent; passed
    again with the same `workdir` after a failure, those clips and their narration are reused
    instead of paid for again. Returns {"video" (MP4 bytes), "seconds", "srt", "segments", "music",
    "subtitles", "aspect", "minutes", "workdir"}; every segment has its kind, line, said_s,
    length_s and generation id."""
    started = time.perf_counter()
    ids = {} if ids is None else ids
    work = Path(workdir or tempfile.mkdtemp(prefix="el_video_"))
    work.mkdir(parents=True, exist_ok=True)
    size = SIZES[aspect]
    segs = [dict(s) for s in storyboard["segments"]]
    problems = check_plan(storyboard, picture is not None)
    if problems:
        raise ValueError("；".join(problems))

    def step(text: str, frac: float) -> None:
        if cancelled():
            raise Cancelled(text)
        report(text, frac)

    narrate(segs, voice, tts_model, work, ids, step)
    http = ec._http()
    opts = {"style": storyboard.get("style", "").strip(), "video_model": video_model, "aspect": aspect,
            "refs": refs, "picture": picture, "avatar_model": avatar_model}  # fmt: skip
    collect(segs, send(segs, opts, ids, http, step), work, http, poll, step)
    body = assemble(segs, size, work, step)
    music_file = None
    if music:  # written by ElevenLabs for this very video
        step("配樂", 0.84)
        music_file = work / "music.mp3"
        music_file.write_bytes(ec.video_music(body.read_bytes(), storyboard.get("music") or None))
    cue_list = cues(segs)
    subs = subtitle_files(cue_list, size, work, step) if subtitles else []
    out = work / "video.mp4"
    step("合成", 0.95)
    finish(body, music_file, subs, size, out)
    report("完成", 1.0)
    keep = ("kind", "line", "visual", "said_s", "length_s", "clip_s", "id")
    return {"video": out.read_bytes(), "seconds": round(duration(out), 1), "srt": srt(cue_list),
            "segments": [{k: s[k] for k in keep if k in s} for s in segs], "music": music_file is not None,
            "subtitles": bool(subs), "aspect": aspect, "minutes": round((time.perf_counter() - started) / 60, 1),
            "workdir": str(work)}  # fmt: skip


__all__ = [
    "Cancelled",
    "MAX_S",
    "MIN_S",
    "PLAN_MODEL",
    "check_plan",
    "chunks",
    "clip_seconds",
    "cues",
    "estimate",
    "kinds_for",
    "line_chars",
    "make",
    "parse_plan",
    "plan",
    "srt",
]
