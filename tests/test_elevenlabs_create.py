import io
import json
import zipfile

import httpx
import pytest

from local_llm import elevenlabs_create as ec


def fake_api(states: list[dict], sent: list):
    """An ElevenLabs stand-in: a POST starts generation "g1"; each GET answers the next state."""

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"id": "g1", "status": "pending"})
        return httpx.Response(200, json=states.pop(0))

    return httpx.Client(base_url=ec.API, transport=httpx.MockTransport(handle))


def test_image_waits_for_the_generation_and_downloads_it_without_the_key(monkeypatch):
    sent, fetched = [], []
    done = {"id": "g1", "status": "completed", "content_url": "https://files.example/x.png",
            "content_mime_type": "image/png"}  # fmt: skip
    http = fake_api([{"id": "g1", "status": "generating"}, done], sent)

    def fake_get(url, **kwargs):
        fetched.append((url, kwargs))
        return httpx.Response(200, content=b"PNG")

    monkeypatch.setattr(ec.httpx, "get", fake_get)
    monkeypatch.setattr(ec.time, "sleep", lambda s: None)
    out = ec.image("a cat", "gemini-3.1-flash-image", "3:2", [(b"ref", "image/jpeg")], http=http)

    assert out == {"id": "g1", "data": b"PNG", "mime": "image/png"}
    body = json.loads(sent[0].content)
    assert body["model_id"] == "gemini-3.1-flash-image" and body["resolution"] == "1K"
    assert body["aspect_ratio"] == "3:2"
    ref = {"type": "inline_base64", "content_base64": "cmVm", "mime_type": "image/jpeg"}
    assert body["images"][0] == ref
    assert [r.url.path for r in sent[1:]] == ["/v1/flows/image/g1"] * 2
    assert fetched[0][0] == "https://files.example/x.png" and "headers" not in fetched[0][1]


def test_models_without_a_resolution_get_none_and_a_failed_generation_raises(monkeypatch):
    sent = []
    failed = {"id": "g1", "status": "failed", "failure_reason": "moderated", "error_message": "no"}
    monkeypatch.setattr(ec.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="moderated"):
        ec.image("a cat", "gpt-image-1.5", http=fake_api([failed], sent))
    assert "resolution" not in json.loads(sent[0].content)


def test_talking_photo_and_video_send_the_files_inline(monkeypatch):
    sent = []
    done = {"id": "g1", "status": "completed", "content_url": "u", "content_mime_type": "video/mp4"}
    monkeypatch.setattr(ec.httpx, "get", lambda url, **kw: httpx.Response(200, content=b"MP4"))
    ec.avatar((b"img", "image/png"), (b"wav", "audio/wav"), http=fake_api([dict(done)], sent))
    frame = (b"img", "image/png")
    ec.video("a robot", seconds=6, first_frame=frame, http=fake_api([dict(done)], sent))

    talk, clip = json.loads(sent[0].content), json.loads(sent[2].content)
    assert talk["model_id"] == "creatify-aurora-2" and talk["resolution"] == "480p"
    assert talk["image"]["mime_type"] == "image/png" and talk["audio"]["mime_type"] == "audio/wav"
    assert clip["duration_secs"] == 6 and clip["resolution"] == "720p"
    assert clip["generate_audio"] is False
    assert clip["start_frame"]["type"] == "inline_base64"


def test_clone_posts_the_recordings_without_labels():
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"voice_id": "v9", "requires_verification": False})

    http = httpx.Client(base_url=ec.API, transport=httpx.MockTransport(handle))
    assert ec.clone("me", [("a.wav", b"RIFF")], remove_noise=True, http=http) == "v9"
    form = sent[0].content
    assert sent[0].url.path == "/v1/voices/add"
    assert b'name="name"\r\n\r\nme' in form
    assert b'name="remove_background_noise"\r\n\r\ntrue' in form
    assert b'filename="a.wav"' in form and b"labels" not in form


def test_stems_unzips_each_track(monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("vocals.mp3", b"V")
        z.writestr("drums.mp3", b"D")

    class Music:
        def separate_stems(self, file):
            yield buf.getvalue()

    monkeypatch.setattr(ec, "client", lambda: type("C", (), {"music": Music()})())
    assert ec.stems(b"song") == {"vocals": b"V", "drums": b"D"}
