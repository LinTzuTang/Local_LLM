"""ElevenLabs Agent as a cloud engine of the live voice assistant (② turn-based, 12-09).

The agent is set up on ElevenLabs (ELEVENLABS_AGENT_ID; scripts/speech_eval/run_elevenlabs_agent.py
setup --brain platform): Scribe v3 hears, its default LLM decides, Anna Su speaks on v4 Turbo, our
two lookups are its client tools, interruptions are on, and a call lasts at most 3 minutes (the
agent's max duration). A signed URL got here with ELEVENLABS_API_KEY opens one conversation, so the
key never reaches the page; audio is 24 kHz PCM both ways.

It sends one agent_response per reply and no end event: a reply ends at the next one, at a tool
call (what came before is the filler), when the user is heard again, or GAP_S without its audio.
Audio of a reply the user cut off can still arrive after the interruption event; its event ids
are at most the interruption's, and it is dropped.
"""

import asyncio
import base64
import json
import urllib.request
from pathlib import Path

from .voice_cloud import GAP_S, TurnAgent, _env, to_24k

API = "https://api.elevenlabs.io"


def signed_url(agent_id: str | None = None) -> str:
    """A one-conversation WebSocket URL for the agent; the API key stays here."""
    env = _env()
    req = urllib.request.Request(
        f"{API}/v1/convai/conversation/get-signed-url"
        f"?agent_id={agent_id or env['ELEVENLABS_AGENT_ID']}",
        headers={"xi-api-key": env["ELEVENLABS_API_KEY"]},
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())["signed_url"]


SCENE_AGENTS = (
    Path(__file__).resolve().parents[2] / "storage" / "voice" / "elevenlabs_scene_agents.json"
)


def _api(method: str, path: str, body: dict | None = None) -> dict:
    env = _env()
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{API}{path}", data=data, method=method,
                                 headers={"xi-api-key": env["ELEVENLABS_API_KEY"],
                                          "Content-Type": "application/json"})  # fmt: skip
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read() or b"{}")


def scene_agent(scenario) -> str:
    """The ElevenLabs agent for a scenario (voice_scenarios.Session). Its client tools live on
    the agent, not in a conversation's override, so each scenario gets an agent of its own: a copy
    of the platform's agent (same voice, LLM and turn settings) with the scenario's tools.
    Made once, updated when the tools change; ids in
    storage/voice/elevenlabs_scene_agents.json."""
    import hashlib

    tools = [{"type": "client", "name": f["name"], "description": f["description"],
              "parameters": f["parameters"], "expects_response": True,
              "response_timeout_secs": 20}
             for f in (t["function"] for t in scenario.tool_specs())]  # fmt: skip
    digest = hashlib.sha1(
        json.dumps(tools, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()[:12]
    known = json.loads(SCENE_AGENTS.read_text()) if SCENE_AGENTS.exists() else {}
    have = known.get(scenario.id) or {}
    if have.get("tools") == digest:
        return have["agent_id"]
    base = _api("GET", f"/v1/convai/agents/{_env()['ELEVENLABS_AGENT_ID']}")["conversation_config"]
    prompt = {
        k: v for k, v in base["agent"]["prompt"].items() if k not in ("tool_ids", "tools", "prompt")
    }
    base["agent"]["prompt"] = prompt | {"prompt": scenario.instructions(), "tools": tools}
    body = {"name": f"local-agent-lab-scene-{scenario.id}", "conversation_config": base,
            "platform_settings": {"overrides": {"conversation_config_override": {"agent": {
                "language": True, "first_message": True,
                "prompt": {"prompt": True}}}}}}  # fmt: skip
    if have.get("agent_id"):
        _api("PATCH", f"/v1/convai/agents/{have['agent_id']}", body)
        agent_id = have["agent_id"]
    else:
        agent_id = _api("POST", "/v1/convai/agents/create", body)["agent_id"]
    known[scenario.id] = {"agent_id": agent_id, "tools": digest}
    SCENE_AGENTS.parent.mkdir(parents=True, exist_ok=True)
    SCENE_AGENTS.write_text(json.dumps(known, ensure_ascii=False, indent=1))
    return agent_id


class ElevenLabsAgent(TurnAgent):
    """② ElevenLabs Agent: a cascade on ElevenLabs' side; it takes the turns and stops when the
    user speaks; its client tools run here."""

    def __init__(self, emit, **kwargs):
        kwargs["barge_in"] = True  # a setting of the agent itself
        super().__init__(emit, engine="elevenlabs-agent", **kwargs)
        self.last_audio: float | None = None
        self.cut_after = -1  # event ids up to this one belong to replies the user cut off
        self.handlers = {
            "ping": self._ping,
            "user_transcript": self._heard,
            "tentative_user_transcript": self._hearing,
            "agent_response": self._said,
            "audio": self._audio,
            "interruption": self._cut,
            "client_tool_call": self._tool_call,
        }

    async def _session(self) -> None:
        started = self.clock()
        if self.connect is not None:
            self.ws = await self.connect("elevenlabs")
        else:
            import websockets

            agent_id = (
                await asyncio.to_thread(scene_agent, self.scenario)
                if self.scenario is not None
                else None
            )
            self.ws = await websockets.connect(
                await asyncio.to_thread(signed_url, agent_id), max_size=None
            )
        said = self.cloud_instructions()
        agent = {"language": "zh", "first_message": "", "prompt": {"prompt": said}}
        await self._send({"type": "conversation_initiation_client_data",
                          "conversation_config_override": {"agent": agent}})  # fmt: skip
        while True:  # its first event says the conversation is on
            first = json.loads(await self.ws.recv())
            if first.get("type") == "conversation_initiation_metadata":
                break
            if "error" in first or first.get("type") == "error":
                raise RuntimeError(f"start: {json.dumps(first, ensure_ascii=False)[:300]}")
        self.llm_load_s = round(self.clock() - started, 2)
        self.ready.set()
        self.emit({"type": "llm_ready", "llm": self.llm, "seconds": self.llm_load_s})
        tasks = [asyncio.create_task(self._microphone()), asyncio.create_task(self._gaps())]
        try:
            async for message in self.ws:
                await self._event(json.loads(message))
                if self.closed:
                    break
        finally:
            for t in tasks:
                t.cancel()
            self._done()

    async def _microphone(self) -> None:  # 16 kHz from the page, 24 kHz to the agent
        while not self.closed:
            chunks = []
            while not self.mic.empty():
                chunks.append(self.mic.get_nowait())
            if chunks:
                audio = base64.b64encode(to_24k(b"".join(chunks))).decode()
                await self._send({"user_audio_chunk": audio})
            await asyncio.sleep(0.05)

    async def _gaps(self) -> None:
        while not self.closed:
            await asyncio.sleep(0.2)
            quiet = self.last_audio is not None and self.clock() - self.last_audio > GAP_S
            if self.speech is not None and quiet:
                self.last_audio = None
                self._done()

    async def _event(self, e: dict) -> None:
        kind = e.get("type", "")
        handler = self.handlers.get(kind)
        if handler is not None:
            await handler(e)
        elif kind == "error" or kind.endswith("_error"):
            detail = json.dumps(e, ensure_ascii=False)[:200]
            self.emit({"type": "error", "error": f"{self.llm}: {detail}"})

    async def _ping(self, e: dict) -> None:
        await self._send({"type": "pong", "event_id": (e.get("ping_event") or {}).get("event_id")})

    async def _heard(self, e: dict) -> None:
        heard = (e.get("user_transcription_event") or {}).get("user_transcript", "").strip()
        if heard:
            self._done()  # the user spoke after the last reply
            self._caption(heard, final=True)

    async def _hearing(self, e: dict) -> None:
        event = e.get("tentative_user_transcription_event") or {}
        heard = event.get("user_transcript", "").strip()
        if heard:
            self._caption(heard)

    async def _said(self, e: dict) -> None:
        said = (e.get("agent_response_event") or {}).get("agent_response", "").strip()
        if self.speech is not None and self.speech["text"]:
            self._done()  # one agent_response per reply: the one before is over
        if said:
            self._speech_text(self._current(), said)

    async def _audio(self, e: dict) -> None:
        ev = e.get("audio_event") or {}
        if int(ev.get("event_id") or 0) <= self.cut_after or not ev.get("audio_base_64"):
            return  # audio of a reply the user already cut off
        speech = self._current()
        if not speech["interrupted"]:
            self._speech_audio(speech, base64.b64decode(ev["audio_base_64"]))
            self.last_audio = self.clock()

    async def _cut(self, e: dict) -> None:
        self.cut_after = int((e.get("interruption_event") or {}).get("event_id") or 0)
        self.last_audio = None
        self._interrupted()

    async def _tool_call(self, e: dict) -> None:
        self.last_audio = None
        self._called()
        asyncio.create_task(self._answer_call(e.get("client_tool_call") or {}))

    async def _answer_call(self, call: dict) -> None:
        name, args = call.get("tool_name"), call.get("parameters") or {}
        if self.allow_network or self.scenario is not None:
            result, failed = await self._tool(name, args, self._turn()), False
        else:  # the agent always has the tools; with the switch off nothing is looked up
            result, failed = "查詢沒有開放：請使用者先在設定打開連網查詢。", True
        await self._send({"type": "client_tool_result", "tool_call_id": call.get("tool_call_id"),
                          "result": result, "is_error": failed})  # fmt: skip


__all__ = ["ElevenLabsAgent", "signed_url"]
