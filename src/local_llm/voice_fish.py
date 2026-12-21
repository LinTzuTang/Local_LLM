"""③ Fish Audio Realtime1-Mini as a live voice engine: fish-realtime's reference server
fish_duplex (turn detection ATD + Realtime1-Mini-Thinker + a voice, ElevenLabs or S2-Pro), on this
machine's GPU.

It speaks the OpenAI Realtime protocol like gpt-realtime, so the agent is RealtimeAgent with another
address and no key. It is offered while the server runs. It holds most of the GPU, so it is not kept
on: a test starts it (storage/llm_eval/realtime1_duplex_gpu/run_duplex_gpu.sh), or, on the GPU
machine, an admin on the scenarios page (LAUNCHER, fish_platform.sh: refuses while a test runs,
stops after 20 minutes without a call; each call touches STAMP). Its turn detector takes the turns
and the interruptions; it sends no transcript of the caller, so the page shows no user captions.
"""

from __future__ import annotations

import os
import subprocess

import httpx

from .voice_cloud import ENGINES, PROJECT, CloudAgent, RealtimeAgent

URL = os.getenv("LOCAL_LLM_FISH_DUPLEX_URL", "ws://127.0.0.1:8795/v1/realtime")
LAUNCHER = PROJECT / "storage" / "llm_eval" / "realtime1_duplex_gpu" / "fish_platform.sh"
STAMP = PROJECT / "storage" / "voice" / "fish_last_used"


def running() -> bool:
    """Is fish_duplex up (GET /health)?"""
    base = URL.replace("ws://", "http://", 1).replace("wss://", "https://", 1).split("/v1/")[0]
    try:
        return httpx.get(base + "/health", timeout=0.5).status_code == 200
    except httpx.HTTPError:
        return False


def launchable() -> bool:
    """Can this machine start it (the GPU machine, where fish_platform.sh is)?"""
    return LAUNCHER.exists()


def control(action: str) -> str:
    """fish_platform.sh up | down | status: its one-line answer ("starting", "up", "down",
    "busy: ...")."""
    if not launchable():
        return "down"
    try:
        out = subprocess.run(
            ["bash", str(LAUNCHER), action], capture_output=True, text=True, timeout=30
        )
    except subprocess.TimeoutExpired:
        return "busy: no answer"
    return (out.stdout.strip().splitlines() or ["down"])[-1]


class FishDuplexAgent(RealtimeAgent):
    def __init__(self, emit, **kwargs):
        CloudAgent.__init__(self, emit, engine="fish-realtime1", **kwargs)
        try:  # keeps fish_platform.sh's idle watchdog from stopping it during use
            STAMP.parent.mkdir(parents=True, exist_ok=True)
            STAMP.touch()
        except OSError:
            pass
        self.responses: dict[str, dict] = {}  # as RealtimeAgent.__init__
        self.after_tool = False
        self.active = 0
        self.heard: dict[str, str] = {}

    async def _open(self, path: str):
        if self.connect is not None:
            return await self.connect(path)
        import websockets

        return await websockets.connect(URL, max_size=None)


ENGINES["fish-realtime1"] = {
    "kind": "duplex",
    "name": "Fish Realtime1-Mini（ATD＋Thinker）",
    "voice": "fish_duplex",
    "cloud": False,  # this machine's GPU
    "provider": "fish",
    "always_barge": True,  # its turn detector decides
    "available": running,
    "agent": FishDuplexAgent,
}

__all__ = ["LAUNCHER", "STAMP", "URL", "FishDuplexAgent", "control", "launchable", "running"]
