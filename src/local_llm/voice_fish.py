"""③ Fish Audio Realtime1-Mini as a live voice engine: fish-realtime's reference server
fish_duplex (turn detection ATD + Realtime1-Mini-Thinker + a voice, ElevenLabs or S2-Pro), on this
machine's GPU.

It speaks the OpenAI Realtime protocol like gpt-realtime, so the agent is RealtimeAgent with another
address and no key. It is offered only while the server runs (it holds most of the GPU, so it is
started for a test, storage/llm_eval/realtime1_duplex_gpu/run_duplex_gpu.sh, not kept on). Its turn
detector takes the turns and the interruptions; it sends no transcript of the caller, so the page
shows no user captions.
"""

from __future__ import annotations

import os

import httpx

from .voice_cloud import ENGINES, CloudAgent, RealtimeAgent

URL = os.getenv("LOCAL_LLM_FISH_DUPLEX_URL", "ws://127.0.0.1:8795/v1/realtime")


def running() -> bool:
    """Is fish_duplex up (GET /health)?"""
    base = URL.replace("ws://", "http://", 1).replace("wss://", "https://", 1).split("/v1/")[0]
    try:
        return httpx.get(base + "/health", timeout=0.5).status_code == 200
    except httpx.HTTPError:
        return False


class FishDuplexAgent(RealtimeAgent):
    def __init__(self, emit, **kwargs):
        CloudAgent.__init__(self, emit, engine="fish-realtime1", **kwargs)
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

__all__ = ["URL", "FishDuplexAgent", "running"]
