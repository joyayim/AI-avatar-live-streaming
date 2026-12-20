"""Thin client for the LiveTalking render server (https://github.com/lipku/LiveTalking).

LiveTalking renders the avatar locally (wav2lip / musetalk on Apple MPS) and streams it over WebRTC.
We feed it finished speech audio via /humanaudio, so lip-sync follows our own TTS exactly.
"""
from __future__ import annotations

import aiohttp


class LiveTalking:
    def __init__(self, http: aiohttp.ClientSession, base: str):
        self.http = http
        self.base = base.rstrip("/")

    async def _post_json(self, path: str, body: dict) -> dict:
        async with self.http.post(self.base + path, json=body, timeout=aiohttp.ClientTimeout(total=10)) as r:
            return await r.json(content_type=None)

    async def alive(self) -> bool:
        try:
            async with self.http.get(self.base + "/api/admin/sessions", timeout=aiohttp.ClientTimeout(total=3)) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001
            return False

    async def sessions(self) -> list[dict] | None:
        try:
            async with self.http.get(self.base + "/api/admin/sessions", timeout=aiohttp.ClientTimeout(total=3)) as r:
                data = await r.json(content_type=None)
                return (data.get("data") or {}).get("sessions") or []
        except Exception:  # noqa: BLE001
            return None

    async def push_audio(self, sessionid: str, wav: bytes) -> None:
        form = aiohttp.FormData()
        form.add_field("sessionid", sessionid)
        form.add_field("file", wav, filename="speech.wav", content_type="audio/wav")
        async with self.http.post(self.base + "/humanaudio", data=form, timeout=aiohttp.ClientTimeout(total=20)) as r:
            data = await r.json(content_type=None)
        if data.get("code", 0) != 0:
            raise RuntimeError(f"LiveTalking /humanaudio: {data.get('msg')}")

    async def interrupt(self, sessionid: str) -> None:
        await self._post_json("/interrupt_talk", {"sessionid": sessionid})

    async def is_speaking(self, sessionid: str) -> bool:
        data = await self._post_json("/is_speaking", {"sessionid": sessionid})
        return bool(data.get("data"))

    async def set_audiotype(self, sessionid: str, audiotype: int) -> None:
        await self._post_json("/set_audiotype", {"sessionid": sessionid, "audiotype": audiotype})

    async def set_expression(self, sessionid: str, expression: str, duration: float = 4.5) -> dict:
        return await self._post_json(
            "/set_expression",
            {"sessionid": sessionid, "expression": expression, "duration": duration},
        )
