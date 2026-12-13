"""Vidu S3 Avatar Component bridge.

The Vidu API key and component WebSocket secret stay on the director server. The
stage only receives the short-lived AliRTC join fields needed to render video.
Creating a Vidu session is billable, so ``start`` is only called from an explicit
live-start action; it is never called by construction or health checks.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import time
import uuid
from pathlib import Path
from urllib.parse import urlencode

import aiohttp
import numpy as np
import soundfile as sf


ACTION_TEXT = {
    "neutral": "自然放松地看向镜头，保持轻微的呼吸和自然微动作",
    "happy": "露出自然温暖的微笑，眼神明亮地看向镜头",
    "shy": "露出轻微害羞的笑容，短暂垂眸后自然看回镜头",
    "curious": "带着好奇的神情微微歪头，然后自然看向镜头",
    "wave": "像和熟人打招呼一样轻轻挥手，然后自然放下手",
    "heart": "俏皮地比一个小爱心，然后温柔地看向镜头",
    "wink": "俏皮地眨一下眼并露出轻微微笑",
}


def _resample_mono(pcm: np.ndarray, source_rate: int, target_rate: int = 24000) -> np.ndarray:
    samples = np.asarray(pcm, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    if source_rate <= 0:
        raise ValueError("TTS 音频采样率无效")
    if source_rate != target_rate and samples.size:
        target_count = max(1, round(samples.size * target_rate / source_rate))
        old_x = np.arange(samples.size, dtype=np.float64)
        new_x = np.linspace(0, samples.size - 1, target_count, dtype=np.float64)
        samples = np.interp(new_x, old_x, samples).astype(np.float32)
    return np.clip(samples, -1.0, 1.0)


def wav_to_pcm_frames(wav: bytes, frame_ms: int = 20) -> tuple[bytes, list[bytes]]:
    """Decode TTS WAV and convert it to paced 24 kHz mono s16le frames."""
    if frame_ms not in (20, 100):
        raise ValueError("Vidu 音频帧只支持 20ms 或 100ms")
    audio, sample_rate = sf.read(io.BytesIO(wav), dtype="float32", always_2d=False)
    mono = _resample_mono(audio, int(sample_rate))
    pcm = (mono * 32767.0).round().astype("<i2").tobytes()
    frame_bytes = 24000 * 2 * frame_ms // 1000
    frames = [pcm[i:i + frame_bytes] for i in range(0, len(pcm), frame_bytes)]
    if frames and len(frames[-1]) < frame_bytes:
        frames[-1] += bytes(frame_bytes - len(frames[-1]))
    return pcm, frames


class ViduComponent:
    API_PATH = "/live/s_avatar/component"
    WS_PATH = "/live/v1/external-lives/{live_id}/stream"

    def __init__(self, http: aiohttp.ClientSession, cfg: dict):
        self.http = http
        self.cfg = cfg or {}
        self.api_base = str(self.cfg.get("api_base_url") or "https://api.vidu.cn").rstrip("/")
        self._api_key = self._read_api_key()
        self.live_id = ""
        self._conn_id = ""
        self._client_secret = ""
        self._rtc: dict = {}
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._reader: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()
        self._seq = 0
        self._started_at = 0.0
        self.last_error = ""

    def _read_api_key(self) -> str:
        env_name = str(self.cfg.get("api_key_env") or "VIDU_API_KEY")
        value = os.environ.get(env_name, "").strip()
        if value:
            return value
        key_file = Path(str(self.cfg.get("api_key_file") or "~/.config/vidu/api_key")).expanduser()
        try:
            return key_file.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    @property
    def configured(self) -> bool:
        return bool(self._api_key and (self.cfg.get("avatar_id") or self.cfg.get("image_uri")))

    @property
    def active(self) -> bool:
        return bool(self.live_id and self._ws and not self._ws.closed and not self.last_error)

    def status(self) -> dict:
        self._api_key = self._read_api_key()
        elapsed = max(0, int(time.time() - self._started_at)) if self._started_at else 0
        missing = []
        if not self._api_key:
            missing.append("API Key")
        if not (self.cfg.get("avatar_id") or self.cfg.get("image_uri")):
            missing.append("形象 ID")
        return {
            "provider": "vidu",
            "ready": self.active,
            "configured": self.configured,
            "missing": missing,
            "active": self.active,
            "elapsed": elapsed,
            "error": self.last_error,
        }

    def rtc_config(self) -> dict | None:
        if not self.active or not self._rtc:
            return None
        # Deliberately exclude client_secret and API key. Only RTC join values are
        # exposed to the trusted local stage page.
        return {**self._rtc, "live_id": self.live_id}

    def _headers(self) -> dict:
        return {"Authorization": f"Token {self._api_key}", "Content-Type": "application/json"}

    async def start(self) -> dict:
        if self.active:
            return self.rtc_config() or {}
        if self.last_error:
            raise RuntimeError(f"{self.last_error}；请先确认 Vidu 控制台中的旧会话已结束，再重启服务")
        self._api_key = self._read_api_key()
        if not self.configured:
            raise RuntimeError(
                "Vidu 尚未配置：需要设置 Vidu API Key，并填写已创建的 avatar_id（或 image_uri）"
            )
        payload = {
            "model": str(self.cfg.get("model") or "vidu-s3"),
            "resolution": str(self.cfg.get("resolution") or "720p"),
            "managed_rtc": {"provider": "artc"},
        }
        if self.cfg.get("avatar_id"):
            payload["avatar_id"] = str(self.cfg["avatar_id"])
        else:
            payload["image_uri"] = str(self.cfg["image_uri"])
        if self.cfg.get("persona"):
            payload["persona"] = str(self.cfg["persona"])

        try:
            async with self.http.post(
                self.api_base + self.API_PATH,
                json=payload,
                headers=self._headers(),
                timeout=aiohttp.ClientTimeout(total=30),
            ) as response:
                data = await response.json(content_type=None)
                if response.status >= 400:
                    message = data.get("message") or data.get("msg") or "Vidu 拒绝创建会话"
                    raise RuntimeError(f"Vidu 创建会话失败（HTTP {response.status}）：{str(message)[:180]}")

            live = data.get("live") or {}
            rtc = data.get("managed_rtc") or {}
            self.live_id = str(live.get("id") or data.get("live_id") or "")
            self._client_secret = str(data.get("client_secret") or "")
            self._conn_id = uuid.uuid4().hex
            if live.get("model") and str(live["model"]) != "vidu-s3":
                raise RuntimeError("Vidu 创建会话未返回 vidu-s3 模型，请检查账号权限和接口响应")
            required = (self.live_id, self._client_secret, rtc.get("app_id"), rtc.get("channel_id"),
                        rtc.get("user_id"), rtc.get("token"))
            if not all(required):
                raise RuntimeError("Vidu 创建会话的响应缺少 RTC/连接凭据")
            self._rtc = {
                "app_id": str(rtc["app_id"]),
                "channel_id": str(rtc["channel_id"]),
                "user_id": str(rtc["user_id"]),
                "token": str(rtc["token"]),
                "token_expire_at": rtc.get("token_expire_at"),
            }
            await self._open_control_socket()
            self._started_at = time.time()
            self.last_error = ""
            self._reader = asyncio.create_task(self._read_control_messages())
            return self.rtc_config() or {}
        except Exception as exc:
            self.last_error = str(exc)[:200]
            await self.close()
            raise

    def _ws_url(self) -> str:
        query = urlencode({"conn_id": self._conn_id, "client_secret": self._client_secret})
        return f"{self.api_base.replace('https://', 'wss://').replace('http://', 'ws://')}{self.WS_PATH.format(live_id=self.live_id)}?{query}"

    async def _open_control_socket(self) -> None:
        self._ws = await self.http.ws_connect(self._ws_url(), heartbeat=20, autoping=True,
                                              timeout=aiohttp.ClientWSTimeout(ws_receive=10))
        self._seq = 1
        await self._ws.send_json({
            "type": 1,
            "live_id": self.live_id,
            "conn_id": self._conn_id,
            "seq_id": self._seq,
            "payload": {"conn_init": {"version": 1}},
        })
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            msg = await self._ws.receive(timeout=max(0.1, deadline - time.monotonic()))
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except (TypeError, ValueError):
                    continue
                if data.get("type") == 2 and (data.get("payload") or {}).get("conn_init_ack", {}).get("success") is True:
                    return
                ack = (data.get("payload") or {}).get("conn_init_ack") or {}
                if ack.get("code") == "NOT_READY":
                    await asyncio.sleep(2)
                    self._seq += 1
                    await self._ws.send_json({
                        "type": 1, "live_id": self.live_id, "conn_id": self._conn_id,
                        "seq_id": self._seq, "payload": {"conn_init": {"version": 1}},
                    })
                    continue
                if ack:
                    detail = (ack.get("error_msg") or ack.get("msg") or ack.get("error_code")
                              or ack.get("code") or "unknown")
                    raise RuntimeError(f"Vidu 组件连接未就绪：{str(detail)[:120]}")
            elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                raise RuntimeError("Vidu 组件 WebSocket 在初始化时断开")
        raise RuntimeError("等待 Vidu 组件连接确认超时")

    async def _read_control_messages(self) -> None:
        ws = self._ws
        if not ws:
            return
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except (TypeError, ValueError):
                        continue
                    if data.get("type") == 6:
                        self.last_error = "Vidu 服务端结束了当前会话"
                        self._started_at = 0.0
                        return
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            self.last_error = "Vidu 控制连接中断"

    async def _send_control(self, message_type: int, payload: dict) -> None:
        ws = self._ws
        if not self.active or not ws:
            raise RuntimeError("Vidu 会话未连接")
        async with self._send_lock:
            self._seq += 1
            await ws.send_json({"type": message_type, "live_id": self.live_id,
                                "conn_id": self._conn_id, "seq_id": self._seq,
                                "payload": payload})

    async def set_expression(self, expression: str) -> None:
        text = ACTION_TEXT.get(expression, ACTION_TEXT["neutral"])
        await self._send_control(9, {"text_msg": {
            "msg_id": uuid.uuid4().hex,
            "content": text,
            "timestamp": int(time.time() * 1000),
        }})

    async def push_speech(self, text: str, wav: bytes) -> None:
        _, frames = wav_to_pcm_frames(wav)
        await self._send_control(10, {"text_msg": {
            "msg_id": uuid.uuid4().hex,
            "content": text,
            "timestamp": int(time.time() * 1000),
        }})
        ws = self._ws
        if not self.active or not ws:
            raise RuntimeError("Vidu 会话已结束")
        frame_seconds = 0.020
        loop = asyncio.get_running_loop()
        deadline = loop.time()
        for frame in frames:
            await ws.send_bytes(frame)
            deadline += frame_seconds
            delay = deadline - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)

    async def interrupt(self) -> None:
        if self.active:
            await self._send_control(7, {})

    async def alive(self) -> bool:
        return self.active

    async def close(self) -> None:
        ws, live_id = self._ws, self.live_id
        conn_id = self._conn_id
        self._ws = None
        hangup_sent = False
        if ws and not ws.closed:
            try:
                self._seq += 1
                await ws.send_json({"type": 5, "live_id": live_id,
                                    "conn_id": conn_id, "seq_id": self._seq,
                                    "payload": {"hangup": {"hangup_reason": "client_hangup"}}})
                hangup_sent = True
            except Exception:
                pass
            try:
                await ws.close()
            except Exception:
                pass
        if live_id and not hangup_sent and self._client_secret:
            # A failed RTC/WS initialization can happen after the paid REST
            # create call. Also retry when an open socket rejected hangup; do
            # not assume that closing the socket ended a billable session.
            temp_ws = None
            try:
                temp_ws = await self.http.ws_connect(
                    self._ws_url(), heartbeat=10, autoping=True,
                    timeout=aiohttp.ClientWSTimeout(ws_receive=5),
                )
                seq = 1
                await temp_ws.send_json({
                    "type": 1, "live_id": live_id, "conn_id": conn_id,
                    "seq_id": seq, "payload": {"conn_init": {"version": 1}},
                })
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    msg = await temp_ws.receive(timeout=max(0.1, deadline - time.monotonic()))
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    try:
                        data = json.loads(msg.data)
                    except (TypeError, ValueError):
                        continue
                    ack = (data.get("payload") or {}).get("conn_init_ack") or {}
                    if data.get("type") == 2 and ack.get("success") is True:
                        await temp_ws.send_json({
                            "type": 5, "live_id": live_id, "conn_id": conn_id,
                            "seq_id": seq + 1, "payload": {"hangup": {"hangup_reason": "client_hangup"}},
                        })
                        hangup_sent = True
                        break
                    if ack.get("error_code") == "NOT_READY" or ack.get("code") == "NOT_READY":
                        await asyncio.sleep(2)
                        seq += 1
                        await temp_ws.send_json({
                            "type": 1, "live_id": live_id, "conn_id": conn_id,
                            "seq_id": seq, "payload": {"conn_init": {"version": 1}},
                        })
            except Exception:
                pass
            finally:
                if temp_ws and not temp_ws.closed:
                    try:
                        await temp_ws.close()
                    except Exception:
                        pass

        ended = not live_id
        if live_id and self._api_key:
            ended = False
            for _ in range(12):
                try:
                    async with self.http.get(
                        f"{self.api_base}/live/v1/lives/{live_id}",
                        headers=self._headers(), timeout=aiohttp.ClientTimeout(total=3),
                    ) as response:
                        if response.status == 404:
                            ended = True
                            break
                        data = await response.json(content_type=None)
                    live = data.get("live") or data
                    if str(live.get("status") or "").lower() == "ended":
                        ended = True
                        break
                except Exception:
                    break
                await asyncio.sleep(1)

        reader, self._reader = self._reader, None
        if reader and not reader.done() and reader is not asyncio.current_task():
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        if ended:
            self.live_id = ""
            self._conn_id = ""
            self._client_secret = ""
            self._rtc = {}
            self._started_at = 0.0
            self.last_error = ""
        else:
            reason = "挂断信号发送失败" if not hangup_sent else "未确认会话结束"
            self.last_error = f"Vidu {reason}，请检查 Vidu 控制台中的会话状态"
