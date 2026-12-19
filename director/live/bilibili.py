"""Real-time Bilibili live danmaku / gift / superchat WebSocket client.

Uses WBI signing + buvid3 cookie to obtain WebSocket token via
  https://api.live.bilibili.com/xlive/web-room/v1/index/getDanmuInfo
and decodes protover 0 (raw JSON), 2 (zlib), and 3 (brotli) packets.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import time
import urllib.parse
import zlib
from typing import Awaitable, Callable

import aiohttp
import brotli

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)

_MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]

HEADER_STRUCT = struct.Struct(">IHHII")

OP_HEARTBEAT = 2
OP_HEARTBEAT_REPLY = 3
OP_SEND_SMS_REPLY = 5
OP_AUTH = 7
OP_AUTH_REPLY = 8


def wbi_sign(params: dict[str, str], img_key: str, sub_key: str, wts: int | None = None) -> dict[str, str]:
    raw = img_key + sub_key
    mixin = "".join(raw[i] for i in _MIXIN_KEY_ENC_TAB if i < len(raw))[:32]
    out = {k: str(v) for k, v in params.items()}
    out["wts"] = str(int(time.time()) if wts is None else wts)
    clean = {k: "".join(ch for ch in v if ch not in "!'()*") for k, v in sorted(out.items())}
    query = urllib.parse.urlencode(clean)
    clean["w_rid"] = hashlib.md5((query + mixin).encode("utf-8")).hexdigest()
    return clean


def pack_packet(op: int, body: bytes = b"", protover: int = 1, seq: int = 1) -> bytes:
    return HEADER_STRUCT.pack(HEADER_STRUCT.size + len(body), HEADER_STRUCT.size, protover, op, seq) + body


def unpack_packets(data: bytes) -> list[tuple[int, dict]]:
    """Decode one WebSocket binary frame into [(op, json_dict), ...], recursing into zlib/brotli batches."""
    events: list[tuple[int, dict]] = []
    offset = 0
    total = len(data)
    while offset + HEADER_STRUCT.size <= total:
        pkt_len, hdr_len, protover, op, _seq = HEADER_STRUCT.unpack_from(data, offset)
        if pkt_len < hdr_len or offset + pkt_len > total:
            break
        body = data[offset + hdr_len : offset + pkt_len]
        offset += pkt_len

        if op == OP_HEARTBEAT_REPLY:
            continue
        if op == OP_AUTH_REPLY:
            try:
                events.append((op, json.loads(body.decode("utf-8", "ignore"))))
            except Exception:  # noqa: BLE001
                pass
            continue
        if op != OP_SEND_SMS_REPLY:
            continue

        if protover == 2:
            events.extend(unpack_packets(zlib.decompress(body)))
        elif protover == 3:
            events.extend(unpack_packets(brotli.decompress(body)))
        else:
            try:
                obj = json.loads(body.decode("utf-8", "ignore"))
                if isinstance(obj, dict):
                    events.append((op, obj))
            except Exception:  # noqa: BLE001
                pass
    return events


def parse_bili_command(obj: dict) -> dict | None:
    """Convert a Bilibili CMD JSON message into /api/danmaku payload, or None if irrelevant."""
    cmd = str(obj.get("cmd") or "")
    if cmd == "DANMU_MSG" or cmd.startswith("DANMU_MSG:"):
        info = obj.get("info")
        if not isinstance(info, list) or len(info) < 3:
            return None
        text = str(info[1] or "").strip()
        user_info = info[2] if isinstance(info[2], list) else []
        nick = str(user_info[1] if len(user_info) > 1 else "").strip() or "观众"
        if not text:
            return None
        return {"user": nick, "text": text, "gift": 0, "source": "bilibili"}

    if cmd == "SEND_GIFT":
        d = obj.get("data") or {}
        uname = str(d.get("uname") or "").strip() or "观众"
        gift_name = str(d.get("giftName") or "").strip() or "礼物"
        try:
            num = int(d.get("num") or 1)
        except (TypeError, ValueError):
            num = 1
        try:
            total_coin = int(d.get("total_coin") or 0) or int(d.get("price") or 0) * num
        except (TypeError, ValueError):
            total_coin = 0
        # 1000 gold coin = 1 RMB (~10 battery); keep >= 1 so gift jumps queue
        gift_val = max(1.0, round(total_coin / 1000.0, 2))
        return {"user": uname, "text": "", "gift": gift_val, "gift_item": gift_name, "source": "bilibili"}

    if cmd == "SUPER_CHAT_MESSAGE":
        d = obj.get("data") or {}
        u = d.get("user_info") or {}
        uname = str(u.get("uname") or "").strip() or "观众"
        msg = str(d.get("message") or "").strip()
        try:
            price = float(d.get("price") or 30)
        except (TypeError, ValueError):
            price = 30.0
        return {"user": uname, "text": msg, "gift": max(1.0, price), "gift_item": "醒目留言", "source": "bilibili"}

    if cmd == "INTERACT_WORD":
        d = obj.get("data") or {}
        uname = str(d.get("uname") or "").strip() or "观众"
        msg_type = int(d.get("msg_type") or 0)
        if msg_type == 1:
            return {"kind": "enter", "user": uname, "source": "bilibili"}
        if msg_type == 2:
            return {"kind": "follow", "user": uname, "source": "bilibili"}
        return None

    if cmd == "LIKE_INFO_V3_CLICK":
        d = obj.get("data") or {}
        uname = str(d.get("uname") or "").strip() or "观众"
        return {"kind": "like", "user": uname, "source": "bilibili"}

    return None


class BilibiliDanmakuClient:
    def __init__(
        self,
        http: aiohttp.ClientSession,
        on_event: Callable[[dict], Awaitable[None]],
        log_fn: Callable[[str, str], None] | None = None,
    ):
        self.http = http
        self.on_event = on_event
        self.log = log_fn or (lambda lvl, msg: None)
        self.room_id: int = 0
        self.connected: bool = False
        self.received: int = 0
        self.last_error: str = ""
        self._task: asyncio.Task | None = None
        self._stop = False

    def status(self) -> dict:
        return {
            "room_id": self.room_id,
            "connected": self.connected,
            "running": self._task is not None and not self._task.done(),
            "received": self.received,
            "last_error": self.last_error,
        }

    async def start(self, room_id: int) -> None:
        await self.stop()
        self.room_id = int(room_id)
        if self.room_id <= 0:
            return
        self._stop = False
        self.last_error = ""
        self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        self._stop = True
        self.connected = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def _fetch_conn_info(self, room_id: int) -> tuple[str, str, list[dict]]:
        headers = {"User-Agent": UA, "Referer": f"https://live.bilibili.com/{room_id}"}
        buvid3 = ""
        buvid4 = ""
        async with self.http.get(
            "https://api.bilibili.com/x/frontend/finger/spi",
            headers={"User-Agent": UA},
            timeout=aiohttp.ClientTimeout(total=8),
        ) as r:
            spi = await r.json(content_type=None)
            buvid3 = (spi.get("data") or {}).get("b_3") or ""
            buvid4 = (spi.get("data") or {}).get("b_4") or ""

        cookie = f"buvid3={buvid3}; buvid4={buvid4}"
        async with self.http.get(
            "https://api.bilibili.com/x/web-interface/nav",
            headers={**headers, "Cookie": cookie},
            timeout=aiohttp.ClientTimeout(total=8),
        ) as r:
            nav = await r.json(content_type=None)
        wbi = (nav.get("data") or {}).get("wbi_img") or {}
        img_key = str(wbi.get("img_url") or "").rsplit("/", 1)[-1].split(".")[0]
        sub_key = str(wbi.get("sub_url") or "").rsplit("/", 1)[-1].split(".")[0]

        # Resolve real room_id in case short_id was entered
        real_room = room_id
        async with self.http.get(
            f"https://api.live.bilibili.com/room/v1/Room/room_init?id={room_id}",
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=8),
        ) as r:
            ri = await r.json(content_type=None)
            if ri.get("code") == 0 and (ri.get("data") or {}).get("room_id"):
                real_room = int(ri["data"]["room_id"])

        signed = wbi_sign({"id": str(real_room), "type": "0"}, img_key, sub_key)
        url = "https://api.live.bilibili.com/xlive/web-room/v1/index/getDanmuInfo?" + urllib.parse.urlencode(signed)
        async with self.http.get(
            url,
            headers={**headers, "Cookie": cookie},
            timeout=aiohttp.ClientTimeout(total=8),
        ) as r:
            dm = await r.json(content_type=None)
        if dm.get("code") != 0:
            raise RuntimeError(f"getDanmuInfo code={dm.get('code')} msg={dm.get('message')}")
        data = dm.get("data") or {}
        token = str(data.get("token") or "")
        hosts = data.get("host_list") or [{"host": "broadcastlv.chat.bilibili.com", "wss_port": 443}]
        return buvid3, token, hosts

    async def _run_loop(self) -> None:
        backoff = 2
        while not self._stop:
            try:
                buvid3, token, hosts = await self._fetch_conn_info(self.room_id)
                host_info = hosts[0]
                ws_url = f"wss://{host_info['host']}:{host_info.get('wss_port', 443)}/sub"
                headers = {
                    "User-Agent": UA,
                    "Origin": "https://live.bilibili.com",
                    "Referer": f"https://live.bilibili.com/{self.room_id}",
                }
                async with self.http.ws_connect(ws_url, headers=headers, heartbeat=None) as ws:
                    auth_payload = json.dumps({
                        "uid": 0,
                        "roomid": self.room_id,
                        "protover": 3,
                        "buvid": buvid3,
                        "platform": "web",
                        "type": 2,
                        "key": token,
                    }, separators=(",", ":")).encode("utf-8")
                    await ws.send_bytes(pack_packet(OP_AUTH, auth_payload, protover=1))
                    self.connected = True
                    self.last_error = ""
                    backoff = 2
                    self.log("info", f"B站弹幕已连接：房间 {self.room_id}")

                    async def heartbeat():
                        while True:
                            await asyncio.sleep(30)
                            await ws.send_bytes(pack_packet(OP_HEARTBEAT, b"[object Object]", protover=1))

                    hb_task = asyncio.create_task(heartbeat())
                    try:
                        async for frame in ws:
                            if frame.type != aiohttp.WSMsgType.BINARY:
                                continue
                            for op, obj in unpack_packets(frame.data):
                                if op == OP_AUTH_REPLY:
                                    continue
                                ev = parse_bili_command(obj)
                                if ev is not None:
                                    self.received += 1
                                    await self.on_event(ev)
                    finally:
                        hb_task.cancel()
                        self.connected = False
            except asyncio.CancelledError:
                self.connected = False
                raise
            except Exception as e:  # noqa: BLE001
                self.connected = False
                self.last_error = f"{type(e).__name__}: {str(e)[:120]}"
                self.log("warn", f"B站弹幕连接断开（{self.last_error}），{backoff}s 后重连")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)
