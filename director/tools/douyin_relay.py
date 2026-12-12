#!/usr/bin/env python3
"""抖音弹幕采集器 → 导播服务 (/api/danmaku) 转发器。

Adapted from cyber-xiaoya/cyber-xiaoya-live tools/douyin_relay.py, using aiohttp
(already included in director/.venv, zero extra dependencies).

Usage:
    director/.venv/bin/python director/tools/douyin_relay.py --room <房间号>
"""
from __future__ import annotations

import argparse
import asyncio
import json

import aiohttp


def _as_int(v, default=0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def to_bridge_payload(msg: dict) -> dict | None:
    """把 douyinLive 的一条消息翻译成 /api/danmaku 请求体；不关心的消息返回 None。"""
    if not isinstance(msg, dict) or msg.get("type") == "system":
        return None
    method = msg.get("method") or ""
    user = msg.get("user") or {}
    nick = str(user.get("nickname") or "").strip()

    if method == "WebcastChatMessage":
        content = str(msg.get("content") or "").strip()
        if not nick or not content:
            return None
        return {"nick": nick, "content": content, "text": content, "platform": "抖音", "kind": ""}

    if method in ("WebcastGiftMessage", "WebcastLightGiftMessage", "WebcastBindingGiftMessage"):
        inner = msg.get("msg") if method == "WebcastBindingGiftMessage" else msg
        if not isinstance(inner, dict) or not inner:
            return None
        if method == "WebcastBindingGiftMessage":
            nick = str(((inner.get("user") or {}).get("nickname")) or nick).strip()
        gift = inner.get("gift") or {}
        item = str(gift.get("name") or "").strip()
        if not nick or not item:
            return None
        grouped = bool(inner.get("groupId"))
        if grouped and not _as_int(inner.get("repeatEnd")):
            return None
        num = max(
            _as_int(inner.get("repeatCount")),
            _as_int(inner.get("comboCount")),
            _as_int(inner.get("totalCount")),
            _as_int(inner.get("count")),
            _as_int(inner.get("groupCount")),
            1,
        )
        return {
            "kind": "gift",
            "nick": nick,
            "gift_item": item,
            "gift_num": num,
            "gift_value": _as_int(gift.get("diamondCount")),
            "platform": "抖音",
            "content": item,
            "text": item,
        }

    return None


async def relay(room: str, ws_base: str, bridge: str, verbose: bool) -> None:
    url = f"{ws_base.rstrip('/')}/ws/{room}"
    push_url = f"{bridge.rstrip('/')}/api/danmaku"
    backoff = 3
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as cli:
        while True:
            try:
                async with cli.ws_connect(url, heartbeat=20) as ws:
                    print(f"[relay] 已连接 {url}", flush=True)
                    backoff = 3
                    async for frame in ws:
                        if frame.type != aiohttp.WSMsgType.TEXT:
                            continue
                        try:
                            msg = json.loads(frame.data)
                        except (ValueError, TypeError):
                            continue
                        if isinstance(msg, dict) and msg.get("type") == "system":
                            if verbose:
                                print(f"[relay] 系统: {msg.get('code')} {msg.get('message') or ''}", flush=True)
                            continue
                        payload = to_bridge_payload(msg)
                        if payload is None:
                            if verbose:
                                print(f"[relay] 忽略 {msg.get('method')}", flush=True)
                            continue
                        try:
                            async with cli.post(push_url, json=payload) as r:
                                if r.status >= 400:
                                    body = await r.text()
                                    print(f"[relay] 桥返回 {r.status}: {body[:120]}", flush=True)
                        except Exception as e:  # noqa: BLE001
                            print(f"[relay] 转发失败: {type(e).__name__}: {e}", flush=True)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                print(f"[relay] 连接断开: {type(e).__name__}: {e} · {backoff}s 后重连", flush=True)
            await asyncio.sleep(backoff)
            backoff = min(backoff + 3, 30)


def main() -> None:
    ap = argparse.ArgumentParser(description="抖音弹幕 → 导播服务转发器")
    ap.add_argument("--room", required=True, help="抖音直播间号（房间号，不是昵称）")
    ap.add_argument("--ws-base", default="ws://127.0.0.1:1089", help="douyinLive 服务地址")
    ap.add_argument("--bridge", default="http://127.0.0.1:8795", help="导播服务地址")
    ap.add_argument("--verbose", action="store_true", help="打印被忽略的消息类型")
    args = ap.parse_args()
    try:
        asyncio.run(relay(args.room, args.ws_base, args.bridge, args.verbose))
    except KeyboardInterrupt:
        print("\n[relay] 已退出", flush=True)


if __name__ == "__main__":
    main()
