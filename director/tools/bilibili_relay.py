#!/usr/bin/env python3
"""独立的 B 站直播间弹幕 → 导播台 (/api/danmaku) 转发脚本（也可直接在导播台内自动连接）。

Usage:
    director/.venv/bin/python director/tools/bilibili_relay.py --room 5319106
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live.bilibili import BilibiliDanmakuClient  # noqa: E402


async def run(room: int, bridge: str) -> None:
    push_url = bridge.rstrip("/") + "/api/danmaku"
    async with aiohttp.ClientSession() as http:
        async def on_event(ev: dict) -> None:
            print(f"[bili] {ev.get('user')}: {ev.get('text') or ev.get('gift_item')}", flush=True)
            try:
                async with http.post(push_url, json=ev, timeout=aiohttp.ClientTimeout(total=5)) as r:
                    if r.status >= 400:
                        print(f"[bili] bridge {r.status}: {await r.text()}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[bili] forward failed: {e}", flush=True)

        client = BilibiliDanmakuClient(http, on_event, log_fn=lambda lvl, msg: print(f"[{lvl}] {msg}", flush=True))
        await client.start(room)
        while True:
            await asyncio.sleep(3600)


def main() -> None:
    ap = argparse.ArgumentParser(description="B 站直播间实时弹幕转发器")
    ap.add_argument("--room", type=int, required=True, help="B 站直播间房间号（如 5319106）")
    ap.add_argument("--bridge", default="http://127.0.0.1:8795", help="导播服务地址")
    args = ap.parse_args()
    try:
        asyncio.run(run(args.room, args.bridge))
    except KeyboardInterrupt:
        print("\n[bili] 已退出")


if __name__ == "__main__":
    main()
