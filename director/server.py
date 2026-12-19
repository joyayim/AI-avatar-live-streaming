"""AI 数字人直播 · 导播服务 (Mac)

  弹幕 ──▶ /api/danmaku ──▶ 过滤 ▸ 识别 ▸ 排队 ──▶ LLM(人设) ──▶ 本机 TTS(MLX OmniVoice) ──▶ 渲染器
                                                                                         │ WebRTC / Vidu RTC
  OBS 浏览器源 ◀── /stage  (数字人画面 + 字幕 + 弹幕 + 说明卡 + "AI 实时生成画面"标识) ◀──┘
  /console  主播控制台：开播/下播、模拟弹幕、直接说话、打断、队列、过滤记录、音色切换

Ports: this service 8795 (same as cyber-xiaoya-live, so its danmaku collector posts here unchanged),
LiveTalking 8010 when the local renderer is selected; Vidu uses the cloud component service.
"""
from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from live.room import LiveRoom  # noqa: E402

DEFAULTS = {
    "server": {"host": "127.0.0.1", "port": 8795},
    "renderer": {"provider": "livetalking"},
    "livetalking": {"url": "http://127.0.0.1:8010", "avatar_id": ""},
    "vidu": {"model": "vidu-s3", "resolution": "720p", "api_base_url": "https://api.vidu.cn",
             "api_key_env": "VIDU_API_KEY", "api_key_file": "~/.config/vidu/api_key",
             "avatar_id": "", "image_uri": "", "persona": ""},
    "llm": {"base_url": "", "model": "", "api_key": "", "key_file": "", "temperature": 0.8,
            "max_tokens": 200, "history_turns": 12, "fallback_models": []},
    "tts": {"provider": "mlx", "voice": "", "voices_dir": "voices", "mlx_model": "mlx-community/OmniVoice-bfloat16",
            "mlx_lang": "zh", "mlx_num_steps": 32, "edge_voice": "zh-CN-XiaoxiaoNeural", "say_voice": "Tingting"},
    "avatar": {"name": "小A", "persona_file": "persona.md",
               "greeting_instruction": "用一句话热情地跟直播间观众打招呼，告诉大家可以发弹幕跟你聊天",
               "idle_topics": []},
    "schedule": {"interval_seconds": 3, "policy": "gift_first_fifo", "max_age_seconds": 180, "max_queue": 200,
                 "idle_prompt_after_seconds": 45, "speech_gap_seconds": 0.6, "auto_start": False},
    "bilibili": {"room_id": 0, "auto_connect": False},
    "actions": [],
    "wardrobe": {},
    "moderation_file": "moderation.json",
    "stage_panel_file": "stage_panel.json",
}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


CFG_PATH = ROOT / "config.json"


def load_cfg() -> dict:
    if not CFG_PATH.exists():
        example = ROOT / "config.example.json"
        if example.exists():
            CFG_PATH.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    user = json.loads(CFG_PATH.read_text(encoding="utf-8")) if CFG_PATH.exists() else {}
    return deep_merge(DEFAULTS, user)


def make_saver(cfg: dict):
    def save():
        try:
            user = json.loads(CFG_PATH.read_text(encoding="utf-8")) if CFG_PATH.exists() else {}
            user.setdefault("schedule", {}).update({k: cfg["schedule"][k] for k in
                                                    ("interval_seconds", "idle_prompt_after_seconds", "policy")})
            user.setdefault("tts", {}).update({"provider": cfg["tts"]["provider"], "voice": cfg["tts"].get("voice", "")})
            llm_src = cfg.get("llm") or {}
            llm_dst = user.setdefault("llm", {})
            for k in ("base_url", "model", "api_key"):
                if k in llm_src:
                    llm_dst[k] = llm_src[k]
            if (cfg.get("avatar") or {}).get("name"):
                user.setdefault("avatar", {})["name"] = cfg["avatar"]["name"]
            if "bilibili" in cfg:
                user.setdefault("bilibili", {}).update({"room_id": cfg["bilibili"].get("room_id", 0)})
            CFG_PATH.write_text(json.dumps(user, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            print("save config failed:", e)
    return save


def ok(data=None):
    return web.json_response({"ok": True, **(data or {})}, dumps=lambda o: json.dumps(o, ensure_ascii=False))


async def body_of(request) -> dict:
    try:
        return await request.json()
    except Exception:  # noqa: BLE001
        return {}


def parse_danmaku(b: dict) -> tuple[str, str, float, str]:
    """Accepts gary's {user,text,gift} and cyber-xiaoya-danmaku's {nick,content,kind,gift_value,...}."""
    user = b.get("user") or b.get("nick") or b.get("nickname") or (b.get("user_info") or {}).get("nickname") or "观众"
    text = b.get("text") if "user" in b else (b.get("content") or b.get("text") or "")
    gift = 0.0
    try:
        gift = float(b.get("gift") or 0)
    except (TypeError, ValueError):
        gift = 1.0 if b.get("gift") else 0.0
    if b.get("kind") == "gift":
        try:
            gift = max(gift, float(b.get("gift_value") or 0) or float(b.get("gift_num") or 1))
        except (TypeError, ValueError):
            gift = max(gift, 1.0)
        if not b.get("content"):
            text = ""
    source = b.get("platform") or b.get("source") or "api"
    return str(user), str(text or ""), gift, str(source)


def build_app(cfg: dict) -> web.Application:
    app = web.Application(client_max_size=20 * 1024 ** 2)

    async def on_startup(app):
        app["http"] = aiohttp.ClientSession()
        room = LiveRoom(ROOT, cfg, app["http"], make_saver(cfg))
        app["room"] = room
        room.lt_alive = await room.renderer_alive()
        if room.renderer_provider == "vidu":
            status = room.vidu.status()
            if status["ready"]:
                room.log("info", "Vidu 组件会话已连接")
            elif not status["configured"]:
                room.log("warn", "Vidu 尚未配置 API Key 和形象 ID；不会自动启动计费会话")
            else:
                room.log("info", "Vidu 组件已配置；点击控制台「开播」并确认费用后创建会话")
        elif room.lt_alive:
            room.log("info", f"LiveTalking 已连接：{cfg['livetalking']['url']}")
        else:
            room.log("warn", f"LiveTalking 未启动（{cfg['livetalking']['url']}），先运行 启动-数字人直播-Mac.command")
        if not room.llm.configured():
            room.log("warn", "LLM 未配置：编辑 director/config.json 或在控制台填写 llm.base_url / model / api_key")
        app["preload"] = asyncio.create_task(preload(room))
        app["health_poll"] = asyncio.create_task(health_poll(room))
        bili_cfg = cfg.get("bilibili") or {}
        if bili_cfg.get("auto_connect") and int(bili_cfg.get("room_id") or 0) > 0:
            await room.connect_bilibili(int(bili_cfg["room_id"]))
        if (cfg.get("schedule") or {}).get("auto_start") and room.renderer_provider == "livetalking":
            await room.start(greet=False)
        elif (cfg.get("schedule") or {}).get("auto_start"):
            room.log("warn", "已跳过 Vidu 自动开播，避免未确认时启动按时长计费会话")

    async def health_poll(room):
        try:
            while True:
                await asyncio.sleep(2 if not room.lt_alive else 10)
                alive = await room.renderer_alive()
                if alive != room.lt_alive:
                    room.lt_alive = alive
                    label = "Vidu 组件" if room.renderer_provider == "vidu" else "LiveTalking"
                    detail = "已上线" if alive else "连接断开"
                    room.log("info" if alive else "warn", f"{label} {detail}")
                    room.broadcast("state")
                    if room.vidu and room.live and not alive:
                        await room.stop()
                        room.log("warn", "Vidu 连接异常，已自动停止直播调度并尝试关闭计费会话")
        except asyncio.CancelledError:
            pass

    async def preload(room):
        room.log("info", f"加载语音引擎：{room.tts.provider_name} …")
        await room.tts.preload()
        st = room.tts.status()
        room.log("info" if not st["error"] else "warn",
                 f"语音引擎就绪：{st['provider']}" + (f"（{st['error']}）" if st["error"] else ""))
        room.broadcast("state")

    async def on_cleanup(app):
        for name in ("preload", "health_poll"):
            task = app.get(name)
            if task and not task.done():
                task.cancel()
        if app.get("room"):
            await app["room"].bili.stop()
            if app["room"].vidu:
                await app["room"].vidu.close()
        await app["http"].close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    R = lambda req: req.app["room"]  # noqa: E731

    async def page(name):
        return web.FileResponse(ROOT / "static" / name)

    async def index(_):
        raise web.HTTPFound("/console")

    async def console(_):
        return await page("console.html")

    async def stage(_):
        return await page("stage.html")

    async def state(req):
        return ok(R(req).snapshot())

    async def stage_config(req):
        room = R(req)
        panel_path = ROOT / cfg.get("stage_panel_file", "stage_panel.json")
        if not panel_path.exists():
            panel_path = ROOT / "stage_panel.example.json"
        panel = json.loads(panel_path.read_text(encoding="utf-8")) if panel_path.exists() else {}
        wardrobe = cfg.get("wardrobe") or {}
        lt_url = cfg["livetalking"]["url"]
        avatar = wardrobe.get(room.outfit) if room.outfit else cfg["livetalking"].get("avatar_id", "")
        return ok({"livetalking": lt_url, "avatar": avatar or "", "panel": panel,
                   "name": room.avatar_cfg.get("name"), "renderer_provider": room.renderer_provider,
                   "renderer_ready": room.lt_alive,
                   "vidu_rtc": room.vidu.rtc_config() if room.vidu else None})

    async def danmaku(req):
        b = await body_of(req)
        kind = str(b.get("kind") or "").strip().lower()
        if kind in ("enter", "like", "follow"):
            user, _text, _gift, source = parse_danmaku(b)
            return ok(await R(req).ingest_social(kind, user, source))
        if kind in ("member", "social", "room_stats"):
            return ok({"accepted": False, "ignored": kind})
        user, text, gift, source = parse_danmaku(b)
        gift_item = str(b.get("gift_item") or "").strip()
        if not text and gift <= 0:
            return ok({"accepted": False, "reason": "empty"})
        return ok(await R(req).ingest(user, text, gift, source, gift_item=gift_item))

    async def live_on(req):
        body = await body_of(req)
        room = R(req)
        remote = (req.remote or "").removeprefix("::ffff:")
        if room.vidu and remote not in {"127.0.0.1", "::1"}:
            return web.json_response({"ok": False, "msg": "Vidu 计费开播只允许从 Mac 本机控制台发起"}, status=403)
        result = await room.start(confirm_paid_renderer=body.get("confirm_paid_renderer") is True)
        if not result.get("ok"):
            return web.json_response(result, status=409)
        return ok(result)

    async def live_off(req):
        return ok(await R(req).stop())

    async def say(req):
        b = await body_of(req)
        text = (b.get("text") or "").strip()
        if not text:
            return ok({"ok": False})
        if b.get("interrupt"):
            await R(req).interrupt()
        if b.get("mode") == "chat":
            await R(req).operator_chat(text)
        else:
            await R(req).speak_text(text)
        return ok()

    async def interrupt(req):
        await R(req).interrupt()
        return ok()

    async def next_now(req):
        R(req).kick()
        return ok()

    async def settings(req):
        R(req).update_settings(await body_of(req))
        return ok()

    async def reset_memory(req):
        R(req).llm.reset_history()
        R(req).log("info", "已清空对话记忆")
        return ok()

    async def action(req):
        b = await body_of(req)
        room = R(req)
        sid = room.target_sid()
        if b.get("expression") is not None:
            expr = await room.trigger_expression(str(b.get("expression") or "neutral"),
                                                 duration=float(b.get("duration") or 4.5),
                                                 reason="控制台触发")
            return ok({"expression": expr})
        if room.vidu:
            return ok({"note": "Vidu 组件通过自然语言动作提示控制表演"})
        if not sid:
            return ok({"ok": False, "msg": "舞台页未连接"})
        await room.lt.set_audiotype(sid, int(b.get("audiotype", 1)))
        return ok()

    async def set_expression_api(req):
        b = await body_of(req)
        room = R(req)
        expr = await room.trigger_expression(str(b.get("expression") or "neutral"),
                                             duration=float(b.get("duration") or 4.5),
                                             reason="控制台表情")
        return ok({"expression": expr})

    async def outfit(req):
        b = await body_of(req)
        asyncio.create_task(R(req)._swap_outfit(b.get("name") or ""))
        return ok()

    async def stage_register(req):
        b = await body_of(req)
        return ok(R(req).register_stage(b.get("client_id", ""), b.get("sessionid", ""), b.get("role", "obs"),
                                        b.get("avatar", "")))

    async def stage_heartbeat(req):
        b = await body_of(req)
        return ok({"known": R(req).stage_heartbeat(b.get("client_id", ""))})

    async def stage_release(req):
        b = await body_of(req)
        R(req).release_stage(b.get("client_id", ""))
        return ok()

    async def lt_offer(req):
        """Proxy WebRTC SDP /offer to LiveTalking so /stage stays same-origin (no CORS/mixed-port issues)."""
        if cfg.get("renderer", {}).get("provider", "livetalking") == "vidu":
            return web.json_response({"code": -1, "msg": "当前渲染器使用 Vidu RTC"}, status=409)
        b = await body_of(req)
        lt_url = cfg["livetalking"]["url"].rstrip("/")
        if not b.get("avatar") and cfg["livetalking"].get("avatar_id"):
            b["avatar"] = cfg["livetalking"]["avatar_id"]
        try:
            async with req.app["http"].post(lt_url + "/offer", json=b,
                                            timeout=aiohttp.ClientTimeout(total=15)) as r:
                data = await r.json(content_type=None)
                return web.json_response(data, status=r.status)
        except Exception as e:  # noqa: BLE001
            return web.json_response({"code": -1, "msg": f"连接 LiveTalking 失败: {e}"}, status=502)

    async def obs_layers(req):
        host_cfg = cfg["server"]["host"]
        fallback_host = "127.0.0.1" if host_cfg == "0.0.0.0" else host_cfg
        req_host = (req.host or "").strip()
        if req_host and not req_host.startswith("0.0.0.0"):
            base = f"http://{req_host}"
        else:
            base = f"http://{fallback_host}:{cfg['server']['port']}"
        return ok({
            "layers": [
                {"key": "avatar", "name": "数字人画面", "width": 1080, "height": 1920,
                 "url": f"{base}/stage?obs=1&role=obs&layer=avatar"},
                {"key": "overlay", "name": "弹幕叠层", "width": 1080, "height": 1920,
                 "url": f"{base}/stage?overlay=1"},
                {"key": "overlay_douyin", "name": "抖音横屏叠层", "width": 1296, "height": 1080,
                 "url": f"{base}/stage?overlay=1&layout=douyin"},
                {"key": "all", "name": "画面加叠层", "width": 1080, "height": 1920,
                 "url": f"{base}/stage?obs=1&role=obs&layer=all"},
            ]
        })

    async def avatars_list(req):
        lt_url = cfg["livetalking"]["url"].rstrip("/")
        try:
            async with req.app["http"].get(lt_url + "/api/avatars",
                                           timeout=aiohttp.ClientTimeout(total=3)) as r:
                if r.status == 200:
                    data = await r.json(content_type=None)
                    items = (data.get("data") or {}).get("avatars")
                    if isinstance(items, list):
                        return ok({"avatars": items})
        except Exception:  # noqa: BLE001
            pass
        avatars_dir = ROOT.parent / "LiveTalking" / "data" / "avatars"
        found = []
        if avatars_dir.is_dir():
            for d in sorted(avatars_dir.iterdir()):
                if d.is_dir() and not d.name.startswith("."):
                    found.append({"avatar_id": d.name, "name": d.name})
        return ok({"avatars": found})

    async def avatar_thumb(req):
        avatar_id = (req.query.get("avatar") or cfg["livetalking"].get("avatar_id") or "").strip()
        if not avatar_id or "/" in avatar_id or "\\" in avatar_id or ".." in avatar_id:
            raise web.HTTPNotFound()
        thumb = ROOT.parent / "LiveTalking" / "data" / "avatars" / avatar_id / "thumbnail.jpg"
        if not thumb.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(thumb)

    async def llm_config(req):
        R(req).update_llm_config(await body_of(req))
        return ok()

    async def get_persona(req):
        pf = ROOT / (cfg.get("avatar", {}).get("persona_file") or "persona.md")
        text = pf.read_text(encoding="utf-8") if pf.is_file() else ""
        return ok({"persona": text, "name": cfg.get("avatar", {}).get("name") or "小A"})

    async def set_persona(req):
        b = await body_of(req)
        pf = ROOT / (cfg.get("avatar", {}).get("persona_file") or "persona.md")
        if "persona" in b:
            pf.write_text(str(b["persona"] or ""), encoding="utf-8")
        if (b.get("name") or "").strip():
            R(req).update_llm_config({"name": b["name"].strip()})
        R(req).log("info", "已保存人设")
        return ok()

    async def health(req):
        room = R(req)
        room.lt_alive = await room.renderer_alive()
        return ok({"livetalking": room.lt_alive if room.renderer_provider == "livetalking" else None,
                   "renderer_provider": room.renderer_provider, "renderer_ready": room.lt_alive,
                   "renderer_status": room.vidu.status() if room.vidu else None,
                   "tts": room.tts.status(), "bilibili": room.bili.status()})

    async def bili_connect(req):
        b = await body_of(req)
        try:
            rid = int(b.get("room_id") or 0)
        except (TypeError, ValueError):
            return web.json_response({"ok": False, "msg": "无效房间号"}, status=400)
        return ok({"bilibili": await R(req).connect_bilibili(rid)})

    async def bili_disconnect(req):
        return ok({"bilibili": await R(req).disconnect_bilibili()})

    async def events(req):
        room = R(req)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                                           "Connection": "keep-alive"})
        await resp.prepare(req)
        q: asyncio.Queue = asyncio.Queue()
        room.subscribers.append(q)
        try:
            await resp.write(f"data: {json.dumps({'event': 'hello', 'data': {}})}\n\n".encode())
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15)
                    await resp.write(f"data: {msg}\n\n".encode("utf-8"))
                except asyncio.TimeoutError:
                    await resp.write(b": ping\n\n")
        except (asyncio.CancelledError, ConnectionResetError, RuntimeError):
            pass
        finally:
            if q in room.subscribers:
                room.subscribers.remove(q)
        return resp

    app.router.add_get("/", index)
    app.router.add_get("/console", console)
    app.router.add_get("/stage", stage)
    app.router.add_get("/api/state", state)
    app.router.add_get("/api/stage/config", stage_config)
    app.router.add_get("/api/events", events)
    app.router.add_post("/api/danmaku", danmaku)
    app.router.add_post("/api/live/start", live_on)
    app.router.add_post("/api/live/stop", live_off)
    app.router.add_post("/api/say", say)
    app.router.add_post("/api/interrupt", interrupt)
    app.router.add_post("/api/next", next_now)
    app.router.add_post("/api/settings", settings)
    app.router.add_post("/api/memory/reset", reset_memory)
    app.router.add_post("/api/action", action)
    app.router.add_post("/api/expression", set_expression_api)
    app.router.add_post("/api/outfit", outfit)
    app.router.add_post("/api/stage/register", stage_register)
    app.router.add_post("/api/stage/heartbeat", stage_heartbeat)
    app.router.add_post("/api/stage/release", stage_release)
    app.router.add_post("/api/lt/offer", lt_offer)
    app.router.add_get("/api/obs", obs_layers)
    app.router.add_get("/api/avatars", avatars_list)
    app.router.add_get("/api/avatar/thumb", avatar_thumb)
    app.router.add_post("/api/llm/config", llm_config)
    app.router.add_get("/api/persona", get_persona)
    app.router.add_post("/api/persona", set_persona)
    app.router.add_get("/api/health", health)
    app.router.add_post("/api/bilibili/connect", bili_connect)
    app.router.add_post("/api/bilibili/disconnect", bili_disconnect)
    app.router.add_static("/static", ROOT / "static")
    return app


def main():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    cfg = load_cfg()
    host, port = cfg["server"]["host"], int(cfg["server"]["port"])
    print(f"导播服务 → 控制台 http://{host}:{port}/console   OBS 舞台 http://{host}:{port}/stage", flush=True)
    web.run_app(build_app(cfg), host=host, port=port, print=None)


if __name__ == "__main__":
    main()
