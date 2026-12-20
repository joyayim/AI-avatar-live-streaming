"""One live room: danmaku in -> filter -> queue -> one line at a time -> LLM -> local TTS -> renderer.

Scheduling, filtering and the warm-up topic pool follow garycaogan/gary-ai-live-avatar (live/session.py):
  * every danmaku is filtered (moderation.json) and classified by rules (router.py), no LLM, no delay
  * gifts jump the queue, others are picked by policy; stale ones expire
  * the next one only runs after she has finished her current line
  * when the room is quiet, a warm-up topic is picked (each once per round)
The talking pipeline follows cyber-xiaoya/cyber-xiaoya-live (bridge.py):
  LLM stream -> split into sentences -> TTS on this Mac -> audio to the renderer, sentence by sentence.
The renderer is selected between local LiveTalking and Vidu S3 Avatar Component.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections import deque
from pathlib import Path

from .bilibili import BilibiliDanmakuClient
from .livetalking import LiveTalking
from .vidu import ViduComponent
from .llm import LLMClient, split_for_tts, SentenceStream
from .moderation import Moderator
from .queue import CommandQueue
from .router import VISUAL_KINDS, Command, classify, infer_danmaku_expression
from .tts import TTSManager

IDLE_TOPICS = [
    "刚泡了杯热茶坐下来，问问大家这会儿是在摸鱼还是刚下班",
    "吐槽一下今天点外卖选择困难症犯了，问问大家晚饭吃的啥",
    "随口说说屋里台灯刚调暖了一点，看着还挺舒服",
    "问问大家今天一天累不累，有没有遇到什么好玩的事",
    "聊聊最近单曲循环的一首歌，问问大家平时听啥",
    "聊聊最近在追的剧或者下饭视频，别剧透",
    "自言自语一句好想快点到周末，想睡个懒觉",
    "问问大家一般几点睡，是不是又打算熬夜刷手机了",
    "说说今天出门或者窗外天气咋样，冷不冷",
    "随便发会儿呆，叹口气说今天过得真快",
]
OUTFIT_TOPIC = "随口提一句可以点播换件衣服看看"
RENDER_LATENCY = 0.4   # audio posted -> heard on stream (LiveTalking buffering)
IDLE_EXPRESSIONS = ["curious", "shy", "happy"]
_AUTO_NICK_RE = re.compile(r"^[a-zA-Z0-9_]{7,}$")


def friendly_nick(user: str) -> str:
    """Suppress unreadable auto-generated ASCII handles like 'aiebdhsidwje' when speaking aloud."""
    u = (user or "").strip()
    if not u or u in {"观众", "朋友"}:
        return ""
    if _AUTO_NICK_RE.match(u):
        return ""
    return u


def pick_idle_topic(topics: list[str], used: set[str], last: str = "") -> str:
    fresh = [t for t in topics if t not in used]
    if not fresh:
        used.clear()
        fresh = [t for t in topics if t != last] or list(topics)
    topic = random.choice(fresh)
    used.add(topic)
    return topic


class LiveRoom:
    def __init__(self, root: Path, cfg: dict, http, save_cfg):
        self.root = root
        self.cfg = cfg
        self._save_cfg = save_cfg
        self.moderator = Moderator.from_file(root / cfg.get("moderation_file", "moderation.json"))
        s = cfg["schedule"]
        self.queue = CommandQueue(s["policy"], s["max_age_seconds"], s["max_queue"])
        self.llm = LLMClient(lambda: self.cfg.get("llm"))
        self.tts = TTSManager(lambda: self.cfg.get("tts"))
        self.lt = LiveTalking(http, cfg["livetalking"]["url"])
        self.renderer_provider = str((cfg.get("renderer") or {}).get("provider") or "livetalking").lower()
        if self.renderer_provider not in {"livetalking", "vidu"}:
            raise ValueError(f"未知 renderer.provider: {self.renderer_provider}")
        self.vidu = ViduComponent(http, cfg.get("vidu") or {}) if self.renderer_provider == "vidu" else None
        self.bili = BilibiliDanmakuClient(http, self._on_bili_event, self.log)

        self.live = False
        self._starting = False
        self.started_at = 0.0
        self.history: deque = deque(maxlen=80)
        self.filtered: deque = deque(maxlen=80)
        self.feed: deque = deque(maxlen=30)        # accepted danmaku shown on stage
        self.logs: deque = deque(maxlen=200)
        self.current: Command | None = None
        self.subtitle = ""
        self.speaking_until = 0.0
        self.last_exec_at = 0.0
        self.last_idle_at = 0.0
        self.idle_used: set[str] = set()
        self.last_idle_topic = ""
        self.outfit = ""                          # current wardrobe entry ("" = default avatar)
        self.expression = "neutral"
        self.expression_until = 0.0
        self.last_expr_at = 0.0
        self._last_idle_expr = ""
        self._was_speaking_expr = False
        self.last_enter_welcome_at = 0.0
        self.last_follow_thanks_at = 0.0
        self.recent_entrants: deque = deque(maxlen=20)
        self.lt_alive = False
        self.next_due: float | None = None
        self.swapping: dict | None = None
        self.stats = {"danmaku": 0, "filtered": 0, "gifts": 0, "replies": 0}

        self.stages: dict[str, dict] = {}         # client_id -> {sessionid, role, avatar, seen}
        self._missing_motion_warned: set[tuple[str, str]] = set()
        self.subscribers: list[asyncio.Queue] = []
        self._wake = asyncio.Event()
        self._kicked = False
        self._sched_task: asyncio.Task | None = None
        self._speak_task: asyncio.Task | None = None
        self._gen = 0
        self._sub_handles: list[asyncio.TimerHandle] = []

    # ---------- config helpers ----------
    @property
    def avatar_cfg(self) -> dict:
        return self.cfg.get("avatar") or {}

    def system_prompt(self) -> str:
        a = self.avatar_cfg
        pf = self.root / (a.get("persona_file") or "persona.md")
        text = pf.read_text(encoding="utf-8") if pf.is_file() else "你是一个AI虚拟主播。"
        return text.replace("{name}", a.get("name") or "小A")

    # ---------- events ----------
    def broadcast(self, event: str, data: dict | None = None) -> None:
        msg = json.dumps({"event": event, "data": data or {}}, ensure_ascii=False)
        for q in list(self.subscribers):
            if q.qsize() < 500:
                q.put_nowait(msg)

    def log(self, level: str, message: str) -> None:
        item = {"t": time.time(), "level": level, "msg": message}
        self.logs.appendleft(item)
        print(f"[{time.strftime('%H:%M:%S')}] {level.upper():5s} {message}", flush=True)
        self.broadcast("log", item)

    def snapshot(self) -> dict:
        now = time.time()
        elapsed = max(0, int(now - self.started_at)) if self.live and self.started_at else 0
        next_in = max(0.0, self.next_due - now) if (self.live and self.next_due is not None) else None
        return {
            "live": self.live, "starting": self._starting, "started_at": self.started_at, "elapsed": elapsed,
            "next_in": next_in, "swapping": self.swapping,
            "lt_alive": self.lt_alive, "livetalking_url": self.cfg["livetalking"]["url"],
            "renderer_provider": self.renderer_provider,
            "renderer_status": self.vidu.status() if self.vidu else {
                "provider": "livetalking", "ready": self.lt_alive, "configured": True,
            },
            "bilibili": self.bili.status(),
            "stage": self.active_stage(), "stages": list(self.stages.values()),
            "current": self.current.public() if self.current else None,
            "queue": [c.public() for c in self.queue.waiting()],
            "history": [c.public() for c in list(self.history)[:30]],
            "filtered": list(self.filtered)[:30],
            "feed": list(self.feed)[:12],
            "subtitle": self.subtitle,
            "speaking": now < self.speaking_until,
            "speaking_left": max(0.0, self.speaking_until - now),
            "expression": self.active_expression(),
            "expressions": ["neutral", "talk", "happy", "shy", "curious", "wave", "heart", "wink"],
            "outfit": self.outfit,
            "wardrobe": list((self.cfg.get("wardrobe") or {}).keys()),
            "actions": [a.get("label") or a["keywords"][0] for a in self.cfg.get("actions") or []],
            "tts": self.tts.status(),
            "llm": {"configured": self.llm.configured(),
                    "base_url": (self.cfg.get("llm") or {}).get("base_url") or "",
                    "model": (self.cfg.get("llm") or {}).get("model") or "",
                    "usage": self.llm.usage},
            "stats": self.stats,
            "settings": {
                "interval_seconds": self.cfg["schedule"]["interval_seconds"],
                "idle_prompt_after_seconds": self.cfg["schedule"]["idle_prompt_after_seconds"],
                "policy": self.queue.policy,
                "tts_provider": self.tts.provider_name,
                "voice": (self.cfg.get("tts") or {}).get("voice") or "",
                "name": self.avatar_cfg.get("name"),
            },
            "logs": list(self.logs)[:40],
        }

    # ---------- stage (the page OBS shows; owns the LiveTalking WebRTC session) ----------
    def register_stage(self, client_id: str, sessionid: str, role: str, avatar: str) -> dict:
        self.stages[client_id] = {"client_id": client_id, "sessionid": sessionid, "role": role or "obs",
                                  "avatar": avatar, "seen": time.time(), "joined": time.time()}
        self.log("info", f"舞台页已连接（{role or 'obs'}）session={sessionid[:8]}")
        self.broadcast("state")
        return {"ok": True}

    def stage_heartbeat(self, client_id: str) -> bool:
        st = self.stages.get(client_id)
        if st:
            st["seen"] = time.time()
        return st is not None

    def release_stage(self, client_id: str) -> None:
        if self.stages.pop(client_id, None):
            self.log("info", "舞台页断开")
            self.broadcast("state")

    def active_stage(self) -> dict | None:
        now = time.time()
        for cid in [c for c, s in self.stages.items() if now - s["seen"] > 20]:
            self.stages.pop(cid, None)
        if not self.stages:
            return None
        # OBS beats a preview tab; among equals the newest wins
        return max(self.stages.values(), key=lambda s: (s["role"] == "obs", s["joined"]))

    async def active_live_talking_sessions(self) -> list[str]:
        self.active_stage()  # prune stages whose pages stopped heartbeating
        session_ids = list({st["sessionid"] for st in self.stages.values() if st.get("sessionid")})
        if not session_ids or self.vidu:
            return session_ids
        sessions = await self.lt.sessions()
        if sessions is None:
            return session_ids  # Keep the current behavior if the admin endpoint is temporarily unavailable.
        available = {str(item.get("sessionid") or "") for item in sessions}
        return [session_id for session_id in session_ids if session_id in available]

    def active_expression(self) -> str:
        if self.expression != "neutral" and self.expression_until and time.time() >= self.expression_until:
            self.expression = "neutral"
            self.expression_until = 0.0
        return self.expression

    async def trigger_expression(self, expr: str, duration: float = 4.5, reason: str = "") -> str:
        norm = (expr or "neutral").strip().lower()
        if norm not in {"neutral", "talk", "happy", "shy", "curious", "wave", "heart", "wink"}:
            norm = "neutral"
        now = time.time()
        self.expression = norm
        self.expression_until = (now + float(duration)) if (norm != "neutral" and duration > 0) else 0.0
        self.last_expr_at = now
        sids = await self.active_live_talking_sessions()
        if self.vidu and self.vidu.active:
            try:
                await self.vidu.set_expression(norm)
            except Exception as exc:  # noqa: BLE001
                self.log("warn", f"Vidu 动作提示发送失败：{exc}")
        elif sids:
            results = await asyncio.gather(
                *(self.lt.set_expression(sid, norm, duration=float(duration)) for sid in sids),
                return_exceptions=True,
            )
            for sid, res in zip(sids, results):
                if isinstance(res, Exception):
                    self.log("warn", f"切换舞台动作失败（{sid[:8]}）：{res}")
                    continue
                data = res.get("data") if isinstance(res, dict) else None
                actual = data.get("expression") if isinstance(data, dict) else None
                available = data.get("available") if isinstance(data, dict) else None
                warning_key = (sid, norm)
                if norm != "neutral" and actual != norm and warning_key not in self._missing_motion_warned:
                    self._missing_motion_warned.add(warning_key)
                    names = ", ".join(sorted(str(name) for name in (available or ["neutral"]))) or "neutral"
                    self.log(
                        "warn",
                        f"形象没有「{norm}」动作帧库，当前回退到「{actual or 'neutral'}」；"
                        f"可用动作库：{names}。可用短视频运行 "
                        "LiveTalking/avatars/wav2lip/genmotion.py 导入。",
                    )
                elif actual == norm:
                    self._missing_motion_warned.discard(warning_key)
        self.broadcast("state")
        return norm

    def target_sid(self) -> str | None:
        st = self.active_stage()
        return st["sessionid"] if st else None

    async def renderer_alive(self) -> bool:
        return await self.vidu.alive() if self.vidu else await self.lt.alive()

    # ---------- danmaku ----------
    async def _on_bili_event(self, ev: dict) -> None:
        kind = str(ev.get("kind") or "").strip().lower()
        if kind in ("enter", "like", "follow"):
            await self.ingest_social(kind, str(ev.get("user") or "观众"), str(ev.get("source") or "bilibili"))
            return
        await self.ingest(
            ev.get("user") or "观众",
            ev.get("text") or "",
            float(ev.get("gift") or 0.0),
            ev.get("source") or "bilibili",
            str(ev.get("gift_item") or ""),
        )

    async def ingest_social(self, kind: str, user: str, source: str = "bilibili") -> dict:
        """Handle live social events (enter/like/follow) like a real streamer."""
        user = (user or "观众").strip()[:20]
        kind = (kind or "").strip().lower()
        now = time.time()
        spoken_name = friendly_nick(user)
        if kind == "like":
            if self.active_expression() == "neutral":
                expr = random.choice(["happy", "wink"])
                await self.trigger_expression(expr, duration=3.2, reason="观众点赞")
            self.broadcast("danmaku", {"user": user, "text": "点了赞", "gift": 0})
            return {"accepted": True, "kind": "like"}
        if kind == "follow":
            self.feed.appendleft({"t": now, "user": user, "text": "关注了主播", "gift": 0})
            self.broadcast("danmaku", {"user": user, "text": "关注了主播", "gift": 0})
            if self.live and now - self.last_follow_thanks_at >= 15.0:
                self.last_follow_thanks_at = now
                who = f"「{spoken_name}」" if spoken_name else "刚关注的朋友"
                await self.trigger_expression("heart", duration=4.8, reason="观众关注")
                self._run_speech(self._speak_llm(
                    f"【关注】{who}刚刚点了关注，开心比个心并简短真诚谢一句，别念乱码ID也别催礼物。",
                    record=False, label="感谢关注", fixed_expression="heart",
                ))
            return {"accepted": True, "kind": "follow"}
        if kind == "enter":
            self.recent_entrants.appendleft({"t": now, "user": user})
            self.broadcast("danmaku", {"user": user, "text": "进入直播间", "gift": 0})
            if (
                self.live
                and now >= self.speaking_until + 1.0
                and not self.queue.waiting()
                and now - self.last_enter_welcome_at >= 22.0
            ):
                self.last_enter_welcome_at = now
                who = f"「{spoken_name}」" if spoken_name else "刚进来的朋友"
                await self.trigger_expression("wave", duration=4.8, reason="欢迎进房")
                self._run_speech(self._speak_llm(
                    f"【进房】{who}刚进直播间，你正抬手挥手打招呼，像熟人一样随意欢迎一句并顺带问候一句，简短自然。",
                    record=False, label="欢迎进房", fixed_expression="wave",
                ))
                return {"accepted": True, "kind": "enter", "greeted": True}
            return {"accepted": True, "kind": "enter", "greeted": False}
        return {"accepted": False, "kind": kind}

    async def connect_bilibili(self, room_id: int) -> dict:
        rid = int(room_id or 0)
        self.cfg.setdefault("bilibili", {})["room_id"] = rid
        self._save_cfg()
        if rid <= 0:
            await self.bili.stop()
            self.broadcast("state")
            return self.bili.status()
        await self.bili.start(rid)
        self.broadcast("state")
        return self.bili.status()

    async def disconnect_bilibili(self) -> dict:
        await self.bili.stop()
        self.broadcast("state")
        return self.bili.status()

    async def ingest(self, user: str, text: str, gift: float = 0.0, source: str = "manual",
                     gift_item: str = "") -> dict:
        user = (user or "观众").strip()[:20]
        text = (text or "").strip()
        self.stats["danmaku"] += 1
        if gift > 0:
            self.stats["gifts"] += 1
        if text:
            verdict = self.moderator.check(user, text)
            if not verdict.ok:
                item = {"t": time.time(), "user": user, "text": text, "category": verdict.category,
                        "reason": verdict.reason, "source": source}
                self.filtered.appendleft(item)
                self.stats["filtered"] += 1
                self.broadcast("state")
                return {"accepted": False, **item}
        cmd = classify(user, text, gift)
        if gift_item and not cmd.item:
            cmd.item = gift_item
        self._localize(cmd)
        show_text = text or (f"送出 {gift_item}" if gift_item else f"送出礼物 ×{gift:g}")
        self.feed.appendleft({"t": time.time(), "user": user, "text": show_text, "gift": gift})
        self.queue.push(cmd)
        self.broadcast("danmaku", {"user": user, "text": show_text, "gift": gift})
        self.broadcast("state")
        if self.live:
            self._wake.set()
        else:
            self.log("info", f"未开播，弹幕已排队：{user}：{show_text}")
        return {"accepted": True, "command": cmd.public()}

    def _localize(self, cmd: Command) -> None:
        """Map interaction commands onto the selected renderer's capabilities."""
        wardrobe: dict = self.cfg.get("wardrobe") or {}
        actions: list = self.cfg.get("actions") or []
        if cmd.kind == "reset":
            if wardrobe and self.outfit:
                cmd.kind, cmd.item = "outfit", ""
            else:
                cmd.kind, cmd.note = "chat", "已经是原来的样子"
            return
        if cmd.kind == "garment" or any(p.kind == "garment" for p in cmd.parts):
            hit = next((name for name in wardrobe if name in cmd.text or (cmd.item and (name in cmd.item or cmd.item in name))), None)
            if hit is None and wardrobe and cmd.item is None:   # "换件衣服" -> a random other outfit
                others = [n for n in wardrobe if n != self.outfit]
                hit = random.choice(others) if others else None
            if hit:
                cmd.kind, cmd.item, cmd.parts = "outfit", hit, []
            else:
                cmd.kind, cmd.parts, cmd.note = "chat", [], "衣柜里没有这件，按聊天处理"
            return
        if cmd.kind in VISUAL_KINDS:
            cmd.kind, cmd.parts, cmd.note = "chat", [], "当前形象不支持换背景/道具，按聊天处理"
            return
        if cmd.kind == "action":
            act = next((a for a in actions if any(k in cmd.text for k in a.get("keywords", []))), None)
            if act:
                cmd.asset = {
                    "name": act.get("label") or act["keywords"][0],
                    "expression": act.get("expression"),
                    "duration": float(act.get("duration") or 4.5),
                    "audiotype": act.get("audiotype"),
                }
            else:
                expr, dur = infer_danmaku_expression(cmd)
                cmd.asset = {"name": expr, "expression": expr, "duration": dur}

    # ---------- show control ----------
    async def start(self, greet: bool = True, confirm_paid_renderer: bool = False) -> dict:
        if self.live:
            return {"ok": True, "live": True}
        if self._starting:
            return {"ok": False, "msg": "渲染引擎正在启动，请稍候"}
        if self.vidu and not confirm_paid_renderer:
            return {"ok": False, "msg": "启动 Vidu 会创建按时长计费的会话，请在控制台确认费用后再开始"}
        self._starting = True
        try:
            if self.vidu:
                await self.vidu.start()
                self.lt_alive = True
                self.broadcast("state")
                deadline = time.monotonic() + 25
                while self.vidu.active and time.monotonic() < deadline:
                    if any(st.get("sessionid") == self.vidu.live_id for st in self.stages.values()):
                        break
                    await asyncio.sleep(0.2)
                if not self.vidu.active or not any(
                    st.get("sessionid") == self.vidu.live_id for st in self.stages.values()
                ):
                    await self.vidu.close()
                    self.lt_alive = False
                    self.broadcast("state")
                    return {"ok": False, "msg": "25 秒内没有 OBS 舞台接入 Vidu RTC，会话已关闭"}
            else:
                self.lt_alive = await self.lt.alive()
            self.live, self.started_at = True, time.time()
            self.last_exec_at = 0.0
            self.last_idle_at = time.time()
            self.log("info", "开播")
            self._sched_task = asyncio.create_task(self._scheduler())
            greeting = self.avatar_cfg.get("greeting_instruction") if greet else ""
            if greeting:
                await self.trigger_expression("wave", 5.0, reason="开场打招呼")
                self._run_speech(self._speak_llm(f"【开场】{greeting}", record=False, label="开场白", fixed_expression="wave"))
            self.broadcast("state")
            return {"ok": True, "live": True}
        except Exception as exc:  # noqa: BLE001
            if self.vidu:
                await self.vidu.close()
                self.lt_alive = False
            self.broadcast("state")
            self.log("error", f"渲染引擎启动失败：{exc}")
            return {"ok": False, "msg": str(exc)}
        finally:
            self._starting = False
            self.broadcast("state")

    async def stop(self) -> dict:
        self.live = False
        self.next_due = None
        if self._sched_task:
            self._sched_task.cancel()
        if self.vidu:
            await self.vidu.close()
            self.lt_alive = False
        self._wake.set()
        self.log("info", "下播")
        self.broadcast("state")
        return {"ok": True, "live": False}

    def kick(self) -> None:
        self._kicked = True
        self._wake.set()

    async def interrupt(self) -> None:
        self._gen += 1
        if self._speak_task and not self._speak_task.done():
            self._speak_task.cancel()
        for h in self._sub_handles:
            h.cancel()
        self._sub_handles.clear()
        sid = self.target_sid()
        if self.vidu and self.vidu.active:
            try:
                await self.vidu.interrupt()
            except Exception as e:  # noqa: BLE001
                self.log("warn", f"打断失败：{e}")
        elif sid:
            try:
                await self.lt.interrupt(sid)
            except Exception as e:  # noqa: BLE001
                self.log("warn", f"打断失败：{e}")
        self.speaking_until = time.time()
        self._set_subtitle("")
        self._wake.set()

    # ---------- scheduling (immediate wakeup when idle, throttled by interval_seconds under load) ----------
    async def _scheduler(self) -> None:
        try:
            while self.live:
                for gone in self.queue.expire():
                    self.history.appendleft(gone)
                cmd = self.queue.pick()
                if cmd:
                    interval = self.cfg["schedule"]["interval_seconds"]
                    earliest = (self.last_exec_at + interval) if self.last_exec_at > 0 else 0.0
                    if earliest > time.time() or self._busy_until() > time.time():
                        await self._wait_turn(earliest)
                        if not self.live:
                            break
                        self.queue.push(cmd)
                        cmd = self.queue.pick()
                        if not cmd:
                            continue
                    batch_extra: list[Command] = []
                    if cmd.kind == "chat" and cmd.gift <= 0:
                        batch_extra = self._pop_chat_batch(max_extra=3)
                    if batch_extra:
                        await self._execute(cmd, batch_extra=batch_extra)
                    else:
                        await self._execute(cmd)
                    continue
                await self._maybe_idle()
                await self._maybe_idle_expression()
                self._wake.clear()
                if not self.queue.waiting() and self.live:
                    try:
                        await asyncio.wait_for(self._wake.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        pass
        except asyncio.CancelledError:
            pass
        except Exception as e:  # noqa: BLE001
            self.log("error", f"调度出错：{e}")

    def _busy_until(self) -> float:
        gap = self.cfg["schedule"].get("speech_gap_seconds", 0.6)
        speaking = self._speak_task is not None and not self._speak_task.done()
        return (time.time() + 0.5) if speaking else self.speaking_until + gap

    async def _wait_turn(self, earliest: float) -> None:
        self._kicked = False
        try:
            while self.live:
                due = max(earliest, self._busy_until())
                self.next_due = due
                remaining = due - time.time()
                if remaining <= 0 or self._kicked:
                    return
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=min(remaining, 1.0))
                except asyncio.TimeoutError:
                    pass
        finally:
            self.next_due = None

    async def _maybe_idle(self) -> None:
        idle_after = self.cfg["schedule"]["idle_prompt_after_seconds"]
        now = time.time()
        if idle_after and now - max(self.last_exec_at, self.last_idle_at, self.speaking_until) > idle_after:
            self.last_idle_at = now
            topics = list(self.avatar_cfg.get("idle_topics") or IDLE_TOPICS)
            if not self.avatar_cfg.get("idle_topics") and len(self.cfg.get("wardrobe") or {}) > 1:
                topics.append(OUTFIT_TOPIC)
            topic = pick_idle_topic(topics, self.idle_used, self.last_idle_topic)
            self.last_idle_topic = topic
            await self._speak_and_wait(self._speak_llm(
                f"现在直播间没人说话，你就随口聊一句：{topic}。像平时自己唠嗑那样说一两句，别背台词。", record=False, label="暖场"))

    def _pop_chat_batch(self, max_extra: int = 3) -> list[Command]:
        """Drain up to max_extra waiting non-gift chat commands for natural public-screen replies."""
        picked: list[Command] = []
        keep: list[Command] = []
        waiting = list(self.queue.waiting())
        for c in waiting:
            if len(picked) < max_extra and c.kind == "chat" and c.gift <= 0:
                picked.append(c)
            else:
                keep.append(c)
        if picked:
            self.queue.items = deque(keep)
        return picked

    async def _maybe_idle_expression(self) -> None:
        """Everyday streamer idle choreography (gary-ai-live-avatar IDLE_MOTION):
        occasional post-speech hair-tuck/screen-check + small actions with breathing room."""
        now = time.time()
        speaking_now = now < self.speaking_until + 0.6
        if speaking_now:
            self._was_speaking_expr = True
            return
        if self._was_speaking_expr and now >= self.speaking_until + 1.0:
            self._was_speaking_expr = False
            if random.random() < 0.50:
                expr = random.choice(["shy", "curious"])
                self._last_idle_expr = expr
                await self.trigger_expression(expr, duration=3.3, reason="说完自然小动作")
                return
        if now - max(self.last_expr_at, self.started_at) < 16.0:
            return
        choices = [e for e in IDLE_EXPRESSIONS if e != self._last_idle_expr] or list(IDLE_EXPRESSIONS)
        expr = random.choice(choices)
        self._last_idle_expr = expr
        dur = round(random.uniform(3.2, 3.8), 1)
        await self.trigger_expression(expr, duration=dur, reason="待机日常小动作")

    async def _execute(self, cmd: Command, batch_extra: list[Command] | None = None) -> None:
        batch_extra = batch_extra or []
        cmd.status, cmd.executed_at = "executing", time.time()
        for ex in batch_extra:
            ex.status, ex.executed_at = "executing", time.time()
        self.current, self.last_exec_at = cmd, time.time()
        self.broadcast("state")
        self.broadcast("command", cmd.public())
        try:
            expr, expr_dur = infer_danmaku_expression(cmd)
            await self.trigger_expression(expr, expr_dur, reason=cmd.text or cmd.kind)
            if cmd.kind == "chat":
                if batch_extra:
                    all_cmds = [cmd, *batch_extra]
                    lines = []
                    for c in all_cmds:
                        nm = friendly_nick(c.user) or "观众"
                        lines.append(f"- {nm}：{c.text}")
                    prompt = (
                        "【直播间公屏弹幕】刚才大家连着发了：\n"
                        + "\n".join(lines)
                        + "\n自然挑最有意思的一两条顺嘴接话，一两句说完，别像点名一样逐条念。"
                    )
                    await self._speak_and_wait(self._speak_llm(prompt, label="公屏聊天"))
                else:
                    nm = friendly_nick(cmd.user) or "观众"
                    await self._speak_and_wait(self._speak_llm(f"【弹幕】{nm}：{cmd.text}", label="聊天"))
            elif cmd.kind == "action":
                asset = cmd.asset or {}
                if asset.get("audiotype") is not None and self.target_sid() and not self.vidu:
                    await self.lt.set_audiotype(self.target_sid(), asset["audiotype"])
                if asset.get("name"):
                    prompt = f"观众{cmd.user}让你{cmd.text}，你正在配合做「{asset['name']}」，像平时聊天那样随口接一句。"
                else:
                    prompt = f"观众{cmd.user}在弹幕里说：{cmd.text}，顺着话茬用一两句俏皮话接过去。"
                await self._speak_and_wait(self._speak_llm(prompt, label="动作", fixed_expression=expr))
            elif cmd.kind == "outfit":
                await self._swap_outfit(cmd.item or "", cmd.user)
                what = f"换成了「{cmd.item}」" if cmd.item else "换回了原来的样子"
                await self._speak_and_wait(self._speak_llm(
                    f"观众{cmd.user}让你换身衣服，你刚{what}，像跟朋友展示新衣服一样随口说一句。", label="换装"))
            elif cmd.kind == "gift_thanks":
                gift_part = f"送了个「{cmd.item}」" if cmd.item else "送了个小礼物"
                await self._speak_and_wait(self._speak_llm(
                    f"观众{cmd.user}刚刚{gift_part}，自然真诚地叫名字谢一句就行，简短口语，绝对不要让对方多送礼物。",
                    record=False, label="礼物感谢", fixed_expression=expr))
            if cmd.gift > 0 and cmd.kind != "gift_thanks" and cmd.text:
                pass  # gary: a gift with text jumps the queue and is answered as its own kind
            if cmd.status == "executing":
                cmd.status = "done"
        except asyncio.CancelledError:
            cmd.status, cmd.note = "failed", "被打断"
        except Exception as e:  # noqa: BLE001 - one bad command must not stop the show
            cmd.status, cmd.note = "failed", f"执行失败：{e}"[:160]
            self.log("error", f"#{cmd.id} 执行失败：{e}")
        self.history.appendleft(cmd)
        for ex in batch_extra:
            if ex.status == "executing":
                ex.status, ex.note = cmd.status, cmd.note
            self.history.appendleft(ex)
        self.current = None
        self.broadcast("state")

    async def _swap_outfit(self, name: str, user: str = "") -> None:
        """gary restarts the Vidu session from a whole-outfit photo; here the stage page reconnects to
        LiveTalking with another avatar_id (each outfit is its own pre-generated avatar)."""
        wardrobe = self.cfg.get("wardrobe") or {}
        avatar = wardrobe.get(name) if name else (self.cfg["livetalking"].get("avatar_id") or "")
        self.outfit = name
        self.swapping = {"to": name or "默认", "user": user or "主播"}
        self.broadcast("state")
        self.broadcast("switch_avatar", {"avatar": avatar, "outfit": name})
        self.log("info", f"换装 → {name or '默认'}（avatar={avatar or '默认'}）")
        try:
            # wait for the stage to come back with a fresh session (max ~15 s)
            deadline = time.time() + 15
            old = self.target_sid()
            while time.time() < deadline:
                await asyncio.sleep(0.5)
                sid = self.target_sid()
                if sid and sid != old:
                    await asyncio.sleep(1.0)
                    return
        finally:
            self.swapping = None
            self.broadcast("state")

    # ---------- talking (xiaoya bridge: LLM stream -> sentences -> TTS -> renderer) ----------
    def _run_speech(self, coro) -> asyncio.Task:
        if self._speak_task and not self._speak_task.done():
            self._speak_task.cancel()
        self._speak_task = asyncio.create_task(coro)
        # Greetings and social replies can run without an awaiting command.
        # Their failures are logged below; retrieve the exception in that case.
        self._speak_task.add_done_callback(
            lambda task: task.exception() if not task.cancelled() else None
        )
        return self._speak_task

    async def _speak_and_wait(self, coro) -> None:
        task = self._run_speech(coro)
        try:
            await task
        except asyncio.CancelledError:
            if not task.cancelled():
                raise

    async def speak_text(self, text: str, label: str = "直接说") -> None:
        async def gen():
            for s in split_for_tts(text):
                yield s
        self._run_speech(self._speak_sentences(gen(), label, text))

    async def operator_chat(self, text: str) -> None:
        self._run_speech(self._speak_llm(f"【主播助理】{text}", label="主播"))

    async def _speak_llm(self, prompt: str, record: bool = True, label: str = "",
                         fixed_expression: str | None = None) -> None:
        if not self.llm.configured():
            self.log("warn", f"[{label}] LLM 未配置，跳过：{prompt[:40]}")
            return

        loop = asyncio.get_running_loop()

        def on_emotion(expr: str) -> None:
            if expr == "neutral":
                return
            if fixed_expression:
                return
            loop.create_task(self.trigger_expression(expr, duration=5.0, reason=f"LLM:{label}"))

        async def gen():
            ss = SentenceStream(soft_min=18, hard_max=48, on_emotion=on_emotion)
            async for delta in self.llm.stream(self.system_prompt(), prompt, record=record):
                for s in ss.feed(delta):
                    yield s
            tail = ss.flush()
            if tail:
                yield tail
        self.stats["replies"] += 1
        await self._speak_sentences(gen(), label, prompt)

    async def _speak_sentences(self, sentences, label: str, source: str) -> None:
        gen = self._gen
        sid = self.target_sid()
        q: asyncio.Queue = asyncio.Queue()

        async def producer():
            try:
                async for s in sentences:
                    await q.put(s)
            finally:
                await q.put(None)

        prod = asyncio.create_task(producer())
        spoken: list[str] = []
        first = True
        try:
            while True:
                s = await q.get()
                if s is None:
                    break
                # merge short follow-up sentences into one synthesis unit (xiaoya merge_for_tts)
                if not first:
                    while len(s) < 28 and not q.empty():
                        nxt = q.get_nowait()
                        if nxt is None:
                            await q.put(None)
                            break
                        s += nxt
                first = False
                if gen != self._gen:
                    return
                sids = await self.active_live_talking_sessions()
                spoken.append(s)
                if not sids:
                    dur = max(1.0, len(s) * 0.23)
                    self.log("info", f"[空跑·{label}] {s}")
                else:
                    wav, dur = await self.tts.synth(s)
                    if gen != self._gen:
                        return
                    if self.vidu:
                        results = [await self.vidu.push_speech(s, wav)]
                    else:
                        results = await asyncio.gather(
                            *(self.lt.push_audio(u, wav) for u in sids),
                            return_exceptions=True,
                        )
                    for res in results:
                        if isinstance(res, Exception):
                            self.log("warn", f"[{label}] 推送音频失败：{res}")
                            break
                start = max(time.time() + RENDER_LATENCY, self.speaking_until)
                self.speaking_until = start + dur
                cur_expr = self.active_expression()
                if cur_expr != "neutral" and sids:
                    hold = max(3.5, (self.speaking_until - time.time()) + 1.0)
                    await self.trigger_expression(cur_expr, duration=hold, reason="speech_hold")
                self._schedule_subtitle(s, start, gen)
            # The sentinel also arrives when text generation fails. Await the
            # producer so a missing reply cannot be reported as completed.
            await prod
            if spoken:
                self.log("info", f"[{label}] {''.join(spoken)}")
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            self.log("error", f"[{label}] 说话失败：{e}")
            raise
        finally:
            prod.cancel()
            self._wake.set()

    def _schedule_subtitle(self, text: str, start: float, gen: int) -> None:
        loop = asyncio.get_running_loop()
        end = self.speaking_until

        def show():
            if gen == self._gen:
                self._set_subtitle(text)

        def clear():
            if gen == self._gen and time.time() >= self.speaking_until - 0.05:
                self._set_subtitle("")
        self._sub_handles = [h for h in self._sub_handles if not h.cancelled()][-20:]
        self._sub_handles.append(loop.call_later(max(0.0, start - time.time()), show))
        self._sub_handles.append(loop.call_later(max(0.0, end - time.time()) + 0.8, clear))

    def _set_subtitle(self, text: str) -> None:
        self.subtitle = text
        self.broadcast("subtitle", {"text": text})

    # ---------- settings ----------
    def update_settings(self, body: dict) -> None:
        s = self.cfg["schedule"]
        if "interval_seconds" in body:
            s["interval_seconds"] = max(0, float(body["interval_seconds"]))
        if "idle_prompt_after_seconds" in body:
            s["idle_prompt_after_seconds"] = max(0, float(body["idle_prompt_after_seconds"]))
        if body.get("policy"):
            self.queue.policy = s["policy"] = body["policy"]
        if body.get("tts_provider"):
            self.cfg["tts"]["provider"] = body["tts_provider"]
        if "voice" in body:
            self.cfg["tts"]["voice"] = body["voice"] or ""
        self._save_cfg()
        self.broadcast("state")

    def update_llm_config(self, body: dict) -> None:
        llm = self.cfg.setdefault("llm", {})
        if "base_url" in body:
            llm["base_url"] = (body.get("base_url") or "").strip()
        if "model" in body:
            llm["model"] = (body.get("model") or "").strip()
        if (body.get("api_key") or "").strip():
            llm["api_key"] = body["api_key"].strip()
        if "name" in body and (body.get("name") or "").strip():
            self.cfg.setdefault("avatar", {})["name"] = body["name"].strip()
        self._save_cfg()
        self.log("info", f"已更新 LLM 配置：{llm.get('model') or '-'} @ {llm.get('base_url') or '未设'}")
        self.broadcast("state")
