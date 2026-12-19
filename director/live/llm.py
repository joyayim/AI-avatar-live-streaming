"""LLM client (OpenAI-compatible /chat/completions, streaming) + incremental sentence splitter.

Adapted from cyber-xiaoya/cyber-xiaoya-live src/llm.py (AGPL-3.0):
  - streaming, split into sentences as text arrives, so TTS can start on the first sentence
  - retry on 429/5xx/timeouts, then fall back to llm.fallback_models
  - short rolling history; system-initiated prompts (warm-up) are not recorded
"""
from __future__ import annotations

import asyncio
import collections
import json
import os
import pathlib
import re

import httpx

try:
    import certifi
    _VERIFY = certifi.where()
except Exception:  # noqa: BLE001
    _VERIFY = True

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_MD_NOISE_RE = re.compile(r"[*_#`>\[\]~|]")
_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")

EMOTION_TAG_MAP = {
    "开心": "happy", "笑": "happy", "高兴": "happy", "哈哈": "happy", "happy": "happy",
    "害羞": "shy", "脸红": "shy", "不好意思": "shy", "shy": "shy",
    "好奇": "curious", "思考": "curious", "疑问": "curious", "歪头": "curious", "curious": "curious",
    "挥手": "wave", "打招呼": "wave", "招呼": "wave", "wave": "wave",
    "比心": "heart", "爱心": "heart", "感谢": "heart", "heart": "heart",
    "眨眼": "wink", "俏皮": "wink", "wink": "wink", "比耶": "wink",
    "手势": "talk", "比划": "talk", "聊天": "talk", "talk": "talk",
    "自然": "neutral", "平静": "neutral", "neutral": "neutral",
}
_EMOTION_KEYS = "|".join(sorted((re.escape(k) for k in EMOTION_TAG_MAP), key=len, reverse=True))
_LEADING_EMOTION_RE = re.compile(rf"^\s*[\[【\(（]({_EMOTION_KEYS})[\]】\)）]\s*", re.I)
_ANY_EMOTION_RE = re.compile(rf"[\[【\(（]({_EMOTION_KEYS})[\]】\)）]", re.I)

STRONG_ENDS = "。！？!?；;…"
SOFT_ENDS = "，,、"


def extract_emotion_tag(text: str) -> tuple[str | None, str]:
    """Extract a leading emotion tag like [开心] or 【害羞】 without leaving it in spoken text."""
    m = _LEADING_EMOTION_RE.match(text or "")
    if not m:
        return None, text or ""
    raw = m.group(1).lower()
    expr = EMOTION_TAG_MAP.get(raw) or EMOTION_TAG_MAP.get(m.group(1))
    return expr, (text or "")[m.end():]


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def clean_for_speech(text: str) -> str:
    t = _ANY_EMOTION_RE.sub("", text or "")
    t = _MD_NOISE_RE.sub("", t)
    t = _EMOJI_RE.sub("", t)
    t = re.sub(r"[（(][^）)]{0,20}[）)]", "", t)   # stage directions like （笑）
    t = re.sub(r"[\r\n\t]+", " ", t)
    t = re.sub(r"[ ]{2,}", " ", t)
    return t.strip()


class SentenceStream:
    """feed(delta) -> finished sentences; flush() -> tail. Strong stops always cut, soft stops cut once
    the buffer has soft_min chars, hard_max forces a cut at the nearest punctuation/space."""

    def __init__(self, soft_min: int = 10, hard_max: int = 45, on_emotion=None):
        self.buf = ""
        self.soft_min = soft_min
        self.hard_max = hard_max
        self.on_emotion = on_emotion
        self._think = False
        self._emotion_checked = False

    def _consume_leading_emotion(self) -> bool:
        """Return True if caller should wait for more tokens before splitting a partial [tag]."""
        if self._emotion_checked:
            return False
        s = self.buf.lstrip()
        if not s:
            return True
        if s[0] in "[【(（":
            expr, rest = extract_emotion_tag(s)
            if expr is not None:
                self.buf = rest
                self._emotion_checked = True
                if self.on_emotion:
                    self.on_emotion(expr)
                return False
            # Wait while partial opening bracket tag is still streaming
            if len(s) < 12 and not any(c in s for c in "]】)）"):
                return True
        self._emotion_checked = True
        return False

    def feed(self, delta: str) -> list[str]:
        self.buf += delta or ""
        # drop <think>...</think> blocks from reasoning models
        if "<think>" in self.buf:
            if "</think>" not in self.buf:
                return []
            self.buf = strip_think(self.buf)
        if self._consume_leading_emotion():
            return []
        out: list[str] = []
        while True:
            cut, soft = -1, False
            for i, ch in enumerate(self.buf):
                if ch in STRONG_ENDS:
                    cut = i
                    # keep runs like "！！" or "……" together
                    while cut + 1 < len(self.buf) and self.buf[cut + 1] in STRONG_ENDS:
                        cut += 1
                    break
                if ch in SOFT_ENDS and i + 1 >= self.soft_min:
                    cut, soft = i, True
                    break
            if cut < 0:
                if len(self.buf) > self.hard_max:
                    n = self.hard_max
                    cut_at = max(self.buf.rfind(c, 0, n) for c in SOFT_ENDS)
                    sp = self.buf.rfind(" ", 0, n)
                    if cut_at < 6:
                        cut_at = sp if sp >= 6 else n - 1
                    out.append(self.buf[:cut_at + 1].strip())
                    self.buf = self.buf[cut_at + 1:]
                    continue
                break
            piece = self.buf[:cut + 1].strip()
            self.buf = self.buf[cut + 1:]
            if piece:
                out.append(piece)
            if soft:
                continue
        return [p for p in (clean_for_speech(x) for x in out) if p]

    def flush(self) -> str:
        raw = strip_think(self.buf)
        if not self._emotion_checked:
            expr, raw = extract_emotion_tag(raw)
            self._emotion_checked = True
            if expr and self.on_emotion:
                self.on_emotion(expr)
        tail = clean_for_speech(raw)
        self.buf = ""
        return tail


def split_for_tts(text: str, soft_min: int = 10, hard_max: int = 30) -> list[str]:
    ss = SentenceStream(soft_min, hard_max)
    out = ss.feed(text or "")
    tail = ss.flush()
    if tail:
        out.append(tail)
    return out


class LLMClient:
    def __init__(self, conf_get):
        self._conf_get = conf_get
        self.history: collections.deque = collections.deque(maxlen=60)
        self.usage = {"prompt": 0, "completion": 0, "total": 0, "calls": 0}

    def conf(self) -> dict:
        return self._conf_get() or {}

    def api_key(self) -> str:
        c = self.conf()
        if (c.get("api_key") or "").strip():
            return c["api_key"].strip()
        kf = (c.get("key_file") or "").strip()
        if kf:
            try:
                k = pathlib.Path(os.path.expanduser(kf)).read_text(encoding="utf-8").strip()
                if k:
                    return k
            except Exception:  # noqa: BLE001
                pass
        return (os.environ.get("LLM_API_KEY") or "").strip()

    def configured(self) -> bool:
        return bool((self.conf().get("base_url") or "").strip() and self.api_key())

    def _messages(self, system: str, user_text: str) -> list[dict]:
        msgs = [{"role": "system", "content": system}]
        turns = int(self.conf().get("history_turns", 12))
        hist = list(self.history)[-turns * 2:] if turns > 0 else []
        msgs.extend(hist)
        msgs.append({"role": "user", "content": user_text})
        return msgs

    async def stream(self, system: str, user_text: str, record: bool = True):
        """Yield text deltas. Raises on failure (after retries / fallbacks)."""
        c = self.conf()
        key = self.api_key()
        base = (c.get("base_url") or "").rstrip("/")
        if not base or not key:
            raise RuntimeError("LLM 未配置：请在 config.json 的 llm.base_url / llm.api_key(或 key_file) 填写")
        if not base.endswith("/chat/completions"):
            url = base + "/chat/completions"
        else:
            url = base
        body = {
            "model": c.get("model") or "gpt-4o-mini",
            "messages": self._messages(system, user_text),
            "stream": True,
            "temperature": float(c.get("temperature", 0.8)),
            "max_tokens": int(c.get("max_tokens", 200)),
        }
        if c.get("stream_usage", True):
            body["stream_options"] = {"include_usage": True}
        extra = c.get("extra_body")
        if isinstance(extra, dict):
            body.update(extra)
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        primary = body["model"]
        models = [primary] + [m for m in (c.get("fallback_models") or []) if m and m != primary]
        retry_codes = {429, 500, 502, 503, 504}
        full: list[str] = []
        last_err: Exception | None = None

        async def run_once(client: httpx.AsyncClient, model: str):
            body["model"] = model
            async with client.stream("POST", url, headers=headers, json=body) as r:
                if r.status_code >= 400:
                    text = (await r.aread()).decode("utf-8", "ignore")
                    err = RuntimeError(f"LLM HTTP {r.status_code}: {text[:300]}")
                    err.status = r.status_code  # type: ignore[attr-defined]
                    raise err
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except Exception:  # noqa: BLE001
                        continue
                    u = obj.get("usage")
                    if isinstance(u, dict):
                        self.usage["prompt"] += int(u.get("prompt_tokens") or 0)
                        self.usage["completion"] += int(u.get("completion_tokens") or 0)
                        self.usage["total"] += int(u.get("total_tokens") or 0)
                        self.usage["calls"] += 1
                    delta = ((obj.get("choices") or [{}])[0].get("delta") or {})
                    piece = delta.get("content") or ""
                    if piece:
                        yield piece

        timeout = httpx.Timeout(20.0, read=120.0)
        async with httpx.AsyncClient(verify=_VERIFY, timeout=timeout, trust_env=True) as client:
            done = False
            for model in models:
                for attempt in range(2):
                    got = False
                    try:
                        async for piece in run_once(client, model):
                            got = True
                            full.append(piece)
                            yield piece
                        done = True
                        break
                    except Exception as e:  # noqa: BLE001
                        code = getattr(e, "status", None)
                        retryable = code in retry_codes or isinstance(
                            e, (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError))
                        if got or not retryable:
                            raise
                        last_err = e
                        await asyncio.sleep(0.5 if attempt == 0 else 1.0)
                if done:
                    break
            if not done and last_err is not None:
                raise last_err
        reply = strip_think("".join(full))
        if reply and record:
            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": reply})

    def reset_history(self) -> None:
        self.history.clear()
