"""Local TTS for the Mac: text -> (float32 mono PCM, sample_rate).

Providers follow the macOS port of cyber-xiaoya/cyber-xiaoya-live (README-MAC.md, src/tts/*):
  mlx   - k2-fsa OmniVoice running on Apple Silicon through mlx-audio. Offline, free, can clone a voice
          from a 10-20 s clean recording (voices/<name>/mlx.json). Recommended.
  edge  - Microsoft Edge online voices (free, needs network).
  say   - macOS built-in `say`, always available as a fallback.
The audio is handed to LiveTalking (/humanaudio), which lip-syncs the avatar to it.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import pathlib
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MLX_MODEL = "mlx-community/OmniVoice-bfloat16"


def est_duration_s(text: str) -> float:
    """OmniVoice renders a fixed length; ~0.22 s per CJK char, better too long (trimmed) than cut off."""
    n = sum(1 for ch in text if ord(ch) > 0x2E80)
    n += sum(1 for ch in text if ch.isascii() and ch.isalnum()) * 0.5
    return min(20.0, max(2.0, 1.2 + 0.22 * n))


def trim_silence(pcm: np.ndarray, sr: int, threshold: float = 0.01, keep_ms: int = 120) -> np.ndarray:
    if pcm.size == 0:
        return pcm
    idx = np.nonzero(np.abs(pcm) > threshold)[0]
    if idx.size == 0:
        return pcm
    start = max(0, int(idx[0]) - sr * 40 // 1000)
    end = min(len(pcm), int(idx[-1]) + sr * keep_ms // 1000)
    return pcm[start:end]


def to_wav_bytes(pcm: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, pcm.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def scan_voices(voices_dir: pathlib.Path) -> dict[str, dict]:
    """voices/<name>/mlx.json = {"ref_audio": "ref.wav", "ref_text": "...", "label": "..."} -> cloned voice."""
    out: dict[str, dict] = {}
    if not voices_dir.is_dir():
        return out
    for entry in sorted(voices_dir.iterdir()):
        f = entry / "mlx.json"
        if not (entry.is_dir() and f.is_file()):
            continue
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        ref = str(p.get("ref_audio") or "")
        if ref and not pathlib.Path(ref).is_absolute():
            ref = str((entry / ref).resolve())
        out[entry.name] = {"name": entry.name, "label": str(p.get("label") or entry.name),
                           "ref_audio": ref, "ref_text": str(p.get("ref_text") or "")}
    return out


class MlxTTS:
    """OmniVoice on MLX. Loaded once (~2 GB), first load ~3 s after the weights are cached."""

    def __init__(self, cfg: dict):
        self.model_id = str(cfg.get("mlx_model") or DEFAULT_MLX_MODEL)
        self.lang = str(cfg.get("mlx_lang") or "zh")
        self.num_steps = int(cfg.get("mlx_num_steps") or 32)   # <16 gives broken artefacts
        self.speed = float(cfg.get("mlx_speed") or 1.0)
        self.fixed_duration = bool(cfg.get("mlx_fixed_duration", False))
        self._ref_cache: dict = {}
        self._model = None
        self._tok = None
        self._text_tok = None
        self.load_error = ""
        self._lock = asyncio.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load_sync(self) -> None:
        import mlx.core as mx
        from huggingface_hub import snapshot_download
        mp = snapshot_download(self.model_id)
        try:
            from transformers import AutoTokenizer
            from mlx_audio.codec.models.higgs_audio.higgs_audio import HiggsAudioTokenizer
            from mlx_audio.tts.models.omnivoice.omnivoice import Model, OmniVoiceConfig
            config = OmniVoiceConfig.from_dict(json.load(open(f"{mp}/config.json")))
            model = Model(config)
            weights = model.sanitize(dict(mx.load(f"{mp}/model.safetensors")))
            model.load_weights(list(weights.items()))
            mx.eval(model.parameters())
            self._tok = HiggsAudioTokenizer.from_pretrained(mp)
            self._text_tok = AutoTokenizer.from_pretrained(mp)
            self._model = model
        except ImportError:
            # newer mlx-audio: generic loader handles tokenizers internally
            from mlx_audio.tts.utils import load_model
            self._model = load_model(mp)

    async def preload(self) -> bool:
        async with self._lock:
            if self.loaded:
                return True
            try:
                await asyncio.to_thread(self._load_sync)
                self.load_error = ""
                return True
            except Exception as e:  # noqa: BLE001
                self.load_error = f"{type(e).__name__}: {str(e)[:200]}"
                return False

    def _ref_tokens(self, ref_audio: str, ref_text: str):
        """Encoding the reference clip is slow (CPU); do it once per voice."""
        key = (ref_audio, ref_text)
        if key not in self._ref_cache:
            from mlx_audio.tts.models.omnivoice.utils import create_voice_clone_prompt
            self._ref_cache[key] = create_voice_clone_prompt(ref_audio, tokenizer=self._tok,
                                                             ref_text=ref_text or None, max_duration_s=12.0)
        return self._ref_cache[key]

    def _generate_sync(self, text: str, ref_audio: str, ref_text: str) -> tuple[np.ndarray, int]:
        kwargs: dict = {"num_steps": self.num_steps}
        if self.fixed_duration:   # default: the model's own duration estimator
            kwargs["duration_s"] = est_duration_s(text) / max(self.speed, 0.5)
        if ref_audio and pathlib.Path(ref_audio).is_file():
            if self._tok is not None:
                kwargs["ref_tokens"] = self._ref_tokens(ref_audio, ref_text)
            else:
                kwargs["ref_audio"] = ref_audio
            kwargs["ref_text"] = ref_text or None
        if self._tok is not None:
            kwargs["tokenizer"] = self._tok
            kwargs["text_tokenizer"] = self._text_tok
        last: Exception | None = None
        for _ in range(2):
            try:
                chunks, sr = [], 24000
                for r in self._model.generate(text=text, language=self.lang, **kwargs):
                    chunks.append(np.array(r.audio, dtype=np.float32))
                    sr = int(getattr(r, "sample_rate", sr))
                if not chunks:
                    raise RuntimeError("OmniVoice 返回空音频")
                pcm = np.clip(np.concatenate(chunks), -1.0, 1.0)
                return trim_silence(pcm, sr), sr
            except Exception as e:  # noqa: BLE001
                last = e
        raise RuntimeError(f"MLX 合成失败: {type(last).__name__}: {str(last)[:200]}")

    async def synth(self, text: str, voice: dict | None) -> tuple[np.ndarray, int]:
        if not self.loaded and not await self.preload():
            raise RuntimeError(f"MLX OmniVoice 加载失败（{self.load_error}）")
        voice = voice or {}
        async with self._lock:
            return await asyncio.to_thread(self._generate_sync, text, voice.get("ref_audio", ""),
                                           voice.get("ref_text", ""))


class EdgeTTS:
    def __init__(self, cfg: dict):
        self.voice = str(cfg.get("edge_voice") or "zh-CN-XiaoxiaoNeural")
        self.rate = str(cfg.get("edge_rate") or "+0%")

    async def synth(self, text: str, voice: dict | None) -> tuple[np.ndarray, int]:
        import edge_tts
        name = (voice or {}).get("edge_voice") or self.voice
        buf = io.BytesIO()
        comm = edge_tts.Communicate(text, name, rate=self.rate)
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        if buf.getbuffer().nbytes == 0:
            raise RuntimeError("edge-tts 没有返回音频（网络？）")
        buf.seek(0)
        pcm, sr = sf.read(buf, dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm[:, 0]
        return pcm, sr


class SayTTS:
    def __init__(self, cfg: dict):
        self.voice = str(cfg.get("say_voice") or "Tingting")
        self.rate = int(cfg.get("say_rate") or 200)

    def _run(self, text: str, voice: str) -> tuple[np.ndarray, int]:
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            cmd = ["/usr/bin/say", "-r", str(self.rate), "-o", path, "--file-format=WAVE", "--data-format=LEI16@22050"]
            if voice:
                cmd += ["-v", voice]
            subprocess.run(cmd + [text], check=True, timeout=60, capture_output=True)
            pcm, sr = sf.read(path, dtype="float32")
            return (pcm[:, 0] if pcm.ndim > 1 else pcm), sr
        finally:
            pathlib.Path(path).unlink(missing_ok=True)

    async def synth(self, text: str, voice: dict | None) -> tuple[np.ndarray, int]:
        return await asyncio.to_thread(self._run, text, (voice or {}).get("say_voice") or self.voice)


class TTSManager:
    """Picks the provider from config (hot-switchable), falls back to `say` so the show never goes mute."""

    def __init__(self, conf_get):
        self._conf_get = conf_get
        self._providers: dict[str, object] = {}
        self.recent_ms: list[int] = []
        self.last_error = ""

    def conf(self) -> dict:
        return self._conf_get() or {}

    @property
    def provider_name(self) -> str:
        return (self.conf().get("provider") or "mlx").lower()

    def provider(self, name: str | None = None):
        name = (name or self.provider_name).lower()
        if name not in self._providers:
            cls = {"mlx": MlxTTS, "edge": EdgeTTS, "say": SayTTS}.get(name)
            if cls is None:
                raise RuntimeError(f"未知 tts.provider: {name}（可选 mlx / edge / say）")
            self._providers[name] = cls(self.conf())
        return self._providers[name]

    def voices(self) -> dict[str, dict]:
        return scan_voices(ROOT / (self.conf().get("voices_dir") or "voices"))

    def current_voice(self) -> dict | None:
        name = self.conf().get("voice") or ""
        return self.voices().get(name) if name else None

    async def preload(self) -> None:
        p = self.provider()
        if isinstance(p, MlxTTS):
            ok = await p.preload()
            if ok:  # warm the graph so the first real line is not slow
                try:
                    await p.synth("大家好。", self.current_voice())
                except Exception as e:  # noqa: BLE001
                    self.last_error = str(e)[:200]
            else:
                self.last_error = p.load_error

    async def synth(self, text: str) -> tuple[bytes, float]:
        """-> (wav bytes, seconds)."""
        t0 = time.monotonic()
        try:
            pcm, sr = await self.provider().synth(text, self.current_voice())
            self.last_error = ""
        except Exception as e:  # noqa: BLE001
            self.last_error = f"{self.provider_name}: {str(e)[:200]}"
            if self.provider_name == "say":
                raise
            pcm, sr = await self.provider("say").synth(text, None)
        self.recent_ms = (self.recent_ms + [int((time.monotonic() - t0) * 1000)])[-12:]
        return to_wav_bytes(pcm, sr), len(pcm) / float(sr)

    def status(self) -> dict:
        p = self._providers.get(self.provider_name)
        loaded = getattr(p, "loaded", True) if p else False
        return {"provider": self.provider_name, "loaded": loaded, "voice": self.conf().get("voice") or "",
                "voices": [{"name": v["name"], "label": v["label"]} for v in self.voices().values()],
                "recent_ms": self.recent_ms[-5:], "error": self.last_error}
