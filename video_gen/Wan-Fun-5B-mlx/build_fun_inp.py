"""Build int4 MLX transformers for alibaba-pai/Wan2.2-Fun-5B-InP (trained first/last-frame).

Streams the 10GB bf16 checkpoint from the Hub tensor by tensor (HTTP range
reads), so nothing but the int4 outputs ever touches disk. One pass writes:
  <out>/model.safetensors        Fun-InP, Turbo LoRA merged (4-step, no CFG)
  <out>-base/model.safetensors   Fun-InP as released (50 steps, CFG 6)  [--also-base]

T5 (int8) and the Wan2.2 VAE are identical to TI2V-5B and are symlinked from
--share-from.

Usage:
    python build_fun_inp.py --lora Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors \
        --share-from TI2V-5B-Turbo-int4 --out Fun-5B-InP-Turbo-int4 --also-base
"""

import argparse
import gc
import json
import os
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import HfFileSystem
from mlx.utils import tree_flatten

from build_model import lora_key_to_mlx
from mlx_video.convert_wan import sanitize_wan_transformer_weights
from mlx_video.models.wan.config import WanModelConfig
from mlx_video.models.wan.model import WanModel

REPO_FILE = "alibaba-pai/Wan2.2-Fun-5B-InP/diffusion_pytorch_model.safetensors"
QUANT_SUFFIXES = (
    ".self_attn.q", ".self_attn.k", ".self_attn.v", ".self_attn.o",
    ".cross_attn.q", ".cross_attn.k", ".cross_attn.v", ".cross_attn.o",
    ".ffn.fc1", ".ffn.fc2",
)  # == mlx_video.convert_wan._quantize_predicate


def fun_inp_config() -> WanModelConfig:
    cfg = WanModelConfig.wan22_ti2v_5b()
    cfg.in_dim = 100  # 48 noise + 4 mask + 48 masked-video latents
    return cfg


def stream_tensors(block_mb=256):
    """Yield (name, mx.array bf16) from the remote safetensors via range reads."""
    fs = HfFileSystem()
    with fs.open(REPO_FILE, "rb", block_size=block_mb << 20) as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        base = 8 + n
        # Read in file order so the block cache streams sequentially
        for name, info in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            assert info["dtype"] == "BF16", (name, info["dtype"])
            s, e = info["data_offsets"]
            f.seek(base + s)
            buf = np.frombuffer(f.read(e - s), dtype=np.uint16).reshape(info["shape"])
            yield name, mx.array(buf).view(mx.bfloat16)


def load_lora(path, strength):
    """Map sanitized MLX key -> list of fp32 deltas (low-rank, bias, norm diffs)."""
    lora = mx.load(path)
    deltas = {}
    for k in lora:
        if k.endswith(".lora_down.weight"):
            mod = k[: -len(".lora_down.weight")]
            down = lora[k].astype(mx.float32)
            up = lora[f"{mod}.lora_up.weight"].astype(mx.float32)
            alpha = float(lora[f"{mod}.alpha"].item()) if f"{mod}.alpha" in lora else float(down.shape[0])
            deltas[lora_key_to_mlx(mod) + ".weight"] = ("lowrank", up, down, alpha / down.shape[0] * strength)
        elif k.endswith(".diff_b"):
            deltas[lora_key_to_mlx(k[: -len(".diff_b")]) + ".bias"] = ("full", lora[k].astype(mx.float32) * strength)
        elif k.endswith(".diff"):
            deltas[lora_key_to_mlx(k[: -len(".diff")]) + ".weight"] = ("full", lora[k].astype(mx.float32) * strength)
    return deltas


def apply_delta(w, d):
    if d[0] == "lowrank":
        _, up, down, scale = d
        return (w.astype(mx.float32) + (up @ down).reshape(w.shape) * scale).astype(w.dtype)
    return (w.astype(mx.float32) + d[1].reshape(w.shape)).astype(w.dtype)


def put(out, key, w, bits, group):
    mod = key[: -len(".weight")] if key.endswith(".weight") else None
    if mod is not None and mod.endswith(QUANT_SUFFIXES):
        q, s, b = mx.quantize(w, group_size=group, bits=bits)
        out[mod + ".weight"], out[mod + ".scales"], out[mod + ".biases"] = q, s, b
        mx.eval(q, s, b)
    else:
        out[key] = w
        mx.eval(w)


def finalize(out, path, config, bits, group, extra_cfg):
    # Validate against the real module tree (catches any naming/shape mismatch)
    import mlx.nn as nn
    from mlx_video.convert_wan import _quantize_predicate

    model = WanModel(config)
    nn.quantize(model, group_size=group, bits=bits, class_predicate=lambda p, m: _quantize_predicate(p, m))
    expected = dict(tree_flatten(model.parameters()))
    missing = set(expected) - set(out) - {"freqs"}
    unexpected = set(out) - set(expected)
    bad_shape = [k for k in out if k in expected and out[k].shape != expected[k].shape]
    if missing or unexpected or bad_shape:
        raise RuntimeError(f"missing={sorted(missing)[:5]} unexpected={sorted(unexpected)[:5]} shape={bad_shape[:5]}")
    path.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path / "model.safetensors"), out)
    cfg = config.to_dict()
    cfg["quantization"] = {"bits": bits, "group_size": group}
    cfg.update(extra_cfg)
    (path / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"  saved {path} ({sum(v.nbytes for v in out.values()) / 1e9:.2f} GB, {len(out)} tensors)")


def share(dst: Path, src: Path):
    for name in ("vae.safetensors", "t5_encoder_q8.safetensors"):
        link = dst / name
        if not link.exists():
            os.symlink(os.path.relpath(src / name, dst), link)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lora", required=True)
    p.add_argument("--lora-strength", type=float, default=1.0)
    p.add_argument("--share-from", required=True, help="dir with vae.safetensors + t5_encoder_q8.safetensors")
    p.add_argument("--out", required=True)
    p.add_argument("--also-base", action="store_true", help="also write <out>-base without the LoRA")
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group-size", type=int, default=64)
    a = p.parse_args()

    config = fun_inp_config()
    deltas = load_lora(a.lora, a.lora_strength)
    turbo, base = {}, ({} if a.also_base else None)
    used = set()
    for i, (name, w) in enumerate(stream_tensors()):
        (key, w), = sanitize_wan_transformer_weights({name: w}).items()
        if base is not None:
            put(base, key, w, a.bits, a.group_size)
        if key in deltas:
            w = apply_delta(w, deltas[key])
            used.add(key)
        put(turbo, key, w, a.bits, a.group_size)
        if i % 50 == 0:
            print(f"  [{i}/825] {key}", flush=True)
        del w
    unused = set(deltas) - used
    if unused:
        raise RuntimeError(f"{len(unused)} LoRA deltas matched nothing, e.g. {sorted(unused)[:5]}")
    print(f"  LoRA: applied {len(used)} deltas")

    fun = {"fun_inp": True}
    finalize(turbo, Path(a.out), config, a.bits, a.group_size,
             {**fun, "sample_steps": 4, "sample_guide_scale": 1.0})
    share(Path(a.out), Path(a.share_from))
    del turbo
    gc.collect(); mx.clear_cache()
    if base is not None:
        out_base = Path(a.out + "-base")
        finalize(base, out_base, config, a.bits, a.group_size,
                 {**fun, "sample_steps": 50, "sample_guide_scale": 6.0})
        share(out_base, Path(a.share_from))


if __name__ == "__main__":
    main()
