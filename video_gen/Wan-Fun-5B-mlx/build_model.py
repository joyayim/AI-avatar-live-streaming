"""Build an int4 MLX Wan2.2-TI2V-5B + Turbo (4-step distill) model for FLF2V.

Disk-frugal: with --delete-src the fp32 source is removed as soon as the int4
model is saved, and the Turbo LoRA (incl. its bias / norm deltas that
mlx_video's LoRA loader ignores) is merged in memory before quantization.

Usage:
    python build_model.py --src ~/wan22-ti2v-5b --lora Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors \
        --t5-pth <.../models_t5_umt5-xxl-enc-bf16.pth> --out ~/wan-flf2v-mlx/TI2V-5B-Turbo-int4 [--delete-src]
"""

import argparse
import gc
import json
import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_video.convert_wan import (
    _quantize_predicate,
    load_safetensors_weights,
    load_torch_weights,
    sanitize_wan_t5_weights,
    sanitize_wan_transformer_weights,
)
from mlx_video.models.wan.config import WanModelConfig
from mlx_video.models.wan.model import WanModel
from mlx_video.models.wan.vae22 import sanitize_wan22_vae_weights


def lora_key_to_mlx(module: str) -> str:
    """Map a ComfyUI/Kijai 'diffusion_model.X' module name to the sanitized MLX name."""
    m = module.removeprefix("diffusion_model.")
    m = re.sub(r"^text_embedding\.0$", "text_embedding_0", m)
    m = re.sub(r"^text_embedding\.2$", "text_embedding_1", m)
    m = re.sub(r"^time_embedding\.0$", "time_embedding_0", m)
    m = re.sub(r"^time_embedding\.2$", "time_embedding_1", m)
    m = re.sub(r"^time_projection\.1$", "time_projection", m)
    m = re.sub(r"^patch_embedding$", "patch_embedding_proj", m)
    m = m.replace(".ffn.0", ".ffn.fc1").replace(".ffn.2", ".ffn.fc2")
    return m


def merge_lora(weights: dict, lora_path: str, strength: float) -> None:
    lora = mx.load(lora_path)
    modules = {k.rsplit(".", 2)[0] for k in lora if k.endswith(".lora_down.weight")}
    n_w = n_b = n_d = 0
    missing = []
    for mod in sorted(modules):
        down = lora[f"{mod}.lora_down.weight"].astype(mx.float32)
        up = lora[f"{mod}.lora_up.weight"].astype(mx.float32)
        rank = down.shape[0]
        alpha = float(lora[f"{mod}.alpha"].item()) if f"{mod}.alpha" in lora else float(rank)
        key = lora_key_to_mlx(mod) + ".weight"
        if key not in weights:
            missing.append(key)
            continue
        w = weights[key]
        delta = (up @ down) * (alpha / rank) * strength
        weights[key] = (w.astype(mx.float32) + delta.reshape(w.shape)).astype(w.dtype)
        n_w += 1
    for k, v in lora.items():
        if k.endswith(".diff_b"):
            key = lora_key_to_mlx(k[: -len(".diff_b")]) + ".bias"
            n_b += 1
        elif k.endswith(".diff"):
            key = lora_key_to_mlx(k[: -len(".diff")]) + ".weight"
            n_d += 1
        else:
            continue
        if key not in weights:
            missing.append(key)
            continue
        w = weights[key]
        weights[key] = (w.astype(mx.float32) + v.astype(mx.float32).reshape(w.shape) * strength).astype(w.dtype)
    mx.eval(list(weights.values()))
    print(f"  LoRA merged: {n_w} low-rank, {n_b} bias diffs, {n_d} weight diffs")
    if missing:
        raise RuntimeError(f"{len(missing)} LoRA targets not found in model, e.g. {missing[:5]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--lora", required=True)
    p.add_argument("--lora-strength", type=float, default=1.0)
    p.add_argument("--t5-pth", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--delete-src", action="store_true",
                   help="Delete source shards + VAE .pth once converted (saves ~23GB disk)")
    a = p.parse_args()

    src, out = Path(a.src).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    config = WanModelConfig.wan22_ti2v_5b()

    # 1. Transformer: load -> sanitize -> merge LoRA -> quantize -> save
    print("Loading transformer...")
    # Source is fp32 (~20GB); cast to bf16 in small batches so the fp32 copy is
    # never fully resident.
    raw = sanitize_wan_transformer_weights(load_safetensors_weights(str(src)))
    weights = {}
    for i, k in enumerate(list(raw)):
        weights[k] = raw.pop(k).astype(mx.bfloat16)
        if i % 32 == 31:
            mx.eval(list(weights.values()))
    mx.eval(list(weights.values()))
    del raw
    gc.collect(); mx.clear_cache()
    print("Merging Turbo LoRA...")
    merge_lora(weights, a.lora, a.lora_strength)

    print(f"Quantizing ({a.bits}-bit, group {a.group_size})...")
    model = WanModel(config)
    # strict=False: `freqs` is a RoPE buffer computed at init, not a checkpoint weight
    missing = set(dict(tree_flatten(model.parameters()))) - set(weights) - {"freqs"}
    if missing:
        raise RuntimeError(f"Weights missing for {sorted(missing)[:5]}")
    model.load_weights(list(weights.items()), strict=False)
    del weights
    gc.collect()
    nn.quantize(model, group_size=a.group_size, bits=a.bits,
                class_predicate=lambda path, m: _quantize_predicate(path, m))
    q = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "model.safetensors"), q)
    print(f"  Saved {sum('.scales' in k for k in q)} quantized layers")
    if a.delete_src:  # only once the int4 model is safely on disk
        for f in src.glob("diffusion_pytorch_model*.safetensors"):
            f.unlink()
        print("  Deleted source transformer shards")
    del model, q
    gc.collect(); mx.clear_cache()

    cfg = config.to_dict()
    cfg["quantization"] = {"bits": a.bits, "group_size": a.group_size}
    # Turbo distill: 4 steps, no CFG
    cfg["sample_steps"] = 4
    cfg["sample_guide_scale"] = 1.0
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    # 2. VAE (float32, with encoder for I2V/FLF)
    print("Converting VAE...")
    w = sanitize_wan22_vae_weights(load_torch_weights(str(src / "Wan2.2_VAE.pth")), include_encoder=True)
    mx.save_safetensors(str(out / "vae.safetensors"), {k: v.astype(mx.float32) for k, v in w.items()})
    del w; gc.collect(); mx.clear_cache()
    if a.delete_src:
        (src / "Wan2.2_VAE.pth").unlink()

    # 3. T5 (bf16)
    print("Converting T5...")
    w = sanitize_wan_t5_weights(load_torch_weights(str(Path(a.t5_pth).expanduser())))
    mx.save_safetensors(str(out / "t5_encoder.safetensors"), {k: v.astype(mx.bfloat16) for k, v in w.items()})
    del w; gc.collect()
    print(f"Done: {out}")


if __name__ == "__main__":
    main()
