"""Quantize public bf16 umT5-XXL encoder (11.36 GB) to int8 group_size=64 (~5.7 GB).

Matches the exact architecture and weight layout expected by generate_flf2v.py.
"""
import gc
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_video.models.wan.text_encoder import T5Encoder

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "video_gen" / "Wan-Fun-5B-mlx"


def main():
    cfg_path = MODEL_DIR / "config.json"
    bf16_path = MODEL_DIR / "t5_encoder.safetensors"
    q8_path = MODEL_DIR / "t5_encoder_q8.safetensors"

    if not bf16_path.is_file():
        raise FileNotFoundError(f"Missing bf16 encoder: {bf16_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    print("Instantiating T5Encoder...", flush=True)
    encoder = T5Encoder(
        vocab_size=cfg["t5_vocab_size"],
        dim=cfg["t5_dim"],
        dim_attn=cfg["t5_dim_attn"],
        dim_ffn=cfg["t5_dim_ffn"],
        num_heads=cfg["t5_num_heads"],
        num_layers=cfg["t5_num_layers"],
        num_buckets=cfg["t5_num_buckets"],
        shared_pos=False,
    )

    print(f"Loading bf16 weights from {bf16_path}...", flush=True)
    weights = mx.load(str(bf16_path))
    encoder.load_weights(list(weights.items()))
    del weights
    gc.collect()
    mx.eval(encoder.parameters())

    print("Quantizing to int8 (group_size=64)...", flush=True)
    nn.quantize(encoder, group_size=64, bits=8)
    mx.eval(encoder.parameters())

    flat = dict(tree_flatten(encoder.parameters()))
    print(f"Saving {len(flat)} tensors to {q8_path}...", flush=True)
    mx.save_safetensors(str(q8_path), flat)
    del flat, encoder
    gc.collect()
    print(f"DONE! Size: {q8_path.stat().st_size / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
