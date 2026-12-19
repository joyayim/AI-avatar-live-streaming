"""Low-memory causal (frame-by-frame) decode for mlx_video's Wan2.2 VAE decoder.

mlx_video decodes all latent frames in one pass (37GB peak at 832x480x49f).
The official Wan2.2 VAE instead decodes one latent frame at a time with a
per-conv temporal cache; this reproduces that on top of the existing
Wan22VAEDecoder modules without modifying mlx_video.
"""

import mlx.core as mx
import numpy as np

from mlx_video.models.wan.vae22 import (
    CACHE_T,
    CausalConv3d,
    RMS_norm,
    Resample,
    ResidualBlock,
    _count_conv3d,
    _unpatchify,
)


def _lean_causal_conv3d_call(self, x, cache_x=None):
    """CausalConv3d.__call__ with an eval after every temporal tap.

    Stock mlx_video builds all T_out*kd 2D convs lazily and MLX runs them with
    every im2col buffer alive at once (10-12GB transient for one 240x416x512
    conv). Evaluating per tap is numerically identical, same speed, ~1.3GB.
    """
    B, T, H, W, C = x.shape
    kd, kh, kw = self.kernel_size
    if kd == 1 and kh == 1 and kw == 1:
        y = mx.conv_general(x.reshape(B * T, H, W, C), self.weight[:, 0]) + self.bias
        return y.reshape(B, T, y.shape[1], y.shape[2], -1)
    pad_needed = self._causal_pad_t
    if cache_x is not None and pad_needed > 0:
        x = mx.concatenate([cache_x, x], axis=1)
        pad_needed -= cache_x.shape[1]
    if pad_needed > 0:
        x = mx.concatenate([mx.zeros((B, pad_needed, H, W, C), dtype=x.dtype), x], axis=1)
    if self._pad_h > 0 or self._pad_w > 0:
        x = mx.pad(x, [(0, 0), (0, 0), (self._pad_h, self._pad_h), (self._pad_w, self._pad_w), (0, 0)])
    T_out = (x.shape[1] - kd) // self.stride[0] + 1
    outputs = []
    for t in range(T_out):
        t_start = t * self.stride[0]
        accum = None
        for d in range(kd):
            conv_out = mx.conv_general(x[:, t_start + d], self.weight[:, d],
                                       stride=(self.stride[1], self.stride[2]))
            accum = conv_out if accum is None else accum + conv_out
            mx.eval(accum)
        outputs.append(accum + self.bias)
    return mx.stack(outputs, axis=1)


def _dtype_preserving_rms_norm_call(self, x):
    """RMS_norm.__call__ that keeps x's dtype.

    Stock compares against mx.array(1e-24) (fp32), which silently promotes
    every activation after the first norm to fp32, so an fp16 VAE still ran
    fp32 activations/caches. The norm itself stays in fp32 (fp16 x*x overflows).
    """
    x32 = x.astype(mx.float32)
    l2_sq = mx.sum(x32 * x32, axis=-1, keepdims=True)
    y = x32 * mx.rsqrt(mx.maximum(l2_sq, 1e-24)) * self.scale
    return y.astype(x.dtype) * self.gamma.astype(x.dtype)


def install_lean_conv():
    """Patch mlx_video's CausalConv3d + RMS_norm (VAE encode + decode) in-process."""
    CausalConv3d.__call__ = _lean_causal_conv3d_call
    RMS_norm.__call__ = _dtype_preserving_rms_norm_call


def _conv_cached(conv, x, cache, idx):
    i = idx[0]
    cache_x = x[:, -CACHE_T:]
    if cache_x.shape[1] < 2 and cache[i] is not None:
        cache_x = mx.concatenate([cache[i][:, -1:], cache_x], axis=1)
    out = conv(x, cache_x=cache[i])
    cache[i] = cache_x
    idx[0] += 1
    return out


def _resample_cached(m: Resample, x, cache, idx):
    B, T, H, W, C = x.shape
    if m.mode == "upsample3d":
        i = idx[0]
        if cache[i] is None:
            # First chunk: no temporal upsample (matches reference "Rep" marker)
            cache[i] = "Rep"
            idx[0] += 1
        else:
            cache_x = x[:, -CACHE_T:]
            if cache_x.shape[1] < 2:
                prev = mx.zeros_like(cache_x) if isinstance(cache[i], str) else cache[i][:, -1:]
                cache_x = mx.concatenate([prev, cache_x], axis=1)
            if isinstance(cache[i], str):
                tc = m.time_conv(x)
            else:
                tc = m.time_conv(x, cache_x=cache[i])
            cache[i] = cache_x
            idx[0] += 1
            tc = tc.reshape(B, T, H, W, 2, C)
            x = mx.stack([tc[..., 0, :], tc[..., 1, :]], axis=2).reshape(B, T * 2, H, W, C)
            T = x.shape[1]
    if m.mode in ("upsample2d", "upsample3d"):
        # One frame at a time: a 3x3 conv at 240x416x512 is ~1.8GB of im2col per frame
        frames = []
        for f in x.reshape(-1, H, W, C):
            y = m._conv2d(m._upsample2x(f[None]))
            mx.eval(y)
            frames.append(y)
        x = mx.concatenate(frames, axis=0)
        x = x.reshape(B, T, x.shape[1], x.shape[2], C)
    return x


def _run_up(up, h, first, cache, idx):
    hm = h
    for m in up.upsamples:
        hm = _resample_cached(m, hm, cache, idx) if isinstance(m, Resample) else m(hm, cache, idx)
        mx.eval(hm)
    if up.avg_shortcut is not None:
        hm = hm + up.avg_shortcut(h, first)
    mx.eval(hm)
    return hm


def _copy_cache(cache):
    # Cache entries are x[:, -2:] slices, i.e. views that pin the whole
    # multi-frame activation they came from; copy them out (~3GB saved).
    for i, c in enumerate(cache):
        if isinstance(c, mx.array):
            cache[i] = mx.contiguous(c)
    mx.eval([c for c in cache if isinstance(c, mx.array)])


def decode_streaming(vae, z, to_uint8=False, frame_split=True):
    """Decode z [B, T, H, W, 48] (denormalized) one latent frame at a time.

    With frame_split, everything after the last temporal upsample (the
    full-resolution levels + head) runs one output frame at a time: those
    layers are causal convs / per-frame ops, so this is exact and cuts the
    biggest activations 4x.

    Returns [B, T', H', W', 3] in [-1, 1] (mx.array), or uint8 numpy
    [T', H', W', 3] for B=1 when to_uint8=True (keeps finished frames off-GPU).
    """
    dec = vae.decoder
    # Levels up to and including the last temporal upsample need the whole chunk
    split = 1 + max(i for i, up in enumerate(dec.upsamples)
                    if any(isinstance(m, Resample) and m.mode == "upsample3d" for m in up.upsamples))
    if not frame_split:
        split = len(dec.upsamples)
    x = vae.conv2(z)
    cache = [None] * _count_conv3d(dec)
    outs = []
    for t in range(x.shape[1]):
        idx = [0]
        first = t == 0
        h = _conv_cached(dec.conv1, x[:, t:t + 1], cache, idx)
        for layer in dec.middle:
            h = layer(h, cache, idx) if isinstance(layer, ResidualBlock) else layer(h)
        mx.eval(h)
        for up in dec.upsamples[:split]:
            h = _run_up(up, h, first, cache, idx)
        idx_tail = idx[0]
        for f in range(h.shape[1]):
            idx[0] = idx_tail  # same cache slots, fed frames in order
            g = h[:, f:f + 1]
            for up in dec.upsamples[split:]:
                g = _run_up(up, g, first, cache, idx)
            g = dec.head(g, cache, idx)
            out = mx.clip(_unpatchify(g, patch_size=2), -1.0, 1.0)
            mx.eval(out)
            if to_uint8:
                out = np.clip((np.array(out[0]) + 1.0) * 127.5, 0, 255).astype(np.uint8)
            outs.append(out)
            del g
            _copy_cache(cache)
        del h
    return np.concatenate(outs, axis=0) if to_uint8 else mx.concatenate(outs, axis=1)
