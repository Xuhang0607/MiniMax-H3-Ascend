"""MiniMax H3 audio-video DiT.

Single-stream packed-token transformer denoising video (24ch, patch 1x2x2) and
stereo audio (32ch, 40 Hz) latents jointly, conditioned on Qwen3-VL layer-50 hidden states.
The packed sequence is:
[text | cond rows | audio | video] for t2va/fl2va
[text | reference blocks | audio | video] for ref2va

Timestep domain: the model receives the *video* sigma from the sampler and
derives per-token timesteps t = 1 - sigma internally; the audio stream runs on
its own shifted schedule (sigma_shift video 12.0 / audio 3.0), mapped from the
video sigma in closed form. The sampler carries the audio latent scaled onto the
video schedule (ModelSamplingAV); forward() undoes that scale and converts the
velocity back, so _forward only ever sees the stream's own latent.
"""

import math
import os

import torch
import torch.nn as nn

try:  # Ascend NPU extras; absent on the CPU/CUDA builds of this tree
    import torch_npu
except ImportError:
    torch_npu = None

import comfy.ldm.common_dit
import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.patcher_extension
import comfy.quant_ops
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
VISUAL_COND_TIMESTEP = 0.999
AUDIO_COND_TIMESTEP = 1.0

# ---------------------------------------------------------------- NPU PFA attention
# npu_prompt_flash_attention (aclnnPromptFlashAttentionV3) is the inference-only
# flash-attention entry: same math as F.scaled_dot_product_attention but it does not
# emit the training-only softmax_max/softmax_sum/softmax_out tensors and uses a better
# tiling.  Measured on Atlas 800I A2 (910B4), s=15007 h=56 d=128, 20 cube / 40 vector cores:
#   kernel, strided BNSD via SDPA (model today) .. 74.44 ms =  86.7 TF
#   kernel, contiguous BNSD, PFA bf16 ............ 62.99 ms = 102.5 TF   (1.18x)
#   kernel, contiguous BNSD, PFA fp16 ............ 52.60 ms = 122.7 TF   (1.42x)
#   whole segment (layout + kernel + out transpose) 76.4 -> 67.5 (bf16) -> 59.7 (fp16) ms
#   end-to-end .................................. -0.4576 s/step, 8.672 -> 8.2144 s/step
#   op maxdiff vs SDPA .......................... 4.9e-4 (bf16 and fp16 alike)
# PFA rejects non-contiguous input, hence the BNSD layout step below.  If q/k/v can be
# produced directly in BNSD-contiguous form (e.g. by a fused rmsnorm+rope), call
# h3_pfa_attn_bnsd() instead and skip 3.3 ms/layer.  bf16 -> fp16 is lossless for the
# value range here (RMS-normed tokens, |x| well inside fp16 range), and fp16 has 2 more
# mantissa bits than bf16, so H3_PFA_FP16=1 is numerically fine (standalone fp16-vs-bf16
# PFA maxdiff 4.9e-4).  It is OFF by default because in the real model the cast bf16->fp16
# overflows: the fp16 variant produced NaN/Inf in the audio branch (AAC encoder: 'Input
# contains (near) NaN/+-Inf') -- the range of some layer's q/k/v clearly exceeds fp16.
# H3_PFA=0 restores the previous optimized_attention path bit-for-bit.
_NPU_PFA = None
_H3_PFA_TRIED = False
_NPU_FIA = None
_H3_FIA_TRIED = False
_H3_FIA_STATS = {"fia_hits": 0, "fallback_hits": 0}
_H3_FIA_ATEXIT_REG = False
_H3_BNSD_V3_STATS = {"bnsd_v3_hits": 0, "fallback_hits": 0}
_H3_BNSD_V3_ATEXIT_REG = False
_H3_FIA_LAYOUT_STATS = {"layout_hits": 0, "fallback_hits": 0}
_H3_FIA_LAYOUT_ATEXIT_REG = False
_H3_ROPE_PAD128_STATS = {"hits": 0, "perm_layers": 0}
_H3_ROPE_PAD128_ATEXIT_REG = False
_H3_FIA_PERSIST_OUT_CACHE = {}
_H3_FIA_PERSIST_OUT_STATS = {"allocs": 0, "hits": 0}
_H3_FIA_PERSIST_OUT_ATEXIT_REG = False
_H3_B2_OP = None
_H3_B2_TRIED = False
_H3_FUSED_QKV_ROPE_STATS = {"b2_hits": 0, "fallback_hits": 0}
_H3_FUSED_QKV_ROPE_ATEXIT_REG = False


def _h3_pfa_op():
    global _NPU_PFA, _H3_PFA_TRIED
    if not _H3_PFA_TRIED:
        _H3_PFA_TRIED = True
        try:
            import torch_npu
            _NPU_PFA = torch_npu.npu_prompt_flash_attention
        except Exception:
            _NPU_PFA = None
    return _NPU_PFA


def _h3_fia_summary():
    print("[H3_DIT_FIA] summary: fia_hits=%d fallback_hits=%d" % (_H3_FIA_STATS["fia_hits"], _H3_FIA_STATS["fallback_hits"]), flush=True)


def _h3_bnsd_v3_summary():
    print("[H3_DIT_BNSD_V3] summary: enabled=%s bnsd_v3_hits=%d fallback_hits=%d" % (
        os.environ.get("H3_DIT_BNSD_V3", "0"),
        _H3_BNSD_V3_STATS["bnsd_v3_hits"],
        _H3_BNSD_V3_STATS["fallback_hits"],
    ), flush=True)


def _h3_fia_layout_summary():
    print("[H3_DIT_FIA_LAYOUT] summary: mode=%s layout_hits=%d fallback_hits=%d" % (
        os.environ.get("H3_DIT_FIA_LAYOUT", "0"),
        _H3_FIA_LAYOUT_STATS["layout_hits"],
        _H3_FIA_LAYOUT_STATS["fallback_hits"],
    ), flush=True)


def _h3_rope_pad128_summary():
    print("[H3_DIT_ROPE_PAD128] summary: enabled=%s hits=%d perm_layers=%d" % (
        os.environ.get("H3_DIT_ROPE_PAD128", "0"),
        _H3_ROPE_PAD128_STATS["hits"],
        _H3_ROPE_PAD128_STATS["perm_layers"],
    ), flush=True)


def _h3_fia_persist_out_summary():
    print("[H3_DIT_FIA_PERSIST_OUT] summary: enabled=%s allocs=%d hits=%d" % (
        os.environ.get("H3_DIT_FIA_PERSIST_OUT", "0"),
        _H3_FIA_PERSIST_OUT_STATS["allocs"],
        _H3_FIA_PERSIST_OUT_STATS["hits"],
    ), flush=True)


def _h3_fused_qkv_rope_summary():
    print("[H3_DIT_FUSED_QKV_ROPE] summary: enabled=%s b2_hits=%d fallback_hits=%d" % (
        os.environ.get("H3_DIT_FUSED_QKV_ROPE", "0"),
        _H3_FUSED_QKV_ROPE_STATS["b2_hits"],
        _H3_FUSED_QKV_ROPE_STATS["fallback_hits"],
    ), flush=True)


_H3_FUSED_MOD_NORM_STATS = {"mod_norm_hits": 0, "fallback_hits": 0}
_H3_2A_OP = None
_H3_2A_TRIED = False


def _h3_fused_mod_norm_summary():
    print("[H3_DIT_FUSED_MOD_NORM] summary: enabled=%s mod_norm_hits=%d fallback_hits=%d" % (
        os.environ.get("H3_DIT_FUSED_MOD_NORM", "0"),
        _H3_FUSED_MOD_NORM_STATS["mod_norm_hits"],
        _H3_FUSED_MOD_NORM_STATS["fallback_hits"],
    ), flush=True)


def _h3_2a_op():
    global _H3_2A_OP, _H3_2A_TRIED
    if os.environ.get("H3_DIT_FUSED_MOD_NORM", "0") != "1":
        return None
    if not _H3_2A_TRIED:
        _H3_2A_TRIED = True
        try:
            import importlib.util
            so_path = os.environ.get(
                "H3_DIT_FUSED_MOD_NORM_SO",
                "/data/reports/phase8_2a_mod_norm/build/phase8_2a_mod_norm.so",
            )
            spec = importlib.util.spec_from_file_location("phase8_2a_mod_norm", so_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if hasattr(mod, "fused_gate_add_rms_norm_mod"):
                    _H3_2A_OP = mod
        except Exception:
            _H3_2A_OP = None
    return _H3_2A_OP


def _h3_merge_mod_segments(segments):
    merged = []
    for a, b, row in segments:
        if a >= b:
            continue
        if merged and merged[-1][2] == row and merged[-1][1] == a:
            merged[-1] = (merged[-1][0], b, row)
        else:
            merged.append((a, b, row))
    return merged


def _h3_fused_mod_norm(op2a, x, y, norm_mod, gate, scale, shift, mod_segs):
    if (
        op2a is not None
        and len(mod_segs) > 0
        and len(mod_segs) <= 12
        and x.dim() == 2
        and x.shape[1] == 5376
        and y.shape == x.shape
        and x.dtype == torch.bfloat16
        and y.dtype == torch.bfloat16
        and x.device.type == "npu"
        and x.is_contiguous()
        and y.is_contiguous()
        and norm_mod.weight is not None
        and len(getattr(norm_mod, "weight_function", ())) == 0
        and len(getattr(norm_mod, "bias_function", ())) == 0
        and gate.dtype in (torch.float32, torch.bfloat16)
        and scale.dtype == gate.dtype
        and shift.dtype == gate.dtype
        and gate.device == x.device
    ):
        with comfy.ops.CastBiasWeightContext(norm_mod, x, offloadable=True) as (nw, _):
            if (
                nw is not None
                and nw.dtype == torch.bfloat16
                and nw.is_contiguous()
                and nw.numel() == 5376
                and nw.device == x.device
            ):
                eps = float(getattr(norm_mod, "eps", 1e-5) or 1e-5)
                _H3_FUSED_MOD_NORM_STATS["mod_norm_hits"] += 1
                return op2a.fused_gate_add_rms_norm_mod(
                    x, y, nw,
                    gate.contiguous(), scale.contiguous(), shift.contiguous(),
                    mod_segs, eps,
                )
    return None


def _h3_b2_op():
    global _H3_B2_OP, _H3_B2_TRIED
    if os.environ.get("H3_DIT_FUSED_QKV_ROPE", "0") != "1":
        return None
    if not _H3_B2_TRIED:
        _H3_B2_TRIED = True
        try:
            import importlib.util
            so_path = os.environ.get(
                "H3_DIT_FUSED_QKV_ROPE_SO",
                "/data/reports/phase7_ascendc/b2_qkv_norm_rope/build/b2_qkv_norm_rope.so",
            )
            spec = importlib.util.spec_from_file_location("b2_qkv_norm_rope", so_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if hasattr(mod, "fused_qkv_norm_rope_bnsd_out"):
                    _H3_B2_OP = mod
        except Exception:
            _H3_B2_OP = None
    return _H3_B2_OP


def _h3_rope_pad128_cos_sin(cos, sin):
    cos_b = cos.transpose(1, 2)
    sin_b = sin.transpose(1, 2)
    s = cos_b.shape[2]
    cos128 = torch.ones((1, 1, s, 128), device=cos_b.device, dtype=cos_b.dtype)
    sin128 = torch.zeros((1, 1, s, 128), device=sin_b.device, dtype=sin_b.dtype)
    cos128[..., :48] = cos_b[..., :48]
    cos128[..., 64:112] = cos_b[..., 48:96]
    sin128[..., :48] = sin_b[..., :48]
    sin128[..., 64:112] = sin_b[..., 48:96]
    return cos128, sin128


def _h3_swap_head_rows(sl, heads, head_dim):
    v = sl.view(heads, head_dim, -1)
    tmp = v[:, 48:96, :].clone()
    v[:, 48:64, :].copy_(v[:, 96:112, :])
    v[:, 64:112, :].copy_(tmp)


def _h3_swap_vec128(v):
    tmp = v[48:96].clone()
    v[48:64].copy_(v[96:112])
    v[64:112].copy_(tmp)


def _h3_fia_op():
    global _NPU_FIA, _H3_FIA_TRIED, _H3_FIA_ATEXIT_REG
    if not _H3_FIA_TRIED:
        _H3_FIA_TRIED = True
        try:
            import torch_npu
            _NPU_FIA = torch_npu.npu_fused_infer_attention_score
        except Exception:
            _NPU_FIA = None
    if not _H3_FIA_ATEXIT_REG:
        _H3_FIA_ATEXIT_REG = True
        import atexit
        atexit.register(_h3_fia_summary)
    return _NPU_FIA


def h3_pfa_usable(q):
    return (os.environ.get("H3_PFA", "1") != "0"
            and q.device.type == "npu"
            and q.dtype in (torch.bfloat16, torch.float16)
            and _h3_pfa_op() is not None)


def h3_pfa_attn_bnsd(qc, kc, vc, s, h, d):
    """q/k/v already contiguous [1, h, s, d] (BNSD) -> [s, h*d]. Zero-copy entry."""
    out = _h3_pfa_op()(qc, kc, vc, pse_shift=None, atten_mask=None, actual_seq_lengths=None,
                       num_heads=h, scale_value=d ** -0.5,
                       pre_tokens=2147483647, next_tokens=2147483647,
                       input_layout="BNSD", num_key_value_heads=0,
                       actual_seq_lengths_kv=None, sparse_mode=0)
    return out.squeeze(0).transpose(0, 1).reshape(s, h * d)


def h3_fia_attn_bnsd(qc, kc, vc, s, h, d, out_layout="bnsd_v3"):
    """q/k/v already contiguous [1, h, s, d] (BNSD) -> [s, h*d] via FIA. Zero-copy entry."""
    global _H3_FIA_PERSIST_OUT_ATEXIT_REG
    ilayout = "BNSD_BSND" if out_layout == "bnsd_bsnd" else "BNSD"
    fia_op = _h3_fia_op()
    if (
        os.environ.get("H3_DIT_FIA_PERSIST_OUT", "0") == "1"
        and not torch.is_grad_enabled()
        and torch_npu is not None
        and qc.device.type == "npu"
    ):
        if not _H3_FIA_PERSIST_OUT_ATEXIT_REG:
            _H3_FIA_PERSIST_OUT_ATEXIT_REG = True
            import atexit
            atexit.register(_h3_fia_persist_out_summary)
        out_shape = (qc.shape[0], s, h, d) if ilayout == "BNSD_BSND" else tuple(qc.shape)
        ds_key = (qc.device, int(torch.npu.current_stream(qc.device).npu_stream))
        spec = (qc.dtype, out_shape)
        entry = _H3_FIA_PERSIST_OUT_CACHE.get(ds_key)
        if entry is None or entry[0] != spec:
            if entry is not None:
                _H3_FIA_PERSIST_OUT_CACHE.pop(ds_key, None)
                del entry
            out_buf = torch.empty(out_shape, dtype=qc.dtype, device=qc.device)
            lse_buf = torch.empty((0,), dtype=torch.float32, device=qc.device)
            _H3_FIA_PERSIST_OUT_CACHE[ds_key] = (spec, out_buf, lse_buf)
            _H3_FIA_PERSIST_OUT_STATS["allocs"] += 1
        else:
            out_buf, lse_buf = entry[1], entry[2]
            _H3_FIA_PERSIST_OUT_STATS["hits"] += 1
        fia_op.out(
            qc, kc, vc,
            num_heads=h,
            scale=d ** -0.5,
            pre_tokens=2147483647,
            next_tokens=2147483647,
            input_layout=ilayout,
            num_key_value_heads=0,
            sparse_mode=0,
            softmax_lse_flag=False,
            out=[out_buf, lse_buf],
        )
        out = out_buf
    else:
        out = fia_op(
            qc, kc, vc,
            num_heads=h,
            scale=d ** -0.5,
            pre_tokens=2147483647,
            next_tokens=2147483647,
            input_layout=ilayout,
            num_key_value_heads=0,
            sparse_mode=0,
            softmax_lse_flag=False,
        )[0]
    if ilayout == "BNSD_BSND":
        return out.reshape(s, h * d)
    return out.squeeze(0).transpose(0, 1).reshape(s, h * d)


def h3_pfa_attn(q, k, v, heads, allow_fia=True):
    """q/k/v [s, h, d] with arbitrary stride (qkv-proj split) -> [s, h*d]."""
    s, h, d = q.shape
    dt = q.dtype
    use16 = dt == torch.bfloat16 and os.environ.get("H3_PFA_FP16", "0") == "1"
    if use16:
        dt = torch.float16          # bf16 -> fp16 is exact in this range and 1.2x faster
    # .to() is a no-op when the dtype already matches, so ask for .contiguous() explicitly:
    # PFA rejects non-contiguous input, and the qkv split is a strided view.
    qc = q.transpose(0, 1).to(dt).contiguous().unsqueeze(0)
    kc = k.transpose(0, 1).to(dt).contiguous().unsqueeze(0)
    vc = v.transpose(0, 1).to(dt).contiguous().unsqueeze(0)
    fia_mode = os.environ.get("H3_DIT_FIA", "0")
    if fia_mode == "1" or (fia_mode == "dit_only" and allow_fia):
        fia_op = _h3_fia_op() if (dt == torch.bfloat16 and qc.ndim == 4) else None
        if fia_op is not None:
            out = fia_op(
                qc, kc, vc,
                num_heads=h,
                scale=d ** -0.5,
                pre_tokens=2147483647,
                next_tokens=2147483647,
                input_layout="BNSD",
                num_key_value_heads=0,
                sparse_mode=0,
                softmax_lse_flag=False,
            )[0].squeeze(0).transpose(0, 1).reshape(s, h * d)
            _H3_FIA_STATS["fia_hits"] += 1
            return out
        _H3_FIA_STATS["fallback_hits"] += 1
    elif fia_mode == "dit_only":
        _H3_FIA_STATS["fallback_hits"] += 1
    out = h3_pfa_attn_bnsd(qc, kc, vc, s, h, d)
    return out.to(q.dtype) if use16 else out



def time_shift_sigma(sigma, from_shift, to_shift):
    # invert sigma = s*b/(1+(s-1)*b) to the base grid, re-apply the other shift
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def patchify_video(latent, patch_size=(1, 2, 2)):
    # [B, C, T, H, W] -> [B*t*h*w, C*pt*ph*pw]
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = patch_size
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(rows, t, h, w, c=24, patch_size=(1, 2, 2)):
    pt, ph, pw = patch_size
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw)


def pack_audio(latent):
    # [B, C=32, ch=2, T] -> [ch*T, 32] channel-major (ch0 t0..T-1, ch1 t0..T-1)
    b, c, ch, t = latent.shape
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def unpack_audio(rows, ch=2):
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


def _axis_from_sqrt_area(dim, patch, sqrt_area):
    # linspace((1 - ratio) / 2, (1 + ratio) / 2, dim // patch, endpoint=False) * 32
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def _frame_grid(h, w):
    # area-normalized (h, w) coordinates of one latent frame's 2x2-patch rows
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(_axis_from_sqrt_area(h, 2, area), _axis_from_sqrt_area(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), _axis_from_sqrt_area(w, 2, area)


def _video_t_spans(n):
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]


def _video_t_grid(n, origin):
    # origin + exclusive cumsum
    spans = torch.tensor(_video_t_spans(n), dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _audio_grid(cursor, t, w_low, w_high):
    # channel-major stereo rows: t advances per latent frame, w pinned to the grid extremes per stereo channel, h stays 0
    g = torch.zeros(t * 2, 3, dtype=torch.float64)
    g[:, 0] = (cursor + torch.arange(t, dtype=torch.float64)).repeat(2)
    g[:t, 2] = w_low
    g[t:, 2] = w_high
    return g


def _video_grid(vt, frame, cursor):
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


class TimeEmbedder(nn.Module):
    def __init__(self, freq_dim, hidden, out, dtype=None, device=None, operations=None):
        super().__init__()
        self.freq_dim = freq_dim
        self.proj_in = operations.Linear(freq_dim, hidden, bias=True, dtype=dtype, device=device)
        self.proj_out = operations.Linear(hidden, out, bias=True, dtype=dtype, device=device)

    def forward(self, t):
        # t: [M] in [0, 1]; fp32 throughout, cos before sin
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t.to(torch.float32)[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.proj_out(nn.functional.silu(self.proj_in(emb)))


def rope_rotation_table(angles, dtype):
    """[S, rot_dim] pair angles -> [1, S, 1, rot_dim/2, 2, 2] rotation matrices."""
    half = angles.shape[-1] // 2
    ang = angles[:, :half]  # duplicated halves: [:, :half] == [:, half:]
    c, s = torch.cos(ang), torch.sin(ang)
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2)
    return table.to(dtype)


def rope_cos_sin(angles, dtype):
    """[S, rot_dim] pair angles -> (cos, sin) tables of shape [1, S, 1, rot_dim].

    npu_rotary_mul("half") computes out = cos * x + sin * cat(-x2, x1), i.e. the same
    split-half pairing rope_rotation_table() encodes, so the same duplicated-half
    cos/sin feeds the fused kernel directly.
    """
    half = angles.shape[-1] // 2
    ang = angles[:, :half]  # duplicated halves: [:, :half] == [:, half:]
    c, s = torch.cos(ang), torch.sin(ang)
    cos = torch.cat((c, c), dim=-1).to(dtype)
    sin = torch.cat((s, s), dim=-1).to(dtype)
    return (cos.view(1, angles.shape[0], 1, -1), sin.view(1, angles.shape[0], 1, -1))


def _rope_split_half_npu(x, cos, sin, rot_dim):
    """Split-half rope over the first rot_dim channels of x ([1, S, H, D]), one fused kernel."""
    if rot_dim == x.shape[-1]:
        return torch_npu.npu_rotary_mul(x, cos, sin, rotary_mode="half")
    rotated = torch_npu.npu_rotary_mul(x[..., :rot_dim].contiguous(), cos, sin, rotary_mode="half")
    return torch.cat((rotated, x[..., rot_dim:]), dim=-1)


def _rms_rope_split_half_npu(q, k, cos, sin, rot, qw, kw, eps):
    """q/k per-head RMSNorm + partial split-half rope, out of place.

    W5 owns the rope step (fused npu_rotary_mul). The two F.rms_norm calls below are
    the norm step W1 owns: swapping them for torch_npu.npu_rms_norm(x, w, eps)[0] is
    W1's change and is orthogonal to this one.
    """
    qn = torch_npu.npu_rms_norm(q, qw, eps)[0]   # W1: fused q/k norm
    kn = torch_npu.npu_rms_norm(k, kw, eps)[0]
    return _rope_split_half_npu(qn, cos, sin, rot), _rope_split_half_npu(kn, cos, sin, rot)


class Attention(nn.Module):
    def __init__(self, hidden, heads, head_dim, eps, dtype=None, device=None, operations=None):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.qkv_proj = operations.Linear(hidden, inner * 3, bias=False, dtype=dtype, device=device)
        self.q_norm = operations.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.k_norm = operations.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.out_proj = operations.Linear(inner, hidden, bias=False, dtype=dtype, device=device)
        self._h3_is_dit_attn = False
        self._h3_rope_perm128_done = False

    def _load_from_state_dict(self, *args, **kwargs):
        self._h3_rope_perm128_done = False
        return super()._load_from_state_dict(*args, **kwargs)

    def _ensure_rope_perm128(self):
        if self._h3_rope_perm128_done:
            return
        inner = self.heads * self.head_dim
        w = self.qkv_proj.weight
        if hasattr(w, "_qdata"):
            qdata = w._qdata
            if torch_npu is not None and qdata.device.type == "npu":
                fmt = int(torch_npu.get_npu_format(qdata))
                if fmt == 29:
                    raise RuntimeError("H3_DIT_ROPE_PAD128: qkv_proj._qdata already FRACTAL_NZ before permutation")
            for start in (0, inner):
                _h3_swap_head_rows(qdata[start : start + inner], self.heads, self.head_dim)
            scale = getattr(getattr(w, "_params", None), "scale", None)
            if scale is not None and scale.numel() >= 2 * inner:
                for start in (0, inner):
                    _h3_swap_head_rows(scale[start : start + inner], self.heads, self.head_dim)
        else:
            wd = w.data
            for start in (0, inner):
                _h3_swap_head_rows(wd[start : start + inner], self.heads, self.head_dim)
        if self.qkv_proj.bias is not None:
            bd = self.qkv_proj.bias.data
            for start in (0, inner):
                _h3_swap_head_rows(bd[start : start + inner], self.heads, self.head_dim)
        if self.q_norm.weight is not None:
            _h3_swap_vec128(self.q_norm.weight.data)
        if self.k_norm.weight is not None:
            _h3_swap_vec128(self.k_norm.weight.data)
        self._h3_rope_perm128_done = True
        _H3_ROPE_PAD128_STATS["perm_layers"] += 1

    def forward(self, x, rope_freqs=None, transformer_options={}):
        global _H3_BNSD_V3_ATEXIT_REG, _H3_FIA_LAYOUT_ATEXIT_REG, _H3_ROPE_PAD128_ATEXIT_REG, _H3_FUSED_QKV_ROPE_ATEXIT_REG
        if not _H3_BNSD_V3_ATEXIT_REG:
            _H3_BNSD_V3_ATEXIT_REG = True
            import atexit
            atexit.register(_h3_bnsd_v3_summary)
        fia_layout_mode = os.environ.get("H3_DIT_FIA_LAYOUT", "0")
        if fia_layout_mode != "0" and not _H3_FIA_LAYOUT_ATEXIT_REG:
            _H3_FIA_LAYOUT_ATEXIT_REG = True
            import atexit
            atexit.register(_h3_fia_layout_summary)
        rope_pad128_mode = os.environ.get("H3_DIT_ROPE_PAD128", "0") == "1"
        if rope_pad128_mode and not _H3_ROPE_PAD128_ATEXIT_REG:
            _H3_ROPE_PAD128_ATEXIT_REG = True
            import atexit
            atexit.register(_h3_rope_pad128_summary)
        fused_qkv_rope_mode = os.environ.get("H3_DIT_FUSED_QKV_ROPE", "0") == "1"
        if fused_qkv_rope_mode and not _H3_FUSED_QKV_ROPE_ATEXIT_REG:
            _H3_FUSED_QKV_ROPE_ATEXIT_REG = True
            import atexit
            atexit.register(_h3_fused_qkv_rope_summary)
        use_rope_pad128 = (
            rope_pad128_mode
            and self._h3_is_dit_attn
            and fia_layout_mode == "bnsd_v3"
            and os.environ.get("H3_DIT_FIA", "0") in ("1", "dit_only")
            and rope_freqs is not None
            and self.head_dim == 128
            and isinstance(rope_freqs, tuple)
            and rope_freqs[0].shape[-1] == 96
            and not comfy.model_management.in_training
            and torch_npu is not None
            and transformer_options.get("sequence_parallel_context") is None
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and not (os.environ.get("H3_PFA_FP16", "0") == "1")
            and _h3_fia_op() is not None
            and len(getattr(self.qkv_proj, "weight_function", ())) == 0
            and len(getattr(self.qkv_proj, "bias_function", ())) == 0
            and getattr(self.qkv_proj, "pre_quant_scale", None) is None
        )
        if use_rope_pad128:
            self._ensure_rope_perm128()
        s = x.shape[0]
        qkv = self.qkv_proj(x)
        if fia_layout_mode in ("bnsd_v3", "bnsd_bsnd"):
            fia_mode = os.environ.get("H3_DIT_FIA", "0")
            use_fia_layout = (
                fia_mode in ("1", "dit_only")
                and rope_freqs is not None
                and not comfy.model_management.in_training
                and torch_npu is not None
                and transformer_options.get("sequence_parallel_context") is None
                and h3_pfa_usable(qkv)
                and qkv.dtype == torch.bfloat16
                and not (os.environ.get("H3_PFA_FP16", "0") == "1")
                and _h3_fia_op() is not None
            )
            if use_fia_layout:
                qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
                kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
                cos, sin = rope_freqs
                pad128_cs = transformer_options.get("_h3_rope_pad128_cs") if use_rope_pad128 else None
                if pad128_cs is not None:
                    cos_b, sin_b = pad128_cs
                    rot_dim = 128
                    _H3_ROPE_PAD128_STATS["hits"] += 1
                else:
                    cos_b = cos.transpose(1, 2)
                    sin_b = sin.transpose(1, 2)
                    rot_dim = cos.shape[-1]
                if fused_qkv_rope_mode:
                    b2_mod = _h3_b2_op()
                    b2_ok = (
                        b2_mod is not None
                        and pad128_cs is not None
                        and self.heads == 56
                        and self.head_dim == 128
                        and self.q_norm.eps == self.k_norm.eps
                        and s > 0
                        and qkv.ndim == 2
                        and qkv.shape[0] == s
                        and qkv.shape[1] == 21504
                        and qkv.dtype == torch.bfloat16
                        and qkv.is_contiguous()
                        and qw.shape == (128,) and qw.dtype == torch.bfloat16 and qw.is_contiguous()
                        and kw.shape == (128,) and kw.dtype == torch.bfloat16 and kw.is_contiguous()
                        and cos_b.shape == (1, 1, s, 128) and cos_b.dtype == torch.bfloat16 and cos_b.is_contiguous()
                        and sin_b.shape == (1, 1, s, 128) and sin_b.dtype == torch.bfloat16 and sin_b.is_contiguous()
                    )
                    if b2_ok:
                        b2_ran = False
                        qn = kn = vb = None
                        try:
                            assert qkv.shape == (s, 21504) and qkv.dtype == torch.bfloat16 and qkv.is_contiguous()
                            assert qw.shape == (128,) and qw.dtype == torch.bfloat16 and qw.is_contiguous()
                            assert kw.shape == (128,) and kw.dtype == torch.bfloat16 and kw.is_contiguous()
                            assert cos_b.shape == (1, 1, s, 128) and cos_b.dtype == torch.bfloat16 and cos_b.is_contiguous()
                            assert sin_b.shape == (1, 1, s, 128) and sin_b.dtype == torch.bfloat16 and sin_b.is_contiguous()
                            qn = torch.empty((1, 56, s, 128), device=qkv.device, dtype=torch.bfloat16)
                            kn = torch.empty((1, 56, s, 128), device=qkv.device, dtype=torch.bfloat16)
                            vb = torch.empty((1, 56, s, 128), device=qkv.device, dtype=torch.bfloat16)
                            b2_mod.fused_qkv_norm_rope_bnsd_out(qkv, qw, kw, cos_b, sin_b, qn, kn, vb, float(self.q_norm.eps))
                            b2_ran = True
                        except Exception:
                            qn = kn = vb = None
                            b2_ran = False
                        if b2_ran:
                            del qkv
                            _H3_FUSED_QKV_ROPE_STATS["b2_hits"] += 1
                            _H3_FIA_LAYOUT_STATS["layout_hits"] += 1
                            _H3_FIA_STATS["fia_hits"] += 1
                            attn_out = h3_fia_attn_bnsd(qn, kn, vb, s, self.heads, self.head_dim, out_layout=fia_layout_mode)
                            del qn, kn, vb
                            return self.out_proj(attn_out)
                    _H3_FUSED_QKV_ROPE_STATS["fallback_hits"] += 1
                q, k, v = qkv.split(self.heads * self.head_dim, dim=-1)
                del qkv
                qb = q.view(s, self.heads, self.head_dim).transpose(0, 1).contiguous().unsqueeze(0)
                kb = k.view(s, self.heads, self.head_dim).transpose(0, 1).contiguous().unsqueeze(0)
                vb = v.view(s, self.heads, self.head_dim).transpose(0, 1).contiguous().unsqueeze(0)
                qn = torch_npu.npu_rms_norm(qb, qw, self.q_norm.eps)[0]
                kn = torch_npu.npu_rms_norm(kb, kw, self.k_norm.eps)[0]
                if rot_dim == self.head_dim:
                    qn = torch_npu.npu_rotary_mul(qn, cos_b, sin_b, rotary_mode="half")
                    kn = torch_npu.npu_rotary_mul(kn, cos_b, sin_b, rotary_mode="half")
                else:
                    qn[..., :rot_dim] = torch_npu.npu_rotary_mul(
                        qn[..., :rot_dim].contiguous(), cos_b, sin_b, rotary_mode="half"
                    )
                    kn[..., :rot_dim] = torch_npu.npu_rotary_mul(
                        kn[..., :rot_dim].contiguous(), cos_b, sin_b, rotary_mode="half"
                    )
                _H3_FIA_LAYOUT_STATS["layout_hits"] += 1
                _H3_FIA_STATS["fia_hits"] += 1
                return self.out_proj(h3_fia_attn_bnsd(qn, kn, vb, s, self.heads, self.head_dim, out_layout=fia_layout_mode))
            _H3_FIA_LAYOUT_STATS["fallback_hits"] += 1
        q, k, v = qkv.split(self.heads * self.head_dim, dim=-1)
        del qkv
        use_bnsd_v3 = (
            os.environ.get("H3_DIT_BNSD_V3", "0") == "1"
            and os.environ.get("H3_DIT_FIA", "0") == "0"
            and rope_freqs is not None
            and not comfy.model_management.in_training
            and torch_npu is not None
            and transformer_options.get("sequence_parallel_context") is None
            and h3_pfa_usable(q)
            and not (q.dtype == torch.bfloat16 and os.environ.get("H3_PFA_FP16", "0") == "1")
        )
        if use_bnsd_v3:
            qb = q.view(s, self.heads, self.head_dim).transpose(0, 1).contiguous().unsqueeze(0)
            kb = k.view(s, self.heads, self.head_dim).transpose(0, 1).contiguous().unsqueeze(0)
            vb = v.view(s, self.heads, self.head_dim).transpose(0, 1).contiguous().unsqueeze(0)
            qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
            cos, sin = rope_freqs
            cos_b = cos.transpose(1, 2)
            sin_b = sin.transpose(1, 2)
            rot_dim = cos.shape[-1]
            qn = torch_npu.npu_rms_norm(qb, qw, self.q_norm.eps)[0]
            kn = torch_npu.npu_rms_norm(kb, kw, self.k_norm.eps)[0]
            if rot_dim == self.head_dim:
                qn = torch_npu.npu_rotary_mul(qn, cos_b, sin_b, rotary_mode="half")
                kn = torch_npu.npu_rotary_mul(kn, cos_b, sin_b, rotary_mode="half")
            else:
                qn[..., :rot_dim] = torch_npu.npu_rotary_mul(
                    qn[..., :rot_dim].contiguous(), cos_b, sin_b, rotary_mode="half"
                )
                kn[..., :rot_dim] = torch_npu.npu_rotary_mul(
                    kn[..., :rot_dim].contiguous(), cos_b, sin_b, rotary_mode="half"
                )
            _H3_BNSD_V3_STATS["bnsd_v3_hits"] += 1
            return self.out_proj(h3_pfa_attn_bnsd(qn, kn, vb, s, self.heads, self.head_dim))
        _H3_BNSD_V3_STATS["fallback_hits"] += 1
        v = v.view(s, self.heads, self.head_dim)
        if rope_freqs is not None:
            # fused per-head RMSNorm + partial split-half rope, in place on the qkv buffer
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
            if comfy.model_management.in_training:
                rot = rope_freqs.shape[-3] * 2
                q, k = comfy.quant_ops.ck.rms_rope_split_half(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
            elif torch_npu is None:
                rot = rope_freqs.shape[-3] * 2
                comfy.quant_ops.ck.rms_rope_split_half_(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
            else:
                cos, sin = rope_freqs
                q, k = _rms_rope_split_half_npu(
                    q, k, cos, sin, cos.shape[-1], qw, kw, self.q_norm.eps)
            q = q[0]
            k = k[0]
        else:
            q = self.q_norm(q.view(s, self.heads, self.head_dim))
            k = self.k_norm(k.view(s, self.heads, self.head_dim))
        if transformer_options.get("sequence_parallel_context") is None and h3_pfa_usable(q):
            return self.out_proj(h3_pfa_attn(q, k, v, self.heads, allow_fia=(rope_freqs is not None)))
        if os.environ.get("H3_DIT_FIA", "0") in ("1", "dit_only"):
            _H3_FIA_STATS["fallback_hits"] += 1
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        sp_context = transformer_options.get("sequence_parallel_context")
        if sp_context is not None:
            q = q.contiguous()
            k, v = sp_context["coordinator"].exchange(
                sp_context["rank"], (k.contiguous(), v.contiguous()), (2, 2)
            )
        else:
            v = v.clone()
        q = AttentionTensorContainer(q)
        k = AttentionTensorContainer(k)
        v = AttentionTensorContainer(v)
        out = optimized_attention(q, k, v, self.heads, mask=None, skip_reshape=True, transformer_options=transformer_options)
        return self.out_proj(out.squeeze(0))


class MLP(nn.Module):
    def __init__(self, hidden, ffn, dtype=None, device=None, operations=None):
        super().__init__()
        self.fc1 = operations.Linear(hidden, ffn * 2, bias=False, dtype=dtype, device=device)
        self.fc2 = operations.Linear(ffn, hidden, bias=False, dtype=dtype, device=device)

    def forward(self, x):
        return comfy.ops.linear_input_act(self.fc2, self.fc1(x), "swiglu")


class AdalnProj(nn.Module):
    def __init__(self, t_dim, hidden, expand, modalities, apply_silu=True,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.expand = expand
        self.modalities = modalities
        self.hidden = hidden
        self.apply_silu = apply_silu
        self.linear = operations.Linear(t_dim, expand * hidden * modalities, bias=True, dtype=dtype, device=device)

    def forward(self, t_emb):
        # [M, t_dim] -> expand tensors of [M*modalities, hidden]
        x = self.linear(nn.functional.silu(t_emb) if self.apply_silu else t_emb)
        x = x.view(x.shape[0] * self.modalities, self.expand * self.hidden)
        return x.chunk(self.expand, dim=-1)


def _mod_scale_shift(h, shift, scale, segments):
    # segments: [(start, stop, mod_row)] covering h contiguously.
    for a, b, row in segments:
        h[a:b].mul_(1.0 + scale[row].to(h.dtype)).add_(shift[row].to(h.dtype))
    return h


def _mod_gate(x, gate, other, segments):
    # other is the fresh attn/mlp output: accumulate the gated residual into the stream in place, one fused kernel per segment
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], gate[row].to(x.dtype))
    return x


class RefinerBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, eps, qk_eps, dtype=None, device=None, operations=None):
        super().__init__()
        self.norm1 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.norm2 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, dtype=dtype, device=device, operations=operations)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device, operations=operations)

    def forward(self, x, transformer_options={}):
        # attn/mlp outputs are fresh: accumulate residuals in place
        x = self.attn(self.norm1(x), transformer_options=transformer_options).add_(x)
        return self.mlp(self.norm2(x)).add_(x)


class TokenRefiner(nn.Module):
    def __init__(self, num_layers, hidden, heads, head_dim, ffn, eps, qk_eps, final_eps,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.blocks = nn.ModuleList([
            RefinerBlock(hidden, heads, head_dim, ffn, eps, qk_eps, dtype=dtype, device=device, operations=operations)
            for _ in range(num_layers)])
        self.final_norm = operations.RMSNorm(hidden, eps=final_eps, dtype=dtype, device=device)

    def forward(self, x, transformer_options={}):
        for block in self.blocks:
            x = block(x, transformer_options=transformer_options)
        return self.final_norm(x)


class DiTBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, t_dim, eps, qk_eps,
                 apply_silu=True, adaln_dtype=None, dtype=None, device=None, operations=None):
        super().__init__()
        self.norm1 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.norm2 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, dtype=dtype, device=device, operations=operations)
        self.attn._h3_is_dit_attn = True
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device, operations=operations)
        self.adaln_proj = AdalnProj(t_dim, hidden, 6, 3, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype,
                                    device=device, operations=operations)

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
        x = _mod_gate(x, gate_msa, self.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
        h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
        return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)


class FinalLayer(nn.Module):
    def __init__(self, hidden, t_dim, video_dim, audio_dim, eps, apply_silu=True, adaln_dtype=None,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.norm = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.adaln_proj = AdalnProj(t_dim, hidden, 2, 1, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype,
                                    device=device, operations=operations)
        # output heads are the checkpoint's fp32 island; norm/adaln are stored at model dtype
        self.video_out = operations.Linear(hidden, video_dim, bias=True, dtype=torch.float32, device=device)
        self.audio_out = operations.Linear(hidden, audio_dim, bias=True, dtype=torch.float32, device=device)

    def forward(self, x, t_emb, video_seg, audio_seg):
        # video_seg / audio_seg: (start, stop, timestep_row) of the target streams
        shift, scale = self.adaln_proj(t_emb)
        va, vb, vrow = video_seg
        aa, ab, arow = audio_seg
        hv = (self.norm(x[va:vb]) * (1.0 + scale[vrow]) + shift[vrow]).to(torch.float32)
        ha = (self.norm(x[aa:ab]) * (1.0 + scale[arow]) + shift[arow]).to(torch.float32)
        return self.video_out(hv), self.audio_out(ha)


class PackedLayout:
    """Static packed-sequence structure for one shape/conditioning signature."""

    def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=None, refs=None, frame_count=None):
        frame, w_grid = _frame_grid(latent_h, latent_w)
        frame_rows = frame.shape[0]

        segments = [("text", text_len)]  # (kind, n_rows)
        g = torch.zeros(text_len, 3, dtype=torch.float64)
        g[:, 0] = torch.arange(text_len, dtype=torch.float64)
        pos = [g]  # per segment: [n, 3] float64 (t, h, w)

        img_pos, img_update = [], []
        audio_pos, audio_update = [], []
        cursor = text_len
        row = text_len

        if keyframes:
            # fl2va: keyframe cond rows right after text, sharing the target spatial grid
            for kf in keyframes:
                pixel_index = kf["resolved_frame_index"]
                if pixel_index == 0:
                    cond_t = float(text_len)
                elif frame_count is not None and pixel_index == frame_count - 1:
                    cond_t = float(text_len) + sum(_video_t_spans(latent_t)) - FRAME_RESCALE
                else:
                    raise ValueError("only first/last keyframe anchors are supported")
                g = torch.empty(frame_rows, 3, dtype=torch.float64)
                g[:, 0] = cond_t
                g[:, 1:] = frame
                segments.append(("cond", frame_rows))
                pos.append(g)
                img_pos.append(torch.arange(row, row + frame_rows))
                img_update.append(torch.zeros(frame_rows, dtype=torch.bool))
                row += frame_rows

        target_audio_w = (float(w_grid[0]), float(w_grid[-1]))
        if refs:
            cursor = float(text_len)
            for blk in refs:
                kind = blk["kind"]
                if kind == "image":
                    r_frame, _ = _frame_grid(blk["latent_h"], blk["latent_w"])
                    n = r_frame.shape[0]
                    g = torch.empty(n, 3, dtype=torch.float64)
                    g[:, 0] = cursor
                    g[:, 1:] = r_frame
                    segments.append(("ref_img", n))
                    pos.append(g)
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += 1.0
                elif kind == "audio":
                    rt = blk["ref_audio_t"]
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, *target_audio_w))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    cursor += float(rt)
                elif kind in ("video", "video_audio"):
                    # the block's audio rows pack immediately before its video
                    # rows, both sharing the cursor origin
                    rt = blk["ref_audio_t"]
                    vt = blk["latent_t"]
                    r_frame, r_w_grid = _frame_grid(blk["latent_h"], blk["latent_w"])
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, float(r_w_grid[0]), float(r_w_grid[-1])))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    n = vt * r_frame.shape[0]
                    segments.append(("ref_img", n))
                    pos.append(_video_grid(vt, r_frame, cursor))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += max(float(rt), sum(_video_t_spans(vt)))

        # target audio then target video, always the last two segments
        segments.append(("audio", audio_t * 2))
        pos.append(_audio_grid(cursor, audio_t, *target_audio_w))
        audio_pos.append(torch.arange(row, row + audio_t * 2))
        audio_update.append(torch.ones(audio_t * 2, dtype=torch.bool))
        row += audio_t * 2

        n_video = latent_t * frame_rows
        segments.append(("video", n_video))
        pos.append(_video_grid(latent_t, frame, cursor))
        img_pos.append(torch.arange(row, row + n_video))
        img_update.append(torch.ones(n_video, dtype=torch.bool))
        row += n_video

        self.seq_len = row
        self.position_ids = torch.cat(pos)  # [S, 3] float64
        self.img_pos = torch.cat(img_pos)
        self.img_update = torch.cat(img_update)
        self.audio_pos = torch.cat(audio_pos)
        self.audio_update = torch.cat(audio_update)
        self.signature = (text_len, latent_t, latent_h, latent_w, audio_t)
        # contiguous segment table (start, stop, kind)
        # kinds: text / cond / ref_img / ref_audio / audio / video
        # the packed sequence is uniform per segment in (modality tag, timestep class),
        # except the text span (tag runs resolved at forward time from the presentation tags)
        seg_abs = []
        off = 0
        for kind, n in segments:
            seg_abs.append((off, off + n, kind))
            off += n
        self.segments = seg_abs


class MiniMaxH3Model(nn.Module):
    supports_sequence_parallel = True
    def __init__(self, hidden_size=5376, num_layers=50, token_refiner_num_layers=2,
                 num_attention_heads=56, attention_head_dim=128, ffn_hidden_size=14336,
                 latents_dim=24, audio_latents_dim=32, patch_size=(1, 2, 2), text_dim=5120,
                 timestep_input_dim=256, time_embed_hidden_size=5376, time_embed_dim=2688,
                 rope_inv_freq_len=16, norm_eps=1e-5, qk_norm_eps=1e-5, final_norm_eps=1e-5,
                 sigma_shift_video=12.0, sigma_shift_audio=3.0,
                 adaln_curve_grid=None,
                 image_model=None, dtype=None, device=None, operations=None, **kwargs):
        super().__init__()
        self.dtype = dtype
        self.hidden_size = hidden_size
        self.patch_size = tuple(patch_size)
        self.latents_dim = latents_dim
        self.audio_latents_dim = audio_latents_dim
        self.sigma_shift_video = sigma_shift_video
        self.sigma_shift_audio = sigma_shift_audio
        self.use_adaln_curves = adaln_curve_grid is not None
        # curve-form checkpoints replace the time embedder and full-width adaln weights with a small shared basis of the time-embedding curve
        curve = {"apply_silu": not self.use_adaln_curves,
                 "adaln_dtype": torch.float32 if self.use_adaln_curves else dtype}
        video_patch_dim = latents_dim * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]

        self.video_patch_proj = operations.Linear(video_patch_dim, hidden_size, bias=True, dtype=torch.float32, device=device)
        self.audio_patch_proj = operations.Linear(audio_latents_dim, hidden_size, bias=True, dtype=torch.float32, device=device)
        self.condition_proj = operations.Linear(text_dim, hidden_size, bias=True, dtype=dtype, device=device)
        if self.use_adaln_curves:
            self.register_buffer("adaln_t_table", torch.empty(adaln_curve_grid, time_embed_dim, dtype=torch.float32))
        else:
            self.time_embedder = TimeEmbedder(timestep_input_dim, time_embed_hidden_size, time_embed_dim,
                                              dtype=torch.float32, device=device, operations=operations)
        self.rope = nn.Module()
        self.rope.register_buffer("inv_freq", torch.empty(rope_inv_freq_len, dtype=torch.float32))
        self.token_refiner = TokenRefiner(token_refiner_num_layers, hidden_size, num_attention_heads,
                                          attention_head_dim, ffn_hidden_size, norm_eps, qk_norm_eps,
                                          final_norm_eps, dtype=dtype, device=device, operations=operations)
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size,
                     time_embed_dim, norm_eps, qk_norm_eps, **curve, dtype=dtype, device=device, operations=operations)
            for _ in range(num_layers)])
        self.final_layer = FinalLayer(hidden_size, time_embed_dim, video_patch_dim, audio_latents_dim,
                                      final_norm_eps, **curve, dtype=dtype, device=device, operations=operations)

    def preprocess_text_embeds(self, text_states):
        """[B, L, text_dim] Qwen states -> [B, L, hidden] refined text embeds."""
        if text_states.shape[-1] == self.hidden_size:
            return text_states
        return self.token_refiner(self.condition_proj(text_states[0])).unsqueeze(0)

    def rope_freqs(self, position_ids, device):
        # [S, 3] float64 -> [S, 96] fp32
        pos = position_ids.to(torch.float32).to(device)
        inv = comfy.model_management.cast_to(self.rope.inv_freq, device=device)
        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)      # [S, 3, 16]
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)              # [S, 48]
        return torch.cat((half, half), dim=-1)                 # [S, 96]

    def _cond_video_rows(self, payload, device):
        """Concatenated visual condition rows (normalized latents -> patchified), with condition noise augmentation."""
        rows = []
        aug = payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP)
        seed = int(payload.get("seed", 0))
        # every condition intentionally restarts the same RNG stream
        for z in payload.get("cond_video_latents", []):
            r = patchify_video(z.to(torch.float32), self.patch_size)
            if aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise.to(r.device)
            rows.append(r.to(device))
        return torch.cat(rows, dim=0) if rows else None

    def _cond_audio_rows(self, payload, device):
        rows = []
        aug = payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP)
        seed = int(payload.get("seed", 0)) + 1
        for z in payload.get("cond_audio_latents", []):
            r = pack_audio(z.to(torch.float32))
            if aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise.to(r.device)
            rows.append(r.to(device))
        return torch.cat(rows, dim=0) if rows else None

    def forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        # the sampler carries the audio as (sigma_v / sigma_a) * x_audio; undo it outside
        # the wrappers so they and the network see the stream's own latent and velocity
        scale = float((minimax_payload or {}).get("audio_scale", 1.0))
        audio_src = x[1]
        if scale != 1.0:
            shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video))
            shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio))
            sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
            sigma_a = time_shift_sigma(sigma_v, shift_v, shift_a)
            carry = (sigma_a / sigma_v).to(audio_src.dtype)
            x = [x[0], audio_src * carry]

        out = comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)

        if scale != 1.0:
            # d/d(sigma_v) of the carried variable
            out[1] = ((1.0 - scale) * (audio_src * carry)
                      + (1.0 + (scale - 1.0) * sigma_a).to(out[1].dtype) * out[1])
        return out

    def _forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        video_x, audio_x = x[0], x[1]
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        video_x = comfy.ldm.common_dit.pad_to_patch_size(video_x, self.patch_size)
        if video_x.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        payload = minimax_payload or {}
        device = video_x.device
        dtype = context.dtype  # compute dtype

        latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        audio_t = audio_x.shape[-1]
        text_len = context.shape[1]
        # extra_conds prebuilds the layout once per sampling run
        layout = payload.get("layout")
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, audio_t):
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t,
                                  keyframes=payload.get("keyframes"),
                                  refs=payload.get("refs"),
                                  frame_count=payload.get("frame_count"))

        # model_base passes model_sampling.timestep(sigma) = sigma * 1000
        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video))
        shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio))
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))

        # distinct timesteps are known analytically: text/pad follow video, cond rows pin near 1
        vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
        has_vis_cond = any(k in ("cond", "ref_img") for _, _, k in layout.segments)
        has_aud_cond = any(k == "ref_audio" for _, _, k in layout.segments)
        seg_t = {"text": t_v, "video": t_v, "audio": t_a,
                 "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
                 "ref_audio": max(t_a, aud_aug)}
        unique_t = sorted({t_v, t_a} | ({seg_t["cond"]} if has_vis_cond else set())
                          | ({seg_t["ref_audio"]} if has_aud_cond else set()))
        t_row = {t: i for i, t in enumerate(unique_t)}
        seg_tag = {"text": 1, "video": 0, "audio": 2, "cond": 0, "ref_img": 0, "ref_audio": 2}

        text_tags = payload.get("text_token_tags")
        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                # the presentation text span mixes tags (vision pads carry the video modality) split into tag runs
                tags = text_tags.view(-1).tolist()
                run_start = 0
                for i in range(1, b - a + 1):
                    if i == b - a or tags[i] != tags[run_start]:
                        mod_segments.append((a + run_start, a + i, row_base + int(tags[run_start])))
                        run_start = i
            else:
                mod_segments.append((a, b, row_base + seg_tag[kind]))

        # embed
        img_update = layout.img_update.to(device)
        audio_update = layout.audio_update.to(device)
        video_rows = patchify_video(video_x.to(torch.float32), self.patch_size)
        audio_rows = pack_audio(audio_x.to(torch.float32))
        cond_video_rows = self._cond_video_rows(payload, device)
        cond_audio_rows = self._cond_audio_rows(payload, device)

        all_video_rows = video_rows
        if cond_video_rows is not None:
            all_video_rows = torch.empty(img_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
            all_video_rows[~img_update] = cond_video_rows
            all_video_rows[img_update] = video_rows
        all_audio_rows = audio_rows
        if cond_audio_rows is not None:
            all_audio_rows = torch.empty(audio_update.shape[0], audio_rows.shape[1], dtype=torch.float32, device=device)
            all_audio_rows[~audio_update] = cond_audio_rows
            all_audio_rows[audio_update] = audio_rows

        video_embed = self.video_patch_proj(all_video_rows).to(dtype)
        audio_embed = self.audio_patch_proj(all_audio_rows).to(dtype)
        text_states = context[0]
        if text_states.shape[-1] != self.hidden_size:
            refiner_transformer_options = transformer_options
            if "sequence_parallel_context" in transformer_options:
                refiner_transformer_options = transformer_options.copy()
                refiner_transformer_options.pop("sequence_parallel_context")
            text_states = self.token_refiner(self.condition_proj(text_states),
                                             transformer_options=refiner_transformer_options)

        # segments are contiguous: assemble by slices, embed rows follow segment order
        h = torch.empty(layout.seq_len, self.hidden_size, dtype=dtype, device=device)
        voff = aoff = 0
        for a, b, kind in layout.segments:
            n = b - a
            if kind == "text":
                h[a:b] = text_states
            elif kind in ("cond", "ref_img", "video"):
                h[a:b] = video_embed[voff:voff + n]
                voff += n
            else:  # ref_audio / audio
                h[a:b] = audio_embed[aoff:aoff + n]
                aoff += n

        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
        if self.use_adaln_curves:
            # adaln projections consume interpolated coordinates of the time-embedding curve
            table = comfy.model_management.cast_to(self.adaln_t_table, device=device)
            pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)     # t in [0,1] -> fractional grid index, out-of-range t clamps to the curve ends
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)   # lower grid row, max-clamp keeps t=1.0 on the last interval instead of reading past the table
            t_emb = torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))  # blend the two rows by the fractional part
        else:
            t_emb = self.time_embedder(t_vals).to(dtype)

        # rotation table computed once per forward, consumed by the split-half rope
        rope_angles = self.rope_freqs(layout.position_ids, device)
        if comfy.model_management.in_training or torch_npu is None:
            rope_freqs = rope_rotation_table(rope_angles, dtype)
        else:
            rope_freqs = rope_cos_sin(rope_angles, dtype)

        sp_context = transformer_options.get("sequence_parallel_context")
        if sp_context is not None:
            rank = sp_context["rank"]
            world_size = sp_context["world_size"]
            start = layout.seq_len * rank // world_size
            stop = layout.seq_len * (rank + 1) // world_size
            h = h[start:stop].clone()
            if isinstance(rope_freqs, tuple):
                rope_freqs = tuple(t[:, start:stop].clone() for t in rope_freqs)
            else:
                rope_freqs = rope_freqs[:, start:stop].clone()
            mod_segments = [
                (max(a, start) - start, min(b, stop) - start, row)
                for a, b, row in mod_segments
                if max(a, start) < min(b, stop)
            ]

        if (
            os.environ.get("H3_DIT_ROPE_PAD128", "0") == "1"
            and os.environ.get("H3_DIT_FIA_LAYOUT", "0") == "bnsd_v3"
            and os.environ.get("H3_DIT_FIA", "0") in ("1", "dit_only")
            and sp_context is None
            and isinstance(rope_freqs, tuple)
            and rope_freqs[0].shape[-1] == 96
            and not comfy.model_management.in_training
            and torch_npu is not None
            and dtype == torch.bfloat16
            and device.type == "npu"
            and not (os.environ.get("H3_PFA_FP16", "0") == "1")
        ):
            transformer_options = dict(transformer_options)
            transformer_options["_h3_rope_pad128_cs"] = tuple(t.contiguous() for t in _h3_rope_pad128_cos_sin(rope_freqs[0], rope_freqs[1]))

        # blocks
        patches_replace = transformer_options.get("patches_replace", {})
        blocks_replace = patches_replace.get("dit", {})
        op2a = _h3_2a_op() if (
            os.environ.get("H3_DIT_FUSED_MOD_NORM", "0") == "1"
            and len(blocks_replace) == 0
            and sp_context is None
            and not comfy.model_management.in_training
            and torch_npu is not None
            and dtype == torch.bfloat16
            and device.type == "npu"
        ) else None
        merged_mod_segs = _h3_merge_mod_segments(mod_segments) if op2a is not None else None
        pending_mlp = None
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), device, transformer_options)
        for i, block in enumerate(self.blocks):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block)
            if op2a is not None:
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
                if pending_mlp is not None:
                    gate_prev, mlp_prev = pending_mlp
                    pending_mlp = None
                    h_mod = _h3_fused_mod_norm(op2a, h, mlp_prev, block.norm1, gate_prev, scale_msa, shift_msa, merged_mod_segs)
                    if h_mod is None:
                        _H3_FUSED_MOD_NORM_STATS["fallback_hits"] += 1
                        h = _mod_gate(h, gate_prev, mlp_prev, mod_segments)
                        h_mod = _mod_scale_shift(block.norm1(h), shift_msa, scale_msa, mod_segments)
                    del gate_prev, mlp_prev
                else:
                    h_mod = _mod_scale_shift(block.norm1(h), shift_msa, scale_msa, mod_segments)
                attn_out = block.attn(h_mod, rope_freqs=rope_freqs, transformer_options=transformer_options)
                del h_mod
                h_mod = _h3_fused_mod_norm(op2a, h, attn_out, block.norm2, gate_msa, scale_mlp, shift_mlp, merged_mod_segs)
                if h_mod is None:
                    _H3_FUSED_MOD_NORM_STATS["fallback_hits"] += 1
                    h = _mod_gate(h, gate_msa, attn_out, mod_segments)
                    h_mod = _mod_scale_shift(block.norm2(h), shift_mlp, scale_mlp, mod_segments)
                del attn_out
                mlp_out = block.mlp(h_mod)
                del h_mod
                pending_mlp = (gate_mlp, mlp_out)
            elif ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    return {"img": block(args["img"], args["t_emb"], args["mod_segments"], args["rope_freqs"],
                                         transformer_options=args["transformer_options"])}
                h = blocks_replace[("double_block", i)](
                    {"img": h, "t_emb": t_emb, "mod_segments": mod_segments, "rope_freqs": rope_freqs,
                     "transformer_options": transformer_options},
                    {"original_block": block_wrap})["img"]
            else:
                h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)
        if pending_mlp is not None:
            gate_prev, mlp_prev = pending_mlp
            pending_mlp = None
            h = _mod_gate(h, gate_prev, mlp_prev, mod_segments)
            del gate_prev, mlp_prev
        if prefetch_queue is not None:
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None)
        print("[H3_DIT_BNSD_V3] enabled=%s bnsd_v3_hits=%d fallback_hits=%d" % (
            os.environ.get("H3_DIT_BNSD_V3", "0"),
            _H3_BNSD_V3_STATS["bnsd_v3_hits"],
            _H3_BNSD_V3_STATS["fallback_hits"],
        ), flush=True)
        if os.environ.get("H3_DIT_FIA", "0") != "0":
            print("[H3_DIT_FIA] mode=%s fia_hits=%d fallback_hits=%d" % (
                os.environ.get("H3_DIT_FIA", "0"),
                _H3_FIA_STATS["fia_hits"],
                _H3_FIA_STATS["fallback_hits"],
            ), flush=True)
        if os.environ.get("H3_DIT_FIA_LAYOUT", "0") != "0":
            print("[H3_DIT_FIA_LAYOUT] mode=%s layout_hits=%d fallback_hits=%d" % (
                os.environ.get("H3_DIT_FIA_LAYOUT", "0"),
                _H3_FIA_LAYOUT_STATS["layout_hits"],
                _H3_FIA_LAYOUT_STATS["fallback_hits"],
            ), flush=True)
        if os.environ.get("H3_DIT_ROPE_PAD128", "0") != "0":
            print("[H3_DIT_ROPE_PAD128] enabled=%s hits=%d perm_layers=%d" % (
                os.environ.get("H3_DIT_ROPE_PAD128", "0"),
                _H3_ROPE_PAD128_STATS["hits"],
                _H3_ROPE_PAD128_STATS["perm_layers"],
            ), flush=True)
        if os.environ.get("H3_DIT_FIA_PERSIST_OUT", "0") == "1":
            print("[H3_DIT_FIA_PERSIST_OUT] allocs=%d hits=%d" % (
                _H3_FIA_PERSIST_OUT_STATS["allocs"],
                _H3_FIA_PERSIST_OUT_STATS["hits"],
            ), flush=True)
        if os.environ.get("H3_DIT_FUSED_QKV_ROPE", "0") == "1":
            print("[H3_DIT_FUSED_QKV_ROPE] enabled=%s b2_hits=%d fallback_hits=%d" % (
                os.environ.get("H3_DIT_FUSED_QKV_ROPE", "0"),
                _H3_FUSED_QKV_ROPE_STATS["b2_hits"],
                _H3_FUSED_QKV_ROPE_STATS["fallback_hits"],
            ), flush=True)
        if os.environ.get("H3_DIT_FUSED_MOD_NORM", "0") == "1":
            print("[H3_DIT_FUSED_MOD_NORM] enabled=%s mod_norm_hits=%d fallback_hits=%d" % (
                os.environ.get("H3_DIT_FUSED_MOD_NORM", "0"),
                _H3_FUSED_MOD_NORM_STATS["mod_norm_hits"],
                _H3_FUSED_MOD_NORM_STATS["fallback_hits"],
            ), flush=True)

        if sp_context is not None:
            h, = sp_context["coordinator"].exchange(rank, (h,), (0,))

        # target streams are single contiguous segments (audio then video, last two)
        video_seg = next((a, b, t_row[seg_t["video"]]) for a, b, k in layout.segments if k == "video")
        audio_seg = next((a, b, t_row[seg_t["audio"]]) for a, b, k in layout.segments if k == "audio")
        v, a = self.final_layer(h, t_emb, video_seg, audio_seg)

        video_out = unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
        audio_out = unpack_audio(a)

        return [-video_out.to(video_x.dtype), -audio_out.to(audio_x.dtype)]
