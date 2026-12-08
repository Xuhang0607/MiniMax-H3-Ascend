# MiniMax H3 audio VAE: DAC-lineage waveform encoder + BigVGAN decoder.
# Weight-norm parametrizations are folded into plain conv weights, so this
# module uses ordinary ops.Conv1d / ops.ConvTranspose1d and loads the converted
# checkpoint (plain "*.weight" tensors) with strict=True.
#
# Lineage / licenses of the reference implementation:
#   DAC encoder:      descript-audio-codec (MIT)
#   BigVGAN decoder:  NVIDIA BigVGAN (MIT), adapted from hifi-gan (MIT)
#   Alias-free ops:   junjun3518/alias-free-torch (Apache-2.0), julius (MIT)

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ops

ops = comfy.ops.disable_weight_init

_AVAE_POLYPHASE = os.environ.get("H3_AVAE_POLYPHASE", "0").strip().lower() in ("1", "true", "yes", "on")
_POLY_STATS = [0, 0, 0]  # [upsample_hits, convt_hits, fallbacks]


def _as_int1(v):
    if isinstance(v, (tuple, list)):
        if len(v) != 1:
            return None
        return int(v[0])
    return int(v)


def poly_conv1d_groupsC(
    x,
    weight,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    groups=1,
    dilation=1,
    scale=1.0,
    crop_left=None,
    crop_right=None,
    cache_owner=None,
):
    """Mathematically exact polyphase F.conv1d replacement for 1D transposed conv.

    Supports both depthwise UpSample1d (shared [1, 1, K] filter, groups=C) and
    general ConvTranspose1d ([C_in, C_out//G, K], optional bias, arbitrary L).
    Returns None on unexpected parameters so the caller safely falls back.
    Rearranged weights are stored ONLY as a plain Python attribute (_h3_poly_cache),
    keyed by (weight.device, weight.data_ptr(), weight._version, ...) keeping a
    single latest entry to avoid interfering with state_dict/cast_delta and to
    handle CPU<->NPU offload/reload safely without device mismatch or leaks.
    """
    if torch.is_grad_enabled() and (
        x.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        _POLY_STATS[2] += 1
        return None

    s = _as_int1(stride)
    p = _as_int1(padding)
    op = _as_int1(output_padding)
    d = _as_int1(dilation)
    g = int(groups)
    if (
        x.ndim != 3
        or weight.ndim != 3
        or s is None or p is None or op is None or d is None
        or d != 1 or s <= 1 or p < 0 or op < 0 or g <= 0
    ):
        _POLY_STATS[2] += 1
        return None

    B, C_in, L = x.shape
    K = int(weight.shape[-1])
    if L <= 0 or C_in <= 0 or K <= 0 or (C_in % g != 0):
        _POLY_STATS[2] += 1
        return None

    K_p = (K + s - 1) // s
    is_shared_dw = (g == C_in and int(weight.shape[0]) == 1 and int(weight.shape[1]) == 1)
    b_key = (
        None
        if bias is None
        else (bias.device, bias.data_ptr(), bias._version, bias.dtype, tuple(bias.shape))
    )

    if is_shared_dw:
        C_out = C_in
        if bias is not None and tuple(bias.shape) != (C_out,):
            _POLY_STATS[2] += 1
            return None
        if crop_left is not None or crop_right is not None:
            if crop_left is None or crop_right is None or p != 0 or op != 0:
                _POLY_STATS[2] += 1
                return None
            L_ct = (L - 1) * s + K
            L_out = L_ct - int(crop_left) - int(crop_right)
            if L_out <= 0:
                _POLY_STATS[2] += 1
                return None
            cov_start = (K_p - 1) * s
            cov_end = L * s
            if L >= K_p and int(crop_left) >= cov_start and (L_ct - int(crop_right)) <= cov_end:
                conv_pad = 0
                trim_l = int(crop_left) - cov_start
                q_expected = L - K_p + 1
            else:
                conv_pad = K_p - 1
                trim_l = int(crop_left)
                q_expected = L + K_p - 1
        else:
            L_out = (L - 1) * s - 2 * p + K + op
            if L_out <= 0:
                _POLY_STATS[2] += 1
                return None
            conv_pad = K_p - 1
            trim_l = p
            q_expected = L + K_p - 1

        if trim_l < 0 or trim_l + L_out > q_expected * s:
            _POLY_STATS[2] += 1
            return None

        key = (
            weight.device,
            weight.data_ptr(),
            weight._version,
            x.device,
            x.dtype,
            "dw",
            C_in,
            s,
            K,
            float(scale),
            b_key,
        )
        cache = getattr(cache_owner, "_h3_poly_cache", None) if cache_owner is not None else None
        if cache is not None and cache[0] == key:
            w_poly, b_poly = cache[1], cache[2]
        else:
            f = comfy.ops.cast_to_input(weight, x).view(-1)
            if scale != 1.0:
                f = f * scale
            rem = K_p * s - K
            if rem > 0:
                f = F.pad(f, (0, rem))
            w_s = f.view(K_p, s).flip(0).transpose(0, 1).unsqueeze(1).contiguous()
            w_poly = w_s.unsqueeze(0).expand(C_in, s, 1, K_p).reshape(s * C_in, 1, K_p).contiguous()
            if bias is not None:
                b_cast = comfy.ops.cast_to_input(bias, x).view(C_out)
                b_poly = b_cast.unsqueeze(1).expand(C_out, s).reshape(C_out * s).contiguous()
            else:
                b_poly = None
            if cache_owner is not None:
                cache_owner._h3_poly_cache = (key, w_poly, b_poly)

        y = F.conv1d(x, w_poly, bias=b_poly, stride=1, padding=conv_pad, groups=C_in)
        Q = y.shape[-1]
        y = y.view(B, C_out, s, Q).transpose(2, 3).reshape(B, C_out, Q * s)
        return y[..., trim_l : trim_l + L_out]

    # General ConvTranspose1d path
    if crop_left is not None or crop_right is not None or int(weight.shape[0]) != C_in:
        _POLY_STATS[2] += 1
        return None
    C_in_g = C_in // g
    C_out_g = int(weight.shape[1])
    C_out = C_out_g * g
    if C_out <= 0 or (bias is not None and tuple(bias.shape) != (C_out,)):
        _POLY_STATS[2] += 1
        return None
    L_out = (L - 1) * s - 2 * p + K + op
    conv_pad = K_p - 1
    q_expected = L + K_p - 1
    trim_l = p
    if L_out <= 0 or trim_l + L_out > q_expected * s:
        _POLY_STATS[2] += 1
        return None

    key = (
        weight.device,
        weight.data_ptr(),
        weight._version,
        x.device,
        x.dtype,
        "gen",
        C_in,
        C_out,
        g,
        s,
        K,
        float(scale),
        b_key,
    )
    cache = getattr(cache_owner, "_h3_poly_cache", None) if cache_owner is not None else None
    if cache is not None and cache[0] == key:
        w_poly, b_poly = cache[1], cache[2]
    else:
        w = comfy.ops.cast_to_input(weight, x)
        if scale != 1.0:
            w = w * scale
        rem = K_p * s - K
        if rem > 0:
            w = F.pad(w, (0, rem))
        w_poly = (
            w.reshape(g, C_in_g, C_out_g, K_p, s)
            .flip(3)
            .permute(0, 2, 4, 1, 3)
            .reshape(C_out * s, C_in_g, K_p)
            .contiguous()
        )
        if bias is not None:
            b_cast = comfy.ops.cast_to_input(bias, x).view(C_out)
            b_poly = b_cast.unsqueeze(1).expand(C_out, s).reshape(C_out * s).contiguous()
        else:
            b_poly = None
        if cache_owner is not None:
            cache_owner._h3_poly_cache = (key, w_poly, b_poly)

    y = F.conv1d(x, w_poly, bias=b_poly, stride=1, padding=conv_pad, groups=g)
    Q = y.shape[-1]
    y = y.view(B, C_out, s, Q).transpose(2, 3).reshape(B, C_out, Q * s)
    return y[..., trim_l : trim_l + L_out]


def _run_conv_transpose1d_poly(mod, x):
    if (
        not isinstance(mod, nn.ConvTranspose1d)
        or len(getattr(mod, "weight_function", ())) > 0
        or len(getattr(mod, "bias_function", ())) > 0
    ):
        _POLY_STATS[2] += 1
        return mod(x)
    run_op = getattr(comfy.ops, "run_every_op", None)
    if run_op is not None:
        run_op()
    if getattr(mod, "comfy_cast_weights", False):
        with comfy.ops.CastBiasWeightContext(mod, x, offloadable=True) as (weight, bias):
            owner = mod if (weight is mod.weight and (bias is None or bias is mod.bias)) else None
            out = poly_conv1d_groupsC(
                x,
                weight,
                bias=bias,
                stride=mod.stride,
                padding=mod.padding,
                output_padding=mod.output_padding,
                groups=mod.groups,
                dilation=mod.dilation,
                cache_owner=owner,
            )
            if out is not None:
                _POLY_STATS[1] += 1
                return out
        return mod(x)
    out = poly_conv1d_groupsC(
        x,
        mod.weight,
        bias=mod.bias,
        stride=mod.stride,
        padding=mod.padding,
        output_padding=mod.output_padding,
        groups=mod.groups,
        dilation=mod.dilation,
        cache_owner=mod,
    )
    if out is not None:
        _POLY_STATS[1] += 1
        return out
    return mod(x)


# Snake activations

def snake(x, alpha, beta):
    # x + 1/beta * sin^2(alpha * x)
    t = torch.sin(alpha * x)
    return t.mul_(t).mul_((beta + 1e-9).reciprocal()).add_(x)


class Snake1d(nn.Module):
    """Snake activation with per-channel alpha (encoder side)."""

    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(1, channels, 1))

    def forward(self, x):
        alpha = comfy.ops.cast_to_input(self.alpha, x)
        return snake(x, alpha, alpha)


class SnakeBeta(nn.Module):
    """SnakeBeta := x + 1/beta * sin^2(alpha * x); alpha/beta stored in log scale."""

    def __init__(self, in_features):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(in_features))
        self.beta = nn.Parameter(torch.empty(in_features))

    def forward(self, x):
        alpha = torch.exp(comfy.ops.cast_to_input(self.alpha, x)).view(1, -1, 1)
        beta = torch.exp(comfy.ops.cast_to_input(self.beta, x)).view(1, -1, 1)
        return snake(x, alpha, beta)


# Alias-free (anti-aliased) activation: kaiser-windowed sinc resampling

def kaiser_sinc_filter1d(cutoff, half_width, kernel_size):
    # returns filter [1, 1, kernel_size]
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2

    # kaiser window design
    delta_f = 4 * half_width
    A = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if A > 50.0:
        beta = 0.1102 * (A - 8.7)
    elif A >= 21.0:
        beta = 0.5842 * (A - 21) ** 0.4 + 0.07886 * (A - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)

    if even:
        time = torch.arange(-half_size, half_size) + 0.5
    else:
        time = torch.arange(kernel_size) - half_size

    filter_ = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
    # Normalize filter to have sum = 1, otherwise there is a small leakage of
    # the constant component in the input signal.
    filter_ /= filter_.sum()
    return filter_.view(1, 1, kernel_size)


class UpSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=12):
        super().__init__()
        self.ratio = ratio
        self.stride = ratio
        self.pad = kernel_size // ratio - 1
        self.pad_left = self.pad * ratio + (kernel_size - ratio) // 2
        self.pad_right = self.pad * ratio + (kernel_size - ratio + 1) // 2
        self.register_buffer(
            "filter",
            kaiser_sinc_filter1d(cutoff=0.5 / ratio, half_width=0.6 / ratio, kernel_size=kernel_size),
        )

    def _apply(self, fn):
        if hasattr(self, "_h3_poly_cache"):
            self._h3_poly_cache = None
        return super()._apply(fn)

    def forward(self, x):
        _, C, _ = x.shape
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        if _AVAE_POLYPHASE:
            out = poly_conv1d_groupsC(
                x,
                self.filter,
                bias=None,
                stride=self.stride,
                padding=0,
                output_padding=0,
                groups=C,
                dilation=1,
                scale=self.ratio,
                crop_left=self.pad_left,
                crop_right=self.pad_right,
                cache_owner=self,
            )
            if out is not None:
                _POLY_STATS[0] += 1
                return out
        x = F.conv_transpose1d(x, comfy.ops.cast_to_input(self.filter.expand(C, -1, -1), x), stride=self.stride, groups=C).mul_(self.ratio)
        x = x[..., self.pad_left:-self.pad_right]
        return x


class LowPassFilter1d(nn.Module):
    def __init__(self, cutoff=0.5, half_width=0.6, stride=1, kernel_size=12):
        super().__init__()
        self.pad_left = kernel_size // 2 - int(kernel_size % 2 == 0)
        self.pad_right = kernel_size // 2
        self.stride = stride
        self.register_buffer("filter", kaiser_sinc_filter1d(cutoff, half_width, kernel_size))

    def forward(self, x):
        _, C, _ = x.shape
        x = F.pad(x, (self.pad_left, self.pad_right), mode="replicate")
        return F.conv1d(x, comfy.ops.cast_to_input(self.filter.expand(C, -1, -1), x), stride=self.stride, groups=C)


class DownSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=12):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = kernel_size
        self.lowpass = LowPassFilter1d(
            cutoff=0.5 / ratio,
            half_width=0.6 / ratio,
            stride=ratio,
            kernel_size=self.kernel_size,
        )

    def forward(self, x):
        return self.lowpass(x)


class Activation1d(nn.Module):
    """upsample x2 -> pointwise activation -> downsample x2 (anti-aliased)."""

    def __init__(self, activation, up_ratio=2, down_ratio=2, up_kernel_size=12, down_kernel_size=12):
        super().__init__()
        self.act = activation
        self.upsample = UpSample1d(up_ratio, up_kernel_size)
        self.downsample = DownSample1d(down_ratio, down_kernel_size)

    def forward(self, x):
        x = self.upsample(x)
        x = self.act(x)
        x = self.downsample(x)
        return x


# DAC encoder

class ResidualUnit(nn.Module):
    def __init__(self, dim=16, dilation=1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            ops.Conv1d(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            ops.Conv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return y.add_(x)


class EncoderBlock(nn.Module):
    def __init__(self, dim=16, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake1d(dim // 2),
            ops.Conv1d(
                dim // 2,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, d_model=64, strides=(2, 4, 4, 5, 5), d_latent=2048):
        super().__init__()
        block = [ops.Conv1d(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            block += [EncoderBlock(d_model, stride=stride)]
        block += [
            Snake1d(d_model),
            ops.Conv1d(d_model, d_latent, kernel_size=3, padding=1),
        ]
        self.block = nn.Sequential(*block)

    def forward(self, x):
        return self.block(x)


# Attention projection (encoder posterior head)

class GeGluMlp(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.norm = ops.LayerNorm(in_features)
        self.act = nn.GELU(approximate="tanh")
        self.w0 = ops.Linear(in_features, hidden_features)
        self.w1 = ops.Linear(in_features, hidden_features)
        self.w2 = ops.Linear(hidden_features, in_features)

    def forward(self, x):
        x = self.norm(x)
        return self.w2(self.act(self.w0(x)).mul_(self.w1(x)))


class CausalAttention(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads):
        super().__init__()
        self.head_dim = in_dim // num_heads
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.qkv = ops.Linear(in_dim, in_dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.empty(in_dim))
        self.v_bias = nn.Parameter(torch.empty(in_dim))
        self.register_buffer("zero_k_bias", torch.empty(in_dim))
        self.proj = ops.Linear(out_dim, out_dim)

    def forward(self, x):
        B, N, C = x.shape
        weight, _, offload_stream = comfy.ops.cast_bias_weight(self.qkv, x, offloadable=True)
        qkv = F.linear(x, weight=weight, bias=comfy.ops.cast_to_input(torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)), x))
        comfy.ops.uncast_bias_weight(self.qkv, weight, None, offload_stream)
        q, k, v = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)

        # mean over heads then pool down to the latent width (in_dim >> out_dim)
        x = comfy.ops.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = F.adaptive_avg_pool1d(torch.mean(x, dim=1), self.out_dim)
        return self.proj(x)


class AttnProjection(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads, mlp_ratio=2):
        super().__init__()
        self.norm1 = ops.LayerNorm(in_dim)
        self.attn = CausalAttention(in_dim, out_dim, num_heads)
        self.proj = ops.Linear(in_dim, out_dim)
        self.norm3 = ops.LayerNorm(in_dim)

        self.norm2 = ops.LayerNorm(out_dim)
        hidden_dim = int(out_dim * mlp_ratio)
        self.mlp = GeGluMlp(in_features=out_dim, hidden_features=hidden_dim)

    def forward(self, x):
        # x: [B, T, in_dim]
        x = self.proj(self.norm3(x)).add_(self.attn(self.norm1(x)))
        return x.add_(self.mlp(self.norm2(x)))


# BigVGAN decoder

def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


class AMPBlock1(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                ops.Conv1d(channels, channels, kernel_size, stride=1, dilation=d, padding=get_padding(kernel_size, d))
                for d in dilation
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                ops.Conv1d(channels, channels, kernel_size, stride=1, dilation=1, padding=get_padding(kernel_size, 1))
                for _ in range(len(dilation))
            ]
        )
        self.num_layers = len(self.convs1) + len(self.convs2)
        self.activations = nn.ModuleList(
            [Activation1d(activation=SnakeBeta(channels)) for _ in range(self.num_layers)]
        )

    def forward(self, x):
        acts1, acts2 = self.activations[::2], self.activations[1::2]
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, acts1, acts2):
            xt = a1(x)
            xt = c1(xt)
            xt = a2(xt)
            xt = c2(xt)
            x = xt.add_(x)
        return x


class BigVGAN(nn.Module):
    """BigVGAN vocoder (MiniMax H3 32 kHz configuration).

    use_bias_at_final=False, use_tanh_at_final=False (output clamped to [-1, 1]).
    """

    def __init__(
        self,
        num_mels=2048,
        upsample_initial_channel=1024,
        upsample_rates=(5, 5, 2, 2, 2, 2, 2),
        upsample_kernel_sizes=(9, 9, 4, 4, 4, 4, 4),
        resblock_kernel_sizes=(3, 7, 11),
        resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)

        self.conv_pre = ops.Conv1d(num_mels, upsample_initial_channel, 7, 1, padding=3)

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                nn.ModuleList(
                    [
                        ops.ConvTranspose1d(
                            upsample_initial_channel // (2 ** i),
                            upsample_initial_channel // (2 ** (i + 1)),
                            k,
                            u,
                            padding=(k - u) // 2,
                        )
                    ]
                )
            )

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(AMPBlock1(ch, k, d))

        self.activation_post = Activation1d(activation=SnakeBeta(ch))
        self.conv_post = ops.Conv1d(ch, 1, 7, 1, padding=3, bias=False)

    def _apply(self, fn):
        for up_list in getattr(self, "ups", ()):
            for up in up_list:
                if hasattr(up, "_h3_poly_cache"):
                    up._h3_poly_cache = None
        return super()._apply(fn)

    def forward(self, x):
        x = self.conv_pre(x)

        for i in range(self.num_upsamples):
            for i_up in range(len(self.ups[i])):
                if _AVAE_POLYPHASE:
                    x = _run_conv_transpose1d_poly(self.ups[i][i_up], x)
                else:
                    x = self.ups[i][i_up](x)
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x)
                else:
                    xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs.div_(self.num_kernels)

        x = self.activation_post(x)
        return self.conv_post(x).clamp_(-1.0, 1.0)


# Top-level VAE

class MiniMaxH3AudioVAE(nn.Module):
    """MiniMax H3 stereo audio VAE at 32 kHz.

    Latents are [B, 32, 2, T]: 32 channels, 2 stereo channels, T frames at
    40 latent frames per second (800 audio samples per latent frame). The
    stereo channels are processed independently by the mono encoder/decoder.
    Latents are normalized with the stored per-channel latents_mean/std.
    """

    def __init__(
        self,
        encoder_dim=64,
        encoder_rates=(2, 4, 4, 5, 5),
        latent_dim=2048,
        decoder_dim=1024,
        vae_latent_channels=32,
    ):
        super().__init__()
        self.sample_rate = 32000

        self.hop_length = 1
        for r in encoder_rates:
            self.hop_length *= r
        self.samples_per_latent = self.hop_length  # 800
        self.latents_per_second = self.sample_rate // self.hop_length  # 40
        self.output_sample_rate = self.sample_rate  # read by LTXVAudioVAEDecode

        self.encoder = Encoder(encoder_dim, encoder_rates, latent_dim)

        self.pre_block = AttnProjection(latent_dim, vae_latent_channels, num_heads=8)

        self.mean_proj = ops.Conv1d(vae_latent_channels, vae_latent_channels, 1)
        # logs_proj exists in the checkpoint but is unused at inference
        # (encode returns the posterior mean, no sampling).
        self.logs_proj = ops.Conv1d(vae_latent_channels, vae_latent_channels, 1)

        self.dec_in_proj = ops.Conv1d(vae_latent_channels, latent_dim, 1)
        self.decoder = BigVGAN(num_mels=latent_dim, upsample_initial_channel=decoder_dim)

        self.register_buffer("latents_mean", torch.empty(vae_latent_channels))
        self.register_buffer("latents_std", torch.empty(vae_latent_channels))

    def decode(self, z):
        """Decode normalized latents [B, 32, 2, T] to stereo waveforms [B, 2, L] at 32 kHz."""
        b, c, s, t = z.shape
        z = z.permute(0, 2, 1, 3).reshape(b * s, c, t)
        mean = self.latents_mean.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        std = self.latents_std.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        z = z * std + mean
        x = self.dec_in_proj(z)
        if _AVAE_POLYPHASE:
            h0_up, h0_ct, h0_fb = _POLY_STATS
            x = self.decoder(x)  # [b * s, 1, L], already clamped to [-1, 1]
            du = _POLY_STATS[0] - h0_up
            dc = _POLY_STATS[1] - h0_ct
            df = _POLY_STATS[2] - h0_fb
            print(
                f"[H3_AVAE_POLYPHASE] enabled=1 upsample_hits={du} convt_hits={dc} fallbacks={df} total_hits={_POLY_STATS[0] + _POLY_STATS[1]}",
                flush=True,
            )
        else:
            x = self.decoder(x)  # [b * s, 1, L], already clamped to [-1, 1]
        return x.reshape(b, s, -1)

    def encode(self, waveform):
        """Encode stereo waveforms [B, 2, L] at 32 kHz (in [-1, 1]) to normalized latents [B, 32, 2, T].

        L is right-padded with zeros to a multiple of 800 samples; the returned
        posterior mean is used directly (no sampling).
        """
        b, s, length = waveform.shape
        right_pad = math.ceil(length / self.hop_length) * self.hop_length - length
        waveform = F.pad(waveform, (0, right_pad))
        x = waveform.reshape(b * s, 1, -1)
        x = self.encoder(x)  # [b * s, latent_dim, T]
        x = self.pre_block(x.transpose(1, 2)).transpose(1, 2)  # [b * s, 32, T]
        z = self.mean_proj(x)
        mean = self.latents_mean.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        std = self.latents_std.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        z = (z - mean) / std
        return z.reshape(b, s, z.shape[1], z.shape[2]).permute(0, 2, 1, 3)
