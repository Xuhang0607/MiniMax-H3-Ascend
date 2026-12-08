#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qgate.py — 视频质量闸门 · 单一命令行入口
=================================================================
把 SPEC.md（可执行规格书）实现成一个可运行的 CPU-only 工具。

  qgate.py run      --a A帧目录 --b B帧目录 --mode {tile,quant,decoder} --out 报告目录
  qgate.py nulltest --a A --a2 A_prime --repeat 5 --out 报告目录
  qgate.py geometry --width 864 --height 480 --tile-size 256
  qgate.py selftest [--bench]

设计约束（见 INSTALL.md / README.md）：
  * 必需依赖只有 numpy；Pillow 可选（缺失时用内置 PNG 解码器兜底）。
  * 可选依赖 torch / lpips / scipy：缺失时对应指标输出 SKIP + 缺什么，绝不崩。
  * 不用 pyiqa（PolyForm Noncommercial）、不用 cv2 / decord / av。
  * 每条被实现的指标都有 tests/ 下的「已知答案」测试。

所有阈值都带来源等级（A=论文/标准正文，B=官方代码/文档，C=厂商工程文档，
D=社区惯例，E=本场景推演）。E 级必须被 nulltest 实测替换后才可对外。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import wave
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

QGATE_VERSION = "1.1.0-clean-seal"
SPEC_VERSION = "SPEC.md rev 417 行（2026-11-28）"

# =============================================================================
# 0. 依赖探测（分级：必需 / 可选；可选缺失一律走 SKIP，不抛异常）
# =============================================================================


def _try_import(name: str):
    import importlib
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001 - 任何 import 期异常都视为缺失
        return None


np = _try_import("numpy")
_PIL_IMAGE = _try_import("PIL.Image")
_has_pil = _PIL_IMAGE is not None
_scipy = _try_import("scipy")
_torch = _try_import("torch")

DEP_STATUS: Dict[str, Any] = {
    "numpy": {"present": np is not None, "kind": "required",
              "note": "必需，CPU 版 wheel 约 6–20 MB（aarch64 有 wheel）"},
    "Pillow": {"present": _has_pil, "kind": "recommended",
               "note": "可选；缺失时用内置 PNG 解码器（仅 8bit RGB/RGBA/L 非隔行）"},
    "scipy": {"present": _scipy is not None, "kind": "optional",
              "note": "可选；缺了不影响任何已实现指标（本工具不依赖 scipy）"},
    "torch": {"present": _torch is not None, "kind": "optional",
              "note": "仅 LPIPS / FVD 需要"},
    "lpips": {"present": _try_import("lpips") is not None, "kind": "optional",
              "note": "BSD；LPIPS 需要（+torch +squeeze 权重 4.7 MB）"},
}


def _require_numpy() -> None:
    if np is None:
        sys.stderr.write(
            "[qgate] 环境错误：缺少 numpy（必需依赖）。\n"
            "  安装：python3 -m pip install numpy  # aarch64 CPU wheel\n"
            "  离线：python3 -m pip install --no-index --find-links /path/to/wheels/ numpy\n"
            "  详见 quality_standards/INSTALL.md\n"
        )
        raise SystemExit(2)


# =============================================================================
# 1. 接缝几何：split_tiles() 的逐字复算
# =============================================================================
# 依据 comfy/ldm/minimax/vae.py:424-446（tile_size=256 / tile_overlap_min=64 /
# vae_ratio=16），由 plan_D_vae.md §5.3 的逐行复算表校对：
#   高 480 → 3 块，overlap [144,144]，起点 0,112,224
#   宽 864 → 5 块，overlap [112,112,96,96]，起点 0,144,288,448,608
# 仅作通用 tiling 接缝诊断参考（默认保持原生 tile_size=256）
#
# 接缝位置 = 每个「内部 tile 的起点」（相邻两块的交接像素列/行）。这与
# plan_D_vae.md §7.2「tile 256 有 4 条：144/288/448/608；tile 512 只有 1 条：x≈352」
# 以及 SPEC §1.2 的 dump 语义一致。


def split_tiles(length: int, tile_size: int = 256, overlap_min: int = 64,
                vae_ratio: int = 16) -> Tuple[List[int], List[int], List[int]]:
    """复算 vae.py::split_tiles()：返回 (起点列表, 每块长度列表, 相邻 overlap 列表)。

    规则（逐字复算，tests 里对着 plan_D 的表断言）：
      1. 若 length <= tile_size：单块，起点 [0]，长度 [length]，无 overlap；
      2. 否则块数 num = ceil(length / (tile_size - overlap_min))；
      3. 从 0 起逐步前进，步长 = floor_to(vae_ratio) 的 (剩余可走距离 / 剩余步数)，
         保证最后一块刚好贴在末尾（起点 = length - tile_size）。
    """
    if length <= tile_size:
        return [0], [length], []
    stride_max = max(1, tile_size - overlap_min)
    num = int(math.ceil(length / stride_max))
    num = max(num, 1)
    starts: List[int] = []
    idx = 0
    for left in range(num - 1, 0, -1):
        rem = length - idx - tile_size
        step = rem // left
        step = (step // vae_ratio) * vae_ratio
        step = max(step, 0)
        starts.append(idx)
        idx += step
    starts.append(length - tile_size)
    lengths = [tile_size] * len(starts)
    overlaps = [lengths[i] - (starts[i + 1] - starts[i]) for i in range(len(starts) - 1)]
    return starts, lengths, overlaps


@dataclass
class SeamGeom:
    tile_size: int
    overlap_min: int
    vae_ratio: int
    width: int
    height: int
    seam_x: List[int]
    seam_y: List[int]
    x_tiles: int
    y_tiles: int
    x_overlaps: List[int]
    y_overlaps: List[int]
    source: str = "recompute(split_tiles)"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "tile_size": self.tile_size, "overlap_min": self.overlap_min,
            "vae_ratio": self.vae_ratio, "width": self.width, "height": self.height,
            "seam_x": list(self.seam_x), "seam_y": list(self.seam_y),
            "x_tiles": self.x_tiles, "y_tiles": self.y_tiles,
            "x_overlaps": list(self.x_overlaps), "y_overlaps": list(self.y_overlaps),
            "source": self.source,
        }


def seam_geometry(width: int, height: int, tile_size: int = 256,
                  overlap_min: int = 64, vae_ratio: int = 16,
                  seam_x: Optional[Sequence[int]] = None,
                  seam_y: Optional[Sequence[int]] = None,
                  source: str = "recompute(split_tiles)") -> SeamGeom:
    """算接缝几何。给了 seam_x/seam_y（VAE 侧 dump）就以 dump 为准（SPEC §1.2）。"""
    xs, xl, xo = split_tiles(width, tile_size, overlap_min, vae_ratio)
    ys, yl, yo = split_tiles(height, tile_size, overlap_min, vae_ratio)
    sx = [int(v) for v in (seam_x if seam_x is not None else xs[1:])]
    sy = [int(v) for v in (seam_y if seam_y is not None else ys[1:])]
    return SeamGeom(tile_size=tile_size, overlap_min=overlap_min, vae_ratio=vae_ratio,
                    width=width, height=height, seam_x=sx, seam_y=sy,
                    x_tiles=len(xs), y_tiles=len(ys), x_overlaps=xo, y_overlaps=yo,
                    source=source)


def geometry_report(geoms: Dict[str, SeamGeom]) -> str:
    lines = ["| 臂 | tile_size | 轴 | 块数 | 起点 | overlap | 接缝位置 |",
             "|---|---|---|---|---|---|---|"]
    for arm, g in geoms.items():
        xs, _, xo = split_tiles(g.width, g.tile_size, g.overlap_min, g.vae_ratio)
        ys, _, yo = split_tiles(g.height, g.tile_size, g.overlap_min, g.vae_ratio)
        lines.append(f"| {arm} | {g.tile_size} | x | {g.x_tiles} | {xs} | {xo} | {g.seam_x} |")
        lines.append(f"| {arm} | {g.tile_size} | y | {g.y_tiles} | {ys} | {yo} | {g.seam_y} |")
    return "\n".join(lines)


# =============================================================================
# 2. IO：帧序列 + PNG 解码（Pillow 优先，内置解码器兜底）
# =============================================================================


def _png_decode_builtin(path: str) -> "np.ndarray":
    """最小 PNG 解码器（8bit，非隔行，color type 0/2/4/6），仅作 Pillow 缺失兜底。"""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"不是 PNG：{path}")
    pos = 8
    idat = bytearray()
    width = height = bitdepth = colortype = interlace = 0
    palette: Optional[bytes] = None
    while pos < len(data):
        ln = int.from_bytes(data[pos:pos + 4], "big")
        typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            width = int.from_bytes(body[0:4], "big")
            height = int.from_bytes(body[4:8], "big")
            bitdepth = body[8]
            colortype = body[9]
            interlace = body[12]
        elif typ == b"PLTE":
            palette = bytes(body)
        elif typ == b"IDAT":
            idat += body
        elif typ == b"IEND":
            break
    if bitdepth != 8:
        raise ValueError(f"内置解码器只支持 8bit PNG（{path} 是 {bitdepth}bit）：请装 Pillow")
    if interlace:
        raise ValueError(f"内置解码器不支持隔行 PNG（{path}）：请装 Pillow")
    nch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[colortype]
    raw = zlib.decompress(bytes(idat))
    stride = width * nch
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    p = 0
    for y in range(height):
        ft = raw[p]
        p += 1
        line = np.frombuffer(raw[p:p + stride], dtype=np.uint8).copy()
        p += stride
        if ft == 1:      # Sub
            for i in range(nch, stride):
                line[i] = (int(line[i]) + int(line[i - nch])) & 0xFF
        elif ft == 2:    # Up
            line = (line.astype(np.int16) + prev.astype(np.int16)).astype(np.uint8)
        elif ft == 3:    # Average
            for i in range(stride):
                a = int(line[i - nch]) if i >= nch else 0
                line[i] = (int(line[i]) + ((a + int(prev[i])) >> 1)) & 0xFF
        elif ft == 4:    # Paeth
            for i in range(stride):
                a = int(line[i - nch]) if i >= nch else 0
                b = int(prev[i])
                c = int(prev[i - nch]) if i >= nch else 0
                pp = a + b - c
                pa, pb, pc = abs(pp - a), abs(pp - b), abs(pp - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (int(line[i]) + pr) & 0xFF
        out[y] = line
        prev = line
    img = out.reshape(height, width, nch)
    if colortype == 3:
        if palette is None:
            raise ValueError(f"调色板 PNG 缺 PLTE：{path}")
        pal = np.frombuffer(palette, dtype=np.uint8).reshape(-1, 3)
        img = pal[img[..., 0]]
    elif colortype == 0:
        img = np.repeat(img, 3, axis=2)
    elif colortype == 4:
        img = np.repeat(img[..., :1], 3, axis=2)
    elif colortype == 6:
        img = img[..., :3]
    return img


def load_frame(path: str) -> "np.ndarray":
    """读一帧为 float32 (H,W,3)，值域 [0,255]。"""
    if _has_pil:
        with _PIL_IMAGE.open(path) as im:
            if im.mode in ("I;16", "I;16B", "I"):
                arr = np.asarray(im, dtype=np.float32)
                mx = float(arr.max()) if arr.size else 1.0
                scale = 255.0 / mx if mx > 255.0 else 1.0
                im2 = (arr * scale).clip(0, 255).astype(np.uint8)
                rgb = np.repeat(im2[..., None], 3, axis=2)
            else:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    else:
        rgb = _png_decode_builtin(path)
    return rgb.astype(np.float32)


def list_frames(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        raise SystemExit(_env_err(f"帧目录不存在：{directory}"))
    names = [n for n in os.listdir(directory) if n.lower().endswith((".png", ".jpg", ".jpeg"))]
    if not names:
        raise SystemExit(_env_err(f"帧目录为空：{directory}"))

    def key(n: str):
        m = re.findall(r"\d+", os.path.splitext(n)[0])
        return (int(m[-1]) if m else -1, n)

    return [os.path.join(directory, n) for n in sorted(names, key=key)]


def load_sequence(directory: str, max_frames: Optional[int] = None) -> List["np.ndarray"]:
    paths = list_frames(directory)
    if max_frames:
        paths = paths[:max_frames]
    return [load_frame(p) for p in paths]


def gray_luma(rgb: "np.ndarray") -> "np.ndarray":
    """(H,W,3) [0,255] → (H,W) 灰度，ITU-R BT.601 luma（等价 PIL convert('L')）。"""
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


# =============================================================================
# 3. 统计工具：MDD 系数、Wilcoxon 符号秩、帧 bootstrap
# =============================================================================
# t_{0.975, df} for df=1..30（SPEC §8.4 的 MDD 公式用）+ df>=31 用 1.96 近似。
_T975 = [None, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262,
         2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093,
         2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t975(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df < len(_T975):
        return float(_T975[df])
    # df>=31：Cornish–Fisher 展开（z + (z³+z)/4ν + (5z⁵+16z³+3z)/96ν²），
    # df=94 时给 1.9855（与 SURVEY §8.4 表里的 1.9855 一致）
    z = 1.959963985
    nu = float(df)
    return (z + (z ** 3 + z) / (4 * nu)
            + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * nu ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * nu ** 3))


def mdd_coeff(n: int, alpha: float = 0.05) -> float:
    """配对检验 MDD 系数：MDD = coeff · σ_Δ = t_{1-α/2,n-1} / √n。

    n=22 → 0.4434（SPEC §0 P3 / SURVEY §8.4 的 0.443），n=14 → 0.577，n=95 → 0.204。
    """
    if n is None or n < 2:
        return float("nan")
    if alpha != 0.05:
        raise ValueError("本实现只内置 α=0.05 的 t 分位表")
    return t975(n - 1) / math.sqrt(n)


def mdd_abs(n: int, sigma_delta: float) -> float:
    c = mdd_coeff(n)
    if not (c == c) or sigma_delta is None or not (sigma_delta == sigma_delta):
        return float("nan")
    return c * float(sigma_delta)


def _ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def wilcoxon_signed_rank(diffs: Sequence[float], zero_method: str = "wilcox") -> Dict[str, Any]:
    """双侧 Wilcoxon 符号秩检验。

    n<=20 且无并列秩 → 精确分布（DP 枚举 2^n 秩和）；否则正态近似（含并列方差修正
    与连续性修正）。返回 {"p", "n", "w", "method", "note"}。
    """
    d = [float(x) for x in diffs if x is not None and not (x != x)]
    if zero_method == "wilcox":
        d = [x for x in d if x != 0.0]
    n = len(d)
    if n == 0:
        return {"p": None, "n": 0, "w": None, "method": "n/a", "note": "无有效非零配对差"}
    absd = [abs(x) for x in d]
    r = _ranks(absd)
    has_ties = len(set(absd)) != len(absd)
    w_plus = float(sum(ri for ri, xi in zip(r, d) if xi > 0))
    w_minus = float(sum(ri for ri, xi in zip(r, d) if xi < 0))
    w = min(w_plus, w_minus)
    if n <= 20 and not has_ties:
        # 精确双侧 p：P(W+ <= w) * 2，用整数秩（1..n）做子集和 DP
        rint = [int(round(x)) for x in r]
        total = sum(rint)
        counts = [0] * (total + 1)
        counts[0] = 1
        for ri in rint:
            for s in range(total, ri - 1, -1):
                counts[s] += counts[s - ri]
        wint = int(round(w))
        tail = sum(counts[: wint + 1]) / float(2 ** n)
        p = min(1.0, 2.0 * tail)
        return {"p": p, "n": n, "w": w, "method": "exact",
                "note": f"精确枚举 2^{n}；w+={w_plus:.1f} w-={w_minus:.1f}"}
    mu = n * (n + 1) / 4.0
    if has_ties:
        # 并列修正：σ² = n(n+1)(2n+1)/24 − Σ(t³−t)/48
        tie_term = 0.0
        vals: Dict[float, int] = {}
        for a in absd:
            vals[a] = vals.get(a, 0) + 1
        for t in vals.values():
            if t > 1:
                tie_term += t ** 3 - t
        var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
    else:
        var = n * (n + 1) * (2 * n + 1) / 24.0
    if var <= 0:
        return {"p": None, "n": n, "w": w, "method": "n/a", "note": "方差为 0"}
    z = (abs(w - mu) - 0.5) / math.sqrt(var)
    p = math.erfc(z / math.sqrt(2.0))
    return {"p": float(min(1.0, max(0.0, p))), "n": n, "w": w,
            "method": "normal+ties" if has_ties else "normal",
            "note": f"z={z:.3f} μ={mu:.2f} σ²={var:.2f}"}


def bootstrap_p95(values: Sequence[float], repeats: int = 5, rng_seed: int = 0) -> float:
    """对一组逐帧值做 bootstrap，取 95 分位（nulltest 用；帧非独立单位，仅作噪声带估计）。"""
    vals = np.asarray([v for v in values
                       if v is not None and not (v != v) and abs(v) != float("inf")],
                      dtype=np.float64)
    if vals.size == 0:
        return float("nan")
    rs = np.random.RandomState(rng_seed)
    stats = []
    for _ in range(max(1, repeats) * 200):
        idx = rs.randint(0, vals.size, vals.size)
        stats.append(float(np.percentile(vals[idx], 95)))
    return float(np.percentile(stats, 95))


# =============================================================================
# 4. 指标实现
# =============================================================================


def psnr_frame(a: "np.ndarray", b: "np.ndarray", max_val: float = 255.0) -> float:
    """SPEC §5.1：逐帧 PSNR，mse==0 → inf（不许省略，逐位一致靠它判定）。"""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 0.0:
        return float("inf")
    return 10.0 * math.log10(max_val ** 2 / mse)


def _gauss_kernel(win: int = 11, sigma: float = 1.5) -> "np.ndarray":
    g = np.arange(win, dtype=np.float64) - (win - 1) / 2.0
    g = np.exp(-(g ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def _sep_blur_zero(img: "np.ndarray", k: "np.ndarray") -> "np.ndarray":
    """可分离高斯滤波，零填充（与 SPEC §5.2 torch 版 padding=5 一致）。img: (H,W[,C])。"""
    if img.ndim == 2:
        return _sep_blur_zero(img[..., None], k)[..., 0]
    r = k.size // 2
    p = np.pad(img, ((0, 0), (r, r), (0, 0)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(p, k.size, axis=1)   # (H,W,C,k)
    out = np.tensordot(win, k, axes=([-1], [0]))
    p2 = np.pad(out, ((r, r), (0, 0), (0, 0)), mode="constant")
    win2 = np.lib.stride_tricks.sliding_window_view(p2, k.size, axis=0)  # (H,W,C,k)
    out2 = np.tensordot(win2, k, axes=([-1], [0]))
    return out2


def _gauss_blur(img: "np.ndarray", win: int = 11, sigma: float = 1.5) -> "np.ndarray":
    return _sep_blur_zero(img.astype(np.float64), _gauss_kernel(win, sigma))


def _gauss_blur_multi(arrs: Sequence["np.ndarray"], win: int = 11,
                      sigma: float = 1.5, strip: int = 96) -> List["np.ndarray"]:
    """一次把多张图沿着通道轴拼起来做可分离高斯（float32，分条带以留在 cache 里）。

    SSIM 要 5 次滤波（μa, μb, E[a²], E[b²], E[ab]）。逐张滤波是内存带宽瓶颈
    （864×480×3 float64 每次 ~110 MB 临时数组）。这里把 5 张图拼成 (H,W,15) 一次做完，
    再按行分条带处理：条带工作集 ~96×864×15×4B ≈ 5 MB，能压进 L2/L3，实测 2× 以上。
    """
    k = _gauss_kernel(win, sigma).astype(np.float32)
    r = k.size // 2
    big = np.concatenate([a.astype(np.float32).reshape(a.shape[0], a.shape[1], -1)
                          for a in arrs], axis=2)
    h, w, c = big.shape
    # 先做水平 pass（整图，行方向连续，带宽友好）
    pad = np.zeros((h, w + 2 * r, c), dtype=np.float32)
    pad[:, r:r + w, :] = big
    tmp = np.zeros((h, w, c), dtype=np.float32)
    acc = np.empty((h, w, c), dtype=np.float32)
    for i in range(k.size):
        np.multiply(pad[:, i:i + w, :], k[i], out=acc)
        tmp += acc
    del pad
    # 再做垂直 pass：按条带，每带只读 sh+2r 行
    res = np.zeros((h, w, c), dtype=np.float32)
    buf = np.zeros((strip + 2 * r, w, c), dtype=np.float32)
    for y0 in range(0, h, strip):
        y1 = min(h, y0 + strip)
        lo, hi = y0 - r, y1 + r
        buf[:] = 0.0
        src_lo, src_hi = max(0, lo), min(h, hi)
        buf[src_lo - lo:src_hi - lo, :, :] = tmp[src_lo:src_hi, :, :]
        out = res[y0:y1]
        for i in range(k.size):
            np.multiply(buf[i:i + (y1 - y0), :, :], k[i], out=acc[:y1 - y0])
            out += acc[:y1 - y0]
    outs, pos = [], 0
    for a in arrs:
        n = a.shape[2]
        outs.append(res[:, :, pos:pos + n].astype(np.float64))
        pos += n
    return outs


def ssim_frame(a: "np.ndarray", b: "np.ndarray", data_range: float = 255.0,
               win: int = 11, sigma: float = 1.5) -> float:
    """SPEC §5.2 的标准 SSIM（高斯窗 11×11/σ1.5、零填充、C1=(0.01R)²、C2=(0.03R)²）。

    a,b: (H,W,3) [0,255]。逐通道算再取均值 → 与 torch 版 `s.mean(dim=(1,2,3))` 等价。
    注意：这跟 skimage 的默认（7×7 均匀窗 + crop=5）**不是同一个实现**；本工具按 SPEC
    给定的公式实现（TF / pytorch-ssim 谱系），README 里有说明。
    """
    a32 = a.astype(np.float32)
    b32 = b.astype(np.float32)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    mu_a, mu_b, eaa, ebb, eab = _gauss_blur_multi([a32, b32, a32 * a32, b32 * b32, a32 * b32],
                                                  win, sigma)
    C1f, C2f = np.float32(C1), np.float32(C2)
    saa = eaa - mu_a ** 2
    sbb = ebb - mu_b ** 2
    sab = eab - mu_a * mu_b
    num = (2 * mu_a * mu_b + C1f) * (2 * sab + C2f)
    den = (mu_a ** 2 + mu_b ** 2 + C1f) * (saa + sbb + C2f)
    return float(np.mean(num / den, dtype=np.float64))


_MS_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def msssim_frame(a: "np.ndarray", b: "np.ndarray", data_range: float = 255.0,
                 levels: int = 5) -> float:
    """MS-SSIM（Wang 2003 权重 [0.0448,0.2856,0.3001,0.2363,0.1333]，2×2 均值下采样）。"""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    vals: List[float] = []
    for lvl in range(levels):
        mu_a = _gauss_blur(a)
        mu_b = _gauss_blur(b)
        saa = _gauss_blur(a * a) - mu_a ** 2
        sbb = _gauss_blur(b * b) - mu_b ** 2
        sab = _gauss_blur(a * b) - mu_a * mu_b
        cs = float(np.mean((2 * sab + C2) / (saa + sbb + C2)))
        if lvl == levels - 1:
            lum = float(np.mean((2 * mu_a * mu_b + C1) / (mu_a ** 2 + mu_b ** 2 + C1)))
            vals.append(cs)
            return float(np.prod([max(v, 1e-8) ** w for v, w in zip(vals, _MS_WEIGHTS[:len(vals)])]) * lum)
        vals.append(cs)
        # 2×2 均值下采样（对齐 Wang 2003 的 low-pass + decimate）
        h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
        a = a[:h, :w].reshape(h // 2, 2, w // 2, 2, a.shape[2]).mean(axis=(1, 3))
        b = b[:h, :w].reshape(h // 2, 2, w // 2, 2, b.shape[2]).mean(axis=(1, 3))
    return float("nan")


# Laplacian：Pech-Pacheco ICPR 2000 的标准 4-邻域核；reflect 填充（常数图必然 0 方差）
_LAP_KERNEL = ((0.0, 1.0, 0.0), (1.0, -4.0, 1.0), (0.0, 1.0, 0.0))


def laplacian_var(gray: "np.ndarray") -> float:
    """focus measure（variance of Laplacian），SPEC §6.1 / SURVEY §7.1（ICPR 2000）。"""
    g = gray.astype(np.float64)
    p = np.pad(g, 1, mode="reflect")
    lap = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1])
    return float(lap.var())


def grid16_frame(rgb: "np.ndarray") -> Tuple[float, float]:
    """16 px 周期网格边界差分比（gx, gy）：(idx+1)%16==0 均值 / 非 16 像素边界均值。"""
    g = rgb.astype(np.float64).mean(axis=2) if rgb.ndim == 3 else rgb.astype(np.float64)
    gx = np.abs(np.diff(g, axis=1)).mean(axis=0)
    gy = np.abs(np.diff(g, axis=0)).mean(axis=1)
    ix, iy = np.arange(len(gx)), np.arange(len(gy))
    mx_on = float(gx[(ix + 1) % 16 == 0].mean()) if np.any((ix + 1) % 16 == 0) else float("nan")
    mx_off = float(gx[(ix + 1) % 16 != 0].mean()) if np.any((ix + 1) % 16 != 0) else float("nan")
    my_on = float(gy[(iy + 1) % 16 == 0].mean()) if np.any((iy + 1) % 16 == 0) else float("nan")
    my_off = float(gy[(iy + 1) % 16 != 0].mean()) if np.any((iy + 1) % 16 != 0) else float("nan")
    rx = (mx_on / mx_off) if (mx_off == mx_off and mx_off > 1e-12) else float("nan")
    ry = (my_on / my_off) if (my_off == my_off and my_off > 1e-12) else float("nan")
    return float(rx), float(ry)


def inspect_mp4_spec(mp4_path: str) -> Dict[str, Any]:
    """检查 480P MP4 硬断言规格（864×480 / 107f / 24fps / h264 x264 crf=23.0 / AAC 32kHz 2ch）与洁净体积观测项。"""
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", mp4_path],
        stderr=subprocess.PIPE,
    ).decode("utf-8", errors="replace")
    j = json.loads(out)
    v_streams = [s for s in j.get("streams", []) if s.get("codec_type") == "video"]
    a_streams = [s for s in j.get("streams", []) if s.get("codec_type") == "audio"]
    if not v_streams or not a_streams:
        raise ValueError(f"Missing video/audio stream in {mp4_path}")
    v, a = v_streams[0], a_streams[0]
    with open(mp4_path, "rb") as fh:
        raw = fh.read()
    m = re.search(rb"x264 - core [^\x00]+", raw)
    x264_str = m.group(0).decode("ascii", errors="replace") if m else ""
    crf_m = re.search(r"crf=([0-9.]+)", x264_str)
    crf_val = crf_m.group(1) if crf_m else "?"
    size_bytes = os.path.getsize(mp4_path)
    fps_str = str(v.get("r_frame_rate", ""))
    fps_num = None
    if "/" in fps_str:
        num, den = fps_str.split("/", 1)
        if float(den) != 0:
            fps_num = float(num) / float(den)
    elif fps_str:
        fps_num = float(fps_str)
    width = int(v.get("width", 0))
    height = int(v.get("height", 0))
    nb_frames = int(v.get("nb_frames", 0))
    v_codec = str(v.get("codec_name", ""))
    v_br_bps = int(v.get("bit_rate", 0))
    a_codec = str(a.get("codec_name", ""))
    a_rate = int(a.get("sample_rate", 0))
    a_ch = int(a.get("channels", 0))
    fails: List[str] = []
    if (width, height) != (864, 480):
        fails.append(f"res={width}x{height}!=864x480")
    if nb_frames != 107:
        fails.append(f"frames={nb_frames}!=107")
    if fps_num is None or abs(fps_num - 24.0) > 0.01:
        fails.append(f"fps={fps_str}!=24/1")
    if v_codec != "h264":
        fails.append(f"v_codec={v_codec}!=h264")
    if crf_val != "23.0":
        fails.append(f"x264_crf={crf_val}!=23.0")
    if a_codec != "aac":
        fails.append(f"a_codec={a_codec}!=aac")
    if a_rate != 32000:
        fails.append(f"a_rate={a_rate}!=32000")
    if a_ch != 2:
        fails.append(f"a_ch={a_ch}!=2")
    return {
        "path": mp4_path,
        "width": width,
        "height": height,
        "res": f"{width}x{height}",
        "frames": nb_frames,
        "fps": fps_str,
        "v_codec": v_codec,
        "x264_crf": crf_val,
        "a_codec": a_codec,
        "a_rate": a_rate,
        "a_ch": a_ch,
        "bytes": size_bytes,
        "size_mb_dec": round(size_bytes / 1e6, 4),
        "v_br_mbps": round(v_br_bps / 1e6, 3),
        "hard_spec_pass": len(fails) == 0,
        "hard_spec_fails": fails,
    }


def gbim(gray: "np.ndarray", seam_centers: Sequence[int], half_band: int = 8,
         axis: str = "x") -> float:
    """GBIM（Wu & Yuen, IEEE SPL 4(11):317-320, 1997）：块边界差分 / 块内差分。

    SPEC §5.3 的伪代码逐字实现；两处改动（须写进报告）：边界先验从 8×8 DCT 网格换成
    VAE tile 网格；增加配对口径 B/A。gray: (H,W) [0,255]；axis='x' 沿列方向差分。
    无接缝（seam_centers 空）或内部分母为 0 → nan。
    """
    g = gray.astype(np.float64)
    if axis == "y":
        g = g.T
    if not seam_centers:
        return float("nan")
    d = np.abs(np.diff(g, axis=1))
    n = d.shape[1]
    if n < 8:
        return float("nan")
    mask = np.zeros(n, dtype=bool)
    for c in seam_centers:
        lo = max(0, int(c) - int(half_band))
        hi = min(n, int(c) + int(half_band))
        if hi > lo:
            mask[lo:hi] = True
    mask[:2] = False
    mask[-2:] = False
    if not mask.any() or mask.all():
        return float("nan")
    inner = float(d[:, ~mask].mean())
    if inner <= 1e-9:
        return float("nan")
    return float(d[:, mask].mean() / inner)


def gbim_series(frames: Sequence["np.ndarray"], seam_centers: Sequence[int],
                half_band: int = 2, axis: str = "x") -> List[float]:
    return [gbim(gray_luma(f), seam_centers, half_band, axis) for f in frames]


def frame_diff_energy(gray_a: "np.ndarray", gray_b: "np.ndarray") -> float:
    """FLK 的原子量：mean|I[f]-I[f-1]|（灰度，0–255）。"""
    return float(np.mean(np.abs(gray_a.astype(np.float64) - gray_b.astype(np.float64))))


def flk_series(frames: Sequence["np.ndarray"]) -> List[float]:
    grays = [gray_luma(f) for f in frames]
    return [frame_diff_energy(grays[i], grays[i - 1]) for i in range(1, len(grays))]


def frechet_distance(feat_a: "np.ndarray", feat_b: "np.ndarray", pca_dim: int = 64) -> float:
    """FVD 的 Fréchet 部分（arXiv:1812.01717 Eq.2）。

    F = |μa−μb|² + Tr(Σa + Σb − 2(Σa Σb)^{1/2})。样本数 < 特征维度时先 PCA 降维
    （NVIDIA 官方脚本同样处理，避免协方差秩亏）。
    """
    x = np.asarray(feat_a, dtype=np.float64)
    y = np.asarray(feat_b, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("特征矩阵形状不匹配")
    dim = x.shape[1]
    if min(x.shape[0], y.shape[0]) < dim:
        n_comp = min(pca_dim, dim, x.shape[0] + y.shape[0] - 2)
        allf = np.vstack([x, y])
        allf = allf - allf.mean(axis=0, keepdims=True)
        # 用 SVD 求主成分（不依赖 sklearn）
        mu_all = allf.mean(axis=0, keepdims=True)
        u, s, vt = np.linalg.svd(allf, full_matrices=False)
        comp = vt[:max(1, n_comp)].T
        x = (x - mu_all) @ comp
        y = (y - mu_all) @ comp
    mu1, mu2 = x.mean(axis=0), y.mean(axis=0)
    c1 = np.cov(x, rowvar=False) + np.eye(x.shape[1]) * 1e-6
    c2 = np.cov(y, rowvar=False) + np.eye(x.shape[1]) * 1e-6
    diff = mu1 - mu2
    covmean, _ = _sqrtm_psd(c1 @ c2)
    tr = np.trace(c1) + np.trace(c2) - 2.0 * np.trace(covmean.real)
    return float(diff @ diff + max(tr, 0.0))


def _sqrtm_psd(m: "np.ndarray") -> Tuple["np.ndarray", "np.ndarray"]:
    """PSD 矩阵平方根（特征分解，对称化 + 负特征值截零）。"""
    m = (m + m.T) / 2.0
    w, v = np.linalg.eigh(m)
    w = np.clip(w, 0.0, None)
    return (v * np.sqrt(w)) @ v.T, w


# =============================================================================
# 5. 音频侧（SPEC §5.7，零下载必测）
# =============================================================================

_ONE_THIRD_CENTERS = [25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0,
                      200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0,
                      1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0,
                      6300.0, 8000.0, 10000.0, 12500.0, 16000.0]


def file_md5(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def read_wav(path: str) -> Dict[str, Any]:
    """读 PCM wav（标准库 wave，不依赖 soundfile/librosa）。返回 float64 (n,ch)、sr、位深。"""
    with wave.open(path, "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nfr = wf.getnframes()
        raw = wf.readframes(nfr)
    if sw == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0
        peak = 128.0
    elif sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        peak = 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        data = v.astype(np.float64)
        peak = float(1 << 23)
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64)
        peak = float(1 << 31)
    else:
        raise ValueError(f"不支持的 wav 位深：{sw} 字节")
    n = data.size // nch if nch else 0
    data = data[: n * nch].reshape(n, nch)
    return {"samples": data, "sr": sr, "sampwidth": sw, "nch": nch, "peak": peak,
            "n_frames": n, "duration_s": n / float(sr) if sr else 0.0}


def _resample_linear(x: "np.ndarray", src_sr: int, dst_sr: int) -> "np.ndarray":
    if src_sr == dst_sr or x.shape[0] == 0:
        return x
    n_out = int(round(x.shape[0] * dst_sr / float(src_sr)))
    if n_out <= 1:
        return x[:1]
    src_t = np.arange(x.shape[0], dtype=np.float64) / float(src_sr)
    dst_t = np.arange(n_out, dtype=np.float64) / float(dst_sr)
    out = np.empty((n_out, x.shape[1]), dtype=np.float64)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(dst_t, src_t, x[:, c])
    return out


def estimate_lag(mono_a: "np.ndarray", mono_b: "np.ndarray", sr: int,
                 max_lag_s: float = 0.5) -> int:
    """FFT 互相关估 B 相对 A 的整数样本延迟（正数 = B 比 A 晚）。"""
    max_lag = int(max_lag_s * sr)
    n = mono_a.size
    if n == 0 or mono_b.size == 0:
        return 0
    seg = min(n, 1 << 18, mono_b.size)
    a = mono_a[:seg] - mono_a[:seg].mean()
    b = mono_b[:seg] - mono_b[:seg].mean()
    nfft = 1 << int(math.ceil(math.log2(2 * seg)))
    fa = np.fft.rfft(a, nfft)
    fb = np.fft.rfft(b, nfft)
    cc = np.fft.irfft(fb * np.conj(fa), nfft)
    cc = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
    lag = int(np.argmax(cc)) - max_lag
    return lag


def audio_waveform_psnr(a: "np.ndarray", b: "np.ndarray", peak: float) -> Dict[str, Any]:
    """对齐后的波形 PSNR（SPEC §5.7 第 2 步）。a,b: (n,ch) float，已同长同采样率。"""
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0.0:
        return {"psnr_db": float("inf"), "mse": 0.0, "peak": peak, "n_samples": int(a.size)}
    return {"psnr_db": 10.0 * math.log10(peak ** 2 / mse), "mse": mse,
            "peak": peak, "n_samples": int(a.size)}


def band_energies(x: "np.ndarray", sr: int, centers: Sequence[float] = _ONE_THIRD_CENTERS,
                  win: int = 2048, hop: Optional[int] = None) -> "np.ndarray":
    """1/3 倍频程能量谱（IEC 61260 名义中心频率，带宽 2^(±1/6)）。零依赖：numpy rfft。"""
    mono = x.mean(axis=1) if x.ndim > 1 else x
    if mono.size == 0:
        return np.zeros(len(centers))
    hop = hop or win // 2
    w = np.hanning(win)
    nfr = max(1, (mono.size - win) // hop + 1)
    acc = np.zeros(win // 2 + 1)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    for i in range(nfr):
        seg = mono[i * hop: i * hop + win]
        if seg.size < win:
            seg = np.pad(seg, (0, win - seg.size))
        spec = np.fft.rfft(seg * w)
        acc += (np.abs(spec) ** 2) / nfr
    out = np.zeros(len(centers))
    for k, fc in enumerate(centers):
        lo, hi = fc * 2.0 ** (-1.0 / 6.0), fc * 2.0 ** (1.0 / 6.0)
        sel = (freqs >= lo) & (freqs < hi)
        if not sel.any():
            j = int(np.argmin(np.abs(freqs - fc)))
            out[k] = acc[j]
        else:
            out[k] = acc[sel].mean()
    return out


def cosine_similarity(u: "np.ndarray", v: "np.ndarray") -> float:
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu <= 1e-12 or nv <= 1e-12:
        return float("nan")
    return float(np.dot(u, v) / (nu * nv))


def compare_audio(path_a: str, path_b: str, max_lag_s: float = 0.5) -> Dict[str, Any]:
    """SPEC §5.7 全流程：MD5 → 对齐 → 波形 PSNR → 1/3 倍频程余弦。全程不抛异常。"""
    out: Dict[str, Any] = {"md5_a": None, "md5_b": None, "identical_bytes": None,
                           "psnr_db": None, "cos_bands": None, "lag_samples": None,
                           "lag_ms": None, "resampled": False, "peak": None,
                           "n_samples": None, "sr": None, "error": None}
    try:
        out["md5_a"] = file_md5(path_a)
        out["md5_b"] = file_md5(path_b)
    except OSError as exc:
        out["error"] = f"读文件失败：{exc}"
        return out
    if out["md5_a"] == out["md5_b"]:
        out["identical_bytes"] = True
        out["psnr_db"] = float("inf")
        out["cos_bands"] = 1.0
        out["note"] = "逐字节一致 → 音频路径未被触及"
        return out
    out["identical_bytes"] = False
    try:
        wa = read_wav(path_a)
        wb = read_wav(path_b)
    except Exception as exc:  # noqa: BLE001 - 非 PCM/损坏文件也要降级
        out["error"] = f"wav 解析失败：{exc}"
        return out
    out["peak"] = wa["peak"]
    out["sr"] = wa["sr"]
    sa, sb = wa["samples"], wb["samples"]
    if wb["sr"] != wa["sr"]:
        sb = _resample_linear(sb, wb["sr"], wa["sr"])
        out["resampled"] = True
    nch = min(sa.shape[1], sb.shape[1])
    sa, sb = sa[:, :nch], sb[:, :nch]
    lag = estimate_lag(sa.mean(axis=1), sb.mean(axis=1), wa["sr"], max_lag_s)
    out["lag_samples"] = lag
    out["lag_ms"] = 1000.0 * lag / float(wa["sr"]) if wa["sr"] else None
    if lag > 0:
        sb = sb[lag:]
    elif lag < 0:
        sa = sa[-lag:]
    n = min(sa.shape[0], sb.shape[0])
    sa, sb = sa[:n], sb[:n]
    out["n_samples"] = int(n)
    if n == 0:
        out["error"] = "对齐后无重叠样本"
        return out
    ps = audio_waveform_psnr(sa, sb, wa["peak"])
    out["psnr_db"] = ps["psnr_db"]
    ea = band_energies(sa, wa["sr"])
    eb = band_energies(sb, wa["sr"])
    out["cos_bands"] = cosine_similarity(ea, eb)
    out["band_energies_a"] = [float(v) for v in ea]
    out["band_energies_b"] = [float(v) for v in eb]
    out["band_centers_hz"] = list(_ONE_THIRD_CENTERS)
    return out


# =============================================================================
# 6. LPIPS / FVD / VBench（可选依赖，全走优雅降级）
# =============================================================================


class MetricUnavailable(RuntimeError):
    """可选依赖/权重缺失 → 报告里写 SKIP + 缺什么。"""

    def __init__(self, reason: str, missing: Sequence[str] = ()):
        super().__init__(reason)
        self.reason = reason
        self.missing = list(missing)


_LPIPS_CACHE: Dict[Any, Any] = {}


def _get_lpips_fn(net: str = "squeeze", version: str = "0.1", device: str = "cpu"):
    if _torch is None:
        raise MetricUnavailable("LPIPS 需要 torch（本机/目标机未安装）", ["torch"])
    mod = _try_import("lpips")
    if mod is None:
        raise MetricUnavailable(
            "LPIPS 需要 lpips 包（BSD）：python3 -m pip install lpips", ["lpips"])
    key = (net, version, device)
    if key in _LPIPS_CACHE:
        return _LPIPS_CACHE[key]
    try:
        try:
            fn = mod.LPIPS(net=net, version=version, verbose=False)
        except TypeError:
            fn = mod.LPIPS(net=net, version=version)
    except Exception as exc:  # noqa: BLE001 - 权重下载失败也降级
        raise MetricUnavailable(
            f"LPIPS 初始化失败（多为权重下载失败，需 lpips-{net} 权重）：{exc}",
            [f"lpips {net} weights"]) from exc
    fn = fn.to(device).eval()
    _LPIPS_CACHE[key] = fn
    return fn


def lpips_series(frames_a: Sequence["np.ndarray"], frames_b: Sequence["np.ndarray"],
                 net: str = "squeeze", version: str = "0.1", batch: int = 8) -> Dict[str, Any]:
    """逐帧 LPIPS（输入归一化到 [-1,1]，shape (N,3,H,W)）。返回逐帧值 + meta。"""
    fn = _get_lpips_fn(net, version)
    torch = _torch
    vals: List[float] = []
    n = min(len(frames_a), len(frames_b))
    with torch.no_grad():
        for i in range(0, n, batch):
            ta = torch.from_numpy(np.stack([
                np.transpose(frames_a[j] / 127.5 - 1.0, (2, 0, 1)) for j in range(i, min(i + batch, n))
            ]).astype(np.float32))
            tb = torch.from_numpy(np.stack([
                np.transpose(frames_b[j] / 127.5 - 1.0, (2, 0, 1)) for j in range(i, min(i + batch, n))
            ]).astype(np.float32))
            d = fn(ta, tb)
            vals.extend([float(v) for v in d.reshape(-1).tolist()])
    return {"values": vals, "net": net, "version": version,
            "impl": "qgate.lpips_series → lpips.LPIPS(net=%s, version=%s)" % (net, version)}


# --- I3D（FVD 的特征提取器；权重 ~49 MB，见 SURVEY §6/§9） -------------------
# 说明：内置架构是 pytorch_i3d 的 Inception-v3D（RGB, 400 类）结构，加载时用
# strict=True，key 一旦不匹配立刻 SKIP —— 宁可不出数，也不出错的数。


def _build_i3d(torch, in_channels: int = 3):
    nn = torch.nn

    class Unit3D(nn.Module):
        def __init__(self, in_ch, out_ch, kernel=(1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0)):
            super().__init__()
            self.conv3d = nn.Conv3d(in_ch, out_ch, kernel, stride, padding, bias=False)
            self.bn = nn.BatchNorm3d(out_ch, eps=0.001, momentum=0.01, affine=True)
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(self.bn(self.conv3d(x)))

    class Inception(nn.Module):
        def __init__(self, in_ch, out1, red3, out3, red5, out5, redp, outp):
            super().__init__()
            self.b0 = Unit3D(in_ch, out1, (1, 1, 1))
            self.b1 = nn.Sequential(Unit3D(in_ch, red3, (1, 1, 1)),
                                    Unit3D(red3, out3, (3, 3, 3), padding=(1, 1, 1)))
            self.b2 = nn.Sequential(Unit3D(in_ch, red5, (1, 1, 1)),
                                    Unit3D(red5, out5, (3, 3, 3), padding=(1, 1, 1)))
            self.b3 = nn.Sequential(nn.MaxPool3d((3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
                                    Unit3D(in_ch, outp, (1, 1, 1)))

        def forward(self, x):
            return torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x)], dim=1)

    class InceptionI3d(nn.Module):
        def __init__(self):
            super().__init__()
            self.Conv3d_1a_7x7 = Unit3D(in_channels, 64, (7, 7, 7), (2, 2, 2), (3, 3, 3))
            self.MaxPool3d_2a_3x3 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.Conv3d_2b_1x1 = Unit3D(64, 64, (1, 1, 1))
            self.Conv3d_2c_3x3 = Unit3D(64, 192, (3, 3, 3), padding=(1, 1, 1))
            self.MaxPool3d_3a_3x3 = nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
            self.Mixed_3b = Inception(192, 64, 96, 128, 16, 32, 32, 32)
            self.Mixed_3c = Inception(256, 128, 128, 192, 32, 96, 64, 64)
            self.MaxPool3d_4a_3x3 = nn.MaxPool3d((3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1))
            self.Mixed_4b = Inception(480, 192, 96, 208, 16, 48, 64, 64)
            self.Mixed_4c = Inception(512, 160, 112, 224, 24, 64, 64, 64)
            self.Mixed_4d = Inception(512, 128, 128, 256, 24, 64, 64, 64)
            self.Mixed_4e = Inception(512, 112, 144, 288, 32, 64, 64, 64)
            self.Mixed_4f = Inception(528, 256, 160, 320, 32, 128, 128, 128)
            self.MaxPool3d_5a_2x2 = nn.MaxPool3d((2, 2, 2), stride=(2, 2, 2))
            self.Mixed_5b = Inception(832, 256, 160, 320, 32, 128, 128, 128)
            self.Mixed_5c = Inception(832, 384, 192, 384, 48, 128, 128, 128)

        def features(self, x):
            x = self.Conv3d_1a_7x7(x)
            x = self.MaxPool3d_2a_3x3(x)
            x = self.Conv3d_2b_1x1(x)
            x = self.Conv3d_2c_3x3(x)
            x = self.MaxPool3d_3a_3x3(x)
            x = self.Mixed_3b(x)
            x = self.Mixed_3c(x)
            x = self.MaxPool3d_4a_3x3(x)
            x = self.Mixed_4b(x)
            x = self.Mixed_4c(x)
            x = self.Mixed_4d(x)
            x = self.Mixed_4e(x)
            x = self.Mixed_4f(x)
            x = self.MaxPool3d_5a_2x2(x)
            x = self.Mixed_5b(x)
            x = self.Mixed_5c(x)
            return x   # (N,1024,T',H',W')

    return InceptionI3d()


def fvd_features_from_dir(frame_paths: Sequence[str], weights: Optional[str],
                          clip_length: int = 16, clips_per_video: int = 6,
                          size: int = 224, device: str = "cpu") -> Dict[str, Any]:
    """I3D 特征抽取。torch 或权重缺失 → MetricUnavailable（不替代、不换算法）。"""
    if _torch is None:
        raise MetricUnavailable("FVD 需要 torch 做 I3D 前向", ["torch"])
    if not weights or not os.path.exists(weights):
        raise MetricUnavailable(
            "FVD 需要 I3D 权重（rgb_imagenet.pt ≈49 MB 或 NVIDIA i3d_torchscript.pt）；"
            "未提供 --i3d-weights 或文件不存在",
            ["I3D weights (rgb_imagenet.pt ≈49MB)"])
    torch = _torch
    model = None
    feats: List["np.ndarray"] = []
    try:
        try:
            model = torch.jit.load(weights, map_location=device).eval()
            scripted = True
        except Exception:  # noqa: BLE001 - 不是 TorchScript，退回内置架构
            model = _build_i3d(torch).to(device).eval()
            sd = torch.load(weights, map_location=device)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            model.load_state_dict(sd, strict=True)
            scripted = False
    except Exception as exc:  # noqa: BLE001
        raise MetricUnavailable(
            f"I3D 权重与内置架构不匹配（strict 加载失败），不出数：{exc}", ["matching I3D ckpt"]) from exc
    idxs = np.linspace(0, max(0, len(frame_paths) - clip_length), clips_per_video, dtype=int)
    with torch.no_grad():
        for start in sorted(set(int(i) for i in idxs)):
            clip = [load_frame(p) for p in frame_paths[start:start + clip_length]]
            arr = np.stack(clip)                                   # (T,H,W,3)
            arr = _resize_uint8(arr.astype(np.uint8), size)         # (T,224,224,3)
            t = torch.from_numpy(arr.transpose(3, 0, 1, 2)[None].astype(np.float32) / 255.0)
            t = (t - 0.5) / 0.5
            if scripted:
                out = model(t.to(device))
            else:
                out = model.features(t.to(device))
            v = out.mean(dim=(2, 3, 4)).reshape(-1)
            feats.append(v.cpu().numpy().astype(np.float64))
    return {"features": np.stack(feats), "n_clips": len(feats), "clip_length": clip_length,
            "size": size, "weights": os.path.basename(weights), "scripted": scripted}


def _resize_uint8(arr: "np.ndarray", size: int) -> "np.ndarray":
    """最近邻缩放 (T,H,W,3) uint8 → (T,size,size,3)（I3D 标准输入 224）。"""
    t, h, w, c = arr.shape
    yi = (np.arange(size) * h / size).astype(int).clip(0, h - 1)
    xi = (np.arange(size) * w / size).astype(int).clip(0, w - 1)
    return arr[:, yi][:, :, xi]


def load_feature_npz(path: str) -> Dict[str, Any]:
    with np.load(path) as z:
        keys = list(z.keys())
        key = "features" if "features" in keys else keys[0]
        f = np.asarray(z[key], dtype=np.float64)
    if f.ndim == 1:
        f = f[None, :]
    return {"features": f, "n_clips": int(f.shape[0]), "dim": int(f.shape[1]), "key": key}


# --- VBench：只做「配对统计 + 保留率」，分数由外部跑出来喂进来 ----------------

VBench_DIMS = ["imaging_quality", "aesthetic_quality", "subject_consistency",
               "background_consistency", "motion_smoothness"]
# temporal_flickering 不用（SPEC §3 G2-1 / R10：我们的 prompt 不是静态场景）


def load_vbench_scores(path: str) -> Dict[str, List[float]]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    out: Dict[str, List[float]] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                out[k] = [float(x) for x in v.values()]
            elif isinstance(v, (list, tuple)):
                out[k] = [float(x) for x in v]
            elif isinstance(v, (int, float)):
                out[k] = [float(v)]
    return out


def vbench_compare(scores_a: Dict[str, List[float]], scores_b: Dict[str, List[float]],
                   dims: Sequence[str] = VBench_DIMS) -> List[Dict[str, Any]]:
    """逐维配对：保留率 = mean(B)/mean(A)、median Δ、Wilcoxon p、MDD（n=配对数）。"""
    rows: List[Dict[str, Any]] = []
    for d in dims:
        a = scores_a.get(d)
        b = scores_b.get(d)
        if not a or not b:
            rows.append({"dim": d, "n": 0, "retention_pct": None, "median_delta": None,
                         "p": None, "mdd": None, "skip": "差该维分数"})
            continue
        n = min(len(a), len(b))
        diffs = [b[i] - a[i] for i in range(n)]
        ma = float(np.mean(a[:n]))
        mb = float(np.mean(b[:n]))
        row = {"dim": d, "n": n,
               "mean_a": ma, "mean_b": mb,
               "retention_pct": 100.0 * mb / ma if abs(ma) > 1e-12 else None,
               "median_delta": float(np.median(diffs)),
               "sigma_delta": float(np.std(diffs, ddof=1)) if n > 1 else None}
        wt = wilcoxon_signed_rank(diffs)
        row["p"] = wt["p"]
        row["wilcoxon"] = wt
        row["mdd"] = mdd_abs(n, row["sigma_delta"]) if row["sigma_delta"] is not None else None
        rows.append(row)
    return rows


# =============================================================================
# 7. 指标行 / 判定
# =============================================================================

V_PASS, V_FAIL, V_REVIEW = "PASS", "FAIL", "REVIEW"
V_SKIP, V_INFO, V_UNCAL = "SKIP", "INFO", "UNCALIBRATED"
V_NO_SEAM = "NO_SEAM"

# 阈值表（每行都必须带来源等级；E 级必须被 nulltest 实测替换后才可对外）
THRESH: Dict[str, Tuple[str, str, str]] = {
    # key: (阈值表达式, 等级, 一句解释)
    "seam_ratio": ("B/A ≤ 1.00（不得变差）", "E / 算子 A(GIBM)",
                   "方向判据，无自由参数；GBIM 算子见 Wu&Yuen 1997 DOI 10.1109/97.641398"),
    "seam_delta": ("|GBIM(B)−GBIM(A)| > null_p95(ΔGBIM) 才算确有变化", "E", "需 nulltest 标定"),
    "psnr_oracle": ("PSNR(B,oracle) ≥ PSNR(A,oracle)", "E", "单调方向判据，无需常数"),
    "ssim_oracle": ("SSIM(B,oracle) ≥ SSIM(A,oracle)", "E", "同上，辅助"),
    "focus": ("0.95 ≤ B/A ≤ 1.15（双向锐度留存门禁）", "A / 算子 ICPR 2000 / 判据 E",
              "Laplacian 方差比双向门禁：既防模糊（<95%），也防 16 px 网格马赛克异常过锐（>115%）"),
    "grid16_veto": ("max(gx, gy) ≤ 1.45 且 Δgrid16 ≤ +0.15（相对参考）", "E / 实测标定",
                    "基于洁净基线参考区间 (1.14–1.30) 标定；16 px 周期网格伪影一票否决"),
    "media_spec_480p": ("864×480 / 107 帧 / 24 fps / h264 x264 crf=23.0 / AAC 32 kHz 2ch", "E / 修订媒体规格",
                        "硬断言锁死编码规格；体积（洁净参考 0.618–0.733 MB）与 v:0 bit_rate（0.965–1.172 Mbps）为洁净区间观测项"),
    "flk": ("FLK ≤ 1.05 且 |FLK−1| > null_p95", "E", "0.05 是初值，须由 nulltest 替换"),
    "psnr_review": ("PSNR(A,B) < 33.0 dB → 人工复核（不作首判）", "E",
                    "33 dB = 我们实测区间 33.1–36.1 的下沿"),
    "ssim_record": ("记录用（median / min）", "—", "不作首判"),
    "lpips_record": ("记录 + 棘轮（mean / median）", "—", "LPIPS 只记不判（quant 模式）"),
    "fvd": ("ΔFVD > 50 → 人工复核；≤50 不能据此说无差异", "A",
            "FVD 原论文 §4.3.1 arXiv:1812.01717"),
    "audio_bytes": ("MD5 一致 → 音频路径未被触及（PASS）", "E", "最强判据"),
    "audio_psnr": ("波形 PSNR ≥ 30 dB", "E", "PSNR 惯例分档下沿"),
    "audio_cos": ("1/3 倍频程能量余弦 ≥ 0.99", "E", "初值，须标定"),
    "vbench_ret": ("保留率 ≥ 99.0%（5 维均值）", "A/B",
                   "99% 规则借自 MLPerf v6.0；不能借 69.7752 这个数"),
    "vbench_dim": ("median Δ < −MDD 且 p<0.05 → 需复核", "E", "MDD 由实测 σ_Δ 算"),
    "dpsnr": ("ΔPSNR ≥ −2.0 dB PASS；−3.0~−2.0 CONDITIONAL；< −3.0 FAIL", "A/B",
              "LightVAE −1.80 / Flash-VAED −2.79 / LeanVAE <0.3"),
    "dlpips": ("ΔLPIPS ≤ +0.030", "A/B", "LightVAE +0.029 / Flash-VAED +0.0095"),
    "alive_lap": ("0 < Laplacian 方差(B) < 3× median(A)", "E", "防纯色/纯噪声"),
    "alive_stats": ("每通道 |Δmean|/|mean| < 10% 且 |Δstd|/std < 10%", "E",
                    "防 latent 分布漂移（Flash-VAED 记录的失败模式）"),
    "fvd_samples": ("< 256 clips 有噪声（NVIDIA 官方）；2048+ 才可发布", "A/B", "132 clips 必须注明"),
}


@dataclass
class Row:
    id: str
    role: str                 # main / aux / blocker / info
    unit: str = ""
    val_a: Any = None
    val_b: Any = None
    delta: Any = None
    ratio: Any = None
    null_p95: Any = None
    threshold: str = ""
    level: str = ""
    verdict: str = V_INFO
    impl: str = ""
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "value": self.val_b if self.val_b is not None else self.val_a,
                "value_a": self.val_a, "value_b": self.val_b, "delta": self.delta,
                "ratio": self.ratio, "unit": self.unit, "null_p95": self.null_p95,
                "threshold": self.threshold, "threshold_level": self.level,
                "verdict": self.verdict, "role": self.role, "impl": self.impl,
                "note": self.note}


def _f(x: Any, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, float):
        if x != x:
            return "nan"
        if x == float("inf"):
            return "inf"
        if x == float("-inf"):
            return "-inf"
        return f"{x:.{nd}g}" if abs(x) < 1e-3 and x else f"{x:.{nd}f}"
    if isinstance(x, (list, tuple)):
        return ", ".join(_f(v, nd) for v in x)
    return str(x)


def judge(rows: Sequence[Row], blockers: Sequence[Row], n_prompts: int,
          force_conditional: Sequence[str] = ()) -> Tuple[str, int]:
    """SPEC §3 判定合成规则 + 退出码。"""
    if any(r.verdict == V_FAIL for r in blockers):
        return "FAIL", 1
    mains = [r for r in rows if r.role == "main"]
    if any(r.verdict == V_FAIL for r in mains):
        return "FAIL", 1
    evaluated = [r for r in mains if r.verdict != V_SKIP]
    if not evaluated:
        return "INCONCLUSIVE", 3
    if any(r.verdict == V_SKIP for r in mains) or force_conditional:
        return "CONDITIONAL", 0
    if any(r.verdict in (V_REVIEW, V_UNCAL) for r in evaluated):
        return "CONDITIONAL", 0
    if all(r.verdict == V_PASS for r in evaluated):
        return "PASS", 0
    return "CONDITIONAL", 0


# =============================================================================
# 8. 并行（fork 继承帧数组，COW 零拷贝；aarch64 192 核可吃满）
# =============================================================================

_G: Dict[str, Any] = {"A": None, "B": None, "O": None,
                      "grid_x": [], "grid_y": [], "hb": 2, "hb_wide": 8}
_JOBS = 1


def _w_psnr_ab(i: int) -> float:
    return psnr_frame(_G["A"][i], _G["B"][i])


def _w_ssim_ab(i: int) -> float:
    return ssim_frame(_G["A"][i], _G["B"][i])


def _w_msssim_ab(i: int) -> float:
    return msssim_frame(_G["A"][i], _G["B"][i])


def _w_psnr_oracle(i: int) -> Tuple[float, float]:
    o = _G["O"][i]
    return psnr_frame(_G["A"][i], o), psnr_frame(_G["B"][i], o)


def _w_ssim_oracle(i: int) -> Tuple[float, float]:
    o = _G["O"][i]
    return ssim_frame(_G["A"][i], o), ssim_frame(_G["B"][i], o)


def _w_lap(i: int) -> Tuple[float, float]:
    return laplacian_var(gray_luma(_G["A"][i])), laplacian_var(gray_luma(_G["B"][i]))


def _w_grid16(i: int) -> Tuple[float, float, float, float]:
    ax, ay = grid16_frame(_G["A"][i])
    bx, by = grid16_frame(_G["B"][i])
    return ax, ay, bx, by


def _w_gbim(i: int) -> Dict[str, float]:
    ga, gb = gray_luma(_G["A"][i]), gray_luma(_G["B"][i])
    hb, hw = _G["hb"], _G["hb_wide"]
    out = {"a_x": gbim(ga, _G["grid_x"], hb, "x"), "b_x": gbim(gb, _G["grid_x"], hb, "x"),
           "a_y": gbim(ga, _G["grid_y"], hb, "y"), "b_y": gbim(gb, _G["grid_y"], hb, "y")}
    if hw > hb:
        out.update({"a_x_w": gbim(ga, _G["grid_x"], hw, "x"),
                    "b_x_w": gbim(gb, _G["grid_x"], hw, "x"),
                    "a_y_w": gbim(ga, _G["grid_y"], hw, "y"),
                    "b_y_w": gbim(gb, _G["grid_y"], hw, "y")})
    return out


def _w_diff(i: int) -> float:
    """第 i 帧的 |B−A| 逐帧差（诊断量，DIFF 探针）。"""
    return float(np.abs(_G["A"][i] - _G["B"][i]).mean())


def pmap(fn: Callable[[int], Any], n: int, jobs: int) -> List[Any]:
    if n <= 0:
        return []
    if jobs <= 1 or n < 4:
        return [fn(i) for i in range(n)]
    try:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=min(jobs, n)) as pool:
            return pool.map(fn, range(n), chunksize=max(1, n // (jobs * 4)))
    except Exception:  # noqa: BLE001 - fork 不可用（非 Linux/受限）时串行
        return [fn(i) for i in range(n)]


# =============================================================================
# 9. 分析核心（三种 mode 共用；先算一次 series，再按 mode 组织判定行）
# =============================================================================


def load_prompts(path: Optional[str]) -> Tuple[List[str], Optional[int]]:
    """prompt 清单：['p1',...] 或 {'prompts':[...], 'frames_per_video':107}。"""
    if not path:
        return [], None
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    fpv = None
    if isinstance(raw, dict):
        fpv = raw.get("frames_per_video") or raw.get("fpv")
        items = raw.get("prompts") or raw.get("items") or []
    else:
        items = raw
    ids: List[str] = []
    if isinstance(items, dict):
        ids = [str(k) for k in items.keys()]
        if fpv is None:
            first = next(iter(items.values()), None)
            if isinstance(first, (list, tuple)):
                fpv = len(first)
    else:
        for i, it in enumerate(items):
            if isinstance(it, dict):
                ids.append(str(it.get("id") or it.get("prompt_id") or it.get("name") or i))
            else:
                ids.append(str(it)[:40] if it else str(i))
    return ids, (int(fpv) if fpv else None)


def prompt_groups(n_frames: int, n_prompts: int, fpv: Optional[int]) -> Optional[List[List[int]]]:
    """把平铺的帧号切成逐 prompt 的连续块；切不整齐就返回 None（不做假分组）。"""
    if n_prompts and n_prompts > 0:
        if fpv and fpv * n_prompts <= n_frames:
            return [list(range(i * fpv, (i + 1) * fpv)) for i in range(n_prompts)]
        if n_frames % n_prompts == 0:
            k = n_frames // n_prompts
            return [list(range(i * k, (i + 1) * k)) for i in range(n_prompts)]
    return None


def _nanmed(vals: Sequence[float]) -> float:
    """中位数（保留 inf 语义：某帧 PSNR=inf 表示逐位一致，不能被悄悄丢掉）。"""
    v = [x for x in vals if x is not None and not (x != x)]
    if not v:
        return float("nan")
    return float(np.median(v))


def _stats(vals: Sequence[float]) -> Dict[str, Any]:
    v = np.asarray([x for x in vals if x is not None and not (x != x)], dtype=np.float64)
    if v.size == 0:
        return {"n": 0, "median": None, "mean": None, "min": None, "p10": None, "max": None}
    inf = bool(np.isinf(v).any())
    finite = v[np.isfinite(v)]
    out: Dict[str, Any] = {"n": int(v.size)}
    # median 用全量（inf 视为 +inf，故 [inf,10,12] 的中位数是 12，[inf,inf] 是 inf）；
    # mean/min/p10 只在有限值上算，inf 的帧数单独报 inf_count
    out["median"] = float(np.median(v)) if v.size else None
    out["mean"] = float(np.mean(finite)) if finite.size else (float("inf") if inf else None)
    out["min"] = float(np.min(finite)) if finite.size else (float("inf") if inf else None)
    out["max"] = float(np.max(finite)) if finite.size else (float("inf") if inf else None)
    out["p10"] = float(np.percentile(finite, 10)) if finite.size else None
    out["inf_count"] = int(np.isinf(v).sum())
    return out


def _ratio(num: Optional[float], den: Optional[float], eps: float = 1e-12) -> Optional[float]:
    if num is None or den is None:
        return None
    if num != num or den != den:
        return None
    if abs(den) < eps:
        return None
    if den == float("inf"):
        return None
    return float(num) / float(den)


@dataclass
class Ctx:
    mode: str
    a_dir: str
    b_dir: str
    o_dir: Optional[str] = None
    case_id: str = "case"
    frames_a: List[Any] = field(default_factory=list)
    frames_b: List[Any] = field(default_factory=list)
    frames_o: List[Any] = field(default_factory=list)
    geoms: Dict[str, SeamGeom] = field(default_factory=dict)
    eval_geom: Optional[SeamGeom] = None
    grid_x: List[int] = field(default_factory=list)
    grid_y: List[int] = field(default_factory=list)
    half_band: int = 2
    prompt_ids: List[str] = field(default_factory=list)
    groups: Optional[List[List[int]]] = None
    fpv: Optional[int] = None
    n_prompts: Optional[int] = None
    series: Dict[str, Any] = field(default_factory=dict)
    stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    timings: Dict[str, float] = field(default_factory=dict)
    audio: Optional[Dict[str, Any]] = None
    lpips: Optional[Dict[str, Any]] = None
    fvd: Optional[Dict[str, Any]] = None
    vbench: Optional[List[Dict[str, Any]]] = None
    skips: List[Dict[str, str]] = field(default_factory=list)
    yellow: List[str] = field(default_factory=list)
    null: Optional[Dict[str, Any]] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    ms_ssim: bool = False
    mp4_a: Optional[str] = None
    mp4_b: Optional[str] = None
    media_spec: Optional[Dict[str, Any]] = None

    @property
    def n_frames(self) -> int:
        return len(self.frames_a)

    @property
    def resolution(self) -> Tuple[int, int]:
        if not self.frames_a:
            return (0, 0)
        return int(self.frames_a[0].shape[1]), int(self.frames_a[0].shape[0])

    def units(self) -> Tuple[int, str]:
        if self.groups:
            return len(self.groups), "prompt"
        return self.n_frames, "帧（非独立单位，仅参考）"


def _env_err(msg: str) -> str:
    return f"[qgate] 输入/环境错误：{msg}"


def build_context(args) -> Ctx:
    t0 = time.time()
    mode = args.mode
    ctx = Ctx(mode=mode, a_dir=args.a, b_dir=args.b, o_dir=getattr(args, "oracle", None),
              case_id=getattr(args, "case_id", None) or os.path.basename(
                  os.path.abspath(getattr(args, "out", "case"))),
              half_band=getattr(args, "seam_half_band", 2))
    ctx.meta = _read_meta(getattr(args, "meta", None))
    ctx.frames_a = load_sequence(args.a, getattr(args, "max_frames", None))
    ctx.frames_b = load_sequence(args.b, getattr(args, "max_frames", None))
    if ctx.o_dir:
        ctx.frames_o = load_sequence(ctx.o_dir, getattr(args, "max_frames", None))
    if len(ctx.frames_a) != len(ctx.frames_b):
        raise SystemExit(_env_err(f"两臂帧数不一致：A={len(ctx.frames_a)} B={len(ctx.frames_b)}"))
    if ctx.o_dir and len(ctx.frames_o) != len(ctx.frames_a):
        raise SystemExit(_env_err(f"oracle 帧数不一致：A={len(ctx.frames_a)} O={len(ctx.frames_o)}"))
    sa = {f.shape for f in ctx.frames_a}
    sb = {f.shape for f in ctx.frames_b}
    if len(sa) > 1 or len(sb) > 1 or sa != sb:
        raise SystemExit(_env_err(f"帧分辨率不一致：A={sa} B={sb}（配对比较的前提是逐帧同形）"))
    # 接缝几何：A 臂 = tile_size_a，B 臂 = tile_size_b（tile 模式默认 256→512）
    h, w = ctx.frames_a[0].shape[0], ctx.frames_a[0].shape[1]
    sg = (ctx.meta.get("seam_geom") or {}) if ctx.meta else {}
    ov = int(getattr(args, "overlap_min", None) or sg.get("overlap_min") or 64)
    vr = int(getattr(args, "vae_ratio", None) or sg.get("vae_ratio") or 16)
    ta = int(getattr(args, "tile_size_a", None) or sg.get("tile_size") or
             (256 if mode == "tile" else 256))
    tb = int(getattr(args, "tile_size_b", None) or ta)
    dump_x = sg.get("seam_x")
    dump_y = sg.get("seam_y")
    ctx.geoms["A"] = seam_geometry(w, h, ta, ov, vr)
    ctx.geoms["B"] = seam_geometry(w, h, tb, ov, vr)
    if dump_x or dump_y:
        # SPEC §1.2：判据以 VAE 侧 dump 为准；复算只做交叉校验（漂移必须显性）
        recomputed = ctx.geoms["A"]
        if list(dump_x or []) != list(recomputed.seam_x) or list(dump_y or []) != list(recomputed.seam_y):
            ctx.yellow.append(
                "seam 几何漂移：meta.json dump="
                f"x{list(dump_x or [])}/y{list(dump_y or [])} ≠ 复算 x{recomputed.seam_x}/y{recomputed.seam_y}；"
                "判据按 dump 执行（SPEC §1.2），但复刻已与源码漂移，必须人工核对 split_tiles()。")
        ctx.geoms["A"] = seam_geometry(w, h, ta, ov, vr, seam_x=dump_x, seam_y=dump_y,
                                       source="dump(meta.seam_geom)")
    # 评估网格：tile 模式默认取两臂接缝的并集（同一套 mask 才可比价），其它模式取 A
    grid_mode = getattr(args, "seam_grid", None) or "union"
    gx = sorted(set(ctx.geoms["A"].seam_x) | (set(ctx.geoms["B"].seam_x) if grid_mode == "union" else set()))
    gy = sorted(set(ctx.geoms["A"].seam_y) | (set(ctx.geoms["B"].seam_y) if grid_mode == "union" else set()))
    if grid_mode == "b":
        gx, gy = list(ctx.geoms["B"].seam_x), list(ctx.geoms["B"].seam_y)
    ctx.grid_x, ctx.grid_y = gx, gy
    ctx.timings["load_frames_s"] = time.time() - t0
    # prompts
    ctx.prompt_ids, fpv = load_prompts(getattr(args, "prompts", None))
    ctx.fpv = fpv or ctx.meta.get("frames_per_video")
    ctx.n_prompts = len(ctx.prompt_ids) or ctx.meta.get("n_prompts")
    ctx.groups = prompt_groups(ctx.n_frames, ctx.n_prompts or 0, ctx.fpv)
    ctx.null = _read_null(getattr(args, "null", None))
    ctx.ms_ssim = bool(getattr(args, "ms_ssim", False))
    ctx.mp4_a = getattr(args, "mp4_a", None)
    ctx.mp4_b = getattr(args, "mp4_b", None)
    if ctx.mp4_b:
        try:
            ms: Dict[str, Any] = {"b": inspect_mp4_spec(ctx.mp4_b)}
            if ctx.mp4_a:
                ms["a"] = inspect_mp4_spec(ctx.mp4_a)
            ctx.media_spec = ms
        except Exception as exc:
            ctx.media_spec = {"error": str(exc), "b": {"path": ctx.mp4_b, "hard_spec_pass": False, "hard_spec_fails": [str(exc)]}}
    return ctx


def _read_meta(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(_env_err(f"--meta 读取失败：{exc}")) from exc


def _read_null(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(_env_err(f"--null 读取失败：{exc}")) from exc


def null_p95(ctx: Ctx, metric: str) -> Optional[float]:
    if not ctx.null:
        return None
    pm = (ctx.null.get("nulltest") or ctx.null).get("per_metric") or {}
    node = pm.get(metric) or {}
    val = node.get("null_p95")
    return float(val) if isinstance(val, (int, float)) else None


def compute_series(ctx: Ctx, args) -> None:
    """跑一遍逐帧指标，写进 ctx.series；每个 stage 记时。"""
    global _JOBS
    _JOBS = int(getattr(args, "jobs", 1) or 1)
    _G["A"], _G["B"], _G["O"] = ctx.frames_a, ctx.frames_b, (ctx.frames_o or None)
    _G["grid_x"], _G["grid_y"] = ctx.grid_x, ctx.grid_y
    _G["hb"], _G["hb_wide"] = ctx.half_band, _wide_band(ctx)
    n = ctx.n_frames
    no_ssim = bool(getattr(args, "no_ssim", False))
    force_ssim = bool(getattr(args, "ssim", False))
    do_ssim_ab = (ctx.mode in ("quant", "decoder") or force_ssim) and not no_ssim
    # tile 模式默认不算 SSIM（G1-3 只是辅助；0.19 s/帧 @864×480 会吃掉 S1 预算），--ssim 可开
    do_ssim_o = bool(ctx.frames_o) and (ctx.mode in ("quant", "decoder") or force_ssim) and not no_ssim
    jobs = _JOBS

    t = time.time()
    ctx.series["psnr_ab"] = pmap(_w_psnr_ab, n, jobs)
    ctx.timings["psnr_ab_s"] = time.time() - t

    t = time.time()
    laps = pmap(_w_lap, n, jobs)
    ctx.series["lap_a"] = [v[0] for v in laps]
    ctx.series["lap_b"] = [v[1] for v in laps]
    ctx.timings["focus_laplacian_s"] = time.time() - t

    t = time.time()
    g16 = pmap(_w_grid16, n, jobs)
    ctx.series["grid16_a_x"] = [v[0] for v in g16]
    ctx.series["grid16_a_y"] = [v[1] for v in g16]
    ctx.series["grid16_b_x"] = [v[2] for v in g16]
    ctx.series["grid16_b_y"] = [v[3] for v in g16]
    ctx.timings["grid16_s"] = time.time() - t

    t = time.time()
    gb = pmap(_w_gbim, n, jobs)
    for k in ("a_x", "b_x", "a_y", "b_y", "a_x_w", "b_x_w", "a_y_w", "b_y_w"):
        if gb and k in gb[0]:
            ctx.series["gbim_" + k] = [row[k] for row in gb]
    ctx.timings["seam_gbim_s"] = time.time() - t

    t = time.time()
    ctx.series["flk_a"] = flk_series(ctx.frames_a)
    ctx.series["flk_b"] = flk_series(ctx.frames_b)
    ctx.series["diff_ab"] = pmap(_w_diff, n, jobs)
    ctx.timings["flk_diff_s"] = time.time() - t

    if do_ssim_ab:
        t = time.time()
        ctx.series["ssim_ab"] = pmap(_w_ssim_ab, n, jobs)
        ctx.timings["ssim_ab_s"] = time.time() - t
    if ctx.ms_ssim:
        t = time.time()
        ctx.series["msssim_ab"] = pmap(_w_msssim_ab, n, jobs)
        ctx.timings["msssim_ab_s"] = time.time() - t
    if ctx.frames_o:
        t = time.time()
        po = pmap(_w_psnr_oracle, n, jobs)
        ctx.series["psnr_oracle_a"] = [v[0] for v in po]
        ctx.series["psnr_oracle_b"] = [v[1] for v in po]
        ctx.timings["psnr_oracle_s"] = time.time() - t
        if do_ssim_o:
            t = time.time()
            so = pmap(_w_ssim_oracle, n, jobs)
            ctx.series["ssim_oracle_a"] = [v[0] for v in so]
            ctx.series["ssim_oracle_b"] = [v[1] for v in so]
            ctx.timings["ssim_oracle_s"] = time.time() - t
    for k, v in list(ctx.series.items()):
        if isinstance(v, list) and v and isinstance(v[0], float):
            ctx.stats[k] = _stats(v)


# =============================================================================
# 10. 可选 stage（音频 / LPIPS / FVD / VBench）：缺依赖 → SKIP + 缺什么
# =============================================================================


def run_optional_stages(ctx: Ctx, args) -> None:
    if getattr(args, "wav_a", None) and getattr(args, "wav_b", None):
        t = time.time()
        ctx.audio = compare_audio(args.wav_a, args.wav_b)
        ctx.timings["audio_s"] = time.time() - t
    elif getattr(args, "wav_a", None) or getattr(args, "wav_b", None):
        ctx.skips.append({"id": "audio", "missing": "需要同时给 --wav-a 与 --wav-b",
                          "hint": "只给了一条音频无法配对比较"})

    want_lpips = ctx.mode in ("quant", "decoder") and not getattr(args, "no_lpips", False)
    if want_lpips:
        t = time.time()
        net = getattr(args, "lpips_net", None) or "squeeze"
        try:
            res = {"ab": lpips_series(ctx.frames_a, ctx.frames_b, net=net)}
            if ctx.frames_o:
                res["ao"] = lpips_series(ctx.frames_a, ctx.frames_o, net=net)
                res["bo"] = lpips_series(ctx.frames_b, ctx.frames_o, net=net)
            ctx.lpips = res
        except MetricUnavailable as exc:
            ctx.skips.append({"id": "lpips", "missing": ", ".join(exc.missing) or exc.reason,
                              "hint": exc.reason})
        ctx.timings["lpips_s"] = time.time() - t
    else:
        ctx.skips.append({"id": "lpips", "missing": "本 mode 不判定 LPIPS",
                          "hint": "mode=qant/decoder 时才跑；或加了 --no-lpips"})

    # FVD
    want_fvd = ctx.mode in ("quant", "decoder")
    if want_fvd:
        t = time.time()
        try:
            fa = None
            if getattr(args, "fvd_features_a", None) and getattr(args, "fvd_features_b", None):
                fa = load_feature_npz(args.fvd_features_a)
                fb = load_feature_npz(args.fvd_features_b)
                meta = {"n_clips": min(fa["n_clips"], fb["n_clips"]),
                        "source": "precomputed features", "clip_length": None}
            else:
                w = getattr(args, "i3d_weights", None)
                pa = list_frames(ctx.a_dir)
                pb = list_frames(ctx.b_dir)
                fa = fvd_features_from_dir(pa, w, clips_per_video=getattr(args, "clips_per_video", 6))
                fb = fvd_features_from_dir(pb, w, clips_per_video=getattr(args, "clips_per_video", 6))
                meta = {"n_clips": min(fa["n_clips"], fb["n_clips"]),
                        "source": f"I3D({fa['weights']})", "clip_length": fa["clip_length"]}
            ctx.fvd = {"value": frechet_distance(fa["features"], fb["features"],
                                                 pca_dim=getattr(args, "pca_dim", 64)),
                       **meta}
        except MetricUnavailable as exc:
            ctx.skips.append({"id": "fvd", "missing": ", ".join(exc.missing) or exc.reason,
                              "hint": exc.reason})
        ctx.timings["fvd_s"] = time.time() - t

    if getattr(args, "vbench_a", None) and getattr(args, "vbench_b", None):
        t = time.time()
        try:
            ctx.vbench = vbench_compare(load_vbench_scores(args.vbench_a),
                                        load_vbench_scores(args.vbench_b))
        except Exception as exc:  # noqa: BLE001
            ctx.skips.append({"id": "vbench", "missing": "分数文件无法解析",
                              "hint": str(exc)})
        ctx.timings["vbench_stats_s"] = time.time() - t
    elif ctx.mode in ("quant", "decoder"):
        ctx.skips.append({
            "id": "vbench", "missing": "VBench 权重（1.69 GB）+ vbench/open_clip 包",
            "hint": ("本机与目标机都没有装（SURVEY §9.1）。已实现的替代路径：用 --vbench-a/-b "
                     "喂外部跑出的逐维逐 prompt 分数，本次只做保留率+配对显著性算术。")})


# =============================================================================
# 11. 逐门（G1/G2/G3）指标行
# =============================================================================


def _unit_medians(ctx: Ctx, series: Sequence[float]) -> List[float]:
    if not series:
        return []
    if ctx.groups:
        out = []
        for g in ctx.groups:
            out.append(_nanmed([series[i] for i in g if i < len(series)]))
        return out
    return [float(x) for x in series if x is not None and not (x != x)]


def _paired(ctx: Ctx, sa: Sequence[float], sb: Sequence[float]) -> Dict[str, Any]:
    """配对统计：单位 = prompt（无分组则退化为帧，标注非独立）。"""
    ua = _unit_medians(ctx, sa)
    ub = _unit_medians(ctx, sb)
    n = min(len(ua), len(ub))
    if n == 0:
        return {"n": 0}
    diffs = [ub[i] - ua[i] for i in range(n)]
    finite = [d for d in diffs if d == d and abs(d) != float("inf")]
    sigma = float(np.std(finite, ddof=1)) if len(finite) > 1 else None
    wt = wilcoxon_signed_rank(finite)
    return {"n": n, "median_delta": float(np.median(finite)) if finite else None,
            "mean_delta": float(np.mean(finite)) if finite else None,
            "sigma_delta": sigma, "mdd": mdd_abs(n, sigma) if sigma else None,
            "p": wt.get("p"), "wilcoxon": wt,
            "units": "prompt" if ctx.groups else "帧（非独立单位，仅参考）"}


def _wide_band(ctx: Ctx) -> int:
    """带宽容差对照：窄带（判据）vs 宽带（敏感性检查，覆盖整个 overlap 羽化区）。"""
    return max(8, ctx.half_band * 4)


def _y_bar(ctx: Ctx) -> List[str]:
    out = list(ctx.yellow)
    n, kind = ctx.units()
    if n < 95:
        out.append(f"n={n}（单位={kind}）< 95：本报告所有「PASS」一律读作「**未检出差异**」"
                   "（措辞纪律，SPEC §0 P3）——它只表示统计上没看出差别，不等于两臂等价")
    if kind != "prompt":
        out.append("未提供逐 prompt 分组：统计单位退化为帧，帧之间不独立 → 配对检验的 p 值偏乐观，仅作参考")
    if not ctx.frames_o:
        out.append("无 oracle（oracle_kind=none）： G1-2/G1-3（vs oracle）已跳过，不做静默降级")
    if not ctx.null:
        out.append("未提供 --null：null_p95 全部为空，凡『是否确有变化』的判断一律标 UNCALIBRATED")
    return out


def rows_tile(ctx: Ctx) -> List[Row]:
    rows: List[Row] = []
    for axis, grid in (("x", ctx.grid_x), ("y", ctx.grid_y)):
        sa = ctx.series.get(f"gbim_a_{axis}", [])
        sb = ctx.series.get(f"gbim_b_{axis}", [])
        th, lvl, why = THRESH["seam_ratio"]
        if not grid:
            rows.append(Row(id=f"seam_gbim_ratio_{axis}", role="info", unit="ratio",
                            threshold=th, level=lvl, verdict=V_NO_SEAM, impl="qgate.gbim",
                            note=f"两臂在 {axis} 向都没有接缝（tile_size ≥ 该向长度），本项不适用"))
            continue
        va, vb = _nanmed(sa), _nanmed(sb)
        if va != va and vb != vb:
            rows.append(Row(id=f"seam_gbim_ratio_{axis}", role="main", unit="ratio",
                            threshold=th, level=lvl, verdict=V_REVIEW, impl="qgate.gbim",
                            note="两个方向都取不到值（内部分母≈0，画面近乎平坦），无法判定"))
            continue
        ratio = _ratio(vb, va)
        worst_a = max([x for x in sa if x == x], default=None)
        worst_b = max([x for x in sb if x == x], default=None)
        n_p95 = null_p95(ctx, f"seam_gbim_{axis}")
        delta = (vb - va) if (va == va and vb == vb) else None
        if ratio is None:
            verdict, note = V_REVIEW, "A 臂 GBIM≈0，比值无定义（改用绝对值比较）"
        elif ratio <= 1.00:
            verdict, note = V_PASS, "方向判据：B 不超过 A（接缝未变差）"
        else:
            verdict, note = V_FAIL, f"方向判据违反：B/A={ratio:.4f} > 1.00"
        if n_p95 is not None and delta is not None:
            if abs(delta) > n_p95:
                note += f"；ΔGBIM={delta:+.4f} 已超 null_p95={n_p95:.4f}（确有变化）"
            else:
                note += f"；ΔGBIM={delta:+.4f} 落在 null_p95={n_p95:.4f} 内（未检出变化）"
        elif delta is not None:
            note += "；缺 null band → 变化与否未标定（UNCALIBRATED）"
        rows.append(Row(id=f"seam_gbim_ratio_{axis}", role="main", unit="ratio", val_a=va,
                        val_b=vb, ratio=ratio, delta=delta, null_p95=n_p95, threshold=th,
                        level=lvl, verdict=verdict, impl="qgate.gbim (GBIM, IEEE SPL 1997)",
                        note=note + f"；逐帧最差 B={_f(worst_b)} / A={_f(worst_a)}；评估网格={grid}"))
    for axis in ("x", "y"):
        sa, sb = ctx.series.get(f"gbim_a_{axis}_w"), ctx.series.get(f"gbim_b_{axis}_w")
        if sa and sb:
            va, vb = _nanmed(sa), _nanmed(sb)
            rows.append(Row(id=f"seam_gbim_ratio_{axis}_wide", role="info", unit="ratio",
                            val_a=va, val_b=vb, ratio=_ratio(vb, va),
                            threshold="不判定（带宽容差对照）", level="—", verdict=V_INFO,
                            impl="qgate.gbim",
                            note=(f"同网格、半宽 ±{_wide_band(ctx)} px（把 overlap 羽化区一起算进来："
                                  f"x overlap {ctx.geoms['A'].x_overlaps}、" if axis == "x" else
                                  f"同网格、半宽 ±{_wide_band(ctx)} px（把 overlap 羽化区一起算进来："
                                  f"y overlap {ctx.geoms['A'].y_overlaps}、")
                                 + "与窄带结论方向一致才可信"))
    # 主：vs oracle
    if ctx.frames_o:
        pa, pb = ctx.series.get("psnr_oracle_a", []), ctx.series.get("psnr_oracle_b", [])
        va, vb = _nanmed(pa), _nanmed(pb)
        pr = _paired(ctx, pa, pb)
        th, lvl, _ = THRESH["psnr_oracle"]
        verdict = V_PASS if (vb == vb and va == va and vb >= va) else (
            V_REVIEW if (vb != vb or va != va) else V_FAIL)
        note = ""
        if va == float("inf") and vb == float("inf"):
            note = "两臂与 oracle 都逐位一致（PSNR=inf）→ 未检出差异；"
        elif va == float("inf") and vb == vb:
            note = f"A 臂与 oracle 逐位一致（inf），B 臂只有 {vb:.2f} dB → B 相对 oracle 有偏离；"
        elif vb == float("inf"):
            note = "B 臂与 oracle 逐位一致（inf）→ B 在该口径下无可测偏离；"
        if pr.get("median_delta") is not None:
            note = (f"配对 Δ(单位={pr['n']} {pr['units']})={pr['median_delta']:+.4f} dB；"
                    f"MDD={_f(pr.get('mdd'), 3)} dB；p={_f(pr.get('p'), 3)}")
            if abs(pr["median_delta"]) < (pr.get("mdd") or 0):
                note += "；|Δ|<MDD → 未检出差异"
        rows.append(Row(id="psnr_oracle", role="main", unit="dB", val_a=va, val_b=vb,
                        delta=(vb - va) if (va == va and vb == vb) else None,
                        null_p95=null_p95(ctx, "psnr_oracle"), threshold=th, level=lvl,
                        verdict=verdict, impl="qgate.psnr_frame", note=note,
                        ))
        if ctx.series.get("ssim_oracle_a"):
            sa_, sb_ = ctx.series["ssim_oracle_a"], ctx.series["ssim_oracle_b"]
            va2, vb2 = _nanmed(sa_), _nanmed(sb_)
            rows.append(Row(id="ssim_oracle", role="aux", unit="1", val_a=va2, val_b=vb2,
                            delta=(vb2 - va2), threshold=THRESH["ssim_oracle"][0],
                            level=THRESH["ssim_oracle"][1],
                            verdict=V_PASS if vb2 >= va2 else V_FAIL,
                            impl="qgate.ssim_frame",
                            note="辅助：方向与 psnr_oracle 一致才算「更好」"))
    else:
        rows.append(Row(id="psnr_oracle", role="main", unit="dB", threshold=THRESH["psnr_oracle"][0],
                        level=THRESH["psnr_oracle"][1], verdict=V_SKIP, impl="qgate.psnr_frame",
                        note="无 oracle：按 SPEC §3 G1 的降级路径只保留接缝专项（G1-1）"))
    # 解释项：focus variance
    rows.append(_focus_row(ctx))
    # 辅助：FLK
    if ctx.series.get("flk_a") and ctx.series.get("flk_b"):
        fa, fb = _nanmed(ctx.series["flk_a"]), _nanmed(ctx.series["flk_b"])
        r = _ratio(fb, fa)
        n95 = null_p95(ctx, "flk")
        th, lvl, _ = THRESH["flk"]
        if r is None:
            v, note = V_INFO, "FLK 分母≈0（静态画面）"
        elif r <= 1.05:
            v = V_PASS
            note = "FLK ≤ 1.05"
            note += ("；|FLK−1| 超 null band（确有变化）" if (n95 is not None and abs(r - 1) > n95)
                     else "；|FLK−1| 未超 null band（未检出变化）" if n95 is not None
                     else "；缺 null band（未标定）")
        else:
            v, note = V_FAIL, f"FLK={r:.4f} > 1.05"
        rows.append(Row(id="flk_ratio", role="aux", unit="ratio", val_a=fa, val_b=fb, ratio=r,
                        null_p95=n95, threshold=th, level=lvl, verdict=v,
                        impl="qgate.flk_series（VBench temporal_flickering 的配对版）", note=note))
    # 诊断量 DIFF
    if ctx.series.get("diff_ab"):
        d = ctx.series["diff_ab"]
        worst = int(np.nanargmax(np.asarray(d, dtype=np.float64))) if d else -1
        rows.append(Row(id="diff_diag", role="info", unit="0-255", val_b=_nanmed(d),
                        verdict=V_INFO, impl="qgate._w_diff",
                        note=f"逐帧 mean|A−B| 中位数；最差帧 #{worst}（仅用于定位哪一帧炸了，不判）"))
    if ctx.vbench:
        iq = next((r for r in ctx.vbench if r["dim"] == "imaging_quality"), None)
        if iq and iq.get("median_delta") is not None:
            rows.append(Row(id="vbench_imaging_delta", role="aux", unit="score",
                            delta=iq["median_delta"], threshold=THRESH["vbench_dim"][0],
                            level=THRESH["vbench_dim"][1], verdict=V_INFO,
                            impl="qgate.vbench_compare", note=f"n={iq['n']}, p={_f(iq.get('p'),3)}"))
    return rows


def _focus_row(ctx: Ctx) -> Row:
    la, lb = _nanmed(ctx.series.get("lap_a", [])), _nanmed(ctx.series.get("lap_b", []))
    r = _ratio(lb, la)
    th, lvl, why = THRESH["focus"]
    note = why
    if ctx.series.get("psnr_oracle_a") and r is not None:
        d = _nanmed(ctx.series["psnr_oracle_b"]) - _nanmed(ctx.series["psnr_oracle_a"])
        if r > 1.0 and d >= 0:
            note += "；G1-2 通过且 HF>1 → 判为细节恢复（好）"
        elif r > 1.0 and d < 0:
            note += "；G1-2 未通过且 HF>1 → 判为振铃/伪细节（坏）"
        elif r <= 1.0 and d >= 0:
            note += "；G1-2 通过且 HF≤1 → 无锐度代价"
        else:
            note += "；G1-2 未通过且 HF≤1 → 变糊且更偏离 oracle"
    verdict = V_INFO
    if ctx.mode in ("decoder", "quant") and r is not None:
        if r < 0.95:
            verdict = V_FAIL
            note += f"；B/A={r*100:.2f}% < 95%（触发防模糊下限拦截）"
        elif r > 1.15:
            verdict = V_FAIL
            note += f"；B/A={r*100:.2f}% > 115%（触发高频马赛克/过锐上限拦截）"
        else:
            verdict = V_PASS
            note += f"；B/A={r*100:.2f}% 落在双向安全区间 [95%, 115%]"
    elif r is not None:
        note += "；tile 模式结合 oracle 方向判读"
    return Row(id="focus_variance_ratio", role="info", unit="ratio", val_a=la, val_b=lb,
               ratio=r, threshold=th, level=lvl, verdict=verdict,
               impl="qgate.laplacian_var（双向锐度门禁, ICPR 2000）", note=note)


def _lpips_row(ctx: Ctx, key: str = "ab", role: str = "aux") -> Row:
    if not ctx.lpips or key not in ctx.lpips:
        return Row(id=f"lpips_{key}", role=role, unit="dist",
                   threshold=THRESH["lpips_record"][0], level="—", verdict=V_SKIP,
                   impl="qgate.lpips_series", note="缺 torch/lpips 依赖或未启用")
    st = _stats(ctx.lpips[key]["values"])
    return Row(id=f"lpips_{key}", role=role, unit="dist", val_b=st["median"],
               delta=None, threshold=THRESH["lpips_record"][0], level="—", verdict=V_INFO,
               impl=ctx.lpips[key].get("impl", "qgate.lpips_series"),
               note=f"median={_f(st['median'])} mean={_f(st['mean'])} max={_f(st['max'])} "
                    f"(n={st['n']})；net={ctx.lpips[key].get('net')} version={ctx.lpips[key].get('version')}")


def _vbench_rows(ctx: Ctx) -> List[Row]:
    rows: List[Row] = []
    if not ctx.vbench:
        rows.append(Row(id="vbench_retention", role="main" if ctx.mode in ("quant", "decoder") else "aux",
                        unit="%", threshold=THRESH["vbench_ret"][0], level=THRESH["vbench_ret"][1],
                        verdict=V_SKIP, impl="qgate.vbench_compare",
                        note="缺 VBench 权重（1.69 GB）+ open_clip；用 --vbench-a/-b 喂外部分数可启用"))
        return rows
    ok = [r for r in ctx.vbench if r.get("retention_pct") is not None]
    if not ok:
        rows.append(Row(id="vbench_retention", role="main", verdict=V_SKIP, unit="%",
                        threshold=THRESH["vbench_ret"][0], level=THRESH["vbench_ret"][1],
                        impl="qgate.vbench_compare", note="各维分数都缺失"))
        return rows
    overall = float(np.mean([r["retention_pct"] for r in ok]))
    th, lvl, _ = THRESH["vbench_ret"]
    if overall >= 99.0:
        v = V_PASS
    elif overall >= 95.0:
        v = V_REVIEW
    else:
        v = V_FAIL
    dim_notes = []
    for r in ok:
        flag = ""
        if r.get("median_delta") is not None and r.get("mdd") is not None:
            if r["median_delta"] < -abs(r["mdd"]) and (r.get("p") or 1) < 0.05:
                flag = " ← 显著下降(需复核)"
        dim_notes.append(f"{r['dim']}: ret={r['retention_pct']:.2f}% Δmed={_f(r['median_delta'],3)} "
                         f"p={_f(r.get('p'),3)} n={r['n']}{flag}")
        if flag:
            v = V_REVIEW if v == V_PASS else v
    rows.append(Row(id="vbench_retention", role="main", unit="%", val_b=overall,
                    threshold=th, level=lvl, verdict=v, impl="qgate.vbench_compare",
                    note="5 维均值保留率；" + " | ".join(dim_notes)
                         + "；temporal_flickering 不用（SPEC R10）"))
    return rows


def _audio_row(ctx: Ctx) -> Row:
    th_p, lvl_p, _ = THRESH["audio_psnr"]
    th_c = THRESH["audio_cos"][0]
    a = ctx.audio
    if a is None:
        return Row(id="audio", role="main", unit="—",
                   threshold=f"{th_p} 且 {th_c}", level=lvl_p, verdict=V_SKIP,
                   impl="qgate.compare_audio", note="未提供 --wav-a/--wav-b")
    if a.get("error"):
        return Row(id="audio", role="main", unit="—", threshold=f"{th_p} 且 {th_c}",
                   level=lvl_p, verdict=V_SKIP, impl="qgate.compare_audio",
                   note=f"降级：{a['error']}")
    if a["identical_bytes"]:
        return Row(id="audio", role="main", unit="bits", val_a=a["md5_a"][:12], val_b=a["md5_b"][:12],
                   threshold=THRESH["audio_bytes"][0], level=THRESH["audio_bytes"][1],
                   verdict=V_PASS, impl="qgate.compare_audio",
                   note="MD5 逐字节一致 → 音频路径未被触及（最强判据）")
    ps, cs = a.get("psnr_db"), a.get("cos_bands")
    ok_p = ps is not None and (ps == float("inf") or ps >= 30.0)
    ok_c = cs is not None and cs >= 0.99
    verdict = V_PASS if (ok_p and ok_c) else V_FAIL
    note = (f"MD5 不同；波形 PSNR={_f(ps,3)} dB；1/3 倍频程余弦={_f(cs,4)}；"
            f"对齐 lag={a.get('lag_samples')} 样本 ({_f(a.get('lag_ms'),2)} ms)；"
            f"通道={a.get('nch', '—')}；peak={a.get('peak')}")
    note += "；逐位不一致即说明加密/量化动到了音频路径" if verdict == V_FAIL else ""
    return Row(id="audio", role="main", unit="—", val_b=ps, delta=cs,
               threshold=f"{th_p} 且 {th_c}", level=lvl_p, verdict=verdict,
               impl="qgate.compare_audio (wave+numpy.fft)", note=note)


def rows_quant(ctx: Ctx) -> List[Row]:
    rows: List[Row] = []
    if ctx.series.get("psnr_ab"):
        st = _stats(ctx.series["psnr_ab"])
        th, lvl, _ = THRESH["psnr_review"]
        v = V_PASS
        note = f"median={_f(st['median'])} dB p10={_f(st['p10'])} min={_f(st['min'])} (n={st['n']})"
        if st["median"] is not None and st["median"] < 33.0:
            v = V_REVIEW
            note += "；< 33.0 dB → 触发人工复核（不作首判）"
        if st.get("inf_count"):
            note += f"；{st['inf_count']} 帧逐位一致(PSNR=inf)"
        rows.append(Row(id="psnr_ab", role="aux", unit="dB", val_b=st["median"],
                        threshold=th, level=lvl, verdict=v, impl="qgate.psnr_frame", note=note))
    if ctx.series.get("ssim_ab"):
        st = _stats(ctx.series["ssim_ab"])
        rows.append(Row(id="ssim_ab", role="aux", unit="1", val_b=st["median"],
                        delta=st["min"], threshold=THRESH["ssim_record"][0], level="—",
                        verdict=V_INFO, impl="qgate.ssim_frame",
                        note=f"median={_f(st['median'])} min={_f(st['min'])} (n={st['n']})"))
    if ctx.ms_ssim and ctx.series.get("msssim_ab"):
        st = _stats(ctx.series["msssim_ab"])
        rows.append(Row(id="msssim_ab", role="info", unit="1", val_b=st["median"],
                        threshold="记录用", level="A(Wang 2003)", verdict=V_INFO,
                        impl="qgate.msssim_frame", note=f"median={_f(st['median'])}"))
    rows.append(_lpips_row(ctx, "ab", "aux"))
    rows.append(_fvd_row(ctx))
    rows.append(_audio_row(ctx))
    rows.extend(_vbench_rows(ctx))
    return rows


def _fvd_row(ctx: Ctx) -> Row:
    th, lvl, why = THRESH["fvd"]
    if not ctx.fvd:
        sk = next((s for s in ctx.skips if s["id"] == "fvd"), None)
        return Row(id="fvd", role="aux", unit="FVD", threshold=th, level=lvl, verdict=V_SKIP,
                   impl="qgate.frechet_distance + I3D", note=(sk or {}).get("hint", "未计算"))
    v = ctx.fvd["value"]
    n = ctx.fvd.get("n_clips")
    note = f"n_clips={n} clip_length={ctx.fvd.get('clip_length')} 来源={ctx.fvd.get('source')}"
    if n is not None and n < 256:
        note += "；<256 clips 低于 NVIDIA 噪声线，数值不可对外（只作单向报警）"
    verdict = V_REVIEW if v > 50.0 else V_PASS
    if v <= 50.0:
        note += "；ΔFVD ≤ 50 不能据此写「无差异」，只能写「未检出可感知差异」"
    return Row(id="fvd", role="aux", unit="FVD", val_b=v, threshold=th, level=lvl,
               verdict=verdict, impl="qgate.frechet_distance (arXiv:1812.01717 Eq.2)", note=note)


def rows_decoder(ctx: Ctx) -> List[Row]:
    rows: List[Row] = []
    # G3-A ΔPSNR(vs 原视频)
    th, lvl, _ = THRESH["dpsnr"]
    if ctx.frames_o and ctx.series.get("psnr_oracle_a"):
        va = _nanmed(ctx.series["psnr_oracle_a"])
        vb = _nanmed(ctx.series["psnr_oracle_b"])
        d = vb - va if (va == va and vb == vb) else None
        if d is None:
            v = V_REVIEW
        elif d >= -2.0:
            v = V_PASS
        elif d >= -3.0:
            v = V_REVIEW
        else:
            v = V_FAIL
        pr = _paired(ctx, ctx.series["psnr_oracle_a"], ctx.series["psnr_oracle_b"])
        rows.append(Row(id="dpsnr", role="main", unit="dB", val_a=va, val_b=vb, delta=d,
                        threshold=th, level=lvl, verdict=v, impl="qgate.psnr_frame",
                        note=(f"ΔPSNR = PSNR(B,orig) − PSNR(A,orig)；MDD={_f(pr.get('mdd'),3)} dB "
                              f"n={pr.get('n')} p={_f(pr.get('p'),3)}")))
    else:
        rows.append(Row(id="dpsnr", role="main", unit="dB", threshold=th, level=lvl,
                        verdict=V_SKIP, impl="qgate.psnr_frame",
                        note="G3-A 需要 oracle（原始视频帧）；未提供 --oracle"))
    # G3-B ΔLPIPS
    th2, lvl2, _ = THRESH["dlpips"]
    if ctx.lpips and "ao" in ctx.lpips and "bo" in ctx.lpips:
        la = _stats(ctx.lpips["ao"]["values"])
        lb = _stats(ctx.lpips["bo"]["values"])
        d = (lb["mean"] - la["mean"]) if (la["mean"] is not None and lb["mean"] is not None) else None
        v = V_PASS if (d is not None and d <= 0.030) else (V_REVIEW if d is None else V_FAIL)
        rows.append(Row(id="dlpips", role="main", unit="dist", val_a=la["mean"], val_b=lb["mean"],
                        delta=d, threshold=th2, level=lvl2, verdict=v, impl="qgate.lpips_series",
                        note=f"ΔLPIPS = LPIPS(B,orig) − LPIPS(A,orig)；A={_f(la['mean'])} B={_f(lb['mean'])}"))
    else:
        rows.append(Row(id="dlpips", role="main", unit="dist", threshold=th2, level=lvl2,
                        verdict=V_SKIP, impl="qgate.lpips_series",
                        note="G3-B 需要 lpips+torch 且需要 oracle"))
    # G3-C 管线存活（阻断项）→ 由 blockers 生成，这里给解释值
    rows.append(_focus_row(ctx))
    rows.extend(rows_quant(ctx))
    if ctx.meta.get("timing"):
        tm = ctx.meta["timing"]
        va_ = tm.get("vae_A_s")
        vb_ = tm.get("vae_B_s")
        if va_ and vb_:
            ratio = float(va_) / float(vb_)
            dev = abs(ratio - 2.603) / 2.603 * 100.0
            rows.append(Row(id="speedup_vae", role="info", unit="x", val_b=ratio,
                            threshold="实测 2.603×，偏差 >5% 需解释", level="E",
                            verdict=V_REVIEW if dev > 5.0 else V_INFO, impl="meta.timing",
                            note=f"T_vae_A/T_vae_B={ratio:.3f}×，与 2.603× 偏差 {dev:.2f}%；"
                                 f"分母口径须写清（是否含 merge / 音频解码）"))
    return rows


def build_blockers(ctx: Ctx) -> List[Row]:
    rows: List[Row] = []
    # 帧数/分辨率一致（输入契约本身就是阻断项）
    rows.append(Row(id="pipeline_inputs", role="blocker", unit="—",
                    threshold="两臂帧数/分辨率一致", level="E",
                    verdict=V_PASS if len(ctx.frames_a) == len(ctx.frames_b) else V_FAIL,
                    impl="qgate.build_context",
                    note=f"n_frames={ctx.n_frames} 分辨率={ctx.resolution}"))
    if ctx.mode == "decoder":
        la, lb = _nanmed(ctx.series.get("lap_a", [])), _nanmed(ctx.series.get("lap_b", []))
        th, lvl, _ = THRESH["alive_lap"]
        ok = bool(lb == lb and la == la and lb > 0 and lb < 3.0 * la)
        rows.append(Row(id="pipeline_alive_laplacian", role="blocker", unit="var",
                        val_a=la, val_b=lb, ratio=_ratio(lb, la), threshold=th, level=lvl,
                        verdict=V_PASS if ok else V_FAIL, impl="qgate.laplacian_var",
                        note="(1) 解码输出非纯色/非纯噪声"))
        # 逐通道 mean/std 相对偏差 < 10%
        a = np.stack(ctx.frames_a)
        b = np.stack(ctx.frames_b)
        worst_mean, worst_std = 0.0, 0.0
        detail = []
        for c in range(a.shape[-1]):
            ma, mb = float(a[..., c].mean()), float(b[..., c].mean())
            sa_, sb_ = float(a[..., c].std()), float(b[..., c].std())
            rm = abs(mb - ma) / (abs(ma) + 1e-6)
            rs = abs(sb_ - sa_) / (sa_ + 1e-6)
            worst_mean, worst_std = max(worst_mean, rm), max(worst_std, rs)
            detail.append(f"c{c}: Δmean={rm*100:.2f}% Δstd={rs*100:.2f}%")
        th2, lvl2, _ = THRESH["alive_stats"]
        ok2 = worst_mean < 0.10 and worst_std < 0.10
        rows.append(Row(id="pipeline_alive_stats", role="blocker", unit="rel",
                        val_b=max(worst_mean, worst_std), threshold=th2, level=lvl2,
                        verdict=V_PASS if ok2 else V_FAIL, impl="qgate.build_blockers",
                        note="(2) 像素统计偏移；" + "；".join(detail)
                             + "；(3) 抽 5 帧人工检视见报告第 8 节"))
    if ctx.mode == "quant":
        st = _stats(ctx.series.get("psnr_ab", []))
        rows.append(Row(id="bitwise_reproducibility", role="blocker", unit="—",
                        threshold="A vs A′ 必须先复现 PSNR=inf", level="E", verdict=V_INFO,
                        impl="—",
                        note=("本项无法由 A/B 两臂推出：必须在 GPU 侧先跑两次 A（同 seed）确认 "
                              f"PSNR=inf。本次 A/B 的 inf 帧数={st.get('inf_count', 0)}"
                              "（非 0 说明两臂在该帧逐位一致）")))
    # ---- 16 px 周期网格一票否决项（grid16_periodic_veto）----
    if ctx.series.get("grid16_b_x") and ctx.series.get("grid16_b_y"):
        ax = float(np.nanmean(ctx.series["grid16_a_x"]))
        ay = float(np.nanmean(ctx.series["grid16_a_y"]))
        bx = float(np.nanmean(ctx.series["grid16_b_x"]))
        by = float(np.nanmean(ctx.series["grid16_b_y"]))
        max_a = max(ax, ay)
        max_b = max(bx, by)
        delta_max = max(bx - ax, by - ay)
        th_g, lvl_g, _ = THRESH["grid16_veto"]
        ok_g = bool(max_b == max_b and max_b <= 1.45 and (delta_max != delta_max or delta_max <= 0.15))
        rows.append(Row(
            id="grid16_periodic_veto", role="blocker", unit="ratio",
            val_a=max_a, val_b=max_b, delta=delta_max, ratio=_ratio(max_b, max_a),
            threshold=th_g, level=lvl_g, verdict=V_PASS if ok_g else V_FAIL,
            impl="qgate.grid16_frame",
            note=(f"A mean=[{ax:.4f}, {ay:.4f}] → B mean=[{bx:.4f}, {by:.4f}] "
                  f"(max_B={max_b:.4f}, Δmax={delta_max:+.4f})；"
                  + ("通过 16 px 网格一票否决" if ok_g else "命中 16 px 周期网格马赛克拦截")),
        ))
    # ---- 双向锐度留存一票否决项（sharpness_bidir_veto：防模糊 <95% & 防马赛克过锐 >115%）----
    if ctx.mode in ("decoder", "quant") and ctx.series.get("lap_a") and ctx.series.get("lap_b"):
        la_m = float(np.nanmean(ctx.series["lap_a"]))
        lb_m = float(np.nanmean(ctx.series["lap_b"]))
        r_m = _ratio(lb_m, la_m)
        th_s, lvl_s, _ = THRESH["focus"]
        ok_s = bool(r_m is not None and 0.95 <= r_m <= 1.15)
        reason_s = (
            f"mean_Lap B/A={r_m*100:.2f}% 落在 [95%, 115%] 双向安全区"
            if (r_m is not None and ok_s)
            else (f"mean_Lap B/A={r_m*100:.2f}% {'< 95%（模糊拦截）' if (r_m is not None and r_m < 0.95) else '> 115%（高频马赛克过锐拦截）'}"
                  if r_m is not None else "Laplacian 不可计算")
        )
        rows.append(Row(
            id="sharpness_bidir_veto", role="blocker", unit="ratio",
            val_a=la_m, val_b=lb_m, ratio=r_m,
            threshold=th_s, level=lvl_s, verdict=V_PASS if ok_s else V_FAIL,
            impl="qgate.laplacian_var (bidirectional)",
            note=reason_s,
        ))
    # ---- 修订后 480P 媒体规格硬断言 + 洁净体积/码率观测项（提供 --mp4-b 时启用）----
    if ctx.media_spec and "b" in ctx.media_spec:
        mb = ctx.media_spec["b"]
        th_m, lvl_m, _ = THRESH["media_spec_480p"]
        ok_m = bool(mb.get("hard_spec_pass"))
        rows.append(Row(
            id="media_spec_480p", role="blocker", unit="—",
            val_b=f"{mb.get('res')} / {mb.get('frames')}f / {mb.get('fps')} / crf={mb.get('x264_crf')} / {mb.get('a_codec')} {mb.get('a_rate')}Hz {mb.get('a_ch')}ch",
            threshold=th_m, level=lvl_m, verdict=V_PASS if ok_m else V_FAIL,
            impl="qgate.inspect_mp4_spec (ffprobe+x264_sei)",
            note=("硬断言全项 PASS" if ok_m else "FAIL: " + ", ".join(mb.get("hard_spec_fails", []))),
        ))
        rows.append(Row(
            id="media_clean_size_obs", role="info", unit="MB / Mbps",
            val_a=(f"{ctx.media_spec['a'].get('size_mb_dec')} MB / v:0 {ctx.media_spec['a'].get('v_br_mbps')} Mbps"
                   if "a" in ctx.media_spec else None),
            val_b=f"{mb.get('size_mb_dec')} MB / v:0 {mb.get('v_br_mbps')} Mbps",
            threshold="洁净观测项（标准交付参考 0.618–0.733 MB / v:0 0.965–1.172 Mbps；旧 1.4–2.0 MB 马赛克规则已废除）",
            level="E / 观测", verdict=V_INFO,
            impl="qgate.inspect_mp4_spec (v:0 bit_rate)",
            note="仅作洁净区间趋势观测",
        ))
    return rows


# =============================================================================
# 12. 报告输出（markdown / json / csv）
# =============================================================================

_BANNED_WORDING = [
    ("无差异", "未检出差异"), ("没有差异", "未检出差异"), ("毫无差异", "未检出差异"),
    ("质量不变", "未检出差异"), ("无劣化", "未检出差异"), ("没有劣化", "未检出差异"),
    ("无退化", "未检出差异"), ("无衰减", "未检出差异"), ("质量相同", "未检出差异"),
]
_VERDICT_ZH = {V_PASS: "PASS", V_FAIL: "FAIL", V_REVIEW: "需复核", V_SKIP: "未检出/SKIP",
               V_INFO: "只报不判", V_UNCAL: "未标定", V_NO_SEAM: "不适用"}


def sanitize_wording(text: str, n_units: int, units_kind: str) -> str:
    """n<95 时禁止「无差异/质量不变/无劣化」这类绝对措辞（SPEC §0 P3）。"""
    if units_kind == "prompt" and n_units >= 95:
        return text
    out = text
    for bad, good in _BANNED_WORDING:
        out = out.replace(bad, good)
    return out


def _row_table(rows: Sequence[Row], title: str) -> str:
    if not rows:
        return f"### {title}\n\n（无）\n"
    head = ("| 指标 | 值 A | 值 B | Δ | 比值 | null_p95 | 阈值 | 来源等级 | 判定 | 实现 | 备注 |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [f"### {title}\n", head]
    for r in rows:
        cells = [f"`{r.id}`", _f(r.val_a), _f(r.val_b), _f(r.delta), _f(r.ratio),
                 _f(r.null_p95), r.threshold, r.level,
                 f"**{_VERDICT_ZH.get(r.verdict, r.verdict)}**", r.impl,
                 sanitize_wording(r.note or "", 0, "frame")]
        cells = [str(c).replace("|", "\\|").replace("\n", " ") for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build_report(ctx: Ctx, rows: Sequence[Row], blockers: Sequence[Row], verdict: str,
                 exit_code: int, cmd: str, args) -> Dict[str, Any]:
    n_units, units_kind = ctx.units()
    coeff = mdd_coeff(n_units)
    # 用逐帧 PSNR(A,B) 的 σ_Δ 给出绝对 MDD（dB），比只给系数更可操作
    abs_mdd = None
    if ctx.series.get("psnr_ab"):
        vals = [x for x in ctx.series["psnr_ab"] if x == x and abs(x) != float("inf")]
        if len(vals) > 2:
            abs_mdd = mdd_coeff(n_units) * float(np.std(vals, ddof=1))
    paired = []
    if ctx.series.get("psnr_oracle_a"):
        pr = _paired(ctx, ctx.series["psnr_oracle_a"], ctx.series["psnr_oracle_b"])
        paired.append({"metric": "psnr_oracle", **{k: v for k, v in pr.items() if k != "wilcoxon"},
                       "p_wilcoxon": pr.get("p"), "n": pr.get("n"),
                       "verdict": "SIGNIFICANT_CHANGE" if (
                           pr.get("median_delta") is not None and pr.get("mdd") is not None
                           and abs(pr["median_delta"]) > pr["mdd"] and (pr.get("p") or 1) < 0.05)
                       else "未检出差异"})
    for r in ctx.vbench or []:
        if r.get("median_delta") is None:
            continue
        sig = (r.get("mdd") is not None and abs(r["median_delta"]) > abs(r["mdd"])
               and (r.get("p") or 1) < 0.05)
        paired.append({"metric": f"vbench.{r['dim']}", "median_delta": r["median_delta"],
                       "mdd_22": r.get("mdd"), "p_wilcoxon": r.get("p"), "n": r["n"],
                       "verdict": ("SIGNIFICANT_DROP" if sig and r["median_delta"] < 0 else
                                   "SIGNIFICANT_RISE" if sig else "未检出差异")})
    objs = {
        "case_id": ctx.case_id, "kind": ctx.mode, "verdict": verdict, "exit_code": exit_code,
        "qgate_version": QGATE_VERSION, "spec": SPEC_VERSION,
        "n_prompts": ctx.n_prompts, "n_units": n_units, "units_kind": units_kind,
        "n_frames": ctx.n_frames, "resolution": list(ctx.resolution),
        "mdd": {"coefficient": coeff, "formula": "MDD = t(0.975,n-1)·σ_Δ/√n",
                "n": n_units, "abs_psnr_db": abs_mdd,
                "note": (f"本结论的 MDD = {coeff:.3f}·σ_Δ" +
                         (f"（σ_Δ 取逐帧 PSNR(A,B) → {abs_mdd:.3f} dB）" if abs_mdd else "") +
                         f"；小于该值的差异本批次无法判定。n={n_units} <95，故所有结论一律写"
                         "「未检出差异」")},
        "nulltest": {"done": bool(ctx.null), "source": getattr(args, "null", None),
                     "per_metric": ((ctx.null or {}).get("nulltest") or ctx.null or {}).get("per_metric", {})},
        "metrics": [r.as_dict() for r in rows],
        "blockers": [r.as_dict() for r in blockers],
        "paired_tests": paired,
        "skips": ctx.skips,
        "yellow": _y_bar(ctx),
        "geoms": {k: g.as_dict() for k, g in ctx.geoms.items()},
        "eval_grid": {"x": ctx.grid_x, "y": ctx.grid_y, "half_band": ctx.half_band,
                      "mode": getattr(args, "seam_grid", None) or "union",
                      "wide_band": _wide_band(ctx)},
        "timings_s": ctx.timings,
        "timing_total_s": sum(v for k, v in ctx.timings.items()
                              if k.endswith("_s") and k != "total_wall_s"),
        "audio": ctx.audio, "fvd": ctx.fvd, "media_spec": ctx.media_spec,
        "deps": DEP_STATUS,
        "repro": cmd,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    return objs


def render_markdown(rep: Dict[str, Any], rows: Sequence[Row], blockers: Sequence[Row],
                    ctx: Ctx) -> str:
    n_units, units_kind = rep["n_units"], rep["units_kind"]
    L: List[str] = []
    L.append(f"# 质量闸门报告 — `{rep['case_id']}`\n")
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append(f"| case_id | `{rep['case_id']}` |")
    L.append(f"| kind | `{rep['kind']}` |")
    L.append(f"| **verdict** | **{rep['verdict']}**（退出码 {rep['exit_code']}） |")
    L.append(f"| n_prompts | {rep['n_prompts'] if rep['n_prompts'] is not None else '—'}"
             f"（统计单位 n={n_units}，{units_kind}） |")
    L.append(f"| nulltest_done | {rep['nulltest']['done']} |\n")
    mdd = rep["mdd"]
    L.append(f"> **MDD**：{mdd['formula']}；n={mdd['n']} → 系数 **{mdd['coefficient']:.3f}·σ_Δ**"
             + (f"，本批 σ_Δ 取逐帧 PSNR(A,B) → **{mdd['abs_psnr_db']:.3f} dB**"
                if mdd['abs_psnr_db'] else "")
             + f"。小于该值的差异本批次无法判定。\n")
    if n_units < 95:
        L.append(f"> **措辞纪律**：n={n_units} < 95 → 凡 PASS 一律读作「**未检出差异**」"
                 f"（统计功效不足，不等于两臂等价）。要判 0.2σ 级差异必须上 n=95"
                 f"（预期 MDD={mdd_coeff(95):.3f}·σ_Δ）。\n")
    for y in rep["yellow"]:
        L.append(f"> ⚠️ {y}\n")
    L.append(f"> 帧：{rep['n_frames']} 帧 × {rep['resolution'][0]}×{rep['resolution'][1]}；"
             f"接缝评估网格 x={rep['eval_grid']['x']} y={rep['eval_grid']['y']}"
             f"（{rep['eval_grid']['mode']}，半带宽 ±{rep['eval_grid']['half_band']} px）\n")
    L.append(_row_table([r for r in rows if r.role == "main"], "1. 主判据"))
    L.append(_row_table([r for r in rows if r.role == "aux"], "2. 辅助指标"))
    L.append(_row_table([r for r in blockers], "3. 阻断项（一票否决）"))
    L.append(_row_table([r for r in rows if r.role == "info"], "4. 解释项 / 诊断量（不判定）"))
    # SKIP / 降级
    L.append("\n### 5. 未实现 / 降级（缺什么）\n")
    if rep["skips"]:
        L.append("| 指标 | 缺什么 | 说明 |")
        L.append("|---|---|---|")
        for s in rep["skips"]:
            L.append(f"| `{s['id']}` | {s['missing']} | {s.get('hint','')} |")
    else:
        L.append("（无）")
    # 逐 prompt 明细
    L.append("\n### 6. 逐 prompt 明细\n")
    if ctx.groups:
        hdr = ["#"] + [f"prompt {i}" for i in range(len(ctx.groups))][:len(ctx.groups)]
        keys = [("psnr_ab", "PSNR(A,B) dB"), ("gbim_b_x", "GBIM_x(B)"), ("lap_b", "Laplacian(B)")]
        L.append("| 指标 | " + " | ".join(f"P{i}" for i in range(len(ctx.groups))) + " |")
        L.append("|---" * (len(ctx.groups) + 1) + "|")
        for key, label in keys:
            vals = ctx.series.get(key)
            if not vals:
                continue
            cells = [f"{_nanmed([vals[i] for i in g if i < len(vals)]):.3f}" for g in ctx.groups]
            L.append(f"| {label} | " + " | ".join(cells) + " |")
        if rep["n_prompts"] and len(ctx.groups) == rep["n_prompts"] and ctx.prompt_ids:
            L.append("\nprompt 顺序：`" + "`, `".join(ctx.prompt_ids) + "`\n")
    else:
        L.append("（无逐 prompt 分组：未给 --prompts 或帧数不能被 prompt 数整除；"
                 "统计单位退化为帧，非独立单位）")
    # 抽帧人工检视
    L.append("\n### 7. 人工检视抽样（G3-C 第 3 步）\n")
    idxs = sorted({0, ctx.n_frames // 4, ctx.n_frames // 2, (3 * ctx.n_frames) // 4,
                   ctx.n_frames - 1}) if ctx.n_frames else []
    try:
        bpaths = list_frames(ctx.b_dir)
        apaths = list_frames(ctx.a_dir)
    except SystemExit:
        bpaths, apaths = [], []
    L.append("| # | A | B |")
    L.append("|---|---|---|")
    for i in idxs:
        L.append(f"| {i} | `{os.path.basename(apaths[i]) if i < len(apaths) else '—'}` | "
                 f"`{os.path.basename(bpaths[i]) if i < len(bpaths) else '—'}` |")
    # 耗时
    L.append("\n### 8. 耗时（本机实测，CPU）\n")
    L.append("| stage | 秒 |")
    L.append("|---|---|")
    for k, v in rep["timings_s"].items():
        L.append(f"| {k} | {v:.3f} |")
    L.append(f"| **各 stage 合计** | **{rep['timing_total_s']:.3f}** |")
    L.append(f"| **整条命令 wall time** | **{rep['timings_s'].get('total_wall_s', 0):.3f}** |")
    # 接缝几何
    L.append("\n### 9. 接缝几何（split_tiles 复算 / dump）\n")
    L.append(geometry_report(ctx.geoms))
    L.append("\n### 10. 复现命令\n")
    L.append("```bash\n" + rep["repro"] + "\n```\n")
    L.append(f"\n依赖状态：`" +
             "` `".join(f"{k}={'有' if v['present'] else '缺'}" for k, v in rep["deps"].items()) + "`\n")
    return "\n".join(L) + "\n"


def write_reports(rep: Dict[str, Any], md: str, out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    p_json = os.path.join(out_dir, "report.json")
    p_md = os.path.join(out_dir, "report.md")
    p_csv = os.path.join(out_dir, "report.csv")
    with open(p_json, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)
    with open(p_md, "w", encoding="utf-8") as fh:
        fh.write(md)
    with open(p_csv, "w", encoding="utf-8") as fh:
        cols = ["id", "role", "value_a", "value_b", "delta", "ratio", "unit", "null_p95",
                "threshold", "threshold_level", "verdict", "impl", "note"]
        fh.write(",".join(cols) + "\n")
        for sec in ("metrics", "blockers"):
            for m in rep[sec]:
                vals = [str(m.get(c, "")) for c in cols]
                fh.write(",".join('"' + v.replace('"', '""') + '"' for v in vals) + "\n")
    return {"json": p_json, "md": p_md, "csv": p_csv}


# =============================================================================
# 13. 子命令实现
# =============================================================================


def _repro_cmd(args) -> str:
    """按参数重建可复现命令行（不依赖 sys.argv，故在 selftest 里也正确）。"""
    def fmt(k: str, v: Any) -> Optional[str]:
        if v is None or v is False or v == []:
            return None
        if v is True:
            return f"--{k.replace('_', '-')}"
        return f"--{k.replace('_', '-')} {v}"
    order = ["mode", "a", "b", "oracle", "wav_a", "wav_b", "mp4_a", "mp4_b", "prompts", "meta", "null",
             "case_id", "jobs", "seam_half_band", "seam_grid", "tile_size_a", "tile_size_b",
             "overlap_min", "vae_ratio", "max_frames", "no_ssim", "ssim", "ms_ssim",
             "no_lpips", "lpips_net", "i3d_weights", "fvd_features_a", "fvd_features_b",
             "clips_per_video", "pca_dim", "vbench_a", "vbench_b", "require_null", "out"]
    parts = ["qgate run"]
    seen = set()
    for k in order:
        if hasattr(args, k):
            f = fmt(k, getattr(args, k))
            if f:
                parts.append(f)
            seen.add(k)
    return " ".join(parts)


def cmd_run(args) -> int:
    _require_numpy()
    if getattr(args, "require_null", False) and not getattr(args, "null", None):
        raise SystemExit(_env_err("--require-null 已开启但没有 --null：没有噪声带就没有阈值（SPEC §7）"))
    t0 = time.time()
    ctx = build_context(args)
    compute_series(ctx, args)
    run_optional_stages(ctx, args)
    if ctx.mode == "tile":
        rows = rows_tile(ctx)
    elif ctx.mode == "quant":
        rows = rows_quant(ctx)
    else:
        rows = rows_decoder(ctx)
    blockers = build_blockers(ctx)
    force = []
    if ctx.mode == "tile" and not ctx.frames_o:
        force.append("no_oracle")
    verdict, code = judge(rows, blockers, ctx.n_prompts or 0, force)
    cmd = _repro_cmd(args)
    rep = build_report(ctx, rows, blockers, verdict, code, cmd, args)
    rep["timings_s"]["total_wall_s"] = time.time() - t0
    md = render_markdown(rep, rows, blockers, ctx)
    paths = write_reports(rep, md, args.out)
    # 控制台摘要（stderr 免得污染 stdout）
    n_units, kind = ctx.units()
    sys.stderr.write(
        f"[qgate] {ctx.case_id} mode={ctx.mode} verdict={verdict} exit={code} "
        f"n={n_units}({kind}) MDD={mdd_coeff(n_units):.3f}σ  "
        f"wall={rep['timings_s']['total_wall_s']:.2f}s\n")
    for r in list(blockers) + list(rows):
        if r.role in ("main", "blocker") or r.id == "media_clean_size_obs":
            sys.stderr.write(f"    {r.id:26s} {_VERDICT_ZH.get(r.verdict, r.verdict):10s} "
                             f"a={_f(r.val_a)} b={_f(r.val_b)} ratio={_f(r.ratio)}\n")
    for s in ctx.skips:
        sys.stderr.write(f"    SKIP {s['id']}: {s['missing']}\n")
    sys.stderr.write(f"[qgate] 报告：{paths['md']} / {paths['json']} / {paths['csv']}\n")
    return code


def cmd_nulltest(args) -> int:
    """零假设标定：同一配置两次解码（A vs A′）→ 每个指标的噪声带 null_p95。"""
    _require_numpy()
    ns = argparse.Namespace(**vars(args))
    ns.b = args.a2
    ns.mode = args.mode
    ns.case_id = args.case_id or "nulltest"
    ctx = build_context(ns)
    compute_series(ctx, ns)
    R = int(args.repeat or 5)
    per: Dict[str, Any] = {}
    s = ctx.series

    def _band(key: str, values: Sequence[float], signed: Sequence[float]) -> None:
        # inf 的差（inf−inf=nan）与 ±inf 都进不了分位数，先剔掉再算
        vals = [abs(v) for v in values if v == v and abs(v) != float("inf")]
        signed = [v for v in signed if v == v and abs(v) != float("inf")]
        if not vals:
            per[key] = {"null_p95": None, "n": 0, "note": "无有效值"}
            return
        per[key] = {"null_p95": bootstrap_p95(vals, R),
                    "p95_raw": float(np.percentile(vals, 95)),
                    "median_abs": float(np.median(vals)),
                    "bias": float(np.mean([x for x in signed if x == x])) if signed else None,
                    "n": len(vals), "repeat": R,
                    "method": "帧 bootstrap p95（静态帧重复计算等价，故用 bootstrap 近似 R 次重跑）"}

    for axis in ("x", "y"):
        a, b = s.get(f"gbim_a_{axis}", []), s.get(f"gbim_b_{axis}", [])
        if a and b:
            d = [b[i] - a[i] for i in range(min(len(a), len(b)))]
            _band(f"seam_gbim_{axis}", d, d)
    fa, fb = s.get("flk_a", []), s.get("flk_b", [])
    if fa and fb:
        r = [(fb[i] / fa[i] - 1.0) if (fa[i] not in (0, None) and fb[i] == fb[i]) else float("nan")
             for i in range(min(len(fa), len(fb)))]
        _band("flk", r, r)
    if s.get("psnr_ab"):
        st = _stats(s["psnr_ab"])
        per["psnr_ab"] = {"null_p95": None, "median_db": st["median"], "p10_db": st["p10"],
                          "n": st["n"],
                          "note": "同配置两次解码的 PSNR 底噪（>=~40 dB 说明基本可重复）"}
    if s.get("psnr_oracle_a"):
        d = [s["psnr_oracle_b"][i] - s["psnr_oracle_a"][i]
             for i in range(min(len(s["psnr_oracle_a"]), len(s["psnr_oracle_b"])))]
        _band("psnr_oracle", d, d)
    else:
        per["psnr_oracle"] = {"null_p95": None, "n": 0,
                              "note": "需要同时给 --oracle 才能标定 ΔPSNR 的噪声带"}
    if s.get("ssim_ab"):
        per["ssim_ab"] = {"null_p95": None, "median": _nanmed(s["ssim_ab"]),
                          "n": len(s["ssim_ab"]), "note": "同配置 SSIM 底噪"}
    out = {"nulltest": {"done": True, "case_id": ctx.case_id, "mode": ctx.mode,
                        "n_frames": ctx.n_frames, "resolution": list(ctx.resolution),
                        "repeat": R, "per_metric": per,
                        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "note": ("静态帧上重复计算恒等，故 repeat 用帧 bootstrap 近似；"
                                 "真正需要 R=5 的是解码本身，应在目标机跑 5 次落 5 份 A′")}}
    os.makedirs(args.out, exist_ok=True)
    p = os.path.join(args.out, "nulltest.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    sys.stderr.write(f"[qgate] nulltest 写入 {p}\n")
    for k, v in per.items():
        sys.stderr.write(f"    {k:16s} null_p95={_f(v.get('null_p95'))} n={v.get('n')}\n")
    return 0


def cmd_geometry(args) -> int:
    _require_numpy()
    g = seam_geometry(args.width, args.height, args.tile_size, args.overlap_min, args.vae_ratio)
    print(json.dumps(g.as_dict(), ensure_ascii=False, indent=2))
    # 交叉校验用：与 plan_D_vae.md §5.3 的表对照
    print(geometry_report({"argv": g}))
    return 0


# =============================================================================
# 14. selftest：每条「已知答案」测试（不需要 GPU、不需要真实帧）
# =============================================================================


def _synth_img(h: int = 240, w: int = 432, seed: int = 0, kind: str = "smooth") -> "np.ndarray":
    """造一张可控的合成图（float32 (H,W,3), 0..255）。"""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    if kind == "const":
        return np.full((h, w, 3), 128.0, dtype=np.float32)
    base = 110.0 + 60.0 * (xx / max(w - 1, 1)) + 40.0 * (yy / max(h - 1, 1))
    img = np.stack([base, base * 0.95 + 10, base * 0.85 + 25], axis=2)
    # 结构性细节：圆 + 条纹（保证有可测的高频）
    for k in range(6):
        cy = int(h * (0.15 + 0.13 * k))
        cx = int(w * (0.12 + 0.15 * k))
        r = max(6, int(0.06 * min(h, w)))
        m = ((yy - cy) ** 2 + (xx - cx) ** 2) < r * r
        img[m] += 45.0
    stripes = (np.sin(xx * 0.6) > 0.6)
    img[stripes] += 18.0
    img += rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.float32)


def _blur(img: "np.ndarray", sigma: float = 1.6) -> "np.ndarray":
    k = _gauss_kernel(11, sigma)
    return np.stack([_sep_blur_zero(img[..., c].astype(np.float64), k)
                     for c in range(img.shape[2])], axis=2)


def _unsharp(img: "np.ndarray", amount: float = 2.0, sigma: float = 1.2) -> "np.ndarray":
    b = _blur(img, sigma)
    out = img.astype(np.float64) + amount * (img.astype(np.float64) - b)
    return np.clip(out, 0, 255).astype(np.float32)


def _tile_brightness(img: "np.ndarray", offsets_x: Sequence[int], offsets_y: Sequence[int],
                     tile: int = 256, delta: float = 12.0) -> "np.ndarray":
    """按 tile 网格给每块加亮度偏置（制造真接缝）。"""
    out = img.astype(np.float32).copy()
    h, w = out.shape[:2]
    ys = [0] + [v for v in offsets_y] + [h]
    xs = [0] + [v for v in offsets_x] + [w]
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            sign = 1.0 if (i + j) % 2 == 0 else -1.0
            out[ys[j]:ys[j + 1], xs[i]:xs[i + 1]] += sign * delta
    return np.clip(out, 0, 255)


def _write_wav(path: str, sig: "np.ndarray", sr: int = 32000, bits: int = 16) -> None:
    x = np.clip(sig, -1.0, 1.0)
    if bits == 16:
        data = (x * 32767).astype("<i2").tobytes()
    else:
        data = (x * 127).astype(np.int8).tobytes()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2 if x.ndim > 1 else 1)
        wf.setsampwidth(bits // 8)
        wf.setframerate(sr)
        wf.writeframes(data)


def _synth_audio(n: int = 32000, sr: int = 32000, seed: int = 1) -> "np.ndarray":
    t = np.arange(n) / sr
    sig = 0.35 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1320 * t)
    sig += 0.05 * np.random.RandomState(seed).normal(0, 1, n)
    return np.stack([sig, sig * 0.8], axis=1)


def _tmpdir(tag: str) -> str:
    import tempfile
    return tempfile.mkdtemp(prefix=f"qgate_{tag}_")


def _write_frames(directory: str, frames: Sequence["np.ndarray"]) -> None:
    os.makedirs(directory, exist_ok=True)
    for i, f in enumerate(frames):
        p = os.path.join(directory, f"{i:05d}.png")
        if _has_pil:
            _PIL_IMAGE.fromarray(np.clip(f, 0, 255).astype(np.uint8)).save(p)
        else:
            raise RuntimeError("写 PNG 需要 Pillow（本机缺失）")


def _st(name: str, fn: Callable[[], Tuple[bool, str]]):
    return (name, fn)


def selftest_cases() -> List[Tuple[str, Callable[[], Tuple[bool, str]]]]:
    cases: List[Tuple[str, Callable[[], Tuple[bool, str]]]] = []

    # ---- 1. 接缝几何：对着 plan_D §5.3 的逐行复算表断言 -------------------
    def t_geometry():
        xs, xl, xo = split_tiles(864, 256, 64, 16)
        ys, yl, yo = split_tiles(480, 256, 64, 16)
        xs5, _, _ = split_tiles(864, 512, 64, 16)
        ys5, _, _ = split_tiles(480, 512, 64, 16)
        ok = (xs == [0, 144, 288, 448, 608] and xo == [112, 112, 96, 96]
              and ys == [0, 112, 224] and yo == [144, 144]
              and xs5 == [0, 352] and ys5 == [0])
        return ok, (f"864/256 → {xs} overlap {xo}; 480/256 → {ys} overlap {yo}; "
                    f"864/512 → {xs5}; 480/512 → {ys5}（期望 5 块/3 块/2 块/1 块）")
    cases.append(_st("split_tiles 逐字复算（tile 256→512 只有 1 条 x 接缝 x=352）", t_geometry))

    # ---- 2. PSNR：同图 → inf；+1 偏移 → 48.13 dB（解析值） ---------------
    def t_psnr():
        img = _synth_img(seed=3)
        p_same = psnr_frame(img, img.copy())
        p_off = psnr_frame(img, np.clip(img + 1.0, 0, 255))
        expect = 20.0 * math.log10(255.0)
        # 裁剪会破坏 +1 的均匀性，用不裁剪的版本验证解析值
        flat = np.full((32, 32, 3), 100.0, dtype=np.float32)
        p_flat = psnr_frame(flat, flat + 1.0)
        # 剪到 0..255 会把 >255 的像素压回去 → mse 变小 → PSNR 略高于解析值（这是预期行为）
        ok = (p_same == float("inf") and abs(p_flat - expect) < 1e-6
              and abs(p_off - expect) < 0.05)
        return ok, (f"identical={_f(p_same)}; const+1={_f(p_flat)} (解析 {expect:.6f}); "
                    f"clip+1={_f(p_off)}")
    cases.append(_st("PSNR：同图=inf；常数+1 偏移=48.1308 dB（解析解）", t_psnr))

    # ---- 3. SSIM：同图 = 1.0；噪声单调下降 ------------------------------
    def t_ssim():
        img = _synth_img(seed=4)
        s_same = ssim_frame(img, img.copy())
        rng = np.random.RandomState(7)
        s10 = ssim_frame(img, np.clip(img + rng.normal(0, 10, img.shape), 0, 255))
        s30 = ssim_frame(img, np.clip(img + rng.normal(0, 30, img.shape), 0, 255))
        ok = abs(s_same - 1.0) < 1e-9 and 0.0 < s30 < s10 < 1.0
        return ok, f"identical={s_same:.12f}; σ10={s10:.4f}; σ30={s30:.4f}"
    cases.append(_st("SSIM：同图=1.0；噪声越大越低（0<σ30<σ10<1）", t_ssim))

    # ---- 4. 模糊：PSNR↓ / focus↓ / GBIM 不变 ----------------------------
    def t_blur():
        img = _synth_img(320, 576, seed=5)
        bl = _blur(img, 1.8)
        gx = [144, 288, 448]
        # 用 576 宽的图，接缝取 288（tile 网格 144/288/448 里 288 有效）
        p = psnr_frame(img, bl)
        f_a = laplacian_var(gray_luma(img))
        f_b = laplacian_var(gray_luma(bl))
        g_a = gbim(gray_luma(img), [288], 2, "x")
        g_b = gbim(gray_luma(bl), [288], 2, "x")
        # 关键性质不是「数值一模一样」，而是「模糊不会凭空造出接缝」：GBIM 不许上涨，
        # 且必须仍在 ~1 附近（窄带 GBIM 对局部内容敏感，±25% 的漂移是内容效应不是伪影）
        ok = (p < 40.0 and f_b < f_a * 0.5 and g_b < 1.15
              and g_b <= g_a * 1.02 and abs(g_b - g_a) / max(g_a, 1e-9) < 0.25)
        return ok, (f"PSNR={p:.2f} dB (<40)；Laplacian {f_a:.1f}→{f_b:.1f}（<50%）；"
                    f"GBIM {g_a:.4f}→{g_b:.4f}（不上涨、仍在 1 附近）")
    cases.append(_st("高斯模糊：PSNR↓、focus_variance↓、seam_gbim 不变", t_blur))

    # ---- 5. 注入接缝：GBIM 显著上升，且正确网格 > 错误网格 ---------------
    def t_seam():
        img = _synth_img(480, 864, seed=6)
        seam = _tile_brightness(img, [144, 288, 448, 608], [112, 224], 256, 12.0)
        correct = gbim(gray_luma(seam), [144, 288, 448, 608], 2, "x")
        base = gbim(gray_luma(img), [144, 288, 448, 608], 2, "x")
        wrong = gbim(gray_luma(seam), [176, 320, 480, 640], 2, "x")
        correct_y = gbim(gray_luma(seam), [112, 224], 2, "y")
        base_y = gbim(gray_luma(img), [112, 224], 2, "y")
        ok = (correct > 1.5 * base and correct_y > 1.5 * base_y and correct > 1.2 * wrong)
        return ok, (f"x: 注入后 {correct:.3f} vs 清洁 {base:.3f}（>1.5× 期望）；"
                    f"错误网格 {wrong:.3f}；y: {correct_y:.3f} vs {base_y:.3f}")
    cases.append(_st("注入 tile 接缝（x=144/288/448/608, y=112/224）：GBIM 显著上升", t_seam))

    # ---- 6. 振铃可判别性：focus↑ 但 psnr_oracle↓ ------------------------
    def t_ringing():
        clean = _synth_img(320, 576, seed=8)
        a = _blur(clean, 1.6)            # 基线：偏糊但忠实（PSNR vs oracle 29.2 dB）
        b = _unsharp(clean, 2.6, 1.2)    # 过度锐化：锐度高但振铃（PSNR vs oracle 24.5 dB）
        fa = laplacian_var(gray_luma(a))
        fb = laplacian_var(gray_luma(b))
        pa = psnr_frame(a, clean)
        pb = psnr_frame(b, clean)
        ok = fb > fa and pb < pa
        return ok, (f"focus {fa:.1f}→{fb:.1f}（↑）；PSNR(vs oracle) {pa:.2f}→{pb:.2f} dB（↓）"
                    "→「更锐可能是伪影」可判别")
    cases.append(_st("振铃：focus_variance↑ 且 psnr_oracle↓（HF 双向量的可判别性）", t_ringing))

    # ---- 7. 常数图：Laplacian 方差 = 0；GBIM = nan ----------------------
    def t_const():
        c = np.full((64, 64, 3), 77.0, dtype=np.float32)
        return (laplacian_var(gray_luma(c)) == 0.0 and gbim(gray_luma(c), [32], 4, "x") !=
                gbim(gray_luma(c), [32], 4, "x")), \
               f"lap_var={laplacian_var(gray_luma(c))}; gbim={gbim(gray_luma(c), [32], 4, 'x')}"
    cases.append(_st("常数图：Laplacian 方差=0；GBIM=nan（分母为 0 不许除）", t_const))

    # ---- 8. FLK：静止帧 = 0；有运动 > 0 ---------------------------------
    def t_flk():
        a = [_synth_img(120, 216, seed=10) for _ in range(3)]
        static = flk_series(a + [a[-1].copy()])
        moving = flk_series([a[0], np.clip(a[0] + 25.0, 0, 255)])
        return (max(static) < 1e-9 and moving[0] > 1.0), \
               f"静止 FLK={max(static):.3e}; 运动 FLK={moving[0]:.2f}"
    cases.append(_st("FLK：静止帧≈0；有运动>0", t_flk))

    # ---- 9. 音频：复制 → MD5 相同 → 直接 PASS --------------------------
    def t_audio_same():
        d = _tmpdir("wav")
        p1, p2 = os.path.join(d, "A.wav"), os.path.join(d, "B.wav")
        sig = _synth_audio()
        _write_wav(p1, sig)
        _write_wav(p2, sig)
        r = compare_audio(p1, p2)
        return (r["identical_bytes"] is True and r["psnr_db"] == float("inf")), \
               f"md5 相同={r['identical_bytes']} psnr={r['psnr_db']} → 音频路径未被触及"
    cases.append(_st("音频：同一 wav 复制 → MD5 相同 → PASS（不进入 PSNR/频带）", t_audio_same))

    # ---- 10. 音频：轻微噪声 → MD5 不同、PSNR>30 → PASS -----------------
    def t_audio_noise():
        d = _tmpdir("wav2")
        p1, p2 = os.path.join(d, "A.wav"), os.path.join(d, "B.wav")
        sig = _synth_audio(seed=2)
        rng = np.random.RandomState(11)
        sig2 = sig + rng.normal(0, 0.0025, sig.shape)
        _write_wav(p1, sig)
        _write_wav(p2, sig2)
        r = compare_audio(p1, p2)
        ok = (r["identical_bytes"] is False and r["psnr_db"] > 30.0 and r["cos_bands"] > 0.99)
        return ok, (f"MD5 不同；波形 PSNR={r['psnr_db']:.2f} dB(>30)；"
                    f"1/3 倍频程余弦={r['cos_bands']:.6f}(>0.99)；lag={r['lag_samples']}")
    cases.append(_st("音频：加轻微噪声 → MD5 不同、PSNR>30 dB → PASS", t_audio_noise))

    # ---- 11. 音频：重噪声 → FAIL ---------------------------------------
    def t_audio_bad():
        d = _tmpdir("wav3")
        p1, p2 = os.path.join(d, "A.wav"), os.path.join(d, "B.wav")
        sig = _synth_audio(seed=3)
        rng = np.random.RandomState(12)
        _write_wav(p1, sig)
        _write_wav(p2, sig + rng.normal(0, 0.12, sig.shape))
        r = compare_audio(p1, p2)
        ok = r["psnr_db"] < 30.0 or r["cos_bands"] < 0.99
        return ok, f"PSNR={r['psnr_db']:.2f} dB；余弦={r['cos_bands']:.4f} → 触发 FAIL"
    cases.append(_st("音频：加重噪声 → PSNR<30 dB → FAIL", t_audio_bad))

    # ---- 12. MDD 系数 ---------------------------------------------------
    def t_mdd():
        c22, c14, c95 = mdd_coeff(22), mdd_coeff(14), mdd_coeff(95)
        ok = abs(c22 - 0.443) < 1e-3 and abs(c14 - 0.577) < 1e-3 and abs(c95 - 0.204) < 1e-3
        return ok, f"n=22→{c22:.4f} (0.443)  n=14→{c14:.4f} (0.577)  n=95→{c95:.4f} (0.204)"
    cases.append(_st("MDD：MDD=t(.975,n−1)/√n → n=22 得 0.443σ", t_mdd))

    # ---- 13. Wilcoxon 精确 p -------------------------------------------
    def t_wilcoxon():
        d = [0.5, 0.7, 0.6, 0.9, 0.4, 0.8, 0.55, 0.65, 0.75, 0.85]
        r = wilcoxon_signed_rank(d)
        expect = 2.0 / (2 ** 10)
        ok = r["method"] == "exact" and abs(r["p"] - expect) < 1e-12
        # 全负号的镜像检验
        r2 = wilcoxon_signed_rank([-x for x in d])
        return ok and abs(r2["p"] - expect) < 1e-12, \
               f"n=10 全正 → p={r['p']:.6g}（精确 2/2^10={expect:.6g}）；镜像 p={r2['p']:.6g}"
    cases.append(_st("Wilcoxon 符号秩：n=10 全正 → p=2/2^10（精确枚举）", t_wilcoxon))

    # ---- 14. Fréchet 距离解析校验 --------------------------------------
    def t_frechet():
        rng = np.random.RandomState(21)
        a = rng.normal(0, 1, (400, 8))
        b = a.copy()
        f_same = frechet_distance(a, b, pca_dim=8)
        shift = np.full((400, 8), 0.5)
        f_shift = frechet_distance(a, a + shift, pca_dim=8)
        expect = float(8 * 0.5 ** 2)     # 同协方差 → F = ||δ||²
        ok = f_same < 1e-6 and abs(f_shift - expect) / expect < 0.02
        return ok, f"同分布 F={f_same:.2e}；平移 0.5 → F={f_shift:.4f}（解析 8×0.25={expect}）"
    cases.append(_st("Fr\u00e9chet 距离：同分布=0；平移 δ → F=‖δ‖²（解析解）", t_frechet))

    # ---- 15. 措辞纪律 --------------------------------------------------
    def t_wording():
        s = sanitize_wording("结论：两臂无差异，质量不变，无劣化。", 22, "prompt")
        ok = ("无差异" not in s and "质量不变" not in s and "无劣化" not in s
              and "未检出差异" in s)
        s2 = sanitize_wording("无差异", 200, "prompt")
        return ok and s2 == "无差异", f"n=22 → 「{s}」；n=200 不替换 → 「{s2}」"
    cases.append(_st("措辞纪律：n<95 时「无差异/质量不变/无劣化」一律改写为「未检出差异」", t_wording))

    # ---- 16. 内置 PNG 解码器 vs Pillow ---------------------------------
    def t_png():
        if not _has_pil:
            return True, "Pillow 缺失，跳过（内置解码器为兜底路径）"
        img = np.clip(_synth_img(97, 133, seed=13), 0, 255).astype(np.uint8)
        p = os.path.join(_tmpdir("png"), "x.png")
        _PIL_IMAGE.fromarray(img).save(p)
        a = load_frame(p)
        b = _png_decode_builtin(p).astype(np.float32)
        return bool(np.array_equal(a, b)), f"Pillow 与内置解码器逐像素一致={np.array_equal(a, b)}"
    cases.append(_st("PNG：内置解码器与 Pillow 逐像素一致（Pillow 缺失时的兜底路径）", t_png))

    # ---- 17. 端到端：mode=tile 干净 vs 干净 → PASS ----------------------
    def t_e2e_tile_pass():
        if not _has_pil:
            return True, "Pillow 缺失，跳过 PNG 落盘"
        d = _tmpdir("e2e_ok")
        base = [_synth_img(480, 864, seed=30 + i) for i in range(6)]
        _write_frames(os.path.join(d, "A"), base)
        _write_frames(os.path.join(d, "B"), [f.copy() for f in base])
        _write_frames(os.path.join(d, "O"), [f.copy() for f in base])
        pp = os.path.join(d, "prompts.json")
        with open(pp, "w", encoding="utf-8") as fh:
            json.dump({"prompts": [f"p{i}" for i in range(len(base))], "frames_per_video": 1}, fh)
        rc = main(["run", "--a", os.path.join(d, "A"), "--b", os.path.join(d, "B"),
                   "--oracle", os.path.join(d, "O"), "--mode", "tile",
                   "--out", os.path.join(d, "out"), "--case-id", "selftest_tile_ok",
                   "--jobs", "1", "--no-ssim", "--prompts", pp])
        with open(os.path.join(d, "out", "report.json"), "r", encoding="utf-8") as fh:
            rep = json.load(fh)
        md = open(os.path.join(d, "out", "report.md"), "r", encoding="utf-8").read()
        ok = (rc == 0 and rep["verdict"] == "PASS" and rep["n_prompts"] == len(base)
              and "未检出差异" in md and "无差异" not in md and "逐 prompt" in md)
        return ok, (f"exit={rc} verdict={rep['verdict']} n_prompts={rep['n_prompts']} "
                    f"MDD={rep['mdd']['coefficient']:.3f}σ；主判据="
                    f"{[m['id'] for m in rep['metrics'] if m['role']=='main']}")
    cases.append(_st("端到端 mode=tile：A=B=oracle → PASS，报告含「未检出差异」", t_e2e_tile_pass))

    # ---- 18. 端到端：B 注入接缝 → FAIL ---------------------------------
    def t_e2e_tile_fail():
        if not _has_pil:
            return True, "Pillow 缺失，跳过 PNG 落盘"
        d = _tmpdir("e2e_bad")
        base = [_synth_img(480, 864, seed=40 + i) for i in range(4)]
        seam = [_tile_brightness(f, [144, 288, 448, 608], [112, 224], 256, 14.0) for f in base]
        _write_frames(os.path.join(d, "A"), base)
        _write_frames(os.path.join(d, "B"), seam)
        _write_frames(os.path.join(d, "O"), base)
        rc = main(["run", "--a", os.path.join(d, "A"), "--b", os.path.join(d, "B"),
                   "--oracle", os.path.join(d, "O"), "--mode", "tile",
                   "--out", os.path.join(d, "out"), "--case-id", "selftest_tile_bad",
                   "--jobs", "1", "--no-ssim"])
        rep = json.load(open(os.path.join(d, "out", "report.json"), encoding="utf-8"))
        seamrow = next(m for m in rep["metrics"] if m["id"] == "seam_gbim_ratio_x")
        ok = rc == 1 and rep["verdict"] == "FAIL" and seamrow["verdict"] == "FAIL"
        return ok, (f"exit={rc} verdict={rep['verdict']}；seam_gbim_ratio_x="
                    f"{seamrow['ratio']:.3f} ({seamrow['verdict']})")
    cases.append(_st("端到端 mode=tile：B 注入接缝 → FAIL（退出码 1）", t_e2e_tile_fail))

    # ---- 19. 端到端：decoder 缺 oracle → INCONCLUSIVE ------------------
    def t_e2e_inconclusive():
        if not _has_pil:
            return True, "Pillow 缺失，跳过 PNG 落盘"
        d = _tmpdir("e2e_inc")
        base = [_synth_img(120, 216, seed=50 + i) for i in range(3)]
        _write_frames(os.path.join(d, "A"), base)
        _write_frames(os.path.join(d, "B"), [np.clip(f + 0.5, 0, 255) for f in base])
        rc = main(["run", "--a", os.path.join(d, "A"), "--b", os.path.join(d, "B"),
                   "--mode", "decoder", "--out", os.path.join(d, "out"),
                   "--case-id", "selftest_dec_no_oracle", "--jobs", "1", "--no-lpips"])
        rep = json.load(open(os.path.join(d, "out", "report.json"), encoding="utf-8"))
        ok = rc == 3 and rep["verdict"] == "INCONCLUSIVE"
        return ok, f"exit={rc} verdict={rep['verdict']}（G3-A/G3-B 无 oracle → SKIP → INCONCLUSIVE）"
    cases.append(_st("端到端 mode=decoder 缺 oracle → INCONCLUSIVE（退出码 3，不静默降级）",
                     t_e2e_inconclusive))

    # ---- 20. 端到端：quant + 音频 + lpips 缺失降级 ---------------------
    def t_e2e_quant_audio():
        if not _has_pil:
            return True, "Pillow 缺失，跳过 PNG 落盘"
        d = _tmpdir("e2e_quant")
        base = [_synth_img(120, 216, seed=60 + i) for i in range(3)]
        _write_frames(os.path.join(d, "A"), base)
        _write_frames(os.path.join(d, "B"), [np.clip(f + 0.5, 0, 255) for f in base])
        sig = _synth_audio(seed=5)
        p1, p2 = os.path.join(d, "A.wav"), os.path.join(d, "B.wav")
        _write_wav(p1, sig)
        _write_wav(p2, sig + np.random.RandomState(9).normal(0, 0.002, sig.shape))
        rc = main(["run", "--a", os.path.join(d, "A"), "--b", os.path.join(d, "B"),
                   "--mode", "quant", "--wav-a", p1, "--wav-b", p2,
                   "--out", os.path.join(d, "out"), "--case-id", "selftest_quant",
                   "--jobs", "1", "--no-lpips"])
        rep = json.load(open(os.path.join(d, "out", "report.json"), encoding="utf-8"))
        audio = next(m for m in rep["metrics"] if m["id"] == "audio")
        skips = {s["id"] for s in rep["skips"]}
        ok = (audio["verdict"] == "PASS" and "lpips" in skips and "fvd" in skips
              and rc in (0, 3))
        return ok, (f"exit={rc} verdict={rep['verdict']}；audio={audio['verdict']}；"
                    f"缺依赖 SKIP={sorted(skips)}")
    cases.append(_st("端到端 mode=quant：音频 PASS、lpips/fvd 缺依赖 → SKIP 不崩",
                     t_e2e_quant_audio))
    # ---- 21. VBench 保留率算术（喂外部分数） -------------------------
    def t_vbench():
        d = _tmpdir("vb")
        pa, pb, pc = (os.path.join(d, f"{n}.json") for n in ("a", "b", "c"))
        rngv = np.random.RandomState(5)
        jit = rngv.normal(0, 0.004, 22)          # 让逐 prompt 的 Δ 异质，σ_Δ 才非退化
        base = {dim: {f"p{i}": 0.80 + 0.001 * i for i in range(22)} for dim in VBench_DIMS}
        drop = {dim: {f"p{i}": 0.795 + 0.001 * i + jit[i] for i in range(22)} for dim in VBench_DIMS}
        bad = {dim: {f"p{i}": 0.75 + 0.001 * i + jit[i] for i in range(22)} for dim in VBench_DIMS}
        for path, obj in ((pa, base), (pb, drop), (pc, bad)):
            json.dump(obj, open(path, "w", encoding="utf-8"))
        r_ok = vbench_compare(load_vbench_scores(pa), load_vbench_scores(pb))
        r_bad = vbench_compare(load_vbench_scores(pa), load_vbench_scores(pc))
        ret_ok = float(np.mean([r["retention_pct"] for r in r_ok]))
        ret_bad = float(np.mean([r["retention_pct"] for r in r_bad]))
        ok = (99.0 <= ret_ok < 100.0 and ret_bad < 95.0
              and r_ok[0]["n"] == 22 and (r_ok[0]["mdd"] or 0) > 0)
        return ok, (f"-0.005 → 保留率 {ret_ok:.2f}%（应 ≥99%）；-0.05 → {ret_bad:.2f}%（应 <95%）；"
                    f"n=22 MDD={r_ok[0]['mdd']:.4f}")
    cases.append(_st("VBench 保留率算术：均值保留率 + 配对 Wilcoxon + MDD（n=22）", t_vbench))

    # ---- 22. FVD：预抽特征 → 同分布 0；平移 → 解析值 ----------------
    def t_fvd():
        d = _tmpdir("fvd")
        rng = np.random.RandomState(31)
        fa = rng.normal(0, 1, (132, 64))
        np.savez(os.path.join(d, "a.npz"), features=fa)
        np.savez(os.path.join(d, "b.npz"), features=fa.copy())
        np.savez(os.path.join(d, "c.npz"), features=fa + 0.3)
        ba = [_synth_img(64, 64, seed=1) for _ in range(3)]
        _write_frames(os.path.join(d, "A"), ba)
        _write_frames(os.path.join(d, "B"), [f.copy() for f in ba])
        outs = {}
        for tag in ("b", "c"):
            rc = main(["run", "--a", os.path.join(d, "A"), "--b", os.path.join(d, "B"),
                       "--mode", "quant", "--no-lpips",
                       "--fvd-features-a", os.path.join(d, "a.npz"),
                       "--fvd-features-b", os.path.join(d, f"{tag}.npz"),
                       "--out", os.path.join(d, f"out_{tag}"), "--jobs", "1",
                       "--case-id", f"fvd_{tag}"])
            rep = json.load(open(os.path.join(d, f"out_{tag}", "report.json"), encoding="utf-8"))
            outs[tag] = next(m for m in rep["metrics"] if m["id"] == "fvd")
        ok = (abs(outs["b"]["value"] - 0.0) < 1e-3 and outs["c"]["value"] > 0
              and outs["b"]["verdict"] == "PASS")
        return ok, (f"同特征 FVD={outs['b']['value']:.4f}（应 0，verdict={outs['b']['verdict']}）；"
                    f"平移 0.3 → FVD={outs['c']['value']:.3f}（>0）")
    cases.append(_st("FVD：预抽 I3D 特征 → 同分布=0；平移 → >0（判定链路端到端）", t_fvd))

    # ---- 23. nulltest：A vs A′ 产出噪声带 json ----------------------
    def t_nulltest():
        if not _has_pil:
            return True, "Pillow 缺失，跳过"
        d = _tmpdir("null")
        base = [_synth_img(240, 432, seed=70 + i) for i in range(5)]
        ap = [np.clip(f + np.random.RandomState(i).normal(0, 0.4, f.shape), 0, 255) for i, f in enumerate(base)]
        _write_frames(os.path.join(d, "A"), base)
        _write_frames(os.path.join(d, "A2"), ap)
        _write_frames(os.path.join(d, "O"), base)
        rc = main(["nulltest", "--a", os.path.join(d, "A"), "--a2", os.path.join(d, "A2"),
                   "--oracle", os.path.join(d, "O"), "--repeat", "5",
                   "--out", os.path.join(d, "null"), "--jobs", "1", "--case-id", "nt"])
        p = os.path.join(d, "null", "nulltest.json")
        nt = json.load(open(p, encoding="utf-8"))["nulltest"]
        keys = set(nt["per_metric"])
        ok = (rc == 0 and nt["done"] is True
              and {"seam_gbim_x", "seam_gbim_y", "flk", "psnr_oracle", "psnr_ab"} <= keys)
        return ok, (f"per_metric={sorted(keys)}；seam_gbim_x null_p95="
                    f"{_f(nt['per_metric']['seam_gbim_x'].get('null_p95'))}")
    cases.append(_st("nulltest：A vs A′ → 每指标 null_p95（含 psnr_oracle 需 --oracle）", t_nulltest))

    # ---- 24. grid16 16px 周期网格一票否决 ----------------------------
    def t_grid16_veto():
        if not _has_pil:
            return True, "Pillow 缺失，跳过"
        d = _tmpdir("grid16")
        base = [_synth_img(160, 256, seed=80 + i) for i in range(3)]
        bad = []
        for f in base:
            g = f.copy()
            # 注入 16px 周期亮暗网格条纹
            for x in range(15, g.shape[1] - 1, 16):
                g[:, x, :] = np.clip(g[:, x, :] + 18.0, 0, 255)
                g[:, x + 1, :] = np.clip(g[:, x + 1, :] - 18.0, 0, 255)
            bad.append(g)
        _write_frames(os.path.join(d, "A"), base)
        _write_frames(os.path.join(d, "B"), bad)
        rc = main(["run", "--a", os.path.join(d, "A"), "--b", os.path.join(d, "B"),
                   "--mode", "decoder", "--out", os.path.join(d, "out"),
                   "--case-id", "selftest_grid16_fail", "--jobs", "1", "--no-lpips"])
        rep = json.load(open(os.path.join(d, "out", "report.json"), encoding="utf-8"))
        gr = next(b for b in rep["blockers"] if b["id"] == "grid16_periodic_veto")
        ok = (rc == 1 and rep["verdict"] == "FAIL" and gr["verdict"] == "FAIL")
        return ok, f"exit={rc} verdict={rep['verdict']} grid16_B={gr['value_b']:.3f} ({gr['verdict']})"
    cases.append(_st("grid16 16px 周期网格一票否决：注入 16px 网格 → FAIL（退出码 1）", t_grid16_veto))

    # ---- 25. 双向锐度门禁（<95% 模糊 & >115% 过锐双拦截） -----------
    def t_sharpness_bidir():
        if not _has_pil:
            return True, "Pillow 缺失，跳过"
        d = _tmpdir("sharp_bidir")
        base = [_synth_img(160, 256, seed=90 + i) for i in range(3)]
        blur_b = [_blur(f, 1.3) for f in base]
        over_b = [_unsharp(f, 1.8, 0.9) for f in base]
        _write_frames(os.path.join(d, "A"), base)
        _write_frames(os.path.join(d, "B_blur"), blur_b)
        _write_frames(os.path.join(d, "B_over"), over_b)
        rc1 = main(["run", "--a", os.path.join(d, "A"), "--b", os.path.join(d, "B_blur"),
                    "--mode", "decoder", "--out", os.path.join(d, "out_blur"),
                    "--case-id", "st_blur", "--jobs", "1", "--no-lpips"])
        r1 = json.load(open(os.path.join(d, "out_blur", "report.json"), encoding="utf-8"))
        b1 = next(b for b in r1["blockers"] if b["id"] == "sharpness_bidir_veto")
        rc2 = main(["run", "--a", os.path.join(d, "A"), "--b", os.path.join(d, "B_over"),
                    "--mode", "decoder", "--out", os.path.join(d, "out_over"),
                    "--case-id", "st_over", "--jobs", "1", "--no-lpips"])
        r2 = json.load(open(os.path.join(d, "out_over", "report.json"), encoding="utf-8"))
        b2 = next(b for b in r2["blockers"] if b["id"] == "sharpness_bidir_veto")
        ok = (rc1 == 1 and b1["verdict"] == "FAIL" and b1["ratio"] < 0.95
              and rc2 == 1 and b2["verdict"] == "FAIL" and b2["ratio"] > 1.15)
        return ok, f"blur ratio={b1['ratio']:.3f}({b1['verdict']})；over ratio={b2['ratio']:.3f}({b2['verdict']})"
    cases.append(_st("双向锐度门禁：<95% 模糊与 >115% 过锐均触发 FAIL", t_sharpness_bidir))
    return cases


def cmd_selftest(args) -> int:
    _require_numpy()
    cases = selftest_cases()
    if args.only:
        cases = [(n, f) for n, f in cases if args.only.lower() in n.lower()]
    ok_n, bad = 0, []
    t0 = time.time()
    print(f"qgate selftest  版本 {QGATE_VERSION}  numpy={np.__version__ if np else '缺少'}  "
          f"Pillow={'有' if _has_pil else '缺'}  torch={'有' if _torch is not None else '缺'}\n")
    for i, (name, fn) in enumerate(cases, 1):
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            ok, detail = False, f"异常：{exc}\n{traceback.format_exc(limit=3)}"
        print(f"[{'PASS' if ok else 'FAIL'}] {i:02d}. {name}")
        print(f"        {detail}")
        if ok:
            ok_n += 1
        else:
            bad.append(name)
    print(f"\n{ok_n}/{len(cases)} 通过，用时 {time.time()-t0:.1f}s")
    if args.bench:
        bench(n_jobs=args.jobs, frames=args.bench_frames)
    if bad:
        print("失败项：\n  - " + "\n  - ".join(bad))
        return 1
    return 0


def bench(n_jobs: int = 1, frames: int = 107) -> None:
    """单条视频（107 帧 864×480）各指标耗时实测。"""
    h, w = 480, 864
    print(f"\n=== 单条视频耗时实测：{frames} 帧 {w}×{h}，jobs={n_jobs} ===")
    A = [_synth_img(h, w, seed=100 + i) for i in range(frames)]
    B = [np.clip(f + np.random.RandomState(i).normal(0, 1.2, f.shape), 0, 255) for i, f in enumerate(A)]
    rows: List[Tuple[str, float]] = []
    _G["A"], _G["B"], _G["O"] = A, B, None
    _G["grid_x"], _G["grid_y"], _G["hb"] = [144, 288, 448, 608], [112, 224], 8

    def _timeit(label: str, fn: Callable[[], Any]) -> Any:
        t = time.perf_counter()
        r = fn()
        dt = time.perf_counter() - t
        rows.append((label, dt))
        print(f"  {label:24s} {dt:7.3f} s")
        return r

    _timeit("psnr（逐帧）", lambda: pmap(_w_psnr_ab, frames, n_jobs))
    _timeit("ssim（逐帧,高斯11×11）", lambda: pmap(_w_ssim_ab, frames, n_jobs))
    _timeit("focus (Laplacian 方差)", lambda: pmap(_w_lap, frames, n_jobs))
    _timeit("seam_gbim（x+y 双向）", lambda: pmap(_w_gbim, frames, n_jobs))
    _timeit("flk + diff", lambda: (flk_series(A), flk_series(B)))
    _timeit("逐帧差 DIFF", lambda: pmap(_w_diff, frames, n_jobs))
    tot = sum(v for _, v in rows)
    print(f"  {'Tier-0 合计':24s} {tot:7.3f} s  （{frames} 帧 → {tot/frames*1000:.1f} ms/帧）")
    print(f"  单条 22×107 帧的 Tier-0 预估：{tot*22/60:.2f} min（线性外推）")
    if _torch is not None:
        print("  LPIPS/FVD：torch 存在，但本机未装 lpips 权重 → 未测")


# =============================================================================
# 15. CLI
# =============================================================================


def _add_common_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--a", required=True, help="A 臂（基线）帧目录")
    p.add_argument("--b", required=True, help="B 臂（改动）帧目录")
    p.add_argument("--oracle", default=None, help="可选：不分块整帧参考（tile512 的方向判据）")
    p.add_argument("--wav-a", default=None, help="可选：A 臂音频")
    p.add_argument("--wav-b", default=None, help="可选：B 臂音频")
    p.add_argument("--mp4-a", default=None, help="可选：A 臂 MP4（媒体规格对照观测）")
    p.add_argument("--mp4-b", default=None, help="可选：B 臂 MP4（触发修订后 480P 媒体规格硬断言与洁净体积观测）")
    p.add_argument("--prompts", default=None, help="可选：prompt 清单 json")
    p.add_argument("--meta", default=None, help="可选：meta.json（含 seam_geom dump / timing）")
    p.add_argument("--null", default=None, help="可选：nulltest.json（噪声带）")
    p.add_argument("--mode", required=True, choices=["tile", "quant", "decoder"])
    p.add_argument("--out", required=True, help="报告输出目录")
    p.add_argument("--case-id", default=None)
    p.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1),
                   help="并行进程数（fork，COW 继承帧；192 核机器可给 16–32）")
    p.add_argument("--max-frames", type=int, default=None, help="只跑前 N 帧（调试用）")
    p.add_argument("--tile-size-a", type=int, default=None, help="A 臂 tile_size（默认 tile 模式 256）")
    p.add_argument("--tile-size-b", type=int, default=None, help="B 臂 tile_size（默认 tile 模式 512）")
    p.add_argument("--overlap-min", type=int, default=None)
    p.add_argument("--vae-ratio", type=int, default=None)
    p.add_argument("--seam-half-band", type=int, default=2,
                   help="GBIM 接缝带半宽（像素）：1=严格 GBIM 单列边界；2=含 ±1px 几何容差（默认）")
    p.add_argument("--seam-grid", choices=["union", "a", "b"], default="union")
    p.add_argument("--no-ssim", action="store_true", help="跳过 vs-oracle 的 SSIM（省时）")
    p.add_argument("--ssim", action="store_true", help="tile 模式也算 SSIM(A,B)")
    p.add_argument("--ms-ssim", action="store_true", help="额外算 MS-SSIM")
    p.add_argument("--no-lpips", action="store_true")
    p.add_argument("--lpips-net", default="squeeze", choices=["squeeze", "alex", "vgg"])
    p.add_argument("--i3d-weights", default=None, help="FVD 的 I3D 权重（≈49 MB）")
    p.add_argument("--fvd-features-a", default=None, help="预抽好的 I3D 特征 npz（A）")
    p.add_argument("--fvd-features-b", default=None, help="预抽好的 I3D 特征 npz（B）")
    p.add_argument("--clips-per-video", type=int, default=6)
    p.add_argument("--pca-dim", type=int, default=64)
    p.add_argument("--vbench-a", default=None, help="VBench 逐维分数 json（A）")
    p.add_argument("--vbench-b", default=None, help="VBench 逐维分数 json（B）")
    p.add_argument("--require-null", action="store_true",
                   help="严格执行 SPEC §7：没有 --null 就拒绝运行（退出码 2）")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="qgate", description="视频质量闸门（SPEC.md 的可执行实现）")
    ap.add_argument("--version", action="version", version=f"qgate {QGATE_VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="对一对（A,B）帧序列跑质量闸门")
    _add_common_run_args(pr)
    pr.set_defaults(func=cmd_run)

    pn = sub.add_parser("nulltest", help="零假设标定（A vs A′）")
    pn.add_argument("--a", required=True)
    pn.add_argument("--a2", required=True, help="同配置第二次解码（A′）")
    pn.add_argument("--oracle", default=None)
    pn.add_argument("--mode", default="tile", choices=["tile", "quant", "decoder"])
    pn.add_argument("--repeat", type=int, default=5)
    pn.add_argument("--out", required=True)
    pn.add_argument("--case-id", default=None)
    pn.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    pn.add_argument("--max-frames", type=int, default=None)
    pn.add_argument("--tile-size-a", type=int, default=None)
    pn.add_argument("--tile-size-b", type=int, default=None)
    pn.add_argument("--overlap-min", type=int, default=None)
    pn.add_argument("--vae-ratio", type=int, default=None)
    pn.add_argument("--seam-half-band", type=int, default=2)
    pn.add_argument("--seam-grid", choices=["union", "a", "b"], default="union")
    pn.add_argument("--prompts", default=None)
    pn.add_argument("--meta", default=None)
    pn.add_argument("--null", default=None)
    pn.add_argument("--wav-a", default=None)
    pn.add_argument("--wav-b", default=None)
    pn.add_argument("--no-ssim", action="store_true")
    pn.add_argument("--ssim", action="store_true")
    pn.add_argument("--ms-ssim", action="store_true")
    pn.add_argument("--no-lpips", action="store_true")
    pn.add_argument("--lpips-net", default="squeeze")
    pn.add_argument("--i3d-weights", default=None)
    pn.add_argument("--fvd-features-a", default=None)
    pn.add_argument("--fvd-features-b", default=None)
    pn.add_argument("--clips-per-video", type=int, default=6)
    pn.add_argument("--pca-dim", type=int, default=64)
    pn.add_argument("--vbench-a", default=None)
    pn.add_argument("--vbench-b", default=None)
    pn.set_defaults(func=cmd_nulltest)

    pg = sub.add_parser("geometry", help="打印 split_tiles 复算的接缝几何")
    pg.add_argument("--width", type=int, default=864)
    pg.add_argument("--height", type=int, default=480)
    pg.add_argument("--tile-size", type=int, default=256)
    pg.add_argument("--overlap-min", type=int, default=64)
    pg.add_argument("--vae-ratio", type=int, default=16)
    pg.set_defaults(func=cmd_geometry)

    ps = sub.add_parser("selftest", help="跑全部「已知答案」测试")
    ps.add_argument("--only", default=None, help="只跑名字含该子串的用例")
    ps.add_argument("--bench", action="store_true", help="附带单条视频耗时实测")
    ps.add_argument("--bench-frames", type=int, default=107)
    ps.add_argument("--jobs", type=int, default=1)
    ps.set_defaults(func=cmd_selftest)

    args = ap.parse_args(argv)
    # tile 模式的默认 tile_size_b：256→512；其它模式两臂同 tile
    if getattr(args, "tile_size_b", None) is None and getattr(args, "mode", None) == "tile":
        args.tile_size_b = 512
    try:
        return int(args.func(args))
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        if isinstance(exc.code, str):
            sys.stderr.write(exc.code + "\n")
        return code


if __name__ == "__main__":
    sys.exit(main())
