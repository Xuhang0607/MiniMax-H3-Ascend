# MiniMax-H3 8×昇腾 910B4（CANN 8.5.0）推理优化实践与完整代码

[English](README.md) | [中文](README_zh.md)

完整开源 **MiniMax-H3**（`864×480`、107 帧 @ 24 fps、4 步 Turbo LoRA 音画联合生成）在 **8×Ascend 910B4（32 GiB HBM/卡，CANN 8.5.0）** 上的 **`Before`（原生基线）→ `After`（完整优化）** 源码实现、统一补丁集、运行配置、质量门禁与 8 卡实测基准。

![Before vs. After 画质对比（4× 最近邻局部放大）](frames/compare_before_after.png)

> **核心实测（`Before` → `After`，双模生产交付）**
> - **模式一 · DP8 同 Prompt / 高局部性负载（`Before` vs. `After`，`T_cond = 0`）**：
>   - **同步分轮 8 卡直比（48 vs. 48）**：后 40 热条落盘吞吐 **`435.6` → `1,118.34 条/h`**（累计提速 **`2.567×`**）；全 48 条含冷启 **`901.12 条/h`**（`191.762 s`，首破 `900`）；公式稳态 **`1,178.28 条/h`**（**`2.612×`**，单条中位 **`63.85 s` → `24.4425 s`**、`T_denoise = 19.5832 s`、`med_s24 = 4.8457 s`）；7 卡进入 `24.24–24.59 s`、NPU 6 `25.30 s` 为 DP8 同步栅栏；8 卡 Peak HBM **`30,362 MiB`**；热态慢步 **`0/120`**；**`48/48` H.264 与 WAV PCM MD5 逐字节一致**。
>   - **1A 全局抢单异步连续队列长压（160 热条，零改 ComfyUI 源码）**：满载稳态窗口（`152` 条 / `471.535 s`）实测 **`1,160.46 条/h`**（较原生基线 `435.6/h` 达 **`2.664×`**；较同步分轮 `+42.12 条/h / +3.77%`）；全 160 条 **`1,116.50 条/h`**（`med_Total = 24.4672 s`、`121 AudioVAE = 0.1028 s`）；**`0/480`** 慢步；**`0 OOM`**；**`160/160 ffprobe PASS`**；三套算子累计 **`122,640`（`12.2 万+`）次调用零回退**。
> - **模式二 · `1B` 异构 `1 TE + 7 DiT` 全随机多 Prompt 生产（`17_remote_te_hetero.patch` + `te_resident_server.py` + `Lookahead=4`）**：
>   - **同题 24 条全互异 Prompt 直比（DP8 vs. `1B`）**：落盘吞吐 **`321.53` → `777.13 条/h`**（**`2.417×`**），**`24/24` H.264 与 WAV PCM MD5 100% 逐字节一致**（`24/24 ffprobe PASS`），`med_Total` **`75.05` → `25.49 s`**（**`-66.0%`**）、`T_cond` **`46.19` → `0.47 s`**（**`-99.0%`**）、`P99` **`129.18` → `39.48 s`**（**`-69.4%`**）、Host RAM 峰值 **`759.09` → `92.10 GiB`**（**`-87.9%`**），热态 DiT 卸载 **`0` 次**、**`0 OOM`**。
>   - **80 条全新未缓存互异 Prompt 稳态长压**：落盘 **`881.16 条/h`**（`T_wall = 326.84 s`，较 24 条 DP8 多 Prompt `321.53/h` 达 **`2.740×`**；`74` 条稳态窗口 `880.09 条/h`）；第 2 波起 Lookahead 命中率 **`73/73`（`100%`）**（总 `73/80 = 91.2%`）；`med_Total = 25.52 s`（`mean = 28.6 s`，变长动态 `S` 首次 CANN 形状缓存所致）；**`80/80 ffprobe PASS`**、热态 DiT 卸载 **`0` 次**、**`0 OOM`**。
> - **公开可播放样片基准（`AV-SYNC-PROBE`，同会话 8 卡 `Before` vs. `After`，96 条）**：后 40 热条落盘吞吐 **`430.73` → `1,093.73 条/h`**（**`2.539×`**，`+153.92%`；公式稳态 **`1,147.42 条/h`**，**`2.579×`**；单条热中位 **`64.7212 s` → `25.0998 s`**；8 卡 Peak HBM **`31,707` → `30,403 MiB`**，净降 `1,304 MiB`；慢步 **`0/120`**；**8/8 卡 H.264 与 WAV PCM MD5 逐字节一致**）。
> - **统一测试口径**：`8× Ascend 910B4（32 GiB/卡）` · `864×480` · `107 帧 @ 24 fps（4.458 s）` · `4-step Turbo LoRA` · **`T_cond = 0`（同 Prompt 与首尾帧命中条件缓存、换 seed）** · **计入 H.264/AAC MP4 编码与落盘**。
> - **换 Prompt 与动态 `S` 重载安全（单卡 NPU 1 压测）**：切换新 Prompt 完整触发 DiT 卸载与 **`25.9 GB`（`25,883.83 MB`）Qwen3-VL 文本编码器重载**——多轮切换与动态 `S`（`310→160→310`）全程 **`0 OOM`**，P16 原地写回使热态 `measure` 峰值显存反降 **`-1,446.1 ~ -1,462.1 MiB`**（`24.31–24.93 GiB` vs. `25.77–26.39 GiB`），紧接热轮立即恢复（`< 24.6 s`、`0` 慢步）。

---

## 1. 可播放样片与评测提示词

以下两段视频为同会话 8 卡实测 `NPU 0` 原始产出（与上方 4× 放大对比图严格一致；`PSNR = 34.467 dB`、`SSIM = 0.9286`、双向锐度 `100.46%`、音频 `PSNR = 41.644 dB / 频带余弦 0.9959`，`qgate CONDITIONAL [exit 0]`）：

#### Before — 原生基线（`0.7508 MB` · `v:0 1.202 Mbps` · `SHA-256 981e9750fc0f`）
视频：[videos/before.mp4](videos/before.mp4) · 无损关键帧：[f000](frames/before_f000.png) · [f054](frames/before_f054.png) · [f064](frames/before_f064.png)

https://github.com/user-attachments/assets/c6ba74a1-a9b4-4a9d-b886-1a163c0511ad

#### After — 完整优化（`0.7849 MB` · `v:0 1.264 Mbps` · `SHA-256 506c3c9a5da8`）
视频：[videos/after.mp4](videos/after.mp4) · 无损关键帧：[f000](frames/after_f000.png) · [f054](frames/after_f054.png) · [f064](frames/after_f064.png)

https://github.com/user-attachments/assets/ebaf06f5-dc02-4c18-9e87-1e88fd8b0ec3

### 评测提示词与首尾帧输入（`AV-SYNC-PROBE`）

- **首尾帧输入**：`mecha_dragon_lightning.png` → `red_superboy_on_city_roof.png`
- **提示词全文（`SHA-1: b032bf7bd152ac5e0776274916a4072276be4292`）**：

```text
Use the supplied first frame as the exact opening composition and the supplied last frame as the exact ending composition. Create one smooth 4.46-second cinematic transition from the mechanical dragon to the red-clad young hero on the rooftop, keeping geometry consistent without abrupt cuts, subtitles, or watermarks.

Use minimal, sparse sound design with no vocals and no background music. At the very start, play one short, deep kick-drum hit, followed by a clear quiet pause. Around the middle of the transition, trigger a single intense white lightning flash that briefly brightens the entire frame, paired at the exact flash onset with one sharp, dry snare hit. Let the snare decay naturally into quiet rooftop wind for the final second.
```

---

## 2. 工程优化架构全量拆解（`Before → After` 全部改动）

从 `Before`（`63.85–64.72 s/条`）到 `After`（`24.98–25.10 s/条`）的**全部改动**已完整合并至 [src/](src/)、[patches/](patches/) 与 [ascendc/b2_qkv_norm_rope/](ascendc/b2_qkv_norm_rope/)，全部开关均由环境变量控制（见 [configs/optimized.env](configs/optimized.env)），源码默认保持原生 `tile_size=256`：

1. **DiT NPU 算子融合、INT8 量化、融合注意力与自研 Ascend C 融合核（`model.py`、`ops.py`、`ascendc/b2_qkv_norm_rope/`）**：
   - **昇腾 NPU 基础融合算子（源码默认开启）**：用 `torch_npu.npu_rms_norm`、`torch_npu.npu_swiglu`（`_NpuFusedActivations`）、`torch_npu.npu_rotary_mul`（RoPE）和 `torch_npu.npu_prompt_flash_attention`（`H3_PFA=1` 回退路径）替换原生未融合 PyTorch 算子。
   - **W8A8 INT8 动态量化与 NZ 权重重排**：开启 `torch_npu.npu_dynamic_quant` + `QuantBatchMatmulV3`（`H3_INT8_DQ=1`），并通过 `torch_npu.npu_format_cast` 将 DiT 主干线性层权重转换为昇腾 NZ 格式（`H3_W8A8_NZ=1`）。
   - **DiT 专属 BF16 FIA 与 RoPE 对齐**：将 DiT 注意力升级为 BF16 `torch_npu.npu_fused_infer_attention_score`（`H3_DIT_FIA=dit_only`，避开 2 层 RefinerBlock 保护音质），叠加 `bnsd_v3` 布局（`H3_DIT_FIA_LAYOUT=bnsd_v3`）与 RoPE head-dim 128 对齐补齐（`H3_DIT_ROPE_PAD128=1`）。
   - **自研 Ascend C `b2_qkv_norm_rope` 融合核与生命周期瘦身（`15_dit_fused_qkv_rope.patch`，`H3_DIT_FUSED_QKV_ROPE=1`）**：将 DiT `Q/K RMSNorm + Split-Half 3D RoPE + BNSD Transpose + Pad128` 融合为单核原地写回（`h3_qkv_norm_rope_kernel.cpp`、`host_bind.cpp`、`CMakeLists.txt`），并立即释放 `qkv` / `qn, kn, vb`（提前释放 `1.20 GiB` 瞬态显存）。单测 **`100.00000% 0-ULP`**（`107.57M` 元素 `0 diff`）、**`9,600/9,600`** 命中 `0` 回退、**`48/48` H.264 与 WAV PCM MD5 逐字节一致**。
   - **自研 Ascend C `phase8_2a_mod_norm` 融合核与原地写回（`16_dit_fused_mod_norm.patch`，`H3_DIT_FUSED_MOD_NORM=1`）**：将 DiT `RMSNorm/LayerNorm + AdaLN Modulate` 融合为单核原地写回（`h3_mod_norm_kernel.cpp`、`host_bind.cpp`、`CMakeLists.txt`）。单测 **`100% 0-ULP`**、**`48/48` H.264 与 WAV PCM MD5 逐字节一致**、NPU 1 热态显存反降 `-1.46 GiB`（`24.31–24.93 GiB`），`T_denoise` 首破 `20 s` 至 **`19.5832 s`**。
2. **尾延迟根因排查与治理（`model.py`）**：
   - 慢步遥测证实：NPU 1 偶发慢轮表现为 FIA 外部数据搬入耗时拉长（`27.28 → 46.00 ms`），Cube/Vector 计算核时持平，224 个采样点全部维持 `1650 MHz / reason=0`——据此**排除早期板级功耗墙节流假设**。
   - 跨请求常驻复用约 `205 MiB` 的 FIA `.out()` 输出缓冲（`H3_DIT_FIA_PERSIST_OUT=1`），消除 `empty_cache()` 引起的缓冲抖动，将 NPU 1 热极差从 `1.14 s` 收敛至 **`0.11 s`**，达成 **`0/120` 慢步**且音画逐字节无损。*（`empty_cache()` 释放物理段后的物理页 / HBM Bank 重映射作为工作假设单列，驱动层尚无直接探针实证。）*
3. **Video VAE NPU 算子融合、FP16 PFA 与原生 `tile=256` 合批解码（`vae.py`）**：
   - **36 层 ViT NPU 基础融合算子（源码默认开启）**：将 `ViT3DDecoder` 中的 RMSNorm、SwiGLU 与 split-half 3D RoPE 全部替换为 `torch_npu.npu_rms_norm`（`H3_VAE_RMS`）、`torch_npu.npu_swiglu`（`H3_VAE_SWIGLU`）与 `torch_npu.npu_rotary_mul`（`H3_VAE_ROPE`）。
   - **FP16 PFA 与原生 `tile=256` 合批解码**：严格保持原生洁净 `tile_size=256`（`H3_VVAE_TILE_SIZE=256`）确保 3D RoPE 处于训练分布内、零 16 px 网格伪影；开启 FP16 PFA（`H3_VVAE_PFA_FP16=1`），将解码最小重叠由 `64` 缩窄至 `32 px`（`864×480` 空间分块从 `5×3=15` 块降至 `4×2=8` 块），叠加 `tile_batch=2`（`H3_VVAE_TILE_BATCH=2`，`48 tiles → 24 batches`），将 Video VAE 解码从 **`18.64 s` 压降至 `4.17 s`**。
4. **Audio VAE 零损多相分解加速（`audio_vae.py`）**：
   - 将 AudioVAE 全部 127 次 `UpSample1d` 与 7 次 `BigVGAN` `ConvTranspose1d` 精确多相分解为常规 `groups=C` `conv1d`（`H3_AVAE_POLYPHASE=1`），纯 Python 属性 `_h3_poly_cache` 以 `(device, data_ptr, _version)` 为键保存单份缓存，并在 `_apply()` 中随卸载自动清理。
   - 节点 `121`（Audio VAE）由 **`1.10 s` 压降至 `0.30 s`（`-73.1%`，单模块 `9.39×`）**，8 卡实测 **`48/48` H.264 裸流与 WAV PCM MD5 100% 逐字节零损一致**（CPU/NPU 单测 `max_err = 0.000e+00 / raw_f32_eq = True`）。
5. **模型 + 双 VAE 显存常驻与流式 MP4 封装（`samplers.py`、`nodes_minimax_h3.py`、`video_types.py`）**：
   - DiT 与 Video/Audio 双 VAE 常驻 HBM（`H3_KEEP_MODEL=1`、`H3_KEEP_VAE_RESIDENT=all`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`），热态服务端 `offload = 0.000 s`，8 卡 Peak HBM 净降 **`~1.3 GiB`**（`31,707 → 30,354–30,401 MiB`）。
   - 连续 uint8 排布（`H3_ENCODE_CONTIG_U8=1`）、批量帧转换（`_bulk_u8_frames`）叠加流式 MP4 编码（`StreamH264Encoder`、`H3_STREAM_ENCODE=1`）将 `x264` 与 Video VAE 重叠，`T_encode` 从 **`2.39 s` 降至 `0.43–0.49 s`**。
6. **异构常驻远程 TE 与 `Lookahead=4` 多 Prompt 调度（`nodes_minimax_h3.py`、`scripts/te_resident_server.py`、`scripts/bench_1b_hetero_multi_prompt.py`）**：
   - 将 DP8 同步栅栏中最慢的 NPU 6 专职部署为常驻 `25.9 GB` Qwen3-VL 文本编码器 HTTP 服务（`te_resident_server.py`、`H3_REMOTE_TE_URL`、`H3_TE_CACHE_DIR`），其余 7 张快卡（NPU 0–5, 7）常驻 DiT+VAE 异步抢单并叠加 `Lookahead=4` 预编码。
   - 彻底消除随机多 Prompt 负载下的 DiT 卸载抖动（热态 DiT 卸载 `0` 次、`T_cond` `46.19 → 0.47 s`、Host RAM `759.09 → 92.10 GiB`、`24/24` H.264 & WAV PCM MD5 逐字节一致）。
7. **可选设备侧逐拍计时与 NPU Profiler 埋点（`custom_nodes/ComfyUI-MiniMax-H3-Turbo/__init__.py`）**：
   - 提供不影响采样数学逻辑的设备侧逐拍事件计时（`H3_DEVICE_STEPS`）与 `torch_npu.profiler` 抓包开关（`H3_PROFILE_DIR`，默认关闭）。

---

## 3. 代码集成与快速启用

本仓库同时提供**完整可直接覆盖的优化后源码（[src/](src/)）**与**基于干净上游 ComfyUI 的统一 `Before → After` 补丁集（[patches/](patches/)，标准 `git apply -p1`，已验证 `0-fuzz / 0-reject`）**：

| 顺序 | 统一补丁（`Before → After`） | 完整源码（`src/`） | 包含的全部改动 |
|---:|---|---|---|
| 1 | [01_dit_model_opt.patch](patches/01_dit_model_opt.patch)（`+502` 行） | `comfy/ldm/minimax/model.py` | NPU RMSNorm / RoPE 融合、`H3_PFA`、DiT BF16 FIA（`dit_only`, `bnsd_v3`）、RoPE PAD128、常驻 `.out()` 缓冲 |
| 2 | [02_vvae_opt.patch](patches/02_vvae_opt.patch)（`+214` 行） | `comfy/ldm/minimax/vae.py` | NPU RMSNorm / SwiGLU / 3D RoPE 融合（`H3_VAE_*`）、Video VAE FP16 PFA、原生 `tile=256 / ov=32 / B=2`、流式解码 |
| 3 | [03_avae_polyphase.patch](patches/03_avae_polyphase.patch)（`+303` 行） | `comfy/ldm/minimax/audio_vae.py` | Audio VAE 零损多相分解 `groups=C` `conv1d`（`-73.1%`）与 `_apply` 缓存自动清理 |
| 4 | [04_ops_int8_nz.patch](patches/04_ops_int8_nz.patch)（`+181` 行） | `comfy/ops.py` | NPU RMSNorm/SwiGLU 融合（`_NpuFusedActivations`）、INT8 动态量化（`H3_INT8_DQ`）、W8A8 NZ（`H3_W8A8_NZ`） |
| 5 | [05_samplers_vae_residency.patch](patches/05_samplers_vae_residency.patch)（`+47` 行） | `comfy/samplers.py` | 双 VAE HBM 常驻（`H3_KEEP_VAE_RESIDENT=all`） |
| 6 | [06_video_types_stream_encode.patch](patches/06_video_types_stream_encode.patch)（`+280` 行） | `comfy_api/latest/_input_impl/video_types.py` | 批量帧转换、连续 uint8 排布（`H3_ENCODE_CONTIG_U8`）与流式 MP4 封装器（`StreamH264Encoder`） |
| 7 | [07_nodes_stream_encode.patch](patches/07_nodes_stream_encode.patch)（`+42` 行） | `comfy_extras/nodes_minimax_h3.py` | 模型常驻（`H3_KEEP_MODEL=1`）与解码到编码流式交接（`H3_STREAM_ENCODE=1`） |
| 8 | [08_turbo_sampler_telemetry.patch](patches/08_turbo_sampler_telemetry.patch)（`+101` 行） | `custom_nodes/ComfyUI-MiniMax-H3-Turbo/__init__.py` | *（可选）* 设备侧逐拍耗时（`H3_DEVICE_STEPS`）与 NPU Profiler（`H3_PROFILE_DIR`）埋点 |
| 9 | [15_dit_fused_qkv_rope.patch](patches/15_dit_fused_qkv_rope.patch) | `comfy/ldm/minimax/model.py` *（叠加于 01 之上）* | 自研 Ascend C `b2_qkv_norm_rope` 融合核接入（`H3_DIT_FUSED_QKV_ROPE`）与 `1.20 GiB` 显存生命周期瘦身 |
| 10 | [16_dit_fused_mod_norm.patch](patches/16_dit_fused_mod_norm.patch) | `comfy/ldm/minimax/model.py` *（叠加于 15 之上）* | 自研 Ascend C `phase8_2a_mod_norm` 融合核接入（`H3_DIT_FUSED_MOD_NORM`）与原地写回 |
| 11 | [17_remote_te_hetero.patch](patches/17_remote_te_hetero.patch) | `comfy_extras/nodes_minimax_h3.py` *（叠加于 07 之上）* | 1B 异构远程常驻 TE RPC 与缓存接入（`H3_REMOTE_TE_URL`、`H3_TE_CACHE_DIR`） |

```bash
# 方式 A：在干净上游 ComfyUI 根目录按序应用 Before -> After 补丁
(cd patches && sha256sum -c SHA256SUMS.txt)
for p in /path/to/repo/patches/*.patch; do
  git apply -C0 -p1 "$p"
done

# 方式 B：直接覆盖完整优化源码文件
cp -r /path/to/repo/src/* /path/to/ComfyUI/

# 编译两套自研 Ascend C 融合核（纯源码位于 ascendc/，需 CANN 8.5.0）
(cd /path/to/repo/ascendc/b2_qkv_norm_rope && cmake -B build && cmake --build build -j)
(cd /path/to/repo/ascendc/phase8_2a_mod_norm && cmake -B build && cmake --build build -j)

# 启用 After 全量优化开关（取消环境变量即秒级回退默认基线）
source /path/to/repo/configs/optimized.env

# 可选：运行质量门禁脚本自检（25 项断言）
python3 /path/to/repo/scripts/qgate.py selftest
```

---

## 4. 8 卡实测基准（`Before` vs. `After`）

为严守口径、避免跨提示词混用，下面分别列示**生产基准（标准提示词）**与**公开样片同会话基准（`AV-SYNC-PROBE`）**。逐卡 NPU 0–7 指标、`ffprobe` 全检、`qgate` 报告与 MD5 明细见 [BENCHMARKS.md](BENCHMARKS.md) 与 [data/summary.json](data/summary.json)。

### 4.1 生产基准 — 标准提示词（`Before` vs. `After`）

| 指标 / 口径 | Before（原生基线） | **After（`6E-D-CLEAN+P16` 同步分轮）** | **After（1A 异步队列 160 热条）** | 提速 / 净变化 |
|---|---:|---:|---:|---:|
| ① `warm0` 冷启墙钟（8 条） | — | **`63.0 s`** | `65.75 s` | — |
| ② **热态墙钟（含 MP4 落盘）** | — | **`128.762 s`** *（40 条，`5/5` 全胜）* | **`471.535 s`** *（152 条满载窗）* | 全 160 条 `515.896 s` |
| ② **热态吞吐（`条/h`，`T_cond=0`）** | `435.6` *（48 条基线）* | **`1,118.34`** | **`1,160.46`** *（全 160 条 `1,116.50`）* | **`2.567×`** 同步 / **`2.664×`** 异步 |
| ③ 全 48 条含冷启吞吐（`条/h`） | `435.6` | **`901.12`**（`191.762 s`） | — | **`2.069×`** *（首破 `900`）* |
| ④ 公式稳态吞吐（`8×3600 / med_Total`） | `~451` | **`1,178.28`** | `1,177.09` | **`2.612×`**（`63.85 / 24.4425 s`） |
| 单条热中位耗时（`Total`） | `63.85 s` *（均值）* | **`24.4425 s`** | `24.4672 s` | **`-39.41 s`（`-61.7%`）** |
| ↳ `T_denoise` / `122` VVAE / `121` AVAE / `T_encode` | — | **`19.5832` / `4.1940` / `0.2848` / `0.4330 s`** | `19.6322` / `4.1883` / `0.1028` / `0.4394 s` | 热态 `offload = 0.0000 s` |
| 8 卡 Peak HBM Device（`MiB`） | — | **`30,362 MiB`** | `30,363 MiB` | `0 OOM`（NPU 1 热态 `-1.46 GiB`） |
| 热态慢步（`s24 > med + 0.35 s`） | — | **`0/120`（`0.00%`）** | **`0/480`（`0.00%`）** | `med_s24 = 4.8457 / 4.8418 s` |
| 整机 8 卡功耗 均值 / 峰值（`W`） | — | **`2,104.0` / `2,745.8 W`** | `2,298.5 / 2,762.7 W` | — |
| 画质、零损 MD5 与算子命中 | 洁净（`grid16 1.250–1.258`） | **`48/48` 逐字节同 MD5（vs. P15）** | **`160/160 ffprobe PASS`** | 双核 **`100% 0-ULP`** · **`12.2 万+` 次 `0` 回退** |

### 4.2 全随机多 Prompt 生产基准 — `1B` 异构 `1 TE + 7 DiT`（`Lookahead=4`）

| 测试负载 | Before / DP8 | **`After`（`1B` 1 TE + 7 DiT）** | 提速 / 净变化 |
|---|---:|---:|---:|
| **同题 24 条全互异 Prompt**（`条/h`，落盘） | `321.53` | **`777.13`** | **`2.417×`** · **`24/24` MD5 逐字节一致** |
| ↳ `med_Total` / `T_cond` / `P99`（`s`） | `75.05` / `46.19` / `129.18` | **`25.49` / `0.47` / `39.48`** | **`-66.0%`** / **`-99.0%`** / **`-69.4%`** |
| ↳ Host RAM 峰值（`GiB`）/ 热态 DiT 卸载 | `759.09 GiB` | **`92.10 GiB`** / **`0`** | **`-87.9%`** Host RAM · `0 OOM` |
| **80 条全新未缓存互异 Prompt**（`条/h`，落盘） | `321.53` *（24 条 DP8）* | **`881.16`**（`326.84 s`） | **`2.740×`** *（74 条稳态 `880.09/h`）* |
| ↳ Lookahead 命中 / `med_Total` vs. `mean`（`s`） | — | **`73/73 (100%)`** 第 2 波起（总 `91.2%`） | `25.52 s` med / `28.6 s` mean *（动态 `S` CANN 缓存）* · `80/80 ffprobe PASS` |

### 4.3 公开样片同会话基准 — `AV-SYNC-PROBE`（同会话 8 卡 `Before` vs. `After`，96 条）

*注：全部 96 条（`48 Before + 48 After`）在同会话 8×910B4 上顺序实测完成（`After` 启用全量 `configs/optimized.env`，含 AudioVAE 多相分解与自研 Ascend C `b2_qkv_norm_rope` 融合核），8/8 卡产出 H.264 与 WAV PCM MD5 与 `videos/` 样片 100% 逐字节一致。*

| 指标 / 口径 | Before | **After** | After vs. Before |
|---|---:|---:|---:|
| ① `warm0` 冷启墙钟（8 条） | `92.2 s` | **`64.2 s`** | `-28.0 s`（`-30.37%`） |
| ② **后 40 热条墙钟（含 MP4 落盘）** | `334.319 s` | **`131.66 s`** | **`-202.659 s`**（5/5 热轮全胜） |
| ② **后 40 热条吞吐（`条/h`，`T_cond=0`）** | `430.73` | **`1,093.73`** | **`2.539×`（`+153.92%`）** |
| ③ 全 48 条含冷启吞吐（`条/h`） | `405.14` | **`882.26`**（`195.86 s`） | **`2.178×`（`+117.77%`）** |
| ④ 公式稳态吞吐（`8×3600 / med_Total`） | `444.99` | **`1,147.42`** | **`2.579×`（`+157.85%`）** |
| 单条热中位（`Total` / `T_denoise` / `122` VVAE / `121` AVAE / `T_encode`） | `64.72` / `42.08` / `18.99` / `1.24` / `2.38 s` | **`25.10` / `20.21` / `4.20` / `0.28` / `0.49 s`** | **`-39.62 s`**（逐对 `-39.52 s`） |
| 8 卡 Peak HBM Device（`MiB`） | `31,707` | **`30,403`** | **`-1,304 MiB`** |
| 热态慢步（`s24 > med + 0.35 s`） | `0/120`（`0.00%`） | **`0/120`（`0.00%`）** | 零反弹 |
| 中位 MP4 体积 / `v:0` 码率（`x264 crf=23.0`） | `0.8322 MB` / `1.348 Mbps` | **`0.8215 MB` / `1.329 Mbps`** | 与 Before 一致 |
| `qgate.py` 视觉 / `grid16` / 锐度 / 音频（`1201–1203`） | 参考基准 | **`3/3 PASS`**（`grid16 1.21–1.25`，锐度 `99.3%–102.6%`） | `CONDITIONAL (exit 0)` *（离线缺可选 `lpips/fvd/vbench`）* |

---

## 5. 质量门禁与 `AV-SYNC-PROBE` 音画同步验证（`1201 / 1202 / 1203`）

| After vs. Before | Seed | 画面 PSNR / SSIM | `grid16`（`Before → After`, `Δ`） | 双向锐度（`B/A`） | `media_spec_480p`（`体积 / v:0`） | 音频 PSNR / 频带余弦 | `qgate` 原始终判（`exit`） |
|---|---:|---|---|---|---|---|---:|
| **After** | `1201` | `34.982 dB` / `0.9344` | `1.2403→1.2454`（`+0.0052` **PASS**） | `99.28%`（**PASS**） | **PASS**（`0.7505 MB / 1.200 Mbps`） | `37.354 dB` / `0.9997`（**PASS**） | **`CONDITIONAL`**（`0`） |
| **After** | `1202` | `26.091 dB` / `0.8827` | `1.2283→1.2303`（`+0.0019` **PASS**） | `102.62%`（**PASS**） | **PASS**（`0.8058 MB / 1.302 Mbps`） | `30.242 dB` / `0.9982`（**PASS**） | **`CONDITIONAL`**（`0`） |
| **After** | `1203` | `32.850 dB` / `0.9138` | `1.2039→1.2061`（`+0.0021` **PASS**） | `101.07%`（**PASS**） | **PASS**（`0.8570 MB / 1.393 Mbps`） | `40.425 dB` / `0.9996`（**PASS**） | **`CONDITIONAL`**（`0`） |

- **`seed=1202` 音画同步案例** *（有效触发中段强闪光的唯一子样本 `N_eff = 1`）*：Before 与 After 的片头 Kick 起音均锁死 **`384.0 ms`**、主白闪均锁死 **`f064`（`2666.7 ms`）**，军鼓 `1–12 kHz` 谱通量峰值相差仅 **`2.0 ms`（`0.05` 帧）**（`2798.0` vs. `2796.0 ms`），且 After 音画贴合更紧（`+1.81 f` vs. `+2.72 f`）。`1202` 像素级 PSNR 偏低（`26.09 dB`）系 Before 基线自身在 `f25–f27` 多出一次提示词未要求的杂闪（`ΔY=+28.1`），而 After 精准执行了单次主闪光。
- **跨卡确定性**：8/8 张 NPU 卡在全部锚点种子上产出 H.264 裸流与 WAV PCM（`s16le 32k 2ch`）MD5 **100% 逐字节一致**。

---

## 6. 实测证伪与淘汰实验清单（910B4 / CANN 8.5.0）

- **ACLGraph 整图捕获**：端到端 `-0.35%`（该负载不存在明显 Host 派发空隙）。
- **DiT Attention FP16**：触发音频 NaN 崩溃。
- **Attention per-tensor 低比特量化**：数值误差约 `100%`。
- **全量 202 次 FIA（含 2 层 RefinerBlock）**：`seed=1202` 音频 PSNR 跌至 `28.915 dB`（`FAIL`），收窄至 `dit_only` 后恢复通过。
- **将 `W8A8_NZ` 扩展至 `DiT fc2 / out_proj` 及 Video VAE**：总收益低于立项阈值（`+0.17 s/条`），不采纳。
- **Audio VAE FP16 / HF32**：HF32 与默认等价（`0 ms`），FP16 引入音质风险（`PSNR = 30.64 dB`、`max_abs_err = 0.3286`）——已由零损多相分解 `conv1d` 替代。
- **Video VAE `tile=256 / ov=32` 下 `tile_batch=8`**：反慢 **`+198.28 ms`**（`4,282.97` vs. `4,084.69 ms`）且多占 `+494.3 MiB` 峰值分配；确认 `B=2` 最优。
- **Video VAE 朴素 `ROPE_PAD64`（右补零至 64 维）**：`ViT3DDecoder` 在 `[:48]` 采用 split-half 3D RoPE（`[0..23]` 与 `[24..47]` 配对），朴素右补零引发严重 half 通道串道（`max_abs_err = 6.9873`）。
- **Video VAE FP16 BSND PFA**：虽与 BNSD 数值逐位等价（`max_abs_err = 0.0`），但 3 组实现均慢 **`+119–184 ms`**（`4,183–4,248 ms` vs. `4,064 ms` BNSD）。
- **DiT FIA FP16 / DiT FIA INT8（静默仅读 `[0]`）/ Stage A / Ascend C B1（Hadamard+DQ）**：DiT FIA FP16 触发音频 NaN；DiT FIA INT8 静默仅读取 `[0]` 分片导致失真；Stage A 与 Ascend C B1 已被自研 `b2_qkv_norm_rope` 全面替代。

---

## 7. 仓库目录结构

```text
.
├── README.md                                  # 英文说明与 Before vs. After 基准总览
├── README_zh.md                               # 中文说明与 Before vs. After 基准总览
├── BENCHMARKS.md                              # 完整 8 卡 Before vs. After 数据、NPU 0–7、ffprobe、qgate 与 MD5
├── configs/
│   ├── optimized.env                          # After 完整优化环境变量配置
│   └── h3_480p_4step_no_clip.api.json         # 1B 远程 TE 模式无 CLIP 节点工作流配置
├── patches/
│   ├── 01_dit_model_opt.patch                 # 统一 Before -> After 补丁集（git apply -p1）
│   ├── ...
│   ├── 08_turbo_sampler_telemetry.patch
│   ├── 15_dit_fused_qkv_rope.patch            # 补丁 15：自研 Ascend C 融合核与显存生命周期瘦身
│   ├── 16_dit_fused_mod_norm.patch            # 补丁 16：自研 Ascend C 2A ModNorm 融合核与原地写回
│   ├── 17_remote_te_hetero.patch              # 补丁 17：1B 异构远程常驻 TE RPC 接入
│   └── SHA256SUMS.txt
├── ascendc/
│   ├── b2_qkv_norm_rope/                      # 自研 Ascend C 纯源码目录（无二进制产物）
│   │   ├── h3_qkv_norm_rope_kernel.cpp
│   │   ├── host_bind.cpp
│   │   └── CMakeLists.txt
│   └── phase8_2a_mod_norm/                    # 自研 Ascend C 2A 纯源码目录（无二进制产物）
│       ├── h3_mod_norm_kernel.cpp
│       ├── host_bind.cpp
│       └── CMakeLists.txt
├── src/                                       # 完整可直接覆盖的 ComfyUI 优化后源码
│   ├── comfy/ldm/minimax/{model.py,vae.py,audio_vae.py}
│   ├── comfy/{ops.py,samplers.py}
│   ├── comfy_api/latest/_input_impl/video_types.py
│   ├── comfy_extras/nodes_minimax_h3.py
│   └── custom_nodes/ComfyUI-MiniMax-H3-Turbo/__init__.py
├── scripts/
│   ├── bench_1a_workstealing.py               # 8 卡 1A 全局抢单异步连续队列长压脚本
│   ├── bench_1b_hetero_multi_prompt.py        # 1B 异构 Lookahead=4 多 Prompt 压测脚本
│   ├── te_resident_server.py                  # 常驻 Qwen3-VL TE HTTP 服务（NPU 6）
│   └── qgate.py                               # 质量门禁脚本（PSNR/SSIM、grid16、双向锐度、媒体规格、音频）
├── data/
│   └── summary.json                           # 脱敏后的机器可读 Before vs. After 完整评测数据
├── frames/
│   ├── compare_1205_before_after.png          # Before vs. After 双栏 4× 最近邻局部放大对比图
│   └── {before,after}_f{000,054,064}.png
└── videos/
    ├── before.mp4                        # Before（基线）样片
    └── after.mp4                         # After（完整优化）样片
```
