# MiniMax-H3 8×昇腾 910B4（CANN 8.5.0）推理优化实践与基准评测

[English](README.md) | [中文](README_zh.md)

记录 **MiniMax-H3**（`864×480`、107 帧 @ 24 fps、4 步 Turbo LoRA 音画联合生成）在 **8×Ascend 910B4（32 GiB HBM/卡，CANN 8.5.0）** 上从 **`Step 0` → `Step 1` → `Step 2`（`Step 2.1–2.4`）** 的工程优化路径、启动配置与同会话基准实测。

![Step 0 / Step 1 / Step 2 画质对比（seed=1202，4× 最近邻局部放大）](frames/compare_1202_grid_zoom.png)

> **核心实测（`Step 0 → Step 1 → Step 2`，同会话公开基准）**  
> - **稳态吞吐（`T_cond = 0`）**：**`432.51` → `799.90` → `1,042.90 条/h`**（较 Step 0 提速 **`2.411×`**；较 Step 1 再提速 **`+30.38%`**，同步修复 Step 1 的 16 px 周期网格问题，8 卡 Peak HBM 下降 `1,306 MiB` 至 `30,401 MiB`）。
> - **测试口径**：`8× Ascend 910B4（32 GiB/卡）` · `864×480` · `107 帧 @ 24 fps（4.458 s）` · `4-step Turbo LoRA` · **`T_cond = 0`（同 Prompt 与首尾帧命中条件缓存、换 seed）** · **计入 H.264/AAC MP4 编码与落盘**。
> - **换 Prompt 重载安全（独立单卡压测）**：在 **Step 2** 配置下切换新 Prompt，完整触发 DiT 卸载与 **`25.9 GB`（`25,883.83 MB`）Qwen3-VL 文本编码器重载**——实测 **`3/3` 次切换全部 `0 OOM`**，`npu-smi` 峰值显存 **`30,646 MiB`**，紧接热轮自动恢复至 `26.37 s`。

---

## 1. 可播放样片与评测提示词（`seed=1202`）

以下三段视频为同会话 8 卡实测 `NPU 0` 原始产出（与上方 4× 放大对比图严格一致，支持页内直接播放；仓库 `videos/` 同时保留原始 MP4 供离线校验）：

#### Step 0 — 基线（`0.9300 MB` · `v:0 1.524 Mbps` · `grid16 1.2283 PASS` · `SHA-256 ec71007bb51e`）
无损关键帧：[f000](frames/step0_1202_f000.png) · [f054](frames/step0_1202_f054.png) · [f064](frames/step0_1202_f064.png)  
*注：在 `seed=1202` 上，未修改的 Step 0 基线自身在 `~1.1 s`（`f25–f27`）出现一次提示词未要求的早期杂闪，主白闪与 Step 2 同在 `2.67 s`（`f064`）。*

https://github.com/user-attachments/assets/04d89469-6c59-4e6c-92ed-77d5341fa39d

#### Step 1 — 初始优化（含 `tile=512` 退化 · `1.8696 MB` · `v:0 3.211 Mbps` · `grid16 1.5200 FAIL` · `SHA-256 e2231c5a95f8`）
无损关键帧：[f000](frames/step1_1202_f000.png) · [f054](frames/step1_1202_f054.png) · [f064](frames/step1_1202_f064.png)

https://github.com/user-attachments/assets/3c144008-8040-4131-a486-8b3621b007e3

#### Step 2 — 完整优化（`Step 2.1–2.4` · `0.8058 MB` · `v:0 1.302 Mbps` · `grid16 1.2303 PASS` · `SHA-256 61f45b1c5508`）
无损关键帧：[f000](frames/step2_1202_f000.png) · [f054](frames/step2_1202_f054.png) · [f064](frames/step2_1202_f064.png)

https://github.com/user-attachments/assets/5482af83-08c9-4de1-a478-fa9cfc91b6d7

### 评测提示词与首尾帧输入（`AV-SYNC-PROBE`）

- **首尾帧输入**：`mecha_dragon_lightning.png` → `red_superboy_on_city_roof.png`
- **提示词全文（`SHA-1: b032bf7bd152ac5e0776274916a4072276be4292`）**：

```text
Use the supplied first frame as the exact opening composition and the supplied last frame as the exact ending composition. Create one smooth 4.46-second cinematic transition from the mechanical dragon to the red-clad young hero on the rooftop, keeping geometry consistent without abrupt cuts, subtitles, or watermarks.

Use minimal, sparse sound design with no vocals and no background music. At the very start, play one short, deep kick-drum hit, followed by a clear quiet pause. Around the middle of the transition, trigger a single intense white lightning flash that briefly brightens the entire frame, paired at the exact flash onset with one sharp, dry snare hit. Let the snare decay naturally into quiet rooftop wind for the final second.
```

---

## 2. 优化拆解（`Step 0 → Step 1 → Step 2.1–2.4`）

所有新增优化均由环境变量隔离控制（14 个 Step 2 开关在源码中默认关闭，零改源码即可做 A/B 对照或秒级回退）：

- **Step 0 — 基线**：原生未优化路径，Video VAE 默认 `tile_size=256`（`432.51 条/h`，单条 `64.12 s`，Peak HBM `31,707 MiB`；无需设置优化开关）。
- **Step 1 — 初始优化**：开启 INT8 DiT（`H3_INT8_DQ=1`）、模型常驻（`H3_KEEP_MODEL=1`）及基础 PFA/RoPE/RMSNorm 融合（`799.90 条/h`，单条 `35.30 s`），但存在 `tile_size=512` 写死带来的 16 px 周期网格退化。
- **Step 2 — 完整优化**（[configs/step2.env](configs/step2.env)，`1,042.90 条/h`，单条 `26.70 s`），通过 `patches/` 中的 12 个增量补丁分四个子阶段实现：
  - **Step 2.1 — 注意力与量化计算优化（DiT + VAE）**：
    - DiT 层启用 BF16 `npu_fused_infer_attention_score`（`H3_DIT_FIA=dit_only`，避开 2 层 RefinerBlock 以保护音质）与 `bnsd_v3` 布局（`H3_DIT_FIA_LAYOUT=bnsd_v3`）。
    - Video VAE 启用 FP16 PFA（`H3_VVAE_PFA_FP16=1`），DiT 线性层启用 W8A8 NZ 格式（`H3_W8A8_NZ=1`）与 RoPE head-dim 128 对齐补齐（`H3_DIT_ROPE_PAD128=1`）。
  - **Step 2.2 — 双 VAE 显存常驻与流式编码**：
    - Video/Audio 双 VAE 常驻 HBM（`H3_KEEP_VAE_RESIDENT=all` + `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`），热态服务端 `offload = 0.000 s`，8 卡 Peak HBM 降低 `1,306 MiB`（`31,707 → 30,401 MiB`）。
    - 连续 uint8 排布（`H3_ENCODE_CONTIG_U8=1`）叠加流式编码（`H3_STREAM_ENCODE=1`），`T_encode` 由 `2.39 s` 降至 `0.49 s`。
  - **Step 2.3 — NPU 1 尾延迟根因排查与治理**：
    - 慢步遥测显示：NPU 1 偶发慢轮表现为 FIA 外部数据搬入耗时拉长（`27.28 → 46.00 ms`），Cube/Vector 计算核时持平，224 个慢步采样点均维持 `1650 MHz / reason=0`——据此**排除了早期的板级功耗墙节流假设**（已撤回）。
    - 跨请求复用约 `205 MiB` 的常驻 FIA `.out()` 输出缓冲（`H3_DIT_FIA_PERSIST_OUT=1`）后，消除 `empty_cache()` 带来的缓冲抖动，NPU 1 热极差从 `1.14 s` 收敛至 `0.10–0.16 s`（`0/120` 慢步，音画逐字节无损）。*（`empty_cache()` 释放物理段后的物理页 / HBM Bank 重映射差异作为工作假设单列，驱动层尚无直接探针实证。）*
  - **Step 2.4 — 原生 `tile=256` 网格修复与合批解码**：
    - Step 1 将 Video VAE `tile_size` 写死为 `512`，触发 `ViT3DDecoder` 3D RoPE 2× 空间外推，导致 `16×16` patch 边界周期撕裂（`grid16 1.51–1.60`、Laplacian `155%–205%`、`x264 crf=23` 体积膨胀 `2.28×`–`2.6×`）。
    - 恢复原生 `tile_size=256`，将解码最小重叠由 `64` 缩窄到 `32 px`（`864×480` 空间分块从 `5×3=15` 块降至 `4×2=8` 块）并开启 `tile_batch=2`（`48 tiles → 24 batches`），消除网格的同时 Video VAE 解码比 Step 1 再快 **`-2.11 s`**，并带动 `x264` 编码提速。

### 补丁清单与启用方式

[patches/](patches/) 中的 12 个增量补丁均已规范为标准 `git apply -p1` 相对路径；所有新增开关在源码中默认关闭，[configs/step2.env](configs/step2.env) 仅列出需要显式开启的非默认项（清空环境变量即可回到默认行为）：

| 顺序 | 补丁文件 | 目标文件 | 对应阶段 |
|---:|---|---|---|
| 1 | [01_vvae_pfa_fp16.patch](patches/01_vvae_pfa_fp16.patch) | `comfy/ldm/minimax/vae.py` | Step 2.1（Video VAE FP16 PFA） |
| 2 | [02_dit_fia_bf16.patch](patches/02_dit_fia_bf16.patch) | `comfy/ldm/minimax/model.py` | Step 2.1（DiT BF16 FIA） |
| 3 | [03_encode_contig_u8.patch](patches/03_encode_contig_u8.patch) | `comfy_api/latest/_input_impl/video_types.py` | Step 2.2（连续 uint8 排布） |
| 4 | [04_dit_w8a8_nz.patch](patches/04_dit_w8a8_nz.patch) | `comfy/ops.py` | Step 2.1（DiT W8A8 NZ 权重） |
| 5 | [05_dit_bnsd_v3.patch](patches/05_dit_bnsd_v3.patch) | `comfy/ldm/minimax/model.py` | Step 2.1（BNSD v3 布局辅助） |
| 6 | [06_dit_fia_dit_only.patch](patches/06_dit_fia_dit_only.patch) | `comfy/ldm/minimax/model.py` | Step 2.1（FIA 仅作用于 DiT） |
| 7 | [07_keep_vae_resident.patch](patches/07_keep_vae_resident.patch) | `comfy/samplers.py` | Step 2.2（双 VAE 常驻 HBM） |
| 8 | [08_stream_encode.patch](patches/08_stream_encode.patch) | `vae.py`、`nodes_minimax_h3.py`、`video_types.py` | Step 2.2（流式 MP4 编码） |
| 9 | [09_dit_fia_layout.patch](patches/09_dit_fia_layout.patch) | `comfy/ldm/minimax/model.py` | Step 2.1（FIA `bnsd_v3` 布局） |
| 10 | [11_dit_rope_pad128.patch](patches/11_dit_rope_pad128.patch) | `comfy/ldm/minimax/model.py` | Step 2.1（RoPE 128 对齐补齐） |
| 11 | [12_dit_fia_persist_out.patch](patches/12_dit_fia_persist_out.patch) | `comfy/ldm/minimax/model.py` | Step 2.3（FIA `.out()` 常驻缓冲） |
| 12 | [13_vvae_tile_fix.patch](patches/13_vvae_tile_fix.patch) | `comfy/ldm/minimax/vae.py` | Step 2.4（`tile=256 / ov=32 / B=2`） |

```bash
# 1. 校验补丁完整性
(cd patches && sha256sum -c SHA256SUMS.txt)

# 2. 在 ComfyUI 根目录按序应用全部补丁
for p in /path/to/repo/patches/*.patch; do
  git apply -C0 -p1 "$p"
done

# 3. 启用 Step 2 非默认优化开关（取消环境变量即回退默认行为）
source configs/step2.env
```

---

## 3. 同会话 8 卡基准实测（`Step 0 → Step 1 → Step 2`）

全部 **144 条** 成片（3 阶段 × 8 卡 × 6 轮 = 48 条/阶段，含 1 轮冷启动 + 5 轮热态实测）在同一 CANN 8.5.0 容器内顺序跑完，阶段间校验 8 卡完全空闲。逐卡明细、144/144 `ffprobe` 审计及跨卡 MD5 见 [BENCHMARKS.md](BENCHMARKS.md) 与 [data/summary.json](data/summary.json)。

| 指标 / 口径 | Step 0（基线） | Step 1（`tile=512`） | **Step 2（`Step 2.1–2.4`）** | Step 2 vs Step 1 | **Step 2 vs Step 0** |
|---|---:|---:|---:|---:|---:|
| ① `warm0` 冷启墙钟（8 条） | `91.3 s` | `61.6 s` | **`63.6 s`** | `+2.0 s` | `-27.7 s` |
| ② **后 40 热条墙钟（含 MP4 落盘）** | `332.937 s` | `180.022 s` | **`138.076 s`** | `-41.946 s` | **`-194.861 s`** |
| ② **后 40 热条吞吐（`条/h`，`T_cond=0`）** | `432.51` | `799.90` | **`1,042.90`** | `1.304×`（`+30.38%`） | **`2.411×`（`+141.13%`）** |
| ③ 全 48 条含冷启吞吐（`条/h`） | `407.32` | `715.17` | **`856.82`** | `1.198×`（`+19.81%`） | **`2.104×`（`+110.36%`）** |
| ④ 公式稳态吞吐（`8×3600 / med_Total`） | `449.17` | `815.79` | **`1,078.74`** | `1.322×`（`+32.23%`） | **`2.402×`（`+140.16%`）** |
| 8 卡 Peak HBM Device（`MiB`） | `31,707` | `31,696` | **`30,401`** | **`-1,295 MiB`** | **`-1,306 MiB`** |
| 热态慢步（`s24 > med + 0.35 s`） | `0/120`（`0.00%`） | `0/120`（`0.00%`） | **`0/120`（`0.00%`）** | — | — |
| 整机 8 卡功耗 均值 / 峰值（`W`） | `1,624.7` / `2,156.1` | `2,052.0` / `2,550.1` | **`2,075.4` / `2,691.5`** | — | — |
| 中位文件体积 / `v:0` 码率（`x264 crf=23`） | `0.8322 MB` / `1.348 Mbps` | `1.8954 MB` / `3.256 Mbps`（膨胀 2.28×） | **`0.8215 MB` / `1.329 Mbps`** | 消除体积膨胀 | 回归基线体积 |
| 画质与 16 px 网格状态 | 洁净（`grid16 ≤ 1.24`） | **16 px 马赛克 `FAIL`**（`1.51–1.56`） | **洁净 `PASS`**（`1.21–1.25`） | 消网格且再提速 | 洁净且提速 `2.411×` |

### 后 40 热条单条细分耗时（中位数 & 同槽位成对中位差）

| 阶段指标（`s`） | Step 0 中位 | Step 1 中位 | **Step 2 中位** | Step 2 vs Step 1（`Δmed` / `paired Δ`） | Step 2 vs Step 0（`Δmed` / `paired Δ`） |
|---|---:|---:|---:|---:|---:|
| `Total`（`t_total_server_s`） | `64.1189` | `35.3031` | **`26.6978`** | `-8.6053` / `-8.6026` | `-37.4211` / `-37.3888` |
| `T_e2e(sum4)`（`T_te+T_cond+T_denoise+T_vae`） | `61.7271` | `33.1769` | **`26.2017`** | `-6.9753` / `-6.9461` | `-35.5255` / `-35.4849` |
| `T_denoise`（4 步 DiT） | `41.8977` | `25.6906` | **`20.9859`** | `-4.7047` / `-4.6713` | `-20.9118` / `-20.9430` |
| `T_vae`（`121` 音频 + `122` 视频） | `19.8674` | `7.4682` | **`5.2596`** | `-2.2086` / `-2.2387` | `-14.6078` / `-14.6054` |
| ↳ `121`（Audio VAE） | `1.2379` | `1.1801` | **`1.0988`** | `-0.0813` / `-0.0897` | `-0.1391` / `-0.1562` |
| ↳ `122`（Video VAE） | `18.6350` | `6.2918` | **`4.1769`** | `-2.1149` / `-2.0875` | `-14.4580` / `-14.4462` |
| `T_encode`（MP4 编码落盘） | `2.3891` | `2.1086` | **`0.4879`** | `-1.6207` / `-1.6498` | `-1.9012` / `-1.9439` |

> **卸载耗时口径说明**：客户端 `runs.json` 未将热态模型/VAE 卸载耗时单独拆分（上表已移除三组均为 `0.0000` 的客户端 `offload` 行）。Step 0 / Step 1 的热态卸载开销实际计入 `T_e2e(sum4)` 与 `t_total_server_s` 之间的阶段间隙；服务端日志实证 Step 2（Step 2.2 `H3_KEEP_VAE_RESIDENT=all`）下 **`offload = 0.000 s`**（8/8 卡双 VAE 热重载为 `0`）。

---

## 4. 质量门禁与 `AV-SYNC-PROBE` 案例（`1201 / 1202 / 1203`）

### 质量门禁（`qgate.py v1.1.0`，参考 = 同会话 Step 0 NPU 0）

| 阶段 vs Step 0 | Seed | 视觉 PSNR / SSIM | `grid16`（`A → B`, `Δ`, 判定） | 双向锐度（`B/A`, 判定） | 存活（`Lap` / `Stats`） | 修订 `media_spec_480p`（体积 / `v:0`） | 音频 PSNR / 频带余弦 | 原始 `qgate` 终判（`exit`） |
|---|---:|---|---|---|---|---|---|---:|
| Step 1（`tile=512`） | `1201` | `20.958 dB` / `0.5625` | `1.2403→1.5578`（`+0.3702` **FAIL**） | `201.52%`（**FAIL**） | `PASS` / `FAIL` | `PASS`（`1.9211 MB / 3.302 Mbps`） | `31.389 dB` / `0.9852`（**FAIL**） | **`FAIL`**（`1`） |
| Step 1（`tile=512`） | `1202` | `21.201 dB` / `0.5674` | `1.2283→1.5200`（`+0.3303` **FAIL**） | `193.15%`（**FAIL**） | `PASS` / `FAIL` | `PASS`（`1.8696 MB / 3.211 Mbps`） | `24.294 dB` / `0.9954`（**FAIL**） | **`FAIL`**（`1`） |
| Step 1（`tile=512`） | `1203` | `22.464 dB` / `0.5660` | `1.2039→1.5114`（`+0.3356` **FAIL**） | `178.94%`（**FAIL**） | `PASS` / `FAIL` | `PASS`（`1.6915 MB / 2.890 Mbps`） | `35.528 dB` / `0.9973`（**PASS**） | **`FAIL`**（`1`） |
| **Step 2** | `1201` | `34.982 dB` / `0.9344` | `1.2403→1.2454`（`+0.0052` **PASS**） | `99.28%`（**PASS**） | `PASS` / `PASS` | `PASS`（`0.7505 MB / 1.200 Mbps`） | `37.354 dB` / `0.9997`（**PASS**） | **`CONDITIONAL`**（`0`） |
| **Step 2** | `1202` | `26.091 dB` / `0.8827` | `1.2283→1.2303`（`+0.0019` **PASS**） | `102.62%`（**PASS**） | `PASS` / `PASS` | `PASS`（`0.8058 MB / 1.302 Mbps`） | `30.242 dB` / `0.9982`（**PASS**） | **`CONDITIONAL`**（`0`） |
| **Step 2** | `1203` | `32.850 dB` / `0.9138` | `1.2039→1.2061`（`+0.0021` **PASS**） | `101.07%`（**PASS**） | `PASS` / `PASS` | `PASS`（`0.8570 MB / 1.393 Mbps`） | `40.425 dB` / `0.9996`（**PASS**） | **`CONDITIONAL`**（`0`） |

> **门禁注脚**：
> 1. **`seed=1202` 视觉 `26.091 dB` / SSIM `0.8827`**：源于 **Step 0 自身**在 `f25–f27` 出现了未要求的早期杂闪（`ΔY=+28.1`）及中段过渡微小节奏偏移，而 Step 2 仅渲染提示词要求的主白闪（`f064`）。结构与锐度无损（`grid16 Δ=+0.0019 PASS`、双向锐度 `102.62% PASS`，见 [compare_1202_grid_zoom.png](frames/compare_1202_grid_zoom.png)）。
> 2. **`CONDITIONAL (exit 0)`**：离线环境未安装可选重型感知包（`lpips`、`fvd`、`vbench` 标记 `SKIP`）；已执行的视觉、`grid16`、双向锐度（`[95%, 115%]`）、存活、媒体规格与音频门禁均 **`3/3` 全项 `PASS`**。
> 3. **确定性**：Step 0、Step 1、Step 2 在全部 3 个 seed 的 **8/8 卡**上均产出逐字节一致的 H.264 裸流与 WAV PCM（`s16le 32k 2ch`）MD5。

### `AV-SYNC-PROBE` 同 seed 音画同步案例

下表如实列出全部 3 个测试 seed。仅 `seed=1202` 触发了中段强白闪事件（`N_eff = 1`），故 **`1202` 严格定位为同 seed 同步案例**，不外推大样本命中率。

| Seed | 阶段 | Kick 起音（`ms` / 峰值） | 主白闪（`帧` / `ms` / `ΔY`） | 早期杂闪（`f5–f49`） | Snare 起音 `800–12k`（`ms`） | Snare 谱通量峰值（`ms`） | `Δframe`（`高频起音` / `谱通量峰`） |
|---:|---|---|---|---|---:|---:|---|
| **`1202`** *（案例）* | Step 0 | `384.0 ms`（`-5.3 dBFS`） | `f064` / `2666.7 ms`（`ΔY=+68.22`） | `f25`（`+21.1`）、`f26`（`+12.8`）、`f27`（`+28.1`） | `2780.0` | `2796.0` | `+2.72 f` / `+3.10 f` |
| **`1202`** | Step 1（`tile=512`） | `50.0 ms`（`-6.9 dBFS`） | `f064` / `2666.7 ms`（`ΔY=+88.09`） | 无（`0`） | `2742.0` | `2796.0` | `+1.81 f` / `+3.10 f` |
| **`1202`** | **Step 2** | **`384.0 ms`**（`-4.5 dBFS`） | **`f064` / `2666.7 ms`**（`ΔY=+74.04`） | **无（`0`）** | **`2742.0`** | **`2798.0`** | **`+1.81 f` / `+3.15 f`** |
| `1201` *（弱闪）* | Step 0 / Step 1 / **Step 2** | `20.0` / `54.0` / **`20.0 ms`** | `f052`（`+5.25` / `+8.07` / **`+6.04`**） | 无（`0`） | `1070` / `1030` / **`1070 ms`** | `1022` / `1078` / **`1022 ms`** | `-26.32 f` / `-27.28 f` / **`-26.32 f`** |
| `1203` *（弱闪）* | Step 0 / Step 1 / **Step 2** | `20.0` / `232.0` / **`20.0 ms`** | `f071` / `f065` / **`f071`**（`+6.87` / `+14.90` / **`+8.05`**） | 无（`0`） | `1018` / `1018` / **`1018 ms`** | `1032` / `1052` / **`1032 ms`** | `-46.57 f` / `-40.57 f` / **`-46.57 f`** |

- 在 `seed=1202` 上，Step 2 与 Step 0 的开场 Kick 起音（`384.0 ms`）及主白闪（`f064 / 2666.7 ms`）完全锁定，军鼓 `1–12 kHz` 谱通量峰值相差 **`2.0 ms`（`0.05` 帧）**（`2798.0` vs `2796.0 ms`）。
- Step 1 的 `tile=512` 编码端失真连带引起 3 个 seed 音频条件漂移（Kick 漂移至 `50.0 / 54.0 / 232.0 ms`，`1202` 音频 PSNR 跌至 `24.294 dB FAIL`）；Step 2.4 恢复原生 `tile=256` 后视觉网格与音频漂移同步解决。

---

## 5. 无效 / 淘汰尝试记录（910B4 / CANN 8.5.0 避坑）

- **ACLGraph 整图捕获**：端到端 `-0.35%`（当前负载下无明显主机下发空洞）。
- **DiT Attention FP16**：触发音频 NaN 崩溃。
- **Attention per-tensor 低比特量化**：约 `100%` 数值误差。
- **全量 202 次 FIA（含 2 层 RefinerBlock）**：`seed=1202` 音频 PSNR 降至 `28.915 dB`（`FAIL`）；收敛到 `dit_only` 后恢复达标。
- **扩展 `W8A8_NZ` 至 `DiT fc2 / out_proj` 及 Video VAE**：累计收益低于门槛（`+0.17 s/条`），放弃。
- **Audio VAE FP16**：`PSNR = 30.64 dB`、`max_abs_err = 0.3286`（音质风险）；HF32 与默认等价（`0 ms`）。
- **`tile=512` 下的 `B=2` 合批**：反慢 `+0.105 s/条` 且多占 `+401 MiB`（仅在 Step 2.4 恢复原生 `tile=256` + `ov=32` 后正向提速）。

---

## 6. 仓库目录结构

```text
.
├── README.md                       # 英文技术说明与基准汇总
├── README_zh.md                    # 中文技术说明与基准汇总
├── BENCHMARKS.md                   # 完整 8 卡指标、逐卡遥测、ffprobe、qgate 与 MD5 表
├── configs/
│   └── step2.env                   # Step 2 非默认优化开关（Step 2.1–2.4）
├── patches/
│   ├── 01_vvae_pfa_fp16.patch      # 12 个增量源码补丁（01–09、11–13）
│   ├── ...
│   ├── 13_vvae_tile_fix.patch
│   └── SHA256SUMS.txt
├── data/
│   └── summary.json                # 脱敏机器可读数据汇总
├── frames/
│   ├── compare_1202_grid_zoom.png  # 三阶段 4× 最近邻局部对比图（seed=1202）
│   └── step{0,1,2}_1202_f{000,054,064}.png
└── videos/
    ├── step0_1202.mp4              # Step 0 原始样片（seed=1202，供离线校验）
    ├── step1_1202.mp4              # Step 1 原始样片（seed=1202，供离线校验）
    └── step2_1202.mp4              # Step 2 原始样片（seed=1202，供离线校验）
```

---

## 7. 后续计划（Roadmap）

- **“每小时合格成片数”评测范式**：将 `AV-SYNC-PROBE` 扩展至固定大 seed 集（50–100 seeds），引入 **有效合格成片吞吐 = `事件命中率 × 音画同步达标率 × 原始吞吐（条/h）`**。
- **完整感知套件**：在在线 CI 环境中补齐 `LPIPS`、`FVD`、`VBench`，消除 `qgate` 中的 `SKIP` 项。
- **混合 Prompt 到达分布基准**：量化不同缓存命中率下 `25.9 GB` TE 重载的摊销开销。

---

<details>
<summary><strong>附录：独立标准提示词历史对照账（<code>1,048.94 条/h</code>，与公开提示词分栏）</strong></summary>

为避免跨提示词口径混淆，以下单列标准提示词（`SHA-1 前缀：7822b44d2217`）在相同负载前提（`8×910B4 / 864×480 / 107f / 4-step / T_cond=0 / 含 MP4 落盘`）下的历史实测（与上文公开提示词 `1,042.90 条/h` 存在约 `0.6%` 提示词相关编码差异）：

| 阶段 | 样本结构 | 含冷启整批吞吐（`条/h`） | 热稳态落盘吞吐（`条/h`） | 公式稳态（`8×3600/med_Total`） | Peak HBM（`MiB`） | 画质 / 网格状态 |
|---|---|---:|---:|---:|---:|---|
| Step 0（基线，原生 `tile=256`） | 48 条 | `435.6`（`63.85 s`/条） | — | `~451` | — | 洁净（`grid16 1.250–1.258`） |
| Step 1（初始优化 · `tile=512`） | 48 条（8+40） | `714.82` | `800.71` | `817.28`（`35.24 s`） | `31,612` | 16 px 网格（`FAIL`） |
| Step 2.1–2.3（修复网格前 · `tile=512`） | 48 条（同会话 A） | `827.52` | `999.88` | `1,032.59`（`27.89 s`） | — | 16 px 网格（`FAIL`，`grid16 1.59–1.60`） |
| **Step 2（`Step 2.4` · `tile=256 / ov=32 / B=2`）** | **48 条（同会话 B）** | **`860.21`**（`+3.95%`） | **`1,048.94`**（`+4.91%`，对 Step 0 `2.408×`） | **`1,083.88`**（`26.57 s`，`2.403×`） | **`30,361`**（`-1,251 MiB`） | **洁净 `PASS`**（`33.63–35.05 dB`，`grid16 1.248–1.258`，`24/24` 跨卡 MD5 一致） |

</details>
