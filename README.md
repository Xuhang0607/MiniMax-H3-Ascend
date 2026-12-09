# MiniMax-H3 Inference Optimization on 8× Ascend 910B4 (CANN 8.5.0)

[English](README.md) | [中文](README_zh.md)

Complete source code, unified **Before → After** patches, runtime configuration, quality gate, and 8-card benchmarks for optimizing **MiniMax-H3** (`864×480`, 107 frames @ 24 fps, 4-step Turbo LoRA, joint audio-video generation) on **8× Ascend 910B4 (32 GiB HBM/card, CANN 8.5.0)**.

![Before vs. After Visual Comparison (seed=1202, 4x Nearest-Neighbor Crop)](frames/compare_1202_before_after.png)

> **Key Results (`Before` Baseline → `After` Full Optimization, Sealed `6E-D-CLEAN+P15`)**
> - **Production Benchmark (Standard Prompt, Complete 8-File Optimization + Custom Ascend C Kernel)**: Post-40 hot throughput **`435.6` → `1,101.52 clips/h`** (**`2.529×`** cumulative speedup; formula steady-state **`1,153.12 clips/h`** [`2.556×`]; median latency **`63.85 s` → `24.9757 s/clip`**, `T_denoise = 20.1076 s`; 7 cards at `24.85–25.07 s` with NPU 6 at `25.71 s` DP8 sync barrier; 8-card peak HBM **`30,354 MiB`**; **`0/120`** slow steps; **`9,600/9,600`** kernel hits / `0` fallbacks; **`48/48` bit-identical H.264 & WAV PCM MD5s** vs. pre-P15).
> - **Public Playable Showcase (`AV-SYNC-PROBE`, Same-Session 8-Card Run)**: Post-40 hot throughput **`432.51` → `1,042.90 clips/h`** (**`2.411×`**; peak HBM **`31,707` → `30,401 MiB`**, `-1,306 MiB`; **`0/120`** slow steps; *captured prior to AudioVAE Polyphase and the custom Ascend C `b2_qkv_norm_rope` kernel, both of which preserve `48/48` bit-identical H.264 & WAV PCM output while cutting Audio VAE `1.10 s → 0.28–0.30 s` and DiT `T_denoise` `20.88 s → 20.11 s`*).
> - **Workload Scope**: `8× Ascend 910B4 (32 GiB/card)` · `864×480` · `107 frames @ 24 fps (4.458 s)` · `4-step Turbo LoRA` · **`T_cond = 0` (same prompt & first/last frames cached across varying seeds)** · **includes H.264/AAC MP4 encode and disk write**.
> - **Prompt-Switch & Dynamic `S` Memory Safety (Single-Card NPU 1 Stress Test)**: Switching prompts triggers full DiT offload and **`25.9 GB` (`25,883.83 MB`) Qwen3-VL text-encoder reload** — **`0 OOM`** across repeated switches and dynamic `S` (`310→160→310`), with hot `measure` peak HBM dropping by **`-618.9 ~ -828.8 MiB`** (`25,772.6–25,773.0 MiB` vs. `26,601.8 MiB`) and immediate recovery to **`24.8188 s`** (`0` slow steps) on the next cached round.

---

## 1. Playable Outputs & Showcase Prompt (`seed=1202`)

Unmodified `NPU 0` outputs from the same-session 8-card **Before vs. After** run (matching the 4× nearest-neighbor crop above; local copies are archived in `videos/`):

#### Before — Baseline (`0.9300 MB` · `v:0 1.524 Mbps` · `grid16 1.2283 PASS` · `SHA-256 ec71007bb51e`)
Keyframes: [f000](frames/before_1202_f000.png) · [f054](frames/before_1202_f054.png) · [f064](frames/before_1202_f064.png)  
*Note: On `seed=1202`, the unmodified baseline model emits an unprompted early flash around `~1.1 s` (`f25–f27`) before the prompted main flash at `2.67 s` (`f064`).*

https://github.com/user-attachments/assets/04d89469-6c59-4e6c-92ed-77d5341fa39d

#### After — Optimized (`0.8058 MB` · `v:0 1.302 Mbps` · `grid16 1.2303 PASS` · `SHA-256 61f45b1c5508`)
Keyframes: [f000](frames/after_1202_f000.png) · [f054](frames/after_1202_f054.png) · [f064](frames/after_1202_f064.png)

https://github.com/user-attachments/assets/5482af83-08c9-4de1-a478-fa9cfc91b6d7

### Showcase Prompt & Inputs (`AV-SYNC-PROBE`)

- **First / Last Frame Inputs**: `mecha_dragon_lightning.png` → `red_superboy_on_city_roof.png`
- **Prompt (`SHA-1: b032bf7bd152ac5e0776274916a4072276be4292`)**:

```text
Use the supplied first frame as the exact opening composition and the supplied last frame as the exact ending composition. Create one smooth 4.46-second cinematic transition from the mechanical dragon to the red-clad young hero on the rooftop, keeping geometry consistent without abrupt cuts, subtitles, or watermarks.

Use minimal, sparse sound design with no vocals and no background music. At the very start, play one short, deep kick-drum hit, followed by a clear quiet pause. Around the middle of the transition, trigger a single intense white lightning flash that briefly brightens the entire frame, paired at the exact flash onset with one sharp, dry snare hit. Let the snare decay naturally into quiet rooftop wind for the final second.
```

---

## 2. Engineering Architecture — Complete `Before → After` Changes

Every optimization from the unmodified upstream baseline (`63.85–64.12 s/clip`) to the final sealed build (`24.9757 s/clip`) is shipped in [src/](src/), [patches/](patches/), and [ascendc/b2_qkv_norm_rope/](ascendc/b2_qkv_norm_rope/), controlled via environment flags (see [configs/optimized.env](configs/optimized.env)) while keeping clean native `tile_size=256` defaults:

1. **DiT NPU Operator Fusion, INT8 Quantization, Fused Attention & Custom Ascend C Kernel (`model.py`, `ops.py`, `ascendc/b2_qkv_norm_rope/`)**:
   - **Ascend NPU Fused Primitives (enabled by default in code)**: Replaces unfused PyTorch ops with `torch_npu.npu_rms_norm`, `torch_npu.npu_swiglu` (`_NpuFusedActivations`), `torch_npu.npu_rotary_mul` (3D/1D RoPE), and `torch_npu.npu_prompt_flash_attention` (`H3_PFA=1` fallback path).
   - **W8A8 INT8 Dynamic Quantization + NZ Weight Layout**: Activates `torch_npu.npu_dynamic_quant` + `QuantBatchMatmulV3` (`H3_INT8_DQ=1`) and converts DiT main-trunk linear weights to Ascend NZ format via `torch_npu.npu_format_cast` (`H3_W8A8_NZ=1`).
   - **DiT-Scoped BF16 FIA & RoPE Alignment**: Upgrades DiT attention to BF16 `torch_npu.npu_fused_infer_attention_score` (`H3_DIT_FIA=dit_only`, keeping the 2 RefinerBlocks on the safe path to protect audio fidelity) with `bnsd_v3` layout (`H3_DIT_FIA_LAYOUT=bnsd_v3`) and RoPE head-dim 128 alignment (`H3_DIT_ROPE_PAD128=1`).
   - **Custom Ascend C `b2_qkv_norm_rope` Fused Kernel & Lifetime Shrink (`15_dit_fused_qkv_rope.patch`, `H3_DIT_FUSED_QKV_ROPE=1`)**: Fuses DiT `Q/K RMSNorm + Split-Half 3D RoPE + BNSD Transpose + Pad128` into a single custom Ascend C kernel (`h3_qkv_norm_rope_kernel.cpp`, `host_bind.cpp`, `CMakeLists.txt`) and releases `qkv` / `qn, kn, vb` immediately (`1.20 GiB` transient HBM freed early). Verified **`100.00000% 0-ULP`** (`107.57M` elements, `0 diff`), **`9,600/9,600`** hits / `0` fallbacks, **`48/48` bit-identical H.264 & WAV PCM MD5s**, and **`-0.7754 s` (`-3.71%`)** on `T_denoise` (`20.8830 → 20.1076 s`).
2. **Tail-Latency Stabilization (`model.py`)**:
   - Telemetry on NPU 1 slow steps showed inflated FIA external data-load latency (`27.28 → 46.00 ms`) while Cube/Vector compute times stayed flat and clocks held steady at `1650 MHz / reason=0` across 224 samples — **ruling out an earlier power-throttling hypothesis**.
   - Reusing a persistent ~`205 MiB` FIA `.out()` buffer across requests (`H3_DIT_FIA_PERSIST_OUT=1`) eliminated `empty_cache()` buffer churn, tightening NPU 1 hot latency spread from `1.14 s → 0.11 s` with **`0/120` slow steps** and bit-identical output. *(Physical-page / HBM bank remapping after `empty_cache()` remains an unprobed working hypothesis.)*
3. **Video VAE NPU Fusion, FP16 PFA & Native `tile=256` Batched Decode (`vae.py`)**:
   - **36-Layer ViT NPU Fused Ops (enabled by default in code)**: Replaces unfused RMSNorm, SwiGLU, and split-half 3D RoPE inside `ViT3DDecoder` with `torch_npu.npu_rms_norm` (`H3_VAE_RMS`), `torch_npu.npu_swiglu` (`H3_VAE_SWIGLU`), and `torch_npu.npu_rotary_mul` (`H3_VAE_ROPE`).
   - **FP16 PFA & Native `tile=256` Batched Decode**: Preserves native `tile_size=256` (`H3_VVAE_TILE_SIZE=256`) to keep 3D RoPE strictly in-distribution with zero 16 px periodic artifacts, enables FP16 PFA (`H3_VVAE_PFA_FP16=1`), narrows decode minimum overlap (`64 → 32 px`, reducing `864×480` spatial tiles from `5×3=15` to `4×2=8`), and batches tiles at `B=2` (`H3_VVAE_TILE_BATCH=2`, `48 tiles → 24 batches`), cutting Video VAE decode from **`18.64 s → 4.17 s`**.
4. **Audio VAE Zero-Loss Polyphase Decomposition (`audio_vae.py`)**:
   - Rewrites all 127 `UpSample1d` and 7 `BigVGAN` `ConvTranspose1d` ops into mathematically equivalent polyphase `groups=C` `conv1d` (`H3_AVAE_POLYPHASE=1`), with a lightweight single-entry Python cache `_h3_poly_cache` keyed by `(device, data_ptr, _version)` and automatic invalidation in `_apply()` on model offload/reload.
   - Cuts Audio VAE (`node 121`) from **`1.10 s → 0.30 s` (`-73.1%`, `9.39×` module speedup)** with **`48/48` bit-identical H.264 & WAV PCM MD5** (`max_err = 0.000e+00 / raw_f32_eq = True` on CPU & NPU).
5. **Model + Dual-VAE HBM Residency & Streamed MP4 Encode (`samplers.py`, `nodes_minimax_h3.py`, `video_types.py`)**:
   - Keeps DiT and both VAEs resident on HBM (`H3_KEEP_MODEL=1`, `H3_KEEP_VAE_RESIDENT=all`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`), eliminating hot offload (`0.000 s`) and lowering 8-card peak HBM by **`~1.3 GiB`** (`31,707 → 30,354–30,401 MiB`).
   - Contiguous uint8 staging (`H3_ENCODE_CONTIG_U8=1`), bulk frame conversion (`_bulk_u8_frames`), and streamed MP4 encoding (`StreamH264Encoder`, `H3_STREAM_ENCODE=1`) overlap `x264` encoding with Video VAE decode, reducing `T_encode` from **`2.39 s → 0.43–0.49 s`**.
6. **Optional Device-Side Telemetry & NPU Profiler (`custom_nodes/ComfyUI-MiniMax-H3-Turbo/__init__.py`)**:
   - Adds zero-math-impact per-step NPU event timing (`H3_DEVICE_STEPS`) and `torch_npu.profiler` hooks (`H3_PROFILE_DIR`, disabled by default).

---

## 3. Code Integration & Quickstart

The repository ships **both** complete drop-in optimized source files ([src/](src/)) and clean unified **Before → After** patches ([patches/](patches/), standard `git apply -p1` paths verified `0-fuzz / 0-reject` against unmodified upstream ComfyUI):

| Order | Unified Patch (`Before → After`) | Drop-in Source (`src/`) | Complete Changes Included |
|---:|---|---|---|
| 1 | [01_dit_model_opt.patch](patches/01_dit_model_opt.patch) (`+502` lines) | `comfy/ldm/minimax/model.py` | NPU RMSNorm / RoPE fused ops, `H3_PFA`, DiT BF16 FIA (`dit_only`, `bnsd_v3`), RoPE PAD128, persistent `.out()` |
| 2 | [02_vvae_opt.patch](patches/02_vvae_opt.patch) (`+214` lines) | `comfy/ldm/minimax/vae.py` | NPU RMSNorm / SwiGLU / 3D RoPE (`H3_VAE_*`), Video VAE FP16 PFA, native `tile=256 / ov=32 / B=2`, streamed decode |
| 3 | [03_avae_polyphase.patch](patches/03_avae_polyphase.patch) (`+303` lines) | `comfy/ldm/minimax/audio_vae.py` | Audio VAE zero-loss polyphase `groups=C` `conv1d` (`-73.1%`) + `_apply` cache invalidation |
| 4 | [04_ops_int8_nz.patch](patches/04_ops_int8_nz.patch) (`+181` lines) | `comfy/ops.py` | NPU fused RMSNorm/SwiGLU (`_NpuFusedActivations`), INT8 dynamic quant (`H3_INT8_DQ`), W8A8 NZ (`H3_W8A8_NZ`) |
| 5 | [05_samplers_vae_residency.patch](patches/05_samplers_vae_residency.patch) (`+47` lines) | `comfy/samplers.py` | Dual-VAE HBM residency (`H3_KEEP_VAE_RESIDENT=all`) |
| 6 | [06_video_types_stream_encode.patch](patches/06_video_types_stream_encode.patch) (`+280` lines) | `comfy_api/latest/_input_impl/video_types.py` | Bulk frame conversion, contiguous uint8 staging (`H3_ENCODE_CONTIG_U8`), streamed MP4 encoder (`StreamH264Encoder`) |
| 7 | [07_nodes_stream_encode.patch](patches/07_nodes_stream_encode.patch) (`+42` lines) | `comfy_extras/nodes_minimax_h3.py` | Model residency (`H3_KEEP_MODEL=1`) & streamed decode-to-encode handoff (`H3_STREAM_ENCODE=1`) |
| 8 | [08_turbo_sampler_telemetry.patch](patches/08_turbo_sampler_telemetry.patch) (`+101` lines) | `custom_nodes/ComfyUI-MiniMax-H3-Turbo/__init__.py` | *(Optional)* Device-side per-step timing (`H3_DEVICE_STEPS`) & NPU profiler (`H3_PROFILE_DIR`) |
| 9 | [15_dit_fused_qkv_rope.patch](patches/15_dit_fused_qkv_rope.patch) | `comfy/ldm/minimax/model.py` *(on top of 01)* | Custom Ascend C `b2_qkv_norm_rope` fused kernel (`H3_DIT_FUSED_QKV_ROPE`) & `1.20 GiB` HBM lifetime shrink |

```bash
# Option A: Apply unified Before -> After patches onto clean upstream ComfyUI
(cd patches && sha256sum -c SHA256SUMS.txt)
for p in /path/to/repo/patches/*.patch; do
  git apply -C0 -p1 "$p"
done

# Option B: Copy drop-in optimized source files directly into ComfyUI root
cp -r /path/to/repo/src/* /path/to/ComfyUI/

# Build custom Ascend C kernel (pure source in ascendc/b2_qkv_norm_rope/, requires CANN 8.5.0)
cd /path/to/repo/ascendc/b2_qkv_norm_rope
cmake -B build && cmake --build build -j

# Activate all After optimizations (unset H3_* and PYTORCH_NPU_ALLOC_CONF to roll back)
source /path/to/repo/configs/optimized.env

# Optional: Run quality gate self-test (25 checks)
python3 /path/to/repo/scripts/qgate.py selftest
```

---

## 4. 8-Card Benchmarks (`Before` vs. `After`)

To prevent cross-prompt mixing, the **Final Production Benchmark (Standard Prompt)** and the **Public Playable Showcase (`AV-SYNC-PROBE`)** are reported separately below. Full NPU 0–7 per-card telemetry, `ffprobe` audits, `qgate` results, and MD5 checksums are in [BENCHMARKS.md](BENCHMARKS.md) and [data/summary.json](data/summary.json).

### 4.1 Production Benchmark — Standard Prompt (Final Sealed After: `6E-D-CLEAN+P15`, incl. Ascend C Kernel)

| Metric | Before (Baseline) | **After (Full Optimization)** | Speedup / Delta |
|---|---:|---:|---:|
| ① `warm0` Cold-Start Wall (8 clips) | — | **`63.0 s`** | — |
| ② **Post-40 Hot Wall (incl. MP4 disk write)** | — | **`130.729 s`** | `5/5` hot rounds (`25.7–26.4 s`) |
| ② **Post-40 Hot Throughput (`clips/h`, `T_cond=0`)** | `435.6` *(all-48 baseline)* | **`1,101.52`** | **`2.529×`** *(cross-session; `+1.57%` vs. P14)* |
| ③ All-48 Throughput incl. Cold Start (`clips/h`) | `435.6` | **`891.97`** (`193.729 s`) | **`2.048×`** |
| ④ Formula Steady-State (`8×3600 / med_Total`) | `~451` | **`1,153.12`** | **`2.556×`** (`63.85 / 24.9757 s`) |
| Single-Clip Median Latency (`Total`) | `63.85 s` *(mean)* | **`24.9757 s`** | **`-38.87 s` (`-60.9%`)** |
| ↳ `T_denoise` / `122` Video VAE / `121` Audio VAE / `T_encode` | — | **`20.1076` / `4.2084` / `0.2767` / `0.4320 s`** | Hot `offload = 0.0000 s` |
| 8-Card Peak HBM Device (`MiB`) | — | **`30,354 MiB`** | `0 OOM` (single-card hot `-618.9 ~ -828.8 MiB`) |
| Hot Slow Steps (`s24 > med + 0.35 s`) | — | **`0/120` (`0.00%`)** | NPU 1 spread **`0.0264 s`** |
| Whole-Machine 8-Card Power Mean / Peak (`W`) | — | **`2,110.2` / `2,713.7 W`** | — |
| Quality & Zero-Loss MD5 | Clean (`grid16 1.250–1.258`) | **`33.63–35.05 dB` / SSIM `0.916–0.936` / `grid16 1.248–1.258`** | **`100% 0-ULP`** (`107.57M` elems) + **`48/48` bit-identical MD5** |

### 4.2 Public Playable Showcase — `AV-SYNC-PROBE` (Same-Session 8-Card Run, 96 Clips)

*Note: This same-session 8-card showcase (`48 Before + 48 After`) was recorded prior to enabling `H3_AVAE_POLYPHASE=1`; adding `H3_AVAE_POLYPHASE=1` preserves bit-identical H.264 & WAV PCM output while reducing Audio VAE (`node 121`) from `1.10 s → 0.30 s`.*

| Metric | Before (Baseline) | **After (Optimized)** | After vs. Before |
|---|---:|---:|---:|
| ① `warm0` Cold-Start Wall (8 clips) | `91.3 s` | **`63.6 s`** | `-27.7 s` |
| ② **Post-40 Hot Wall (incl. MP4 disk write)** | `332.937 s` | **`138.076 s`** | **`-194.861 s`** |
| ② **Post-40 Hot Throughput (`clips/h`, `T_cond=0`)** | `432.51` | **`1,042.90`** | **`2.411×` (`+141.13%`)** |
| ③ All-48 Throughput incl. Cold Start (`clips/h`) | `407.32` | **`856.82`** | **`2.104×` (`+110.36%`)** |
| ④ Formula Steady-State (`8×3600 / med_Total`) | `449.17` | **`1,078.74`** | **`2.402×` (`+140.16%`)** |
| Single-Clip Hot Median (`Total` / `T_denoise` / `122` VVAE / `T_encode`) | `64.12` / `41.90` / `18.64` / `2.39 s` | **`26.70` / `20.99` / `4.18` / `0.49 s`** | **`-37.42 s`** (`paired -37.39 s`) |
| 8-Card Peak HBM Device (`MiB`) | `31,707` | **`30,401`** | **`-1,306 MiB`** |
| Hot Slow Steps (`s24 > med + 0.35 s`) | `0/120` (`0.00%`) | **`0/120` (`0.00%`)** | Zero regressions |
| Median MP4 Size / `v:0` Bitrate (`x264 crf=23.0`) | `0.8322 MB` / `1.348 Mbps` | **`0.8215 MB` / `1.329 Mbps`** | Matches baseline |
| `qgate.py` Visual, `grid16`, Sharpness & Audio (`1201–1203`) | Reference | **`3/3 PASS`** (`grid16 1.21–1.25`, `99.3%–102.6%`) | `CONDITIONAL (exit 0)` *(offline missing optional `lpips/fvd/vbench`)* |

---

## 5. Quality Gate & `AV-SYNC-PROBE` Verification (`1201 / 1202 / 1203`)

| After vs. Before | Seed | Visual PSNR / SSIM | `grid16` (`Before → After`, `Δ`) | Bidir Sharpness (`B/A`) | `media_spec_480p` (`Size / v:0`) | Audio PSNR / Band Cos | Raw `qgate` Verdict (`exit`) |
|---|---:|---|---|---|---|---|---:|
| **After** | `1201` | `34.982 dB` / `0.9344` | `1.2403→1.2454` (`+0.0052` **PASS**) | `99.28%` (**PASS**) | **PASS** (`0.7505 MB / 1.200 Mbps`) | `37.354 dB` / `0.9997` (**PASS**) | **`CONDITIONAL`** (`0`) |
| **After** | `1202` | `26.091 dB` / `0.8827` | `1.2283→1.2303` (`+0.0019` **PASS**) | `102.62%` (**PASS**) | **PASS** (`0.8058 MB / 1.302 Mbps`) | `30.242 dB` / `0.9982` (**PASS**) | **`CONDITIONAL`** (`0`) |
| **After** | `1203` | `32.850 dB` / `0.9138` | `1.2039→1.2061` (`+0.0021` **PASS**) | `101.07%` (**PASS**) | **PASS** (`0.8570 MB / 1.393 Mbps`) | `40.425 dB` / `0.9996` (**PASS**) | **`CONDITIONAL`** (`0`) |

- **`seed=1202` A/V Sync Case Study** *(sole seed triggering the prompted strong mid-clip flash, `N_eff = 1`)*: Both Before and After lock the opening Kick onset to **`384.0 ms`** and the primary lightning flash to **`f064` (`2666.7 ms`)**, with snare `1–12 kHz` spectral-flux peak within **`2.0 ms` (`0.05` frames)** (`2798.0` vs. `2796.0 ms`) and tighter snare-to-flash alignment (`+1.81 f` vs. `+2.72 f`). The lower pixel-level PSNR on `1202` (`26.09 dB`) is caused by the unmodified Before model emitting an unprompted early stray flash at `f25–f27` (`ΔY=+28.1`), whereas After renders only the prompted single flash.
- **Cross-Card Determinism**: **8/8 NPU cards** produce bit-identical H.264 raw streams and WAV PCM (`s16le 32k 2ch`) MD5 checksums across all tested seeds.

---

## 6. What Didn't Work (Rejected Experiments on 910B4 / CANN 8.5.0)

- **ACLGraph full-graph capture**: `-0.35%` E2E (no meaningful host dispatch gap on this workload).
- **DiT Attention FP16**: triggers Audio NaN collapse.
- **Per-tensor low-bit attention quantization**: ~`100%` numerical error.
- **FIA across all 202 calls (including 2 RefinerBlocks)**: degrades `seed=1202` audio PSNR to `28.915 dB` (`FAIL`); scoping to `dit_only` restores audio fidelity.
- **Extending `W8A8_NZ` to `DiT fc2 / out_proj` & Video VAE**: combined gain below threshold (`+0.17 s/clip`), omitted.
- **Audio VAE FP16 / HF32**: HF32 matches default (`0 ms`); FP16 introduces audio risk (`PSNR = 30.64 dB`, `max_abs_err = 0.3286`) — superseded by zero-loss polyphase `conv1d`.
- **Video VAE `tile_batch=8` at `tile=256 / ov=32`**: `+198.28 ms` slower (`4,282.97` vs. `4,084.69 ms`) and `+494.3 MiB` peak allocation over `B=2`; `B=2` confirmed optimal.
- **Video VAE naive `ROPE_PAD64` (right zero-pad to 64)**: `ViT3DDecoder` uses split-half 3D RoPE on `[:48]` (`[0..23]` paired with `[24..47]`); naive right-padding causes severe half-channel cross-talk (`max_abs_err = 6.9873`).
- **Video VAE FP16 BSND PFA**: bit-identical to BNSD (`max_abs_err = 0.0`), but all 3 implementations run `+119` to `+184 ms` slower (`4,183–4,248 ms` vs. `4,064 ms` BNSD).
- **DiT FIA FP16 / DiT FIA INT8 (silent `[0]`-slice read) / Stage A / Ascend C B1 (Hadamard+DQ)**: DiT FIA FP16 triggers Audio NaN; DiT FIA INT8 silently reads only the `[0]` slice; Stage A & Ascend C B1 were outperformed and superseded by `b2_qkv_norm_rope`.

---

## 7. Repository Layout

```text
.
├── README.md                                  # English write-up & Before vs. After benchmark summary
├── README_zh.md                               # Chinese write-up & Before vs. After benchmark summary
├── BENCHMARKS.md                              # Complete 8-card Before vs. After tables, NPU 0–7, ffprobe, qgate & MD5
├── configs/
│   └── optimized.env                          # Active After runtime environment flags
├── patches/
│   ├── 01_dit_model_opt.patch                 # Unified Before -> After patches (git apply -p1)
│   ├── ...
│   ├── 08_turbo_sampler_telemetry.patch
│   ├── 15_dit_fused_qkv_rope.patch            # Patch 15: Ascend C B2 kernel + HBM lifetime shrink
│   └── SHA256SUMS.txt
├── ascendc/
│   └── b2_qkv_norm_rope/                      # Pure-source custom Ascend C kernel (no binaries)
│       ├── h3_qkv_norm_rope_kernel.cpp
│       ├── host_bind.cpp
│       └── CMakeLists.txt
├── src/                                       # Complete drop-in optimized ComfyUI source files
│   ├── comfy/ldm/minimax/{model.py,vae.py,audio_vae.py}
│   ├── comfy/{ops.py,samplers.py}
│   ├── comfy_api/latest/_input_impl/video_types.py
│   ├── comfy_extras/nodes_minimax_h3.py
│   └── custom_nodes/ComfyUI-MiniMax-H3-Turbo/__init__.py
├── scripts/
│   └── qgate.py                               # Quality gate (PSNR/SSIM, grid16, bidir sharpness, media spec, audio)
├── data/
│   └── summary.json                           # Sanitized machine-readable Before vs. After metrics dump
├── frames/
│   ├── compare_1202_before_after.png          # 2-panel Before vs. After 4x nearest-neighbor visual comparison
│   └── {before,after}_1202_f{000,054,064}.png
└── videos/
    ├── before_1202.mp4                        # Before (Baseline) clip (seed=1202)
    └── after_1202.mp4                         # After (Optimized) clip (seed=1202)
```
