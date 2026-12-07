# MiniMax-H3 Inference Optimization on 8× Ascend 910B4 (CANN 8.5.0)

[English](README.md) | [中文](README_zh.md)

Engineering notes, configurations, and same-session benchmarks for optimizing **MiniMax-H3** (`864×480`, 107 frames @ 24 fps, 4-step Turbo LoRA, joint audio-video generation) across three progressive stages (**`Step 0` → `Step 1` → `Step 2`**) on **8× Ascend 910B4 (32 GiB HBM/card, CANN 8.5.0)**.

![Step 0 / Step 1 / Step 2 Visual Comparison (seed=1202, 4x Nearest-Neighbor Crop)](frames/compare_1202_grid_zoom.png)

> **Summary (`Step 0 → Step 1 → Step 2`, Same-Session Public Benchmark)**  
> - **Throughput (`T_cond = 0`)**: **`432.51` → `799.90` → `1,042.90 clips/h`** (`2.411×` over Step 0; `+30.38%` over Step 1 while fixing Step 1's 16 px periodic mosaic and reducing 8-card peak HBM by `1,306 MiB` to `30,401 MiB`).
> - **Workload Scope**: `8× Ascend 910B4 (32 GiB/card)` · `864×480` · `107 frames @ 24 fps (4.458 s)` · `4-step Turbo LoRA` · **`T_cond = 0` (same prompt & first/last frames cached across varying seeds)** · **includes H.264/AAC MP4 encode and disk write**.
> - **Prompt-Switch Memory Safety (Separate Single-Card Stress Test)**: Under **Step 2**, switching prompts triggers full DiT offload and **`25.9 GB` (`25,883.83 MB`) Qwen3-VL text-encoder reload** — **`3/3` prompt switches completed with `0 OOM`**, `npu-smi` peak HBM **`30,646 MiB`**, and immediate latency recovery (`26.37 s`) on the following cached round.

---

## 1. Playable Outputs & Prompt (`seed=1202`)

Unmodified `NPU 0` outputs from the same-session 8-card run (matching the 4× comparison crop above; local copies are archived in `videos/`):

#### Step 0 — Baseline (`0.9300 MB` · `v:0 1.524 Mbps` · `grid16 1.2283 PASS` · `SHA-256 ec71007bb51e`)
Keyframes: [f000](frames/step0_1202_f000.png) · [f054](frames/step0_1202_f054.png) · [f064](frames/step0_1202_f064.png)  
*Note: On `seed=1202`, the unmodified Step 0 model emits an unprompted early flash around `~1.1 s` (`f25–f27`) before the prompted main flash at `2.67 s` (`f064`).*

https://github.com/user-attachments/assets/04d89469-6c59-4e6c-92ed-77d5341fa39d

#### Step 1 — Initial Optimization (`tile=512` regression · `1.8696 MB` · `v:0 3.211 Mbps` · `grid16 1.5200 FAIL` · `SHA-256 e2231c5a95f8`)
Keyframes: [f000](frames/step1_1202_f000.png) · [f054](frames/step1_1202_f054.png) · [f064](frames/step1_1202_f064.png)

https://github.com/user-attachments/assets/3c144008-8040-4131-a486-8b3621b007e3

#### Step 2 — Full Optimization (`Step 2.1–2.4` · `0.8058 MB` · `v:0 1.302 Mbps` · `grid16 1.2303 PASS` · `SHA-256 61f45b1c5508`)
Keyframes: [f000](frames/step2_1202_f000.png) · [f054](frames/step2_1202_f054.png) · [f064](frames/step2_1202_f064.png)

https://github.com/user-attachments/assets/5482af83-08c9-4de1-a478-fa9cfc91b6d7

### Benchmark Prompt & Inputs (`AV-SYNC-PROBE`)

- **First / Last Frame Inputs**: `mecha_dragon_lightning.png` → `red_superboy_on_city_roof.png`
- **Prompt (`SHA-1: b032bf7bd152ac5e0776274916a4072276be4292`)**:

```text
Use the supplied first frame as the exact opening composition and the supplied last frame as the exact ending composition. Create one smooth 4.46-second cinematic transition from the mechanical dragon to the red-clad young hero on the rooftop, keeping geometry consistent without abrupt cuts, subtitles, or watermarks.

Use minimal, sparse sound design with no vocals and no background music. At the very start, play one short, deep kick-drum hit, followed by a clear quiet pause. Around the middle of the transition, trigger a single intense white lightning flash that briefly brightens the entire frame, paired at the exact flash onset with one sharp, dry snare hit. Let the snare decay naturally into quiet rooftop wind for the final second.
```

---

## 2. Optimization Breakdown (`Step 0 → Step 1 → Step 2.1–2.4`)

Each optimization is isolated behind an environment variable (all 14 Step 2 switches default to off in source for zero-code-change A/B testing and rollback):

- **Step 0 — Baseline**: Unmodified pipeline with native Video VAE `tile_size=256` (`432.51 clips/h`, `64.12 s/clip`, `31,707 MiB` peak HBM; no optimization flags).
- **Step 1 — Initial Optimization**: Enables INT8 DiT (`H3_INT8_DQ=1`), model residency (`H3_KEEP_MODEL=1`), and initial PFA/RoPE/RMSNorm fusion (`799.90 clips/h`, `35.30 s/clip`), but carries a hardcoded `tile_size=512` regression that introduces 16 px periodic mosaic.
- **Step 2 — Full Optimization** ([configs/step2.env](configs/step2.env), `1,042.90 clips/h`, `26.70 s/clip`), implemented via 12 incremental patches (`patches/`) across four focused milestones:
  - **Step 2.1 — Attention & Quantized Compute (`DiT` + `VAE`)**:
    - BF16 `torch_npu.npu_fused_infer_attention_score` scoped to DiT blocks only (`H3_DIT_FIA=dit_only`, keeping the 2 RefinerBlocks out of FIA to protect audio fidelity) with `bnsd_v3` layout (`H3_DIT_FIA_LAYOUT=bnsd_v3`).
    - Video VAE FP16 PFA (`H3_VVAE_PFA_FP16=1`), NZ-format W8A8 linear weights (`H3_W8A8_NZ=1`), and RoPE head-dim 128 padding (`H3_DIT_ROPE_PAD128=1`).
  - **Step 2.2 — Dual-VAE HBM Residency & Streamed Encode**:
    - Keeps both Video and Audio VAEs resident on HBM (`H3_KEEP_VAE_RESIDENT=all` + `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`), eliminating hot offload (`server offload = 0.000 s`) and dropping 8-card peak HBM by `1,306 MiB` (`31,707 → 30,401 MiB`).
    - Contiguous uint8 staging (`H3_ENCODE_CONTIG_U8=1`) and streamed MP4 encoding (`H3_STREAM_ENCODE=1`), reducing `T_encode` from `2.39 s → 0.49 s`.
  - **Step 2.3 — NPU 1 Tail-Latency Root-Cause Fix**:
    - Telemetry on slow iterations showed inflated FIA external data-load latency (`27.28 → 46.00 ms`) while Cube/Vector compute times stayed flat and clocks held steady at `1650 MHz / reason=0` across 224 samples — **ruling out an earlier power-throttling hypothesis** (formally retracted).
    - Reusing a persistent ~`205 MiB` FIA `.out()` buffer (`H3_DIT_FIA_PERSIST_OUT=1`) eliminated `empty_cache()` buffer churn and reduced NPU 1's hot latency spread from `1.14 s → 0.10–0.16 s` (`0/120` slow steps, bit-identical output). *(Physical-page / HBM bank remapping after `empty_cache()` remains an unprobed working hypothesis.)*
  - **Step 2.4 — Native `tile=256` Mosaic Fix & Batched Decode**:
    - Hardcoding `tile_size=512` in Step 1 triggered 2× spatial extrapolation in `ViT3DDecoder`'s 3D RoPE, tearing `16×16` patch boundaries (`grid16 1.51–1.60`, Laplacian `155%–205%`, `x264 crf=23` file size bloated `2.28×`–`2.6×`).
    - Restoring native `tile_size=256`, narrowing decode minimum overlap (`64 → 32 px`, reducing `864×480` spatial tiles from `5×3=15` to `4×2=8`), and enabling `tile_batch=2` (`48 tiles → 24 batches`) fixed the mosaic **and** beat Step 1 by **`-2.11 s`** in Video VAE decode plus faster `x264` encoding.

### Applying Patches & Enabling Step 2

All 12 incremental patches in [patches/](patches/) use standard `git apply -p1` paths (all new switches default to off in code, so only non-default overrides are listed in [configs/step2.env](configs/step2.env)):

| Order | Patch | Target File | Milestone |
|---:|---|---|---|
| 1 | [01_vvae_pfa_fp16.patch](patches/01_vvae_pfa_fp16.patch) | `comfy/ldm/minimax/vae.py` | Step 2.1 (Video VAE FP16 PFA) |
| 2 | [02_dit_fia_bf16.patch](patches/02_dit_fia_bf16.patch) | `comfy/ldm/minimax/model.py` | Step 2.1 (DiT BF16 FIA) |
| 3 | [03_encode_contig_u8.patch](patches/03_encode_contig_u8.patch) | `comfy_api/latest/_input_impl/video_types.py` | Step 2.2 (Contiguous uint8 staging) |
| 4 | [04_dit_w8a8_nz.patch](patches/04_dit_w8a8_nz.patch) | `comfy/ops.py` | Step 2.1 (DiT W8A8 NZ weights) |
| 5 | [05_dit_bnsd_v3.patch](patches/05_dit_bnsd_v3.patch) | `comfy/ldm/minimax/model.py` | Step 2.1 (BNSD v3 layout helper) |
| 6 | [06_dit_fia_dit_only.patch](patches/06_dit_fia_dit_only.patch) | `comfy/ldm/minimax/model.py` | Step 2.1 (Scope FIA to DiT blocks) |
| 7 | [07_keep_vae_resident.patch](patches/07_keep_vae_resident.patch) | `comfy/samplers.py` | Step 2.2 (Dual-VAE HBM residency) |
| 8 | [08_stream_encode.patch](patches/08_stream_encode.patch) | `vae.py`, `nodes_minimax_h3.py`, `video_types.py` | Step 2.2 (Streamed MP4 encode) |
| 9 | [09_dit_fia_layout.patch](patches/09_dit_fia_layout.patch) | `comfy/ldm/minimax/model.py` | Step 2.1 (FIA `bnsd_v3` layout) |
| 10 | [11_dit_rope_pad128.patch](patches/11_dit_rope_pad128.patch) | `comfy/ldm/minimax/model.py` | Step 2.1 (RoPE head-dim 128 pad) |
| 11 | [12_dit_fia_persist_out.patch](patches/12_dit_fia_persist_out.patch) | `comfy/ldm/minimax/model.py` | Step 2.3 (Persistent FIA `.out()` buffer) |
| 12 | [13_vvae_tile_fix.patch](patches/13_vvae_tile_fix.patch) | `comfy/ldm/minimax/vae.py` | Step 2.4 (`tile=256`, `ov=32`, `B=2`) |

```bash
# 1. Verify patch checksums
(cd patches && sha256sum -c SHA256SUMS.txt)

# 2. Apply patches in order from the ComfyUI repository root
for p in /path/to/repo/patches/*.patch; do
  git apply -C0 -p1 "$p"
done

# 3. Enable Step 2 non-default flags (unset variables to roll back to source defaults)
source configs/step2.env
```

---

## 3. Same-Session 8-Card Benchmark (`Step 0 → Step 1 → Step 2`)

All **144 clips** (3 stages × 8 cards × 6 rounds = 48 clips/stage: 1 warmup round + 5 hot measurement rounds) ran sequentially inside one CANN 8.5.0 container with NPU 0–7 idle checks between stages. Full per-card telemetry, 144/144 `ffprobe` audits, and cross-card MD5 hashes are in [BENCHMARKS.md](BENCHMARKS.md) and [data/summary.json](data/summary.json).

| Metric | Step 0 (Baseline) | Step 1 (`tile=512`) | **Step 2 (`Step 2.1–2.4`)** | Step 2 vs. Step 1 | **Step 2 vs. Step 0** |
|---|---:|---:|---:|---:|---:|
| ① `warm0` Cold-Start Wall (8 clips) | `91.3 s` | `61.6 s` | **`63.6 s`** | `+2.0 s` | `-27.7 s` |
| ② **Post-40 Hot Wall (incl. MP4 disk write)** | `332.937 s` | `180.022 s` | **`138.076 s`** | `-41.946 s` | **`-194.861 s`** |
| ② **Post-40 Hot Throughput (`clips/h`, `T_cond=0`)** | `432.51` | `799.90` | **`1,042.90`** | `1.304×` (`+30.38%`) | **`2.411×` (`+141.13%`)** |
| ③ All-48 Throughput incl. Cold Start (`clips/h`) | `407.32` | `715.17` | **`856.82`** | `1.198×` (`+19.81%`) | **`2.104×` (`+110.36%`)** |
| ④ Formula Steady-State (`8×3600 / med_Total`) | `449.17` | `815.79` | **`1,078.74`** | `1.322×` (`+32.23%`) | **`2.402×` (`+140.16%`)** |
| 8-Card Peak HBM Device (`MiB`) | `31,707` | `31,696` | **`30,401`** | **`-1,295 MiB`** | **`-1,306 MiB`** |
| Hot Slow Steps (`s24 > med + 0.35 s`) | `0/120` (`0.00%`) | `0/120` (`0.00%`) | **`0/120` (`0.00%`)** | — | — |
| Whole-Machine 8-Card Power Mean / Peak (`W`) | `1,624.7` / `2,156.1` | `2,052.0` / `2,550.1` | **`2,075.4` / `2,691.5`** | — | — |
| Median MP4 Size / `v:0` Bitrate (`x264 crf=23`) | `0.8322 MB` / `1.348 Mbps` | `1.8954 MB` / `3.256 Mbps` (2.28× bloat) | **`0.8215 MB` / `1.329 Mbps`** | Bloat removed | Matches baseline |
| Quality & 16 px Grid Status | Clean (`grid16 ≤ 1.24`) | **16 px Mosaic `FAIL`** (`1.51–1.56`) | **Clean `PASS`** (`1.21–1.25`) | Mosaic fixed + faster | Clean & `2.411×` faster |

### Single-Item Hot Latency Breakdown (Post-40 Medians & Paired Median Δ)

| Stage Metric (`s`) | Step 0 Med | Step 1 Med | **Step 2 Med** | Step 2 vs. Step 1 (`Δmed` / `paired Δ`) | Step 2 vs. Step 0 (`Δmed` / `paired Δ`) |
|---|---:|---:|---:|---:|---:|
| `Total` (`t_total_server_s`) | `64.1189` | `35.3031` | **`26.6978`** | `-8.6053` / `-8.6026` | `-37.4211` / `-37.3888` |
| `T_e2e(sum4)` (`T_te+T_cond+T_denoise+T_vae`) | `61.7271` | `33.1769` | **`26.2017`** | `-6.9753` / `-6.9461` | `-35.5255` / `-35.4849` |
| `T_denoise` (4-step DiT) | `41.8977` | `25.6906` | **`20.9859`** | `-4.7047` / `-4.6713` | `-20.9118` / `-20.9430` |
| `T_vae` (`121` Audio + `122` Video) | `19.8674` | `7.4682` | **`5.2596`** | `-2.2086` / `-2.2387` | `-14.6078` / `-14.6054` |
| ↳ `121` (Audio VAE) | `1.2379` | `1.1801` | **`1.0988`** | `-0.0813` / `-0.0897` | `-0.1391` / `-0.1562` |
| ↳ `122` (Video VAE) | `18.6350` | `6.2918` | **`4.1769`** | `-2.1149` / `-2.0875` | `-14.4580` / `-14.4462` |
| `T_encode` (MP4 encode & write) | `2.3891` | `2.1086` | **`0.4879`** | `-1.6207` / `-1.6498` | `-1.9012` / `-1.9439` |

> **Offload Accounting Note**: Hot-state offload time is not split out as a standalone client field in `runs.json` (and is omitted above rather than reporting misleading `0.0000` rows). In Step 0 and Step 1, hot offload overhead falls into inter-stage gaps between `T_e2e(sum4)` and `t_total_server_s`; server logs confirm **`offload = 0.000 s`** (zero dual-VAE reloads across `8/8` cards) in Step 2 via Step 2.2 (`H3_KEEP_VAE_RESIDENT=all`).

---

## 4. Quality Gate & `AV-SYNC-PROBE` Case Study (`1201 / 1202 / 1203`)

### Quality Gate (`qgate.py v1.1.0`, Ref = Same-Session Step 0 NPU 0)

| Stage vs. Step 0 | Seed | Visual PSNR / SSIM | `grid16` (`A → B`, `Δ`, Verdict) | Bidir Sharpness (`B/A`, Verdict) | Alive (`Lap` / `Stats`) | `media_spec_480p` (`B` Size / `v:0`) | Audio PSNR / Band Cos | Raw `qgate` Verdict (`exit`) |
|---|---:|---|---|---|---|---|---|---:|
| Step 1 (`tile=512`) | `1201` | `20.958 dB` / `0.5625` | `1.2403→1.5578` (`+0.3702` **FAIL**) | `201.52%` (**FAIL**) | `PASS` / `FAIL` | `PASS` (`1.9211 MB / 3.302 Mbps`) | `31.389 dB` / `0.9852` (**FAIL**) | **`FAIL`** (`1`) |
| Step 1 (`tile=512`) | `1202` | `21.201 dB` / `0.5674` | `1.2283→1.5200` (`+0.3303` **FAIL**) | `193.15%` (**FAIL**) | `PASS` / `FAIL` | `PASS` (`1.8696 MB / 3.211 Mbps`) | `24.294 dB` / `0.9954` (**FAIL**) | **`FAIL`** (`1`) |
| Step 1 (`tile=512`) | `1203` | `22.464 dB` / `0.5660` | `1.2039→1.5114` (`+0.3356` **FAIL**) | `178.94%` (**FAIL**) | `PASS` / `FAIL` | `PASS` (`1.6915 MB / 2.890 Mbps`) | `35.528 dB` / `0.9973` (**PASS**) | **`FAIL`** (`1`) |
| **Step 2** | `1201` | `34.982 dB` / `0.9344` | `1.2403→1.2454` (`+0.0052` **PASS**) | `99.28%` (**PASS**) | `PASS` / `PASS` | `PASS` (`0.7505 MB / 1.200 Mbps`) | `37.354 dB` / `0.9997` (**PASS**) | **`CONDITIONAL`** (`0`) |
| **Step 2** | `1202` | `26.091 dB` / `0.8827` | `1.2283→1.2303` (`+0.0019` **PASS**) | `102.62%` (**PASS**) | `PASS` / `PASS` | `PASS` (`0.8058 MB / 1.302 Mbps`) | `30.242 dB` / `0.9982` (**PASS**) | **`CONDITIONAL`** (`0`) |
| **Step 2** | `1203` | `32.850 dB` / `0.9138` | `1.2039→1.2061` (`+0.0021` **PASS**) | `101.07%` (**PASS**) | `PASS` / `PASS` | `PASS` (`0.8570 MB / 1.393 Mbps`) | `40.425 dB` / `0.9996` (**PASS**) | **`CONDITIONAL`** (`0`) |

> **Gate Footnotes**:
> 1. **`seed=1202` Visual PSNR (`26.091 dB` / SSIM `0.8827`)**: Caused by **Step 0** emitting an unprompted early flash at `f25–f27` (`ΔY=+28.1`) plus minor mid-transition pacing drift, while Step 2 renders only the prompted `f064` flash. Structure and sharpness remain intact (`grid16 Δ=+0.0019 PASS`, bidirectional sharpness `102.62% PASS`; see [compare_1202_grid_zoom.png](frames/compare_1202_grid_zoom.png)).
> 2. **`CONDITIONAL (exit 0)` on Step 2**: Triggered solely because optional heavy perceptual suites (`lpips`, `fvd`, `vbench`) are not installed in the offline container (`SKIP`). Every executed visual, `grid16`, bidirectional sharpness (`[95%, 115%]`), alive, `media_spec_480p`, and audio gate passes **`3/3`**.
> 3. **Determinism**: Across Step 0, Step 1, and Step 2 on all 3 seeds, **8/8 NPU cards** produce bit-identical H.264 raw streams and WAV PCM (`s16le 32k 2ch`) MD5 checksums.

### `AV-SYNC-PROBE` Same-Seed Case Study

All 3 seeds are reported transparently below. Only `seed=1202` triggers the prompted strong mid-clip flash (`N_eff = 1`), so **`1202` is framed strictly as a same-seed synchronization case study** rather than a large-sample trigger-rate claim.

| Seed | Stage | Kick Onset (`ms` / Peak) | Primary Flash (`frame` / `ms` / `ΔY`) | Early Stray Flash (`f5–f49`) | Snare Onset `800–12k` (`ms`) | Snare SpecFlux Peak (`ms`) | `Δframe` (`hi-band` / `flux-peak`) |
|---:|---|---|---|---|---:|---:|---|
| **`1202`** *(Case Study)* | Step 0 | `384.0 ms` (`-5.3 dBFS`) | `f064` / `2666.7 ms` (`ΔY=+68.22`) | `f25` (`+21.1`), `f26` (`+12.8`), `f27` (`+28.1`) | `2780.0` | `2796.0` | `+2.72 f` / `+3.10 f` |
| **`1202`** | Step 1 (`tile=512`) | `50.0 ms` (`-6.9 dBFS`) | `f064` / `2666.7 ms` (`ΔY=+88.09`) | None (`0`) | `2742.0` | `2796.0` | `+1.81 f` / `+3.10 f` |
| **`1202`** | **Step 2** | **`384.0 ms`** (`-4.5 dBFS`) | **`f064` / `2666.7 ms`** (`ΔY=+74.04`) | **None (`0`)** | **`2742.0`** | **`2798.0`** | **`+1.81 f` / `+3.15 f`** |
| `1201` *(weak flash)* | Step 0 / Step 1 / **Step 2** | `20.0` / `54.0` / **`20.0 ms`** | `f052` (`+5.25` / `+8.07` / **`+6.04`**) | None (`0`) | `1070` / `1030` / **`1070 ms`** | `1022` / `1078` / **`1022 ms`** | `-26.32 f` / `-27.28 f` / **`-26.32 f`** |
| `1203` *(weak flash)* | Step 0 / Step 1 / **Step 2** | `20.0` / `232.0` / **`20.0 ms`** | `f071` / `f065` / **`f071`** (`+6.87` / `+14.90` / **`+8.05`**) | None (`0`) | `1018` / `1018` / **`1018 ms`** | `1032` / `1052` / **`1032 ms`** | `-46.57 f` / `-40.57 f` / **`-46.57 f`** |

- On `seed=1202`, Step 2 matches Step 0 on opening Kick onset (`384.0 ms`), locks the primary flash to `f064` (`2666.7 ms`), and keeps snare `1–12 kHz` spectral-flux peak within **`2.0 ms` (`0.05` frames)** (`2798.0` vs. `2796.0 ms`).
- Step 1's `tile=512` encoder distortion also drifted audio conditioning across all 3 seeds (Kick shifted to `50.0 / 54.0 / 232.0 ms`; `1202` audio PSNR fell to `24.294 dB FAIL`). Restoring native `tile=256` in Step 2.4 resolved both visual mosaic and audio drift.

---

## 5. What Didn't Work (Rejected Experiments on 910B4 / CANN 8.5.0)

- **ACLGraph full-graph capture**: `-0.35%` E2E (no meaningful host dispatch gap on this workload).
- **DiT Attention FP16**: causes Audio NaN collapse.
- **Per-tensor low-bit attention quantization**: ~`100%` numerical error.
- **FIA across all 202 calls (including 2 RefinerBlocks)**: degrades `seed=1202` audio PSNR to `28.915 dB` (`FAIL`); scoping to `dit_only` restores audio fidelity.
- **Extending `W8A8_NZ` to `DiT fc2 / out_proj` & Video VAE**: total gain below threshold (`+0.17 s/clip`), omitted.
- **Audio VAE FP16**: `PSNR = 30.64 dB`, `max_abs_err = 0.3286` (audio risk); HF32 matches default (`0 ms`).
- **Tile batching (`B=2`) at `tile=512`**: slower (`+0.105 s/clip`) and `+401 MiB` HBM (only beneficial after restoring native `tile=256` + `ov=32` in Step 2.4).

---

## 6. Repository Layout

```text
.
├── README.md                       # English write-up & benchmark summary
├── README_zh.md                    # Chinese write-up & benchmark summary
├── BENCHMARKS.md                   # Complete 8-card metrics, NPU 0–7, ffprobe, qgate & MD5 tables
├── configs/
│   └── step2.env                   # Step 2 active non-default flags (Step 2.1–2.4)
├── patches/
│   ├── 01_vvae_pfa_fp16.patch      # 12 incremental patches (01–09, 11–13)
│   ├── ...
│   ├── 13_vvae_tile_fix.patch
│   └── SHA256SUMS.txt
├── data/
│   └── summary.json                # Sanitized machine-readable metrics dump
├── frames/
│   ├── compare_1202_grid_zoom.png  # 3-stage 4x nearest-neighbor visual comparison (seed=1202)
│   └── step{0,1,2}_1202_f{000,054,064}.png
└── videos/
    ├── step0_1202.mp4              # Step 0 clip (seed=1202, archived for offline verification)
    ├── step1_1202.mp4              # Step 1 clip (seed=1202, archived for offline verification)
    └── step2_1202.mp4              # Step 2 clip (seed=1202, archived for offline verification)
```

---

## 7. Roadmap

- **Qualified Clips/Hour Evaluation**: Scale `AV-SYNC-PROBE` from a 3-seed case study to a fixed large-seed set (50–100 seeds) and report **Effective Qualified Throughput = `Event Hit Rate × A/V Sync Pass Rate × Raw Clips/Hour`**.
- **Full Perceptual Suite**: Enable `LPIPS`, `FVD`, and `VBench` in online CI environments to replace `SKIP` checks in `qgate`.
- **Mixed-Prompt Arrival Benchmarks**: Quantify amortized `25.9 GB` TE reload overhead across varying cache hit rates.

---

<details>
<summary><strong>Appendix: Separate Standard-Prompt Historical Benchmark (<code>1,048.94 clips/h</code>)</strong></summary>

To avoid cross-prompt mixing, the separate standard-prompt historical benchmark (`SHA-1 prefix: 7822b44d2217`) is kept distinct from the public `AV-SYNC-PROBE` benchmark above (`1,042.90 clips/h`; `~0.6%` prompt-dependent variance under identical `8×910B4 / 864×480 / 107f / 4-step / T_cond=0 / incl. MP4 disk write` conditions):

| Stage | Sample Structure | All-48 Throughput incl. Cold (`clips/h`) | Post-40 Hot Throughput (`clips/h`) | Formula Steady (`8×3600/med_Total`) | Peak HBM (`MiB`) | Quality / Grid Status |
|---|---|---:|---:|---:|---:|---|
| Step 0 (Baseline, native `tile=256`) | 48 clips | `435.6` (`63.85 s`/clip) | — | `~451` | — | Clean (`grid16 1.250–1.258`) |
| Step 1 (Initial Opt · `tile=512`) | 48 clips (8+40) | `714.82` | `800.71` | `817.28` (`35.24 s`) | `31,612` | 16 px mosaic (`FAIL`) |
| Step 2.1–2.3 (Pre-tile-fix · `tile=512`) | 48 clips (same-session A) | `827.52` | `999.88` | `1,032.59` (`27.89 s`) | — | 16 px mosaic (`FAIL`, `grid16 1.59–1.60`) |
| **Step 2 (`Step 2.4` · `tile=256 / ov=32 / B=2`)** | **48 clips (same-session B)** | **`860.21`** (`+3.95%`) | **`1,048.94`** (`+4.91%`, `2.408×` vs. Step 0) | **`1,083.88`** (`26.57 s`, `2.403×`) | **`30,361`** (`-1,251 MiB`) | **Clean `PASS`** (`33.63–35.05 dB`, `grid16 1.248–1.258`, `24/24` MD5 match) |

</details>
