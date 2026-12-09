# MiniMax-H3 on 8× Ascend 910B4 (CANN 8.5.0) — Complete Benchmark Tables (`Before` vs. `After`)

> **Workload Preconditions**: `8× Ascend 910B4 (32 GiB HBM/card)` · `864×480` · `107 frames @ 24 fps (4.458 s)` · `4-step Turbo LoRA` · **`T_cond = 0` (same prompt & first/last frames cached across varying seeds)** · **includes H.264/AAC MP4 encode & disk write** · DP8 with 12 NUMA-pinned CPU cores/card.  
> **Ledger Separation Policy**: To prevent cross-prompt mixing, **Section 1** reports the final sealed **Production Standard-Prompt Benchmark** (`6E-D-CLEAN+P15`, `1,101.52 clips/h`, all 8 modified files + custom Ascend C `b2_qkv_norm_rope` kernel), and **Sections 2–6** report the complete same-session **Public `AV-SYNC-PROBE` Showcase** (`432.51 → 1,042.90 clips/h`, 96 clips = 48 Before + 48 After, including playable videos, 4× crop frames, `ffprobe`, `qgate`, A/V sync, and 8/8 cross-card MD5s).

![Before vs. After Visual Comparison (4x Nearest-Neighbor Crop)](frames/compare_1202_before_after.png)

---

## 1. Final Sealed Production Benchmark — Standard Prompt (`Before` vs. `After: 6E-D-CLEAN+P15`)

- **Prompt SHA-1 Prefix**: `7822b44d2217` · **Sample Structure**: `8 cards × 6 rounds = 48 clips` (1 warmup round + 5 hot measurement rounds = 40 hot clips).
- **Patch 15 (`H3_DIT_FUSED_QKV_ROPE=1`) Same-Session A/B Verification (`P14 → +P15`)**: Enabling the custom Ascend C `b2_qkv_norm_rope` kernel (`100.00000% 0-ULP` over `107.57M` elements, `0 diff`) lifted post-40 hot throughput from `1,084.48 → 1,101.52 clips/h` (`+1.57%`, `5/5` round wins), formula steady-state from `1,120.10 → 1,153.12 clips/h` (`+2.95%`), and cut `T_denoise` from `20.8830 → 20.1076 s` (`-3.71%`) with **`9,600/9,600` hits / `0` fallbacks** and **`48/48` bit-identical H.264 raw stream & WAV PCM MD5s**.

### 1.1 Four-Caliber Throughput & Single-Item Breakdown

| Metric / Caliber | Before (Baseline, native `tile=256`) | **After (`6E-D-CLEAN+P15`)** | Speedup / Delta |
|---|---:|---:|---:|
| ① `warm0` Cold-Start Wall (8 clips) | — | **`63.0 s`** | — |
| ② **Post-40 Hot Wall (disk-saved)** | — | **`130.729 s`** | `round0–4`: `25.7 / 26.0 / 26.3 / 26.4 / 26.3 s` |
| ② **Post-40 Hot Throughput (`clips/h`)** | `435.6` *(48-clip baseline)* | **`1,101.52`** | **`2.529×`** *(cross-session; `+1.57%` vs. P14)* |
| ③ All-48 Wall / Throughput incl. Cold Start | `435.6 clips/h` | **`193.729 s` / `891.97 clips/h`** | **`2.048×`** |
| ④ Formula Steady-State (`8×3600 / med_Total`) | `~451` | **`1,153.12`** | **`2.556×`** (`63.85 / 24.9757 s`) |
| Single-Item `Total` (`t_total_server_s`) | `63.85 s` *(mean)* | **`24.9757 s`** *(hot-40 med)* | **`-38.87 s` (`-60.9%`)** |
| ↳ `T_e2e(sum4)` (`T_te+T_cond+T_denoise+T_vae`) | — | **`24.5165 s`** | — |
| ↳ `T_denoise` (4-step DiT, Ascend C B2) | — | **`20.1076 s`** | `-3.71%` vs. `20.8830 s` pre-P15 |
| ↳ `T_vae` (`121` Audio + `122` Video) | — | **`4.4726 s`** | — |
| ↳↳ `121` (Audio VAE, polyphase `groups=C`) | — | **`0.2767 s`** | `-73.1%` vs. pre-polyphase |
| ↳↳ `122` (Video VAE, `tile=256 / ov=32 / B=2`) | — | **`4.2084 s`** | — |
| ↳ `T_encode` (MP4 encode & write) | — | **`0.4320 s`** | — |
| ↳ Hot `offload` | — | **`0.0000 s`** | `0` dual-VAE reloads across `8/8` cards |
| 8-Card Peak HBM Device (`MiB`) | — | **`30,354 MiB`** | `0 OOM` |
| Hot Slow Steps (`s24 > med + 0.35 s`) | — | **`0/120` (`0.00%`)** | `med_s24 = 4.9861 s`, `thresh = 5.3361 s` |
| Whole-Machine 8-Card Power Mean / Peak (`W`) | — | **`2,110.2` / `2,713.7 W`** | — |
| Media `ffprobe` (`864×480 / 107f / 24fps / crf=23.0 / AAC 32k 2ch`) | Clean | **`48/48 PASS`** | Size med `0.6626 MB`, `v:0` med `1.044 Mbps` |

### 1.2 NPU 0–7 Per-Card Telemetry (Production Final After: `6E-D-CLEAN+P15`)

*Note: 7 cards (NPU 0–5, 7) entered the `24.85–25.07 s` band, while NPU 6 (`25.7111 s`) acts as the DP8 synchronous barrier.*

| Card | Hot Med / Max `Total` (`s`) | Spread (`max-min`, `s`) | `s24` Slow Steps | Peak HBM (`MiB`) | Active Mean Power (`W`) |
|---:|---|---:|---:|---:|---:|
| NPU 0 | `25.0735 / 25.1553` | `0.2091` | `0/15` | **`30,354`** | `315.1` |
| NPU 1 | `24.9301 / 24.9448` | **`0.0264`** | **`0/15`** | `30,298` | `294.9` |
| NPU 2 | `24.9344 / 24.9941` | `0.1821` | `0/15` | `30,288` | `299.0` |
| NPU 3 | `25.0420 / 25.1404` | `0.1676` | `0/15` | `30,292` | `312.1` |
| NPU 4 | `24.9787 / 24.9861` | `0.0779` | `0/15` | `30,292` | `300.7` |
| NPU 5 | `25.0122 / 25.0752` | `0.1611` | `0/15` | `30,292` | `311.9` |
| NPU 6 | `25.7111 / 25.8117` | `0.6633` | `0/15` | `30,292` | `322.0` |
| NPU 7 | `24.8528 / 24.9219` | `0.0842` | `0/15` | `30,291` | `300.0` |

### 1.3 Prompt-Switch & Dynamic `S` Reload Safety (`NPU 1` Single-Card Stress Tests)
- **3-Switch Qwen3-VL TE Reload Stress**: `3/3` real prompt switches triggered full DiT offload + `25,883.83 MB` Qwen3-VL TE reload + DiT reload (`cast_delta=100`) — **`0 OOM`**, `npu-smi` peak HBM **`30,646 MiB`**, immediate recovery to **`26.37 s`** on the following cached round.
- **AudioVAE Polyphase Reload Check (7-Request Sequence)**: `cast_deltas = [100, 0, 0, 0, 100, 100, 0]`, `polyphase = 7/7` (`127 UpSample1d + 7 ConvT1d / 0 fallbacks`), **`0 OOM`** (`/system_stats` device peak `26,771.8 MiB`).
- **Ascend C B2 Dynamic `S` (`310→160→310`) Reload Check (10-Request Sequence)**: `cast_deltas = [100, 0, 0, 0, 0, 0, 0, 100, 100, 0]`, `10/10` requests `b2_hits=200 / fallbacks=0`, **`0 OOM`** (reload peak `27,356.2 MiB`), hot `measure` peak HBM reduced by **`-618.9 ~ -828.8 MiB`** (`25,772.6–25,773.0 MiB` vs. `26,601.8 MiB`), and immediate hot recovery to **`24.8188 s`** (`0` slow steps).

---

## 2. Public Playable Showcase (`AV-SYNC-PROBE`) — Same-Session 8-Card Comparison (`96` Clips)

> All 96 clips (`48 Before + 48 After`) ran sequentially inside the same CANN 8.5.0 container with NPU 0–7 idle checks between runs. Recorded prior to `H3_AVAE_POLYPHASE=1` (whose rewrite is bit-identical on H.264 & WAV PCM while cutting Audio VAE `1.10 s → 0.30 s`).

### 2.1 Four-Caliber Throughput Comparison

| Caliber / Metric | Before (Baseline) | **After (Optimized)** | **After vs. Before** |
|---|---:|---:|---:|
| ① `warm0` Cold-Start Wall (8 clips) | `91.3 s` | **`63.6 s`** | `-27.7 s` |
| ② **Post-40 Hot Wall (disk-saved)** | `332.937 s` | **`138.076 s`** | **`-194.861 s`** |
| ② **Post-40 Hot Throughput (`clips/h`)** | `432.51` | **`1,042.90`** | **`2.411×` (`+141.13%`)** |
| ③ All-48 Wall incl. Cold Start | `424.237 s` | **`201.676 s`** | `-222.561 s` |
| ③ All-48 Throughput incl. Cold (`clips/h`) | `407.32` | **`856.82`** | **`2.104×` (`+110.36%`)** |
| ④ Formula Steady-State (`8×3600 / med_Total`) | `449.17` | **`1,078.74`** | **`2.402×` (`+140.16%`)** |
| 8-Card Peak HBM Device (`MiB`) | `31,707` | **`30,401`** | **`-1,306 MiB`** |
| Hot Slow Steps (`s24 > med + 0.35 s`) | `0/120` (`0.00%`) | **`0/120` (`0.00%`)** | Zero regressions |
| Whole-Machine 8-Card Power Mean / Peak (`W`) | `1,624.7` / `2,156.1` | **`2,075.4` / `2,691.5`** | — |

- **Per-round hot wall (`round0–4`)**:
  - Before: `66.6 / 66.1 / 66.7 / 66.9 / 66.6 s`
  - After: **`27.3 / 27.5 / 27.8 / 27.7 / 27.7 s`**

### 2.2 Post-40 Hot Single-Item Latency Breakdown (Medians & Paired Median Δ)

| Stage Metric (`s`) | Before Med | **After Med** | After vs. Before (`Δmed` / `paired Δ`) |
|---|---:|---:|---:|
| `Total` (`t_total_server_s`) | `64.1189` | **`26.6978`** | `-37.4211` / `-37.3888` |
| `T_e2e(sum4)` | `61.7271` | **`26.2017`** | `-35.5255` / `-35.4849` |
| `T_denoise` | `41.8977` | **`20.9859`** | `-20.9118` / `-20.9430` |
| `T_vae` (`121+122`) | `19.8674` | **`5.2596`** | `-14.6078` / `-14.6054` |
| ↳ `121` (Audio VAE, pre-polyphase) | `1.2379` | **`1.0988`** | `-0.1391` / `-0.1562` *(drops to `~0.30 s` with `H3_AVAE_POLYPHASE=1`)* |
| ↳ `122` (Video VAE) | `18.6350` | **`4.1769`** | `-14.4580` / `-14.4462` |
| `T_encode` | `2.3891` | **`0.4879`** | `-1.9012` / `-1.9439` |

### 2.3 NPU 0–7 Per-Card Telemetry (`AV-SYNC-PROBE`)

- Slow-step threshold (`med_s24 + 0.35 s`): Before `med=9.7598 s` (`0/120`) | After `med=5.2069 s` (`0/120`).

| Card | Before `med/max Total` / `s24 slow` / Peak HBM | **After `med/max Total` / Spread / `s24 slow` / Peak HBM / Active Power** |
|---:|---|---|
| NPU 0 | `63.934/63.948 s` · `0/15` · `31,707 MiB` | **`26.757/26.841 s`** · `Δ0.193 s` · **`0/15`** · **`30,401 MiB`** · `307.1 W` |
| NPU 1 | `63.677/63.812 s` · `0/15` · `31,643 MiB` | **`26.646/26.698 s`** · `Δ0.159 s` · **`0/15`** · **`30,337 MiB`** · `288.0 W` |
| NPU 2 | `64.688/65.962 s` · `0/15` · `31,643 MiB` | **`26.697/26.722 s`** · `Δ0.151 s` · **`0/15`** · **`30,336 MiB`** · `292.3 W` |
| NPU 3 | `66.241/66.439 s` · `0/15` · `31,639 MiB` | **`26.697/26.720 s`** · `Δ0.038 s` · **`0/15`** · **`30,326 MiB`** · `303.6 W` |
| NPU 4 | `64.038/64.160 s` · `0/15` · `31,638 MiB` | **`26.749/26.779 s`** · `Δ0.107 s` · **`0/15`** · **`30,331 MiB`** · `288.8 W` |
| NPU 5 | `64.001/64.597 s` · `0/15` · `31,637 MiB` | **`26.751/26.815 s`** · `Δ0.177 s` · **`0/15`** · **`30,326 MiB`** · `302.3 W` |
| NPU 6 | `63.826/65.066 s` · `0/15` · `31,640 MiB` | **`27.180/27.237 s`** · `Δ0.508 s` · **`0/15`** · **`30,324 MiB`** · `315.0 W` |
| NPU 7 | `65.252/65.617 s` · `0/15` · `31,625 MiB` | **`26.578/26.640 s`** · `Δ0.107 s` · **`0/15`** · **`30,332 MiB`** · `289.9 W` |

---

## 3. 96/96 Media `ffprobe` Audit (`AV-SYNC-PROBE`)

| Stage | Spec Pass (`864×480 / 107f / 24fps / x264 crf=23.0 / AAC 32k 2ch`) | File Size Range (MB) | File Size Median (MB) | Video Stream `v:0 bit_rate` Range (Mbps) | `v:0 bit_rate` Median (Mbps) |
|---|---:|---:|---:|---:|---:|
| Before (Baseline) | `48/48` (`crf=23.0`) | `0.7508–0.9300` | `0.8322` | `1.202–1.524` | `1.348` |
| **After (Optimized)** | `48/48` (`crf=23.0`) | `0.7505–0.9020` | `0.8215` | `1.200–1.473` | `1.329` |

---

## 4. Quality Gate (`qgate.py v1.1.0 --mode decoder`, Ref = Same-Session Before NPU 0)

| Arm vs. Before | Seed | Visual PSNR / SSIM | `grid16` (`A → B`, `Δ`, Verdict) | Bidir Sharpness (`B/A`, Verdict) | Alive (`Lap` / `Stats`) | `media_spec_480p` (`B` Size / `v:0`) | Audio PSNR / Band Cos (`Verdict`) | Raw `qgate` Verdict (`exit`) |
|---|---:|---|---|---|---|---|---|---:|
| **After** | `1201` | `34.982 dB` / `0.9344` | `1.2403→1.2454` (`+0.0052` **PASS**) | `99.28%` (**PASS**) | `PASS` / `PASS` | **PASS** (`0.7505 MB / v:0 1.200 Mbps`) | `37.354 dB` / `0.9997` (**PASS**) | **`CONDITIONAL`** (`0`) |
| **After** | `1202` | `26.091 dB` / `0.8827` | `1.2283→1.2303` (`+0.0019` **PASS**) | `102.62%` (**PASS**) | `PASS` / `PASS` | **PASS** (`0.8058 MB / v:0 1.302 Mbps`) | `30.242 dB` / `0.9982` (**PASS**) | **`CONDITIONAL`** (`0`) |
| **After** | `1203` | `32.850 dB` / `0.9138` | `1.2039→1.2061` (`+0.0021` **PASS**) | `101.07%` (**PASS**) | `PASS` / `PASS` | **PASS** (`0.8570 MB / v:0 1.393 Mbps`) | `40.425 dB` / `0.9996` (**PASS**) | **`CONDITIONAL`** (`0`) |

> - **`CONDITIONAL (exit 0)`**: Triggered solely because optional heavy perceptual suites (`lpips`, `fvd`, `vbench`) are not installed in the offline container (`SKIP`). Every executed visual, `grid16`, bidirectional sharpness (`[95%, 115%]`), alive, `media_spec_480p`, and audio gate passes **`3/3`**.
> - **`seed=1202` Visual PSNR (`26.091 dB`)**: Caused by the unmodified Before model emitting an unprompted early stray flash at `f25–f27` (`ΔY=+28.1`), whereas After executes only the prompted mid-clip flash (`f064`).

---

## 5. `AV-SYNC-PROBE` Same-Seed Case Study (`NPU 0`)

> All 3 tested seeds (`1201/1202/1203`) are reported transparently below. Only `seed=1202` triggers the prompted strong mid-clip white flash (`N_eff = 1`), so `1202` is framed strictly as a same-seed synchronization case study. Frame rate: `24 fps` (`41.67 ms/frame`). `Δframe = (snare_ms - flash_ms) / 41.67`.

| Seed | Stage | Kick Onset (`ms` / Peak `dBFS`) | Primary White Flash (`0-idx` / `ms` / `ΔY`) | Early Stray Flash (`f5–f49`) | Snare Onset `800–12k` (`ms`) | Snare SpecFlux Peak (`ms`) | `Δframe` (`hi-band` / `flux-onset` / `flux-peak`) |
|---:|---|---|---|---|---:|---:|---|
| `1202` | Before | `384.0 ms` (`-5.3 dBFS`) | `f064` / `2666.7 ms` (`ΔY=+68.22`) | `f25` (`+21.1`), `f26` (`+12.8`), `f27` (`+28.1`) | `2780.0` | `2796.0` | `+2.72 f` / `+2.62 f` / `+3.10 f` |
| `1202` | **After** | **`384.0 ms`** (`-4.5 dBFS`) | **`f064` / `2666.7 ms`** (`ΔY=+74.04`) | **None (`0`)** | **`2742.0`** | **`2798.0`** | **`+1.81 f` / `+2.67 f` / `+3.15 f`** |
| `1201` | Before | `20.0 ms` (`-6.3 dBFS`) | `f052` / `2166.7 ms` (`ΔY=+5.25`) | None (`0`) | `1070.0` | `1022.0` | `-26.32 f` / `-27.95 f` / `-27.47 f` |
| `1201` | **After** | **`20.0 ms`** (`-6.7 dBFS`) | **`f052` / `2166.7 ms`** (`ΔY=+6.04`) | None (`0`) | **`1070.0`** | **`1022.0`** | **`-26.32 f` / `-27.95 f` / `-27.47 f`** |
| `1203` | Before | `20.0 ms` (`-7.3 dBFS`) | `f071` / `2958.3 ms` (`ΔY=+6.87`) | None (`0`) | `1018.0` | `1032.0` | `-46.57 f` / `-46.71 f` / `-46.23 f` |
| `1203` | **After** | **`20.0 ms`** (`-8.3 dBFS`) | **`f071` / `2958.3 ms`** (`ΔY=+8.05`) | None (`0`) | **`1018.0`** | **`1032.0`** | **`-46.57 f` / `-46.71 f` / `-46.23 f`** |

---

## 6. Cross-Card Determinism (8/8 Cards)

| Stage | Seed | 8-Card Consistency (`H.264` & `WAV PCM`) | H.264 Raw Stream MD5 | WAV PCM (`s16le 32k 2ch`) MD5 | Match vs. Prior Single-Card Run |
|---|---:|---|---|---|---|
| Before | `1201` | **8/8 IDENTICAL** | `25989cd0fe3168082c3876403f89f1ce` | `c7cd28de500b3dea82d5206b18e7a907` | **100% MATCH** |
| Before | `1202` | **8/8 IDENTICAL** | `7999454b5396046c6be55af0da2b848d` | `8f11f41c203d067ba867c784f0c8947c` | **100% MATCH** |
| Before | `1203` | **8/8 IDENTICAL** | `fb5be0bc31434caa21a836289ff9f0a5` | `a785a2fa08a646540cea0bd93b4614f6` | **100% MATCH** |
| **After** | `1201` | **8/8 IDENTICAL** | `f5995f3c25632d206c51c2b2ab62a76e` | `2230554139b3e2dfc6825a51ec023719` | **100% MATCH** |
| **After** | `1202` | **8/8 IDENTICAL** | `3005f8c5e9e7eb5e42a6906b044dae51` | `f918eb7073b9437feaa49ba46dff50c0` | **100% MATCH** |
| **After** | `1203` | **8/8 IDENTICAL** | `844b9b991c43ccfc27229387efd857ec` | `6944c8bea2435b62dd2b9942dfafec27` | **100% MATCH** |

---

## 7. Environment Fingerprint

- **Hardware**: `8× Ascend 910B4 (32 GiB HBM/card), Atlas 800I A2, Kunpeng-920 192C`
- **CANN / Driver**: `CANN 8.5.0` · `npu-smi 25.5.1`
- **PyTorch / `torch_npu` / Python**: `2.10.0+cpu` / `2.10.0.post2` / `3.12.16`
- **Quality Gate**: `scripts/qgate.py` (`v1.1.0`)
- **Before Config**: Unmodified upstream ComfyUI baseline (native `tile_size=256`, no `H3_*` flags)
- **After Config**: [configs/optimized.env](configs/optimized.env) (all optimizations enabled, native `tile_size=256 / dec_ov=32 / tile_batch=2`, `H3_AVAE_POLYPHASE=1`)
