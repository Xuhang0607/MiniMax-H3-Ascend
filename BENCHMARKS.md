# MiniMax-H3 on 8× Ascend 910B4 (CANN 8.5.0) — Complete Benchmark Tables (`Before` vs. `After`)

> **Workload Preconditions**: `8× Ascend 910B4 (32 GiB HBM/card)` · `864×480` · `107 frames @ 24 fps (4.458 s)` · `4-step Turbo LoRA` · **`T_cond = 0` (same prompt & first/last frames cached across varying seeds)** · **includes H.264/AAC MP4 encode & disk write** · DP8 with 12 NUMA-pinned CPU cores/card.  
> **Ledger Separation Policy**: To prevent cross-prompt mixing, **Section 1** reports the **Production Benchmarks** (**Mode 1: DP8 Same-Prompt + `1A` Async Queue** and **Mode 2: `1B` Heterogeneous `1 TE + 7 DiT` Full-Random Multi-Prompt**), and **Sections 2–6** report the complete same-session **Public `AV-SYNC-PROBE` Showcase** (`Before` vs. `After`: `430.73 → 1,093.73 clips/h`, 96 clips = 48 Before + 48 After, including playable videos, 4× crop frames, `ffprobe`, `qgate`, A/V sync, and 8/8 cross-card MD5s).

![Before vs. After Visual Comparison (4x Nearest-Neighbor Crop)](frames/compare_before_after.png)

---

## 1. Production Benchmark — Standard Prompt (`Before` vs. `After`)

- **Prompt SHA-1 Prefix**: `7822b44d2217` · **Sample Structure**: `8 cards × 6 rounds = 48 clips` (1 warmup round + 5 hot measurement rounds = 40 hot clips).
- **Dual-Mode Production Summary**:
  - **Mode 1 (`After` DP8 Sync Rounds + `1A` Async Queue, `T_cond=0`)**: Sync rounds post-40 **`1,118.34 clips/h`** (`2.567×` vs. Before `435.6/h`; all-48 **`901.12 clips/h`**, formula **`1,178.28 clips/h`**, `med_Total = 24.4425 s`, `T_denoise = 19.5832 s`, `0/120` slow steps, `48/48` bit-identical MD5s vs. P15); `1A` continuous async queue (160 hot clips) full-load steady-state window (`152` clips / `471.535 s`) **`1,160.46 clips/h`** (`2.664×` vs. Before `435.6/h`, `0/480` slow steps, `160/160 ffprobe PASS`, `122,640` kernel calls with `0` fallbacks).
  - **Mode 2 (`1B` Heterogeneous `1 TE + 7 DiT` + `Lookahead=4`, 100% Random Multi-Prompt)**: Same-set 24 distinct prompts **`321.53 → 777.13 clips/h` (`2.417×`)**, `24/24` bit-identical H.264 & WAV PCM MD5s, `med_Total` `75.05 → 25.49 s` (`-66.0%`), `T_cond` `46.19 → 0.47 s` (`-99.0%`), `P99` `129.18 → 39.48 s` (`-69.4%`), Host RAM peak `759.09 → 92.10 GiB` (`-87.9%`), `0` hot DiT offloads, `0 OOM`. 80 fresh uncached distinct prompts sustained stress **`881.16 clips/h`** (`326.84 s`, `2.740×` vs. 24-clip DP8 `321.53/h`; `74`-clip steady window `880.09 clips/h`), `73/73 (100%)` Lookahead hit rate from wave 2 (`91.2%` overall), `med_Total = 25.52 s` (`mean = 28.6 s` due to first-time CANN shape caching on dynamic `S`), `80/80 ffprobe PASS`, `0` hot DiT offloads, `0 OOM`.

### 1.1 Four-Caliber Throughput & Single-Item Breakdown

| Metric / Caliber | Before (native `tile=256`) | **After** | Speedup / Delta |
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

### 1.2 NPU 0–7 Per-Card Telemetry (Production `After`)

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

## 2. Public Playable Showcase (`AV-SYNC-PROBE`) — Same-Session 8-Card `Before` vs. `After` (`96` Clips)

> All 96 clips (`48 Before + 48 After`) ran sequentially inside the same CANN 8.5.0 container with NPU 0–7 idle checks between runs (`After` with full `configs/optimized.env` incl. AudioVAE Polyphase and custom Ascend C `b2_qkv_norm_rope`, `0` fallbacks).

### 2.1 Four-Caliber Throughput Comparison

| Caliber / Metric | Before | **After** | **After vs. Before** |
|---|---:|---:|---:|
| ① `warm0` Cold-Start Wall (8 clips) | `92.2 s` | **`64.2 s`** | `-28.0 s` (`-30.37%`) |
| ② **Post-40 Hot Wall (disk-saved)** | `334.319 s` | **`131.66 s`** | **`-202.659 s`** (`5/5` round wins) |
| ② **Post-40 Hot Throughput (`clips/h`)** | `430.73` | **`1,093.73`** | **`2.539×` (`+153.92%`)** |
| ③ All-48 Wall incl. Cold Start | `426.519 s` | **`195.86 s`** | `-230.659 s` |
| ③ All-48 Throughput incl. Cold (`clips/h`) | `405.14` | **`882.26`** | **`2.178×` (`+117.77%`)** |
| ④ Formula Steady-State (`8×3600 / med_Total`) | `444.99` | **`1,147.42`** | **`2.579×` (`+157.85%`)** |
| 8-Card Peak HBM Device (`MiB`) | `31,707` | **`30,403`** | **`-1,304 MiB`** |
| Hot Slow Steps (`s24 > med + 0.35 s`) | `0/120` (`0.00%`) | **`0/120` (`0.00%`)** | Zero regressions |
| Whole-Machine 8-Card Power Mean / Peak (`W`) | `1,616.2` / `2,182.2` | **`2,096.0` / `2,728.0`** | — |

- **Per-round hot wall (`round0–4`)**:
  - Before: `66.2 / 69.6 / 66.1 / 66.1 / 66.3 s`
  - After: **`25.9 / 26.3 / 26.5 / 26.5 / 26.5 s`**

### 2.2 Post-40 Hot Single-Item Latency Breakdown (Medians & Paired Median Δ)

| Stage Metric (`s`) | Before Med | **After Med** | After vs. Before (`Δmed` / `paired Δ`) |
|---|---:|---:|---:|
| `Total` (`t_total_server_s`) | `64.7212` | **`25.0998`** | `-39.6214` / `-39.5225` |
| `T_e2e(sum4)` | `62.3023` | **`24.6131`** | `-37.6891` / `-37.5516` |
| `T_denoise` | `42.0755` | **`20.2127`** | `-21.8628` / `-21.7220` |
| `T_vae` (`121+122`) | `20.2105` | **`4.4494`** | `-15.7611` / `-15.8107` |
| ↳ `121` (Audio VAE, polyphase `groups=C`) | `1.2406` | **`0.2774`** | `-0.9632` / `-0.9976` |
| ↳ `122` (Video VAE, `tile=256 / ov=32 / B=2`) | `18.9868` | **`4.1986`** | `-14.7883` / `-14.7794` |
| `T_encode` | `2.3829` | **`0.4890`** | `-1.8939` / `-1.9424` |

### 2.3 NPU 0–7 Per-Card Telemetry (`AV-SYNC-PROBE`)

- Slow-step threshold (`med_s24 + 0.35 s`): Before `med=9.7678 s` (`0/120`) | After `med=5.0080 s` (`0/120`).

| Card | Before `med/max Total` / `s24 slow` / Peak HBM | **After `med/max Total` / Spread / `s24 slow` / Peak HBM / Active Power** |
|---:|---|---|
| NPU 0 | `64.016/64.178 s` · `0/15` · `31,707 MiB` | **`25.227/25.280 s`** · `Δ0.122 s` · **`0/15`** · **`30,403 MiB`** · `319.3 W` |
| NPU 1 | `63.669/64.302 s` · `0/15` · `31,647 MiB` | **`24.945/24.983 s`** · `Δ0.129 s` · **`0/15`** · **`30,340 MiB`** · `298.5 W` |
| NPU 2 | `64.655/64.986 s` · `0/15` · `31,641 MiB` | **`25.063/25.104 s`** · `Δ0.093 s` · **`0/15`** · **`30,335 MiB`** · `302.1 W` |
| NPU 3 | `65.593/65.719 s` · `0/15` · `31,628 MiB` | **`25.117/25.144 s`** · `Δ0.070 s` · **`0/15`** · **`30,326 MiB`** · `315.1 W` |
| NPU 4 | `64.034/65.878 s` · `0/15` · `31,626 MiB` | **`25.106/25.128 s`** · `Δ0.034 s` · **`0/15`** · **`30,325 MiB`** · `303.7 W` |
| NPU 5 | `64.440/64.804 s` · `0/15` · `31,626 MiB` | **`25.142/25.201 s`** · `Δ0.140 s` · **`0/15`** · **`30,325 MiB`** · `313.4 W` |
| NPU 6 | `65.488/65.558 s` · `0/15` · `31,626 MiB` | **`25.926/25.963 s`** · `Δ0.649 s` · **`0/15`** · **`30,333 MiB`** · `321.6 W` |
| NPU 7 | `65.700/69.209 s` · `0/15` · `31,626 MiB` | **`24.973/25.013 s`** · `Δ0.065 s` · **`0/15`** · **`30,333 MiB`** · `297.4 W` |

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
| **After** *(Showcase)* | `1205` | `34.467 dB` / `0.9286` | — | `100.46%` (**PASS**) | `PASS` / `PASS` | **PASS** (`0.7849 MB / v:0 1.264 Mbps`) | `41.644 dB` / `0.9959` (**PASS**) | **`CONDITIONAL`** (`0`) |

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
| Before *(Showcase)* | `1205` | **8/8 IDENTICAL** | `02c3e5cd65d150da50877b8da48f293a` | `0ef7a347bd08b768fbff93d04cef4934` | Same-session 8/8 |
| **After** *(Showcase)* | `1205` | **8/8 IDENTICAL** | `c5f7f78d2b3b7fa9bae32d4d8d4bcad9` | `fb48d74a4212cf91f7fea401570b6627` | Same-session 8/8 |

---

## 7. Environment Fingerprint

- **Hardware**: `8× Ascend 910B4 (32 GiB HBM/card), Atlas 800I A2, Kunpeng-920 192C`
- **CANN / Driver**: `CANN 8.5.0` · `npu-smi 25.5.1`
- **PyTorch / `torch_npu` / Python**: `2.10.0+cpu` / `2.10.0.post2` / `3.12.16`
- **Quality Gate**: `scripts/qgate.py` (`v1.1.0`)
- **Before Config**: Unmodified upstream ComfyUI baseline (native `tile_size=256`, no `H3_*` flags)
- **After Config**: [configs/optimized.env](configs/optimized.env) (all optimizations enabled, native `tile_size=256 / dec_ov=32 / tile_batch=2`, `H3_AVAE_POLYPHASE=1`)
