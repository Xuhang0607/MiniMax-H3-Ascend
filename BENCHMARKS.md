# MiniMax-H3 on 8× Ascend 910B4 (CANN 8.5.0) — Same-Session Benchmark Tables (`Step 0 → Step 1 → Step 2`)

> **Same-Session 3-Stage Benchmark (`Step 0 → Step 1 → Step 2`) · Same CANN 8.5.0 Container · Public `AV-SYNC-PROBE` Prompt**  
> **Workload Preconditions**: `8× Ascend 910B4 (32 GiB HBM/card)` · `864×480` · `107 frames @ 24 fps (4.458 s)` · `4-step Turbo LoRA` · **`T_cond = 0` (same prompt & first/last frames cached across varying seeds)** · **includes MP4 encode & disk write**.  
> All 144 clips (3 stages × 8 cards × 6 rounds = 48 clips/stage) were generated back-to-back in a single clean session with full NPU 0–7 idle verification before, between, and after each stage. The showcase videos (`videos/step{0,1,2}_1202.mp4`) and lossless comparison frames (`frames/`) are taken directly from `NPU 0 (Worker 0)` of this run and match [compare_1202_grid_zoom.png](frames/compare_1202_grid_zoom.png).  
> **Prompt-Switch Reload Verification (Separate Single-Card Stress Check)**: Under **Step 2**, switching prompts forces full DiT offload and `25.9 GB` Qwen3-VL text-encoder reload (`3/3` prompt switches, **`0 OOM`**, `npu-smi` peak HBM **`30,646 MiB`**; hot latency recovers immediately on the following cached round).  
> **Ledger Scope Note**: This document reports the same-session `AV-SYNC-PROBE` public benchmark (`432.51 → 799.90 → 1,042.90 clips/h`). The separate standard-prompt historical benchmark (`1,048.94 clips/h`, `~0.6%` prompt-dependent delta) is archived in the README appendix to avoid cross-prompt mixing.

![3-Stage Visual Comparison (4x Nearest-Neighbor Crop)](frames/compare_1202_grid_zoom.png)

---

## 1. Four-Caliber 8-Card Throughput Comparison (48 Clips/Stage, 144 Total)

| Caliber / Metric | Step 0 (Baseline) | Step 1 (Initial Opt · `tile=512`) | **Step 2 (`Step 2.1–2.4`)** | Step 1 vs Step 0 | Step 2 vs Step 1 | **Step 2 vs Step 0 (Total)** |
|---|---:|---:|---:|---:|---:|---:|
| ① `warm0` Cold-Start Wall (8 clips) | `91.3 s` | `61.6 s` | **`63.6 s`** | `-29.7 s` | `+2.0 s` | `-27.7 s` |
| ② **Post-40 Hot Wall (disk-saved)** | `332.937 s` | `180.022 s` | **`138.076 s`** | `-152.915 s` | `-41.946 s` | **`-194.861 s`** |
| ② **Post-40 Hot Throughput (`clips/h`)** | `432.51` | `799.90` | **`1,042.90`** | `1.849×` (`+84.94%`) | `1.304×` (`+30.38%`) | **`2.411×`** (`+141.13%`) |
| ③ All-48 Wall incl. Cold Start | `424.237 s` | `241.622 s` | **`201.676 s`** | `-182.615 s` | `-39.946 s` | `-222.561 s` |
| ③ All-48 Throughput incl. Cold (`clips/h`) | `407.32` | `715.17` | **`856.82`** | `1.756×` (`+75.58%`) | `1.198×` (`+19.81%`) | **`2.104×`** (`+110.36%`) |
| ④ Formula Steady-State (`8×3600/med_Total`) | `449.17` | `815.79` | **`1,078.74`** | `1.816×` (`+81.62%`) | `1.322×` (`+32.23%`) | **`2.402×`** (`+140.16%`) |
| 8-Card Peak HBM Device (MiB) | `31,707` | `31,696` | **`30,401`** | `-11 MiB` | **`-1295 MiB`** | **`-1306 MiB`** |
| Hot Slow Steps (`s24 > med+0.35s`) | `0/120` (`0.00%`) | `0/120` (`0.00%`) | **`0/120` (`0.00%`)** | — | — | — |
| Whole-Machine 8-Card Power Mean / Peak (W) | `1624.7` / `2156.1` | `2052.0` / `2550.1` | **`2075.4` / `2691.5`** | — | — | — |
| Quality & 16 px Grid Status | Clean Baseline (`grid16 ≤ 1.24`) | **16 px Mosaic `FAIL`** (`grid16 1.52–1.56`, ~2.2× file bloat) | **Clean Restored `PASS`** (`grid16 1.23–1.24`, clean size) | Speedup with severe mosaic | **+30.38% faster & mosaic fixed** | **2.411× faster, clean & -1.30 GB HBM** |

- **Per-round hot wall (`round0–4`)**:
  - Step 0: `66.6 / 66.1 / 66.7 / 66.9 / 66.6 s`
  - Step 1: `36.1 / 35.9 / 35.9 / 36.1 / 36.0 s`
  - Step 2: **`27.3 / 27.5 / 27.8 / 27.7 / 27.7 s`**

---

## 2. Post-40 Hot Single-Item Latency Breakdown (Medians & Paired Median Δ)

> Note: `T_e2e(sum4) = T_te + T_cond + T_denoise + T_vae` (explicitly excluding `T_encode` / `T_offload`). Both difference of medians (`Δmed`) and slot-paired median delta (`paired Δ`) are reported.

| Stage Metric (`s`) | Step 0 Med | Step 1 Med | Step 2 Med | Step 1 vs Step 0 (`Δmed` / `paired Δ`) | Step 2 vs Step 1 (`Δmed` / `paired Δ`) | Step 2 vs Step 0 (`Δmed` / `paired Δ`) |
|---|---:|---:|---:|---:|---:|---:|
| `Total` (`t_total_server_s`) | `64.1189` | `35.3031` | **`26.6978`** | `-28.8158` / `-28.8955` | `-8.6053` / `-8.6026` | `-37.4211` / `-37.3888` |
| `T_e2e(sum4)` | `61.7271` | `33.1769` | **`26.2017`** | `-28.5502` / `-28.5928` | `-6.9753` / `-6.9461` | `-35.5255` / `-35.4849` |
| `T_denoise` | `41.8977` | `25.6906` | **`20.9859`** | `-16.2071` / `-16.2381` | `-4.7047` / `-4.6713` | `-20.9118` / `-20.9430` |
| `T_vae` (`121+122`) | `19.8674` | `7.4682` | **`5.2596`** | `-12.3992` / `-12.4442` | `-2.2086` / `-2.2387` | `-14.6078` / `-14.6054` |
| `121` (Audio VAE) | `1.2379` | `1.1801` | **`1.0988`** | `-0.0578` / `-0.0621` | `-0.0813` / `-0.0897` | `-0.1391` / `-0.1562` |
| `122` (Video VAE) | `18.6350` | `6.2918` | **`4.1769`** | `-12.3432` / `-12.3885` | `-2.1149` / `-2.0875` | `-14.4580` / `-14.4462` |
| `T_encode` | `2.3891` | `2.1086` | **`0.4879`** | `-0.2805` / `-0.3013` | `-1.6207` / `-1.6498` | `-1.9012` / `-1.9439` |

> **Offload Accounting Note**: Hot-state model/VAE offload time is not broken out as a standalone field in client-side `runs.json` (so it was previously emitted as `0.0000` across all stages and has been removed from this table to prevent contradiction). In Step 0 and Step 1, hot offload overhead is absorbed into inter-stage gaps between `T_e2e(sum4)` and `t_total_server_s`; server-side logs verify **`offload = 0.000 s`** (zero dual-VAE reloads across 8/8 cards) in Step 2 with `H3_KEEP_VAE_RESIDENT=all`.

---

## 3. NPU 0–7 Per-Card Stability, Slow Steps (`s24`), Peak HBM & Power

- Slow-step threshold (`med_s24 + 0.35 s`): Step 0 `med=9.7598 s` (`thresh=10.1098 s`, **`0/120`**) | Step 1 `med=6.2167 s` (`thresh=6.5667 s`, **`0/120`**) | Step 2 `med=5.2069 s` (`thresh=5.5569 s`, **`0/120`**).

| Card | Step 0 `med/max Total` / `s24 slow` / Peak HBM | Step 1 `med/max Total` / `s24 slow` / Peak HBM | **Step 2 `med/max Total` / Spread / `s24 slow` / Peak HBM / Active Power** |
|---:|---|---|---|
| NPU 0 | `63.934/63.948 s` · `0/15` · `31,707 MiB` | `35.156/35.249 s` · `0/15` · `31,696 MiB` | **`26.757/26.841 s`** · `Δ0.193 s` · **`0/15`** · **`30,401 MiB`** · `307.1 W` |
| NPU 1 | `63.677/63.812 s` · `0/15` · `31,643 MiB` | `35.248/35.704 s` · `0/15` · `31,632 MiB` | **`26.646/26.698 s`** · `Δ0.159 s` · **`0/15`** · **`30,337 MiB`** · `288.0 W` |
| NPU 2 | `64.688/65.962 s` · `0/15` · `31,643 MiB` | `34.964/35.167 s` · `0/15` · `31,630 MiB` | **`26.697/26.722 s`** · `Δ0.151 s` · **`0/15`** · **`30,336 MiB`** · `292.3 W` |
| NPU 3 | `66.241/66.439 s` · `0/15` · `31,639 MiB` | `35.489/35.636 s` · `0/15` · `31,641 MiB` | **`26.697/26.720 s`** · `Δ0.038 s` · **`0/15`** · **`30,326 MiB`** · `303.6 W` |
| NPU 4 | `64.038/64.160 s` · `0/15` · `31,638 MiB` | `35.450/35.632 s` · `0/15` · `31,633 MiB` | **`26.749/26.779 s`** · `Δ0.107 s` · **`0/15`** · **`30,331 MiB`** · `288.8 W` |
| NPU 5 | `64.001/64.597 s` · `0/15` · `31,637 MiB` | `35.350/35.592 s` · `0/15` · `31,637 MiB` | **`26.751/26.815 s`** · `Δ0.177 s` · **`0/15`** · **`30,326 MiB`** · `302.3 W` |
| NPU 6 | `63.826/65.066 s` · `0/15` · `31,640 MiB` | `34.870/34.920 s` · `0/15` · `31,637 MiB` | **`27.180/27.237 s`** · `Δ0.508 s` · **`0/15`** · **`30,324 MiB`** · `315.0 W` |
| NPU 7 | `65.252/65.617 s` · `0/15` · `31,625 MiB` | `35.360/35.445 s` · `0/15` · `31,637 MiB` | **`26.578/26.640 s`** · `Δ0.107 s` · **`0/15`** · **`30,332 MiB`** · `289.9 W` |

- **Step 2 Server Logs Audit**: OOM cards=`0/8`, `perm_layers=50` cards=`8/8`, FIA persist `allocs=1` cards=`8/8`, VVAE tile log=`[H3_VVAE_TILE] tile_size=256 dec_tile_size=256 dec_ov=32 tile_batch=2 tiles=48 batches=24`.

---

## 4. 144/144 Media `ffprobe` Audit (Clean Size → Mosaic Bloat → Clean Restored)

| Stage | Spec Pass (`864×480 / 107f / 24fps / x264 crf=23.0 / AAC 32k 2ch`) | File Size Range (Decimal MB) | File Size Median (MB) | Video Stream `v:0 bit_rate` Range (Mbps) | `v:0 bit_rate` Median (Mbps) |
|---|---:|---:|---:|---:|---:|
| Step 0 (Baseline) | `48/48` (`crf=23.0`) | `0.7508–0.9300` | `0.8322` | `1.202–1.524` | `1.348` |
| Step 1 (`tile=512`) | `48/48` (`crf=23.0`) | `1.6915–2.0820` | `1.8954` | `2.890–3.592` | `3.256` |
| **Step 2 (`Step 2.1–2.4`)** | `48/48` (`crf=23.0`) | `0.7505–0.9020` | `0.8215` | `1.200–1.473` | `1.329` |

> Look at the median MP4 size & `v:0` bitrate under identical `x264 crf=23.0`: Step 0 clean **`0.8322 MB` (`1.348 Mbps`)** → Step 1 `tile=512` mosaic bloat **`1.8954 MB` (`3.256 Mbps`, 2.28×)** → Step 2 back to clean **`0.8215 MB` (`1.329 Mbps`)**.

---

## 5. Quality Gate (`qgate.py v1.1.0 --mode decoder`, Ref = Same-Session Step 0 NPU 0)

| Arm vs Step 0 | Seed | Visual PSNR / SSIM | `grid16` (`A → B`, `Δ`, Verdict) | Bidir Sharpness (`B/A`, Verdict) | Alive (`Lap` / `Stats`) | Revised `media_spec_480p` (`B` Size / `v:0`) | Audio PSNR / Band Cos (`Verdict`) | Raw `qgate` Verdict (`exit`) |
|---|---:|---|---|---|---|---|---|---:|
| Step 1 (`tile=512`) | `1201` | `20.958 dB` / `0.5625` | `1.2403→1.5578` (`+0.3702` **FAIL**) | `201.52%` (**FAIL**) | `PASS` / `FAIL` | **PASS** (`1.9211 MB / v:0 3.302 Mbps`) | `31.389 dB` / `0.9852` (**FAIL**) | **`FAIL`** (`1`) |
| Step 1 (`tile=512`) | `1202` | `21.201 dB` / `0.5674` | `1.2283→1.5200` (`+0.3303` **FAIL**) | `193.15%` (**FAIL**) | `PASS` / `FAIL` | **PASS** (`1.8696 MB / v:0 3.211 Mbps`) | `24.294 dB` / `0.9954` (**FAIL**) | **`FAIL`** (`1`) |
| Step 1 (`tile=512`) | `1203` | `22.464 dB` / `0.5660` | `1.2039→1.5114` (`+0.3356` **FAIL**) | `178.94%` (**FAIL**) | `PASS` / `FAIL` | **PASS** (`1.6915 MB / v:0 2.89 Mbps`) | `35.528 dB` / `0.9973` (**PASS**) | **`FAIL`** (`1`) |
| **Step 2** | `1201` | `34.982 dB` / `0.9344` | `1.2403→1.2454` (`+0.0052` **PASS**) | `99.28%` (**PASS**) | `PASS` / `PASS` | **PASS** (`0.7505 MB / v:0 1.2 Mbps`) | `37.354 dB` / `0.9997` (**PASS**) | **`CONDITIONAL`** (`0`) |
| **Step 2** | `1202` | `26.091 dB` / `0.8827` | `1.2283→1.2303` (`+0.0019` **PASS**) | `102.62%` (**PASS**) | `PASS` / `PASS` | **PASS** (`0.8058 MB / v:0 1.302 Mbps`) | `30.242 dB` / `0.9982` (**PASS**) | **`CONDITIONAL`** (`0`) |
| **Step 2** | `1203` | `32.850 dB` / `0.9138` | `1.2039→1.2061` (`+0.0021` **PASS**) | `101.07%` (**PASS**) | `PASS` / `PASS` | **PASS** (`0.857 MB / v:0 1.393 Mbps`) | `40.425 dB` / `0.9996` (**PASS**) | **`CONDITIONAL`** (`0`) |

> **Transparent Gate Footnotes**:
> - **`CONDITIONAL (exit 0)` on Step 2 (`1201/1202/1203`)**: Triggered solely because optional heavy perceptual suites (`lpips`, `fvd`, `vbench`) are not installed in the offline test container (`SKIP`). Every executed gate passes **`3/3`**: visual/structure checks, `grid16` (`1.2061–1.2454`), bidirectional sharpness (`99.28%–102.62%`), alive checks (`Lap`/`Stats`), revised `media_spec_480p`, and audio (`30.24–40.43 dB`, band cosine `0.9982–0.9997`). Conversely, Step 1 (`tile=512`) is hard-blocked as **`FAIL (exit 1)` on 3/3 seeds** by `grid16_periodic_veto` (`1.51–1.56`) and `sharpness_bidir_veto` (`178.94%–201.52%`), plus audio `FAIL` on `1201` (`band_cos=0.9852`) and `1202` (`24.294 dB`).
> - **`seed=1202` Visual PSNR (`26.091 dB` / SSIM `0.8827`)**: Lower pixel-level PSNR against Step 0 is caused by Step 0 itself producing an unprompted early stray luminance flash at `f25–f27` (`ΔY=+28.1`) along with a slight mid-transition pacing shift, whereas Step 2 executes only the prompted single mid-clip flash (`f064`). Frame structure and sharpness remain clean (`grid16 Δ=+0.0019 PASS`, bidirectional sharpness `102.62% PASS`; see [compare_1202_grid_zoom.png](frames/compare_1202_grid_zoom.png)).

---

## 6. `AV-SYNC-PROBE` Same-Seed Case Study: Luminance Flash & Audio Transient Alignment (`NPU 0`)

> **Statistical Scope**: All 3 tested seeds (`1201/1202/1203`) are reported below without omission. Only `seed=1202` triggers the prompted strong mid-clip white flash (`N_eff = 1`), so `1202` is presented strictly as a same-seed synchronization case study rather than a large-sample hit-rate claim. Frame rate: `24 fps` (`41.67 ms/frame`). `Δframe = (snare_ms - flash_ms) / 41.67` (positive = snare after flash onset).

| Seed | Stage | Kick Onset (`ms` / Peak `dBFS`) | Primary White Flash (`0-idx` / `ms` / `ΔY`) | Early Stray Flash (`f5–f49`) | Snare Onset `800–12k` (`ms`) | Snare SpecFlux Peak (`ms`) | `Δframe` (`hi-band` / `flux-onset` / `flux-peak`) |
|---:|---|---|---|---|---:|---:|---|
| `1202` | Step 0 | `384.0 ms` (`-5.3 dBFS`) | `f064` / `2666.7 ms` (`ΔY=+68.22`) | `f25` (`ΔY=+21.1`), `f26` (`ΔY=+12.8`), `f27` (`ΔY=+28.1`) | `2780.0` | `2796.0` | `+2.72 f` / `+2.62 f` / `+3.10 f` |
| `1202` | Step 1 (`tile=512`) | `50.0 ms` (`-6.9 dBFS`) | `f064` / `2666.7 ms` (`ΔY=+88.09`) | None (`0`) | `2742.0` | `2796.0` | `+1.81 f` / `+2.62 f` / `+3.10 f` |
| `1202` | **Step 2** | `384.0 ms` (`-4.5 dBFS`) | `f064` / `2666.7 ms` (`ΔY=+74.04`) | None (`0`) | `2742.0` | `2798.0` | `+1.81 f` / `+2.67 f` / `+3.15 f` |
| `1201` | Step 0 | `20.0 ms` (`-6.3 dBFS`) | `f052` / `2166.7 ms` (`ΔY=+5.25`) | None (`0`) | `1070.0` | `1022.0` | `-26.32 f` / `-27.95 f` / `-27.47 f` |
| `1201` | Step 1 (`tile=512`) | `54.0 ms` (`-7.2 dBFS`) | `f052` / `2166.7 ms` (`ΔY=+8.07`) | None (`0`) | `1030.0` | `1078.0` | `-27.28 f` / `-26.61 f` / `-26.13 f` |
| `1201` | **Step 2** | `20.0 ms` (`-6.7 dBFS`) | `f052` / `2166.7 ms` (`ΔY=+6.04`) | None (`0`) | `1070.0` | `1022.0` | `-26.32 f` / `-27.95 f` / `-27.47 f` |
| `1203` | Step 0 | `20.0 ms` (`-7.3 dBFS`) | `f071` / `2958.3 ms` (`ΔY=+6.87`) | None (`0`) | `1018.0` | `1032.0` | `-46.57 f` / `-46.71 f` / `-46.23 f` |
| `1203` | Step 1 (`tile=512`) | `232.0 ms` (`-11.8 dBFS`) | `f065` / `2708.3 ms` (`ΔY=+14.90`) | None (`0`) | `1018.0` | `1052.0` | `-40.57 f` / `-40.23 f` / `-39.75 f` |
| `1203` | **Step 2** | `20.0 ms` (`-8.3 dBFS`) | `f071` / `2958.3 ms` (`ΔY=+8.05`) | None (`0`) | `1018.0` | `1032.0` | `-46.57 f` / `-46.71 f` / `-46.23 f` |

> **Key `seed=1202` Spotlight (Effective Flash+Snare Trigger) & Conditioning Drift Fix**:
> - **Step 0 & Step 2** lock the opening Kick onset to the exact same **`384.0 ms`** on `1202` (and **`20.0 ms`** on both `1201` & `1203`) and lock the primary mid-clip white lightning flash to **`f064` (`2666.7 ms`)** on `1202`. Step 2 also eliminates the unprompted early stray flash (`f25–f27`, `ΔY=+28.1`) present in Step 0, keeps snare `1–12 kHz` spectral-flux peak within **`2.0 ms` (`0.05` frames)** of Step 0 (`2798.0` vs `2796.0 ms`), and achieves tighter snare-to-flash alignment (`+1.81 f` vs Step 0 `+2.72 f`).
> - By contrast, **Step 1 (`tile=512`)** not only corrupts video frames with 16 px checkerboard mosaic, its `tile=512` encoder distortion also drifts the audio conditioning trajectory across all 3 seeds (Kick onset drifts to `50.0 / 54.0 / 232.0 ms`, `1202` audio PSNR drops to `24.294 dB FAIL`). Restoring native `tile=256` in Step 2 (Step 2.4) fixes both visual mosaic and audio conditioning alignment simultaneously.

---

## 7. Cross-Card Determinism (8/8 Cards) & Single-Card Consistency Check

| Stage | Seed | 8-Card Consistency (`H.264` & `WAV PCM`) | H.264 Raw Stream MD5 | WAV PCM (`s16le 32k 2ch`) MD5 | Match vs Prior Single-Card `av_sync_probe` |
|---|---:|---|---|---|---|
| Step 0 | `1201` | **8/8 IDENTICAL** | `25989cd0fe3168082c3876403f89f1ce` | `c7cd28de500b3dea82d5206b18e7a907` | **100% MATCH** (H.264 & PCM) |
| Step 0 | `1202` | **8/8 IDENTICAL** | `7999454b5396046c6be55af0da2b848d` | `8f11f41c203d067ba867c784f0c8947c` | **100% MATCH** (H.264 & PCM) |
| Step 0 | `1203` | **8/8 IDENTICAL** | `fb5be0bc31434caa21a836289ff9f0a5` | `a785a2fa08a646540cea0bd93b4614f6` | **100% MATCH** (H.264 & PCM) |
| Step 1 (`tile=512`) | `1201` | **8/8 IDENTICAL** | `80706e60b771f000bfc02097635ffa27` | `06e8db7488642ec87cce851684e498d7` | — |
| Step 1 (`tile=512`) | `1202` | **8/8 IDENTICAL** | `e26f2bee2c73045c3fc761d985e2737f` | `c3f16f0061d537fc66a8aea6af47f940` | — |
| Step 1 (`tile=512`) | `1203` | **8/8 IDENTICAL** | `7988b3e858d8a4ffd53b46fdf275e6cd` | `710afd724f492a79a9f53d05bc940d73` | — |
| **Step 2** | `1201` | **8/8 IDENTICAL** | `f5995f3c25632d206c51c2b2ab62a76e` | `2230554139b3e2dfc6825a51ec023719` | **100% MATCH** (H.264 & PCM) |
| **Step 2** | `1202` | **8/8 IDENTICAL** | `3005f8c5e9e7eb5e42a6906b044dae51` | `f918eb7073b9437feaa49ba46dff50c0` | **100% MATCH** (H.264 & PCM) |
| **Step 2** | `1203` | **8/8 IDENTICAL** | `844b9b991c43ccfc27229387efd857ec` | `6944c8bea2435b62dd2b9942dfafec27` | **100% MATCH** (H.264 & PCM) |

---

## 8. Environment Fingerprint & Public Showcase Prompt

- **Container**: Isolated OCI container (`CANN 8.5.0`, same container across all 3 stages)
- **Hardware**: `8x Ascend 910B4 (32 GiB HBM/card), Atlas 800I A2, Kunpeng-920 192C`
- **CANN**: `8.5.0`
- **Driver (`npu-smi`)**: `npu-smi 25.5.1 (Version: 25.5.1)`
- **PyTorch / torch_npu / Python**: `2.10.0+cpu` / `2.10.0.post2` / `3.12.16`
- **Quality Gate**: `qgate.py 1.1.0`
- **Workload**: `864x480, 107 frames (24 fps, 4.458s), 4-step Turbo LoRA, DP8 (12 cores/card NUMA-pinned), T_cond=0 (same prompt cached, varying seeds), incl. MP4 disk write; 1 warm + 5 measure rounds = 48 items/stage (144 total)`
- **First / Last Frame Inputs**: Node `137` = `mecha_dragon_lightning.png`, Node `139` = `red_superboy_on_city_roof.png`
- **Step 0 Config**: Baseline (all `H3_*` flags off by default, no `PYTORCH_NPU_ALLOC_CONF`, native `tile_size=256`)
- **Step 1 Config**: Initial optimization (`H3_INT8_DQ=1 H3_KEEP_MODEL=1`, all 14 Step 2 flags at source defaults, `tile=512` regression present)
- **Step 2 Config (`Step 2.1–2.4`)**: Full optimization (`configs/step2.env`: active non-default flags enabled, native `tile_size=256` / `dec_ov=32` / `tile_batch=2`)
- **Public Showcase Prompt (`AV-SYNC-PROBE`, Node `138`, SHA-1 = `b032bf7bd152ac5e0776274916a4072276be4292`)**：

```text
Use the supplied first frame as the exact opening composition and the supplied last frame as the exact ending composition. Create one smooth 4.46-second cinematic transition from the mechanical dragon to the red-clad young hero on the rooftop, keeping geometry consistent without abrupt cuts, subtitles, or watermarks.

Use minimal, sparse sound design with no vocals and no background music. At the very start, play one short, deep kick-drum hit, followed by a clear quiet pause. Around the middle of the transition, trigger a single intense white lightning flash that briefly brightens the entire frame, paired at the exact flash onset with one sharp, dry snare hit. Let the snare decay naturally into quiet rooftop wind for the final second.
```

