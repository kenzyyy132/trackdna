# TRACK DNA — Dataset Provenance

**Verified 2026-12-07.** Reproduce with `src/build_provenance_manifest.py --remote` (needs the local raw download in `data/raw/`). Outputs are in `results/provenance/`:

| File | Content |
|---|---|
| `dataset_manifest.csv.gz` | one row per raw lap (9,917): LapId, season, Grand Prix, session, driver, team, lap number, **original telemetry URL**, raw telemetry row count, the 8 eligibility flags, first failed rule, feature-extraction status, partition, difference from the processed table, **SHA-256 of the original JSON file** and the archive check result (used laps) |
| `session_files.csv` | 32 downloaded sessions: SHA-256 of the local lap and telemetry files, lap and row counts, source folder URL |
| `manifest_summary.json` | counts, checks, exclusion counts by rule |
| `published_telemetry_provenance.csv` | the 36 telemetry items published in the repository (from `src/verify_provenance.py`) |

The manifest holds metadata only (identifiers, counts, checksums, URLs). It contains no telemetry values and no lap times.

## 1. How the data was collected
1. **Origin.** During each F1 session, the official Formula 1 live-timing service publishes timing data and car telemetry (speed, RPM, throttle, brake, gear, DRS) and car positions.
2. **FastF1** (open-source Python library, unofficial) downloads this feed and processes it. It merges car data and position data onto one time axis, interpolating channels where the timestamps differ, and computes `Distance` by integrating speed over time (`add_distance`). The telemetry rows are therefore **processed FastF1 output, not raw sensor samples**.
3. **TracingInsights** (https://tracinginsights.com/data/, archive https://github.com/TracingInsights) publishes FastF1's output per season / event / session / driver: `laptimes.json` (lap table) and `<lap>_tel.json` (telemetry of one lap). We used this archive because, since FastF1 3.10, the official live-timing archive requires an F1 account (HTTP 401 for anonymous requests).
4. **`src/collect_data.py`** downloaded, for 6 events × 4 seasons, every driver's lap table and the telemetry of every lap with a lap time. It saved them unfiltered to `data/raw/` (32 sessions, 9,917 laps, 5,450,678 telemetry rows). The x/y/z position channels were **not** kept, except one outline lap per circuit for display (`assets/circuit_outlines.csv`).

## 2. What was verified (all checks pass)
| Check | Result |
|---|---|
| Documented counts | reproduced exactly: 9,917 raw laps → 2,521 eligible → **2,519 clean laps**; **1,231** train (2022: 721, 2023: 510), **668** validation (2024), **620** test (2025); **273** features |
| Every clean lap is traceable | 2,519/2,519 have a telemetry URL and raw rows (510–883 readings, median 677) |
| Original archive | **2,519/2,519** used laps were downloaded again from TracingInsights; every telemetry column matches the local raw data (row count and values). The SHA-256 of each original JSON is stored |
| Feature re-extraction | re-running `src/features.py` on the raw telemetry gives the same lap set, the same partitions and **identical** feature values (max abs. difference 0.0) as `data/processed/lap_features.csv.gz` |
| Published demo/example laps and outlines | 36/36 match the archive (`src/verify_provenance.py`) |

## 3. Excluded laps (first failed rule, sequential)
Rules are metadata-only and were fixed before any model was trained (`src/dataset.py`).

| First failed rule | Laps |
|---|---|
| no lap time recorded (`has_lap_time`) | 3,013 |
| pit out-/in-lap (`not_pit_lap`) | 2,380 |
| not within 107 % of the session's fastest clean lap (`push_lap`) | 1,077 |
| not on slick tyres (`slick_tyres`) | 597 |
| track not green for the whole lap (`green_flag`) | 156 |
| lap time deleted (`not_deleted`) | 115 |
| rainfall during the lap (`no_rain`) | 56 |
| timing not accurate (`accurate_timing`) | 2 |
| **eligible** | **2,521** |
| eligible, but no telemetry in the archive (2024 Monaco Q ALB lap 28, 2024 Suzuka Q MAG lap 2) | 2 |
| **clean laps** | **2,519** |

## 4. Session coverage
- **32 sessions downloaded, 28 with clean laps.** No clean laps in 2022 Silverstone FP1 and Qualifying, or in 2024 Spa FP3 and Qualifying (wet).
- Practice laps are used only for the 2022 British GP (FP2 173 + FP3 129 laps) and the 2024 Belgian GP (FP1 135 + FP2 97). This follows the fixed sampling policy: practice sessions are added when a circuit-season has fewer than 30 eligible qualifying laps.
- Also included: 2023 Spa Sprint Shootout (19 laps) and 2025 Spa Sprint Qualifying (48 laps).

| Clean laps | 2022 | 2023 | 2024 | 2025 | All |
|---|---|---|---|---|---|
| Bahrain | 81 | 75 | 83 | 76 | 315 |
| Monaco | 107 | 137 | 136 | 132 | 512 |
| Monza | 78 | 104 | 76 | 99 | 357 |
| Silverstone | 302 | 72 | 69 | 88 | 531 |
| Spa-Francorchamps | 72 | 52 | 232 | 131 | 487 |
| Suzuka | 81 | 70 | 72 | 94 | 317 |
| **All** | **721** | **510** | **668** | **620** | **2,519** |

## 5. Limitations of the data
- **Processed, not raw:** FastF1 interpolation and speed-integrated `Distance` are already in the source (small distance drift; Brake is on/off only; throttle values of 100–104 % are clipped).
- **Unofficial chain:** the checks prove that our files equal the TracingInsights archive. They cannot prove that the archive equals the official F1 feed.
- **Clustered samples:** laps of one session share conditions (track, weather, car set-up). The 620 test laps come from 7 sessions, so lap-level statistics overstate the independent evidence.
- **Session-type shift:** the 2024 Spa validation laps and the 2022 Silverstone training laps are practice laps; all test laps are qualifying-type laps.
- **Scope:** 6 circuits, 2022–2025 cars, dry laps only in the clean data.

## 6. Licensing and redistribution
- The data is © Formula One World Championship Limited. FastF1 and TracingInsights are unofficial. **Publicly accessible does not mean licensed for unrestricted redistribution**, and we found no explicit open-data licence for the telemetry.
- What we do: raw and cleaned telemetry stay **out of git** (`.gitignore`) and are re-created with `src/collect_data.py`. The public repository contains derived per-lap features, 24 demo laps, 6 example laps, 6 outlines, 2 test-fixture laps (copies of 2 of the example laps) and metadata.
- Purpose: non-commercial academic coursework. The team decided on 2026-12-06 to keep the repository public (FINAL_AUDIT §8). If the rights holder objects, the published laps can be removed and the demo can switch to user uploads only.
