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

## 6. Licensing and redistribution (authoritative terms checked 2026-12-07)
This is a factual record, not legal advice. **Publicly accessible does not mean licensed.**

| Source | What it says (short quotes) | URL |
|---|---|---|
| **Formula 1 — Guidelines** (rights holder) | Section 4, Timing Data: "Our Statistics, Results and Timing Data is protected by copyright and database rights." Substantial pieces "may not be reproduced or used commercially through scraping or any other means." Section 4, Artificial Intelligence: "The FORMULA 1 Rights cannot be used for text and data mining and in or with any artificial intelligence technology", including generative AI training, "without an express licence from the Formula 1 companies." Section 2: limited educational use "may be acceptable … where the use is justified, limited, and non-commercial", but "this does not include public postings such as YouTube, websites and social media" and "must be for a private, educational purpose only." Licensing contact: brandprotection@f1.com | https://www.formula1.com/en/information/guidelines.4EOKE9RRqevL4niTK9kWyt |
| **Formula 1 — Legal Notices** | Content "including, but not limited to live timing data, historical race data" is protected by copyright and database rights. Students may "incorporate material from Formula1.com into educational projects, provided that the projects … are not reproduced and are not for commercial purposes." Permission requests: admin@formula1.com | https://www.formula1.com/en/information/legal-notices.7egvZU48hzrypubGBNcQKt |
| **TracingInsights — data page / terms** | "Yes, you can use this data as you wish"; academic work is listed as an encouraged use; attribution is appreciated. Terms §7: "TracingInsights does not claim ownership of this data"; "Data is used under fair use." | https://tracinginsights.com/data, https://tracinginsights.com/terms |
| **TracingInsights GitHub repositories** | licence files: 2022, 2023, 2024 = MIT; 2025, 2026 = Apache-2.0 (CITATION.cff asks for citation) | https://github.com/TracingInsights |
| **FastF1** (library, MIT) | "unofficial and … not associated in any way with the Formula 1 companies"; the F1 marks belong to Formula One Licensing B.V. | https://github.com/theOehrly/Fast-F1 |

**What this means for TRACK DNA (our reading, not a legal opinion):**
- The archive's MIT/Apache licences cover what TracingInsights can license. TracingInsights says it does not own the data, so these licences cannot grant rights that Formula 1 reserves.
- Formula 1, the rights holder, reserves text and data mining and use "in or with any artificial intelligence technology" without an express licence. Our project extracts features from timing data and trains a classifier on them. **We hold no licence from Formula 1.** Whether a statutory research or educational exception applies depends on jurisdiction and was not assessed.
- Formula 1's educational allowance excludes public postings. **The public repository and the public app publish recorded telemetry:** 24 demo laps, 6 example laps, 2 test-fixture laps (copies of 2 example laps), 6 track outlines (x/y), derived features of 2,519 laps, and metadata. The full raw dataset (5.45 M rows) is git-ignored and not redistributed. Publication of the listed files is **not authorised by Formula 1**.
- **Team decision (2026-12-07):** keep the published files unchanged and disclose these terms accurately; the team and the instructor will decide. Removing files later would not remove them from git history, and making the repository private would break the URL submitted to the university.
- **Citation:** TracingInsights, "Public F1 telemetry data", https://github.com/TracingInsights (2022–2026 repositories).
- **2026 data:** not downloaded or used, because permission could not be established (`docs/EXTERNAL_VALIDATION_2026.md`).
