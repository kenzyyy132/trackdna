# TRACK DNA — Data Dictionary

## 1. Provenance

| Item | Value |
|---|---|
| Origin | Official Formula 1 live timing (timing + car telemetry), processed by the FastF1 library |
| Downloaded from | TracingInsights public archive `https://github.com/TracingInsights/<season>` (`<event>/<session>/<driver>/laptimes.json` and `<lap>_tel.json`) |
| Collected with | `src/collect_data.py` on 2026-12-05 (log: `data/raw/collection_log.csv`) |
| Sessions | 32 downloaded: 24 Qualifying + 2023 Spa Sprint Shootout + 2025 Spa Sprint Qualifying + FP1–FP3 of 2022 British GP and 2024 Belgian GP (coverage fallback) |
| Raw size | 9,917 laps, 5,450,678 telemetry rows (~120 MB compressed) |
| Clean dataset | 2,519 laps, 31 drivers, 13 team names (10 teams; renamed over time: AlphaTauri → RB → Racing Bulls, Alfa Romeo → Kick Sauber), 28 sessions with eligible laps |
| Licence / use | F1 data © Formula One World Championship Ltd. FastF1 and TracingInsights are unofficial. Used for non-commercial academic research; raw data not redistributed (git-ignored). |

## 2. Raw lap table — `data/raw/<session>_laps.csv` (one row per lap)

| Column | Type | Unit | Meaning | Role |
|---|---|---|---|---|
| Season | int | year | championship season | split only |
| Circuit | text | – | our label (Bahrain, Monaco, Monza, Silverstone, Spa-Francorchamps, Suzuka) | **target** |
| EventName | text | – | e.g. "Italian Grand Prix" | excluded (identifier) |
| SessionName | text | – | Qualifying / Sprint Shootout / Sprint Qualifying / Practice 1–3 | provenance |
| Driver, DriverNumber | text | – | driver code / number | excluded (personal ID); robustness analysis |
| Team | text | – | team name | excluded; error analysis |
| LapNumber | int | – | lap number in the session | ID |
| LapTime_s | float | s | lap time | cleaning only (107 % rule); excluded from features (≈ track length / speed) |
| LapStart_s, LapEnd_s | float | s | session time at lap start/end | excluded (timestamps) |
| Compound | text | – | SOFT/MEDIUM/HARD/INTERMEDIATE/WET | cleaning (dry rule) |
| TyreLife, FreshTyre, Stint | num/bool | laps | tyre information | EDA context only |
| TrackStatus | text | code | all track states during the lap ("1" green, "2" yellow, "4" SC, "5" red, "6"/"7" VSC) | cleaning (green rule) |
| IsAccurate | bool | – | FastF1 flag: timing and telemetry synchronised | cleaning |
| Deleted, DeletedReason | bool/text | – | lap deleted by race control (track limits) | cleaning |
| IsPersonalBest | bool | – | personal best lap | not used |
| QualifyingPart | text | – | Q1/Q2/Q3 | not used |
| Rainfall | bool | – | rain recorded at the lap | cleaning (dry rule) |
| TrackTemp, AirTemp | float | °C | weather | EDA only — never a feature (would identify the location) |
| PitOutLap, PitInLap | bool | – | out-lap / in-lap | cleaning |
| SourceURL | text | – | download folder | excluded (identifier) |
| LapId, SessionId | text | – | built keys `season_circuit_session_driver_lap` | keys only |

## 3. Raw telemetry — `data/raw/<session>_telemetry.csv.gz` (one row per sample; median 788 samples per lap, ≈ 7–8 per second)

| Column | Unit | Valid range | Meaning | Role |
|---|---|---|---|---|
| Driver, LapNumber | – | – | link to the lap table | key |
| Time | s | ≥ 0 | time since lap start | not a feature |
| Distance | m | lap 3.0–7.5 km | distance since start line (integrated from speed by FastF1) | → RelativeDistance |
| Speed | km/h | 0–400 | car speed | input signal |
| RPM | 1/min | 0–16,000 | engine speed | input signal |
| Throttle | % | 0–100 (100–105 clipped to 100) | accelerator position | input signal |
| Brake | 0/1 | 0–1 | brake pedal pressed | input signal |
| nGear | – | 0–8 | gear | input signal |
| DRS | 0/1 | 0–1 | rear-wing flap open | not used (not one of the five project signals; its use depends on the gap to other cars and on session rules) |

Position (x, y, z) is **not stored** in the raw telemetry; one lap per circuit is stored in `assets/circuit_outlines.csv` only to draw the track in the app.

## 4. Engineered features — `data/processed/lap_features.csv.gz` (one row per lap)

All features are computed by `src/features.py` from a lap resampled to 1000 equally spaced points of **RelativeDistance** = (Distance − start) / (end − start). Percentages are shares of lap distance.

### 4.1 Statistical features (23)

| Feature | Unit | Formula |
|---|---|---|
| speed_mean / speed_median | km/h | mean / median of Speed |
| speed_max / speed_min | km/h | maximum / minimum Speed |
| speed_std | km/h | standard deviation of Speed |
| speed_range | km/h | speed_max − speed_min |
| rpm_mean / rpm_std | 1/min | mean / std of RPM |
| throttle_mean | % | mean Throttle |
| full_throttle_pct | % of lap | share of points with Throttle ≥ 98 % |
| braking_pct | % of lap | share of points with Brake ≥ 0.5 |
| gear_changes | count | number of changes of the rounded gear along the lap |
| gear_mean | – | mean rounded gear |
| gear_1_pct … gear_8_pct | % of lap | share of points in each gear |
| high_speed_pct | % of lap | share with Speed ≥ 250 km/h |
| low_speed_pct | % of lap | share with Speed < 120 km/h |

### 4.2 Circuit DNA segment features (5 × 50 = 250)

For segment *i* = 01…50 (segment *i* covers relative distance ((i−1)/50, i/50]):

| Feature | Unit | Meaning |
|---|---|---|
| segment_i_mean_speed | km/h | mean speed in the segment |
| segment_i_mean_rpm | 1/min | mean RPM |
| segment_i_mean_throttle | % | mean throttle |
| segment_i_braking_pct | % of segment | share with brake on |
| segment_i_mean_gear | – | mean gear |

The final model uses the **combined** set (23 + 250 = 273 features). A 20-segment version (100 features) was evaluated for comparison.

## 5. Model inputs and outputs

- **X** = the 273 features in the fixed order stored in `models/track_dna_model.joblib["feature_names"]`.
- **y** = `Circuit` (6 classes).
- Output = predicted circuit + one model score per circuit (share of the 100 trees voting; sums to 1; not a calibrated probability).

## 6. Partitions

| Partition | Seasons | Laps | Sessions | Drivers |
|---|---|---|---|---|
| train | 2022, 2023 | 1,231 | 14 | 25 |
| validation | 2024 | 668 | 7 | 21 |
| test | 2025 | 620 | 7 | 21 |
