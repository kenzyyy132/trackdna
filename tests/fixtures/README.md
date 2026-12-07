# Test fixtures — real recorded laps

These two files are **real Formula 1 telemetry**, copied unchanged (columns Time, Distance, Speed, RPM, Throttle, Brake, nGear) from the TracingInsights archive of FastF1 data. They replace the generated sine-wave lap that the unit tests used before 2026-12-07.

| File | Lap | Readings | Original source |
|---|---|---|---|
| `real_lap_2023_monza_SAR_8.csv` | 2023 Italian GP (Monza), Qualifying, SAR lap 8 | 630 | https://raw.githubusercontent.com/TracingInsights/2023/main/Italian%20Grand%20Prix/Qualifying/SAR/8_tel.json |
| `real_lap_2023_spa_ALO_18.csv` | 2023 Belgian GP (Spa-Francorchamps), Qualifying, ALO lap 18 | 852 | https://raw.githubusercontent.com/TracingInsights/2023/main/Belgian%20Grand%20Prix/Qualifying/ALO/18_tel.json |

- Both laps are also in `results/showcase/example_laps_raw_telemetry.csv`; `src/verify_provenance.py` checks that file against the archive (all values match).
- They are 2023 **development** laps that are already part of the training data. The tests only read them; no test trains, tunes or evaluates a model with them, and no ML code reads this folder.
- Invalid-input tests build **deliberately corrupted copies** of these laps in memory (text values, a speed of 500 km/h, a removed column, a 1.5 km cut, a 600 m gap, a part-lap cut in a corner, …). The corrupted copies are never saved.
- Data: FastF1 / TracingInsights, F1 timing data © Formula One World Championship Limited; used here for non-commercial academic purposes only.
