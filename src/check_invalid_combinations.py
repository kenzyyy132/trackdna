r"""
TRACK DNA - supplementary data-quality check (added 2026-12-07, after the locked evaluation; descriptive only).

Requirement 03.C asks to "investigate unusual patterns and invalid combinations". The notebook checked single
signals (ranges, throttle > 100 %, gear 0, outliers). This script also counts CROSS-SIGNAL combinations in the
clean DEVELOPMENT laps (2022-2024; no 2025 data is read). Nothing is removed and no model is changed.

Usage (needs the local raw download):  .venv\Scripts\python.exe src\check_invalid_combinations.py
Output: results/quality/invalid_combination_check.csv
"""

from pathlib import Path

import pandas as pd

from dataset import load_raw_telemetry

ROOT = Path(__file__).resolve().parents[1]

clean = pd.read_csv(ROOT / "data" / "cleaned" / "clean_laps.csv", usecols=["LapId", "SessionId", "Season"])
dev = clean[clean["Season"] <= 2024]
tel = load_raw_telemetry(sorted(dev["SessionId"].unique()))
tel = tel[tel["LapId"].isin(dev["LapId"])]
brake = tel["Brake"].astype(str).str.lower().isin(["true", "1", "1.0"])
combinations = {
    "brake on AND throttle >= 98 %": brake & (tel["Throttle"] >= 98),
    "brake on AND throttle > 50 %": brake & (tel["Throttle"] > 50),
    "speed > 100 km/h AND gear <= 1": (tel["Speed"] > 100) & (tel["nGear"] <= 1),
    "speed < 50 km/h AND gear >= 7": (tel["Speed"] < 50) & (tel["nGear"] >= 7),
    "RPM < 4000 AND speed > 150 km/h": (tel["RPM"] < 4000) & (tel["Speed"] > 150),
}
table = pd.DataFrame([{"combination": name, "readings": int(mask.sum()), "share %": round(mask.mean() * 100, 3),
                       "laps": int(tel.loc[mask, "LapId"].nunique())} for name, mask in combinations.items()])
(ROOT / "results" / "quality").mkdir(parents=True, exist_ok=True)
table.to_csv(ROOT / "results" / "quality" / "invalid_combination_check.csv", index=False)
print(f"{len(tel):,} readings of {tel['LapId'].nunique()} clean development laps")
print(table.to_string(index=False))
