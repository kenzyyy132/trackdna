"""
TRACK DNA - loading raw data, lap eligibility rules and building the feature table.

The eligibility rules were fixed BEFORE any model was trained (see docs/EXPERIMENT_LOG.md).
They only use lap metadata from the timing system (never the model or the target), so they
cannot leak information about the test results.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from features import LapValidationError, extract_features, validate_lap

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

SLICK_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
PUSH_LAP_LIMIT = 1.07  # 107 % of the session's fastest clean lap (the official F1 qualifying rule)

# Rule name -> plain-English explanation (shown in the notebook and the docs)
RULES = {
    "has_lap_time": "The timing system recorded a lap time",
    "not_pit_lap": "Not an out-lap from the pits or an in-lap into the pits",
    "accurate_timing": "FastF1 marks the lap timing as accurate (IsAccurate)",
    "not_deleted": "Lap time not deleted by race control (e.g. track limits)",
    "green_flag": "Track status was green for the whole lap (no yellow/SC/VSC/red)",
    "slick_tyres": "Dry-weather slick tyres (soft/medium/hard)",
    "no_rain": "No rainfall recorded during the lap",
    "push_lap": "Lap time within 107 % of the session's fastest clean lap (removes cool-down laps)",
}


def make_lap_id(table):
    return (table["Season"].astype(str) + "_" + table["Circuit"] + "_" +
            table["SessionName"].str.replace(" ", "") + "_" + table["Driver"] + "_" +
            table["LapNumber"].astype(int).astype(str))


def load_raw_laps(raw_dir=RAW_DIR):
    """Concatenate every <session>_laps.csv file into one table (one row per lap)."""
    files = sorted(Path(raw_dir).glob("*_laps.csv"))
    laps = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    laps = laps.dropna(subset=["LapNumber"])
    laps["LapId"] = make_lap_id(laps)
    laps["SessionId"] = (laps["Season"].astype(str) + "_" + laps["Circuit"] + "_" +
                         laps["SessionName"].str.replace(" ", ""))
    return laps


def load_raw_telemetry(session_ids, raw_dir=RAW_DIR):
    """Load telemetry of the given sessions and add the LapId column."""
    frames = []
    for sid in session_ids:
        tel = pd.read_csv(Path(raw_dir) / f"{sid}_telemetry.csv.gz")
        tel["LapId"] = sid + "_" + tel["Driver"] + "_" + tel["LapNumber"].astype(int).astype(str)
        frames.append(tel)
    return pd.concat(frames, ignore_index=True)


def flag_eligibility(laps):
    """Add one True/False column per rule and an overall 'eligible' column."""
    laps = laps.copy()
    laps["has_lap_time"] = laps["LapTime_s"].notna()
    laps["not_pit_lap"] = ~(laps["PitOutLap"].astype(bool) | laps["PitInLap"].astype(bool))
    laps["accurate_timing"] = laps["IsAccurate"].fillna(False).astype(bool)
    laps["not_deleted"] = ~laps["Deleted"].fillna(False).astype(bool)
    # TrackStatus lists every status seen during the lap, e.g. "1" (green) or "124" (green+yellow+SC)
    laps["green_flag"] = laps["TrackStatus"].astype(str).str.replace(".0", "", regex=False).apply(
        lambda s: set(s) <= {"1"})
    laps["slick_tyres"] = laps["Compound"].isin(SLICK_COMPOUNDS)
    laps["no_rain"] = laps["Rainfall"].fillna(True).astype(str).str.lower().isin(["false", "0", "0.0"])

    clean_before_pace = laps[list(RULES)[:-1]].all(axis=1)
    fastest = laps[clean_before_pace].groupby("SessionId")["LapTime_s"].min()
    limit = laps["SessionId"].map(fastest) * PUSH_LAP_LIMIT
    laps["push_lap"] = laps["LapTime_s"] <= limit  # sessions with no clean lap -> NaN -> False
    laps["eligible"] = laps[list(RULES)].all(axis=1)
    return laps


def build_feature_table(laps, telemetry, config):
    """Extract features for every lap. Returns (features DataFrame, list of rejected laps)."""
    rows, rejected = [], []
    grouped = dict(tuple(telemetry.groupby("LapId")))
    for lap_id in laps["LapId"]:
        if lap_id not in grouped:
            rejected.append({"LapId": lap_id, "reason": "no telemetry"})
            continue
        try:
            row = extract_features(grouped[lap_id], config)
        except LapValidationError as error:
            rejected.append({"LapId": lap_id, "reason": str(error)})
            continue
        row.insert(0, "LapId", lap_id)
        rows.append(row)
    features = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return features, pd.DataFrame(rejected, columns=["LapId", "reason"])
