"""
TRACK DNA - shared lap validation and feature extraction.

This file is used by BOTH the training notebook and the Streamlit app, so a lap is always
turned into features in exactly the same way.

Pipeline for one lap
--------------------
1. validate_lap()        -> checks columns, types, missing / infinite values, physical ranges,
                            number of samples and distance coverage. Raises LapValidationError
                            with a friendly message when the lap cannot be used.
2. resample_lap()        -> converts Distance to RelativeDistance (0 = start line, 1 = finish
                            line) and interpolates every signal onto 1000 equally spaced points.
                            This removes irregular sampling and absolute circuit length.
3. statistical_features() -> 23 whole-lap summary numbers (mean speed, full-throttle %, ...),
                            computed on the resampled profile, so percentages are shares of
                            lap DISTANCE and depend much less on the telemetry sampling rate
                            (not completely: see tests/test_features.py).
4. segment_features()     -> the "Circuit DNA": the lap is cut into N equal parts and each part
                            is described by mean speed, RPM, throttle, gear and braking %.
5. extract_features()    -> combines 3 and/or 4 into one row with a fixed column order.
"""

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Distance", "Speed", "RPM", "Throttle", "Brake", "nGear"]
SIGNALS = ["Speed", "RPM", "Throttle", "Brake", "nGear"]

# Physical plausibility limits for F1 car telemetry (target-independent, fixed in advance).
VALID_RANGES = {
    "Speed": (0, 400),      # km/h  (F1 top speeds are ~350 km/h)
    "RPM": (0, 16000),      # rev/min (engine limit 15,000)
    "Throttle": (0, 100),   # % pedal position
    "Brake": (0, 1),        # 0 = off, 1 = on
    "nGear": (0, 8),        # 0 = neutral, 1-8 gears
}
THROTTLE_ARTEFACT_MAX = 105  # FastF1 sometimes reports 100-104 %: clipped to 100 (sensor artefact)
MIN_SAMPLES = 150                 # a ~70 s lap at ~4 Hz has ~280+ samples
LAP_LENGTH_RANGE_M = (3000, 7500)  # shortest (Monaco 3.3 km) to longest (Spa 7.0 km) F1 lap
MAX_DISTANCE_GAP = 0.05           # largest allowed hole in the lap: 5 % of the lap
N_GRID_POINTS = 1000              # resampling resolution along the lap

FULL_THROTTLE = 98   # % - throttle at or above this value counts as "full throttle"
HIGH_SPEED = 250     # km/h
LOW_SPEED = 120      # km/h

DEFAULT_CONFIG = {"feature_set": "combined", "n_segments": 50}

# Extra plausibility checks for UPLOADED laps (app / predict_lap only - not used to build the
# training data). A complete flying lap starts and ends on the same line, so speed and gear at the
# start and at the end should be similar. Thresholds were set on development laps 2022-2024 only:
# the largest values among 1,899 complete laps were 6.5 m, 54 km/h and 1.5 gears.
START_DISTANCE_MAX_M = 50    # Distance must start at the line (FastF1 add_distance() starts at 0)
END_SPEED_JUMP_MAX = 60      # km/h difference between the first and last 1 % of the lap
END_GEAR_JUMP_MAX = 2        # gears difference between the first and last 1 % of the lap


class LapValidationError(ValueError):
    """Raised when telemetry cannot be used as one complete lap."""


def validate_lap(telemetry):
    """Check one lap of telemetry and return a clean copy sorted by distance.

    Rows with missing / non-numeric / infinite readings are removed only if they are a small
    part of the lap (<= 5 %); otherwise the whole lap is rejected.
    """
    if not isinstance(telemetry, pd.DataFrame) or telemetry.empty:
        raise LapValidationError("The file is empty or is not a table.")

    missing = [col for col in REQUIRED_COLUMNS if col not in telemetry.columns]
    if missing:
        raise LapValidationError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}.")

    lap = telemetry[REQUIRED_COLUMNS].copy()
    # Brake is sometimes stored as True/False (boolean or text) -> convert to 1/0.
    if not pd.api.types.is_numeric_dtype(lap["Brake"]) or pd.api.types.is_bool_dtype(lap["Brake"]):
        lap["Brake"] = lap["Brake"].astype(str).str.strip().str.lower().map(
            {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    for col in REQUIRED_COLUMNS:
        lap[col] = pd.to_numeric(lap[col], errors="coerce")  # text -> NaN
    lap = lap.replace([np.inf, -np.inf], np.nan)

    bad_rows = lap.isna().any(axis=1)
    if bad_rows.mean() > 0.05:
        raise LapValidationError(
            f"{bad_rows.sum()} of {len(lap)} rows have missing, non-numeric or infinite values "
            "(more than 5 % of the lap).")
    lap = lap[~bad_rows]

    # Known telemetry artefact: throttle slightly above 100 % -> treat as 100 %.
    artefact = lap["Throttle"].between(100, THROTTLE_ARTEFACT_MAX, inclusive="right")
    lap.loc[artefact, "Throttle"] = 100.0

    for col, (low, high) in VALID_RANGES.items():
        outside = ~lap[col].between(low, high)
        if outside.any():
            raise LapValidationError(
                f"{outside.sum()} value(s) of {col} are outside the valid range {low}-{high}.")

    if len(lap) < MIN_SAMPLES:
        raise LapValidationError(
            f"Only {len(lap)} valid telemetry rows - at least {MIN_SAMPLES} are needed for a full lap.")

    lap = lap.sort_values("Distance").reset_index(drop=True)
    start, end = lap["Distance"].iloc[0], lap["Distance"].iloc[-1]
    length = end - start
    if not LAP_LENGTH_RANGE_M[0] <= length <= LAP_LENGTH_RANGE_M[1]:
        raise LapValidationError(
            f"The lap covers {length:,.0f} m. A complete F1 lap covers "
            f"{LAP_LENGTH_RANGE_M[0]:,}-{LAP_LENGTH_RANGE_M[1]:,} m - the lap looks incomplete or wrong.")
    largest_gap = lap["Distance"].diff().max() / length
    if largest_gap > MAX_DISTANCE_GAP:
        raise LapValidationError(
            f"Telemetry has a gap of {largest_gap:.0%} of the lap - coverage is insufficient.")
    return lap


def check_lap_completeness(lap):
    """Heuristic checks that a VALIDATED uploaded lap is one complete lap from line to line.

    Limitation: telemetry alone cannot prove that a lap is complete. These checks catch a lap whose
    distance does not start at the line, and part-laps whose end does not match the start (on
    development laps they caught about one in three part-laps that passed the length check, and
    rejected none of the 1,899 complete laps). A part-lap that happens to start and end on similar
    straights is NOT detected, so users must upload complete laps.
    """
    distance = lap["Distance"].to_numpy()
    if abs(distance[0]) > START_DISTANCE_MAX_M:
        raise LapValidationError(
            f"Distance starts at {distance[0]:,.0f} m, not at the start line (0 m). Please upload one "
            "complete lap with Distance measured from the start line.")
    length = distance[-1] - distance[0]
    first = lap[distance <= distance[0] + 0.01 * length]
    last = lap[distance >= distance[-1] - 0.01 * length]
    speed_jump = abs(first["Speed"].mean() - last["Speed"].mean())
    gear_jump = abs(first["nGear"].mean() - last["nGear"].mean())
    if speed_jump > END_SPEED_JUMP_MAX or gear_jump > END_GEAR_JUMP_MAX:
        raise LapValidationError(
            f"The end of the lap does not match its start (speed differs by {speed_jump:.0f} km/h, "
            f"gear by {gear_jump:.1f}). A complete lap starts and ends on the same line - the file "
            "looks like a part of a lap.")
    return lap


def resample_lap(lap, n_points=N_GRID_POINTS):
    """Interpolate a validated lap onto n_points equally spaced relative-distance points.

    RelativeDistance = (Distance - start) / (end - start), so 0 = start line and 1 = finish.
    Using relative distance aligns laps from different drivers and hides the absolute
    circuit length from the model.
    """
    lap = lap.groupby("Distance", as_index=False).mean()  # repeated distances -> one row
    relative = (lap["Distance"] - lap["Distance"].iloc[0]) / (lap["Distance"].iloc[-1] - lap["Distance"].iloc[0])
    grid = (np.arange(n_points) + 0.5) / n_points
    profile = pd.DataFrame({"RelativeDistance": grid})
    for col in SIGNALS:
        profile[col] = np.interp(grid, relative, lap[col])
    return profile


def statistical_features(profile):
    """Whole-lap summary features, computed on the resampled profile (1000 points that are
    equally spaced along the lap). Percentages are therefore shares of the lap DISTANCE."""
    speed, gear = profile["Speed"], profile["nGear"].round()
    features = {
        "speed_mean": speed.mean(),
        "speed_max": speed.max(),
        "speed_min": speed.min(),
        "speed_median": speed.median(),
        "speed_std": speed.std(),
        "speed_range": speed.max() - speed.min(),
        "rpm_mean": profile["RPM"].mean(),
        "rpm_std": profile["RPM"].std(),
        "throttle_mean": profile["Throttle"].mean(),
        "full_throttle_pct": (profile["Throttle"] >= FULL_THROTTLE).mean() * 100,
        "braking_pct": (profile["Brake"] >= 0.5).mean() * 100,
        "gear_changes": int((gear.diff().fillna(0) != 0).sum()),
        "gear_mean": gear.mean(),
        "high_speed_pct": (speed >= HIGH_SPEED).mean() * 100,
        "low_speed_pct": (speed < LOW_SPEED).mean() * 100,
    }
    for g in range(1, 9):
        features[f"gear_{g}_pct"] = (gear == g).mean() * 100
    return features


# Order of the keys written by statistical_features() (used by feature_names()).
STATISTICAL_FEATURE_NAMES = (["speed_mean", "speed_max", "speed_min", "speed_median", "speed_std", "speed_range",
                              "rpm_mean", "rpm_std", "throttle_mean", "full_throttle_pct", "braking_pct",
                              "gear_changes", "gear_mean", "high_speed_pct", "low_speed_pct"]
                             + [f"gear_{g}_pct" for g in range(1, 9)])


def segment_features(profile, n_segments):
    """Circuit DNA: split the resampled lap into n_segments equal parts and average each signal.

    Example column names: segment_01_mean_speed, segment_01_braking_pct, segment_50_mean_gear.
    """
    if len(profile) % n_segments != 0:
        raise ValueError(f"{len(profile)} grid points cannot be split into {n_segments} equal segments")
    points = len(profile) // n_segments
    names = {"Speed": "mean_speed", "RPM": "mean_rpm", "Throttle": "mean_throttle",
             "Brake": "braking_pct", "nGear": "mean_gear"}
    features = {}
    for col, name in names.items():
        # reshape to (segments, points per segment) and average each row
        segment_means = profile[col].to_numpy().reshape(n_segments, points).mean(axis=1)
        if col == "Brake":
            segment_means = segment_means * 100
        for i, value in enumerate(segment_means, start=1):
            features[f"segment_{i:02d}_{name}"] = value
    # sort so all features of segment 1 come first, then segment 2, ...
    return dict(sorted(features.items()))


def extract_features(telemetry, config=None):
    """Full shared pipeline: raw lap telemetry -> one-row DataFrame of model features."""
    config = {**DEFAULT_CONFIG, **(config or {})}
    profile = resample_lap(validate_lap(telemetry))
    features = {}
    if config["feature_set"] in ("statistical", "combined"):
        features.update(statistical_features(profile))
    if config["feature_set"] in ("segments", "combined"):
        features.update(segment_features(profile, config["n_segments"]))
    return pd.DataFrame([features])


def feature_names(config=None):
    """Column order produced by extract_features for a given configuration.

    Built from the same names that statistical_features() and segment_features() write, without
    processing any telemetry. tests/test_features.py checks that this order equals the columns that
    extract_features() returns for a real lap.
    """
    config = {**DEFAULT_CONFIG, **(config or {})}
    names = []
    if config["feature_set"] in ("statistical", "combined"):
        names += STATISTICAL_FEATURE_NAMES
    if config["feature_set"] in ("segments", "combined"):
        per_segment = ["mean_speed", "mean_rpm", "mean_throttle", "braking_pct", "mean_gear"]
        names += sorted(f"segment_{i:02d}_{name}" for i in range(1, config["n_segments"] + 1)
                        for name in per_segment)
    return names
