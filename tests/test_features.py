"""Unit tests for the shared lap validation and feature extraction (src/features.py).
Run from the project root:  .venv\\Scripts\\python.exe -m pytest -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import (LapValidationError, check_lap_completeness, extract_features,  # noqa: E402
                      feature_names, resample_lap, validate_lap)


def synthetic_lap(n=600, length=5000.0):
    """A simple, physically valid lap used only to test the code (not training data)."""
    distance = np.linspace(0, length, n)
    phase = np.sin(distance / length * 2 * np.pi * 6)
    return pd.DataFrame({
        "Distance": distance,
        "Speed": 200 + 100 * phase,
        "RPM": 10500 + 1500 * phase,
        "Throttle": np.where(phase > -0.3, 100.0, 0.0),
        "Brake": (phase < -0.6).astype(int),
        "nGear": np.clip(np.round(5 + 3 * phase), 1, 8),
    })


def test_valid_lap_produces_expected_schema():
    features = extract_features(synthetic_lap())
    assert list(features.columns) == feature_names()
    assert features.shape == (1, 273)
    assert np.isfinite(features.to_numpy()).all()


@pytest.mark.parametrize("config, n_columns", [
    ({"feature_set": "statistical"}, 23),
    ({"feature_set": "segments", "n_segments": 20}, 100),
    ({"feature_set": "segments", "n_segments": 50}, 250),
])
def test_feature_set_sizes(config, n_columns):
    assert extract_features(synthetic_lap(), config).shape[1] == n_columns


def test_missing_column_is_rejected():
    with pytest.raises(LapValidationError, match="Missing required column"):
        validate_lap(synthetic_lap().drop(columns="RPM"))


def test_text_and_infinite_values():
    lap = synthetic_lap().astype({"Speed": object})
    lap.loc[:5, "Speed"] = "fast"          # 6 bad rows = 1 % -> dropped, lap still valid
    lap.loc[10, "RPM"] = np.inf
    assert len(validate_lap(lap)) == len(lap) - 7
    lap.loc[:100, "Speed"] = "fast"        # ~17 % bad rows -> rejected
    with pytest.raises(LapValidationError, match="missing, non-numeric or infinite"):
        validate_lap(lap)


def test_out_of_range_values_rejected():
    lap = synthetic_lap()
    lap.loc[3, "Speed"] = 500
    with pytest.raises(LapValidationError, match="outside the valid range"):
        validate_lap(lap)


def test_throttle_artefact_clipped():
    lap = synthetic_lap()
    lap.loc[0, "Throttle"] = 104
    assert validate_lap(lap)["Throttle"].max() == 100


def test_incomplete_lap_rejected():
    with pytest.raises(LapValidationError, match="incomplete"):
        validate_lap(synthetic_lap(length=1500))


def test_too_few_samples_rejected():
    with pytest.raises(LapValidationError, match="at least"):
        validate_lap(synthetic_lap(n=100))


def test_gap_in_coverage_rejected():
    lap = synthetic_lap()
    lap = lap[(lap["Distance"] < 2000) | (lap["Distance"] > 2600)]
    with pytest.raises(LapValidationError, match="gap"):
        validate_lap(lap)


def test_boolean_brake_text_accepted():
    lap = synthetic_lap()
    lap["Brake"] = lap["Brake"].map({0: "False", 1: "True"})
    assert set(validate_lap(lap)["Brake"].unique()) <= {0, 1}


def test_resampling_is_sampling_rate_independent():
    full = synthetic_lap(n=1201)   # 1201 points -> every 3rd point keeps the last one
    every_third = full.iloc[::3]
    a = extract_features(full)
    b = extract_features(every_third)
    speed_cols = [c for c in a.columns if c.endswith("mean_speed")]
    assert np.allclose(a[speed_cols], b[speed_cols], atol=2.0)


def test_resample_grid_and_unsorted_input():
    shuffled = synthetic_lap().sample(frac=1, random_state=0)
    profile = resample_lap(validate_lap(shuffled))
    assert len(profile) == 1000
    assert profile["RelativeDistance"].between(0, 1).all()
    assert profile["RelativeDistance"].is_monotonic_increasing


def test_complete_synthetic_lap_passes_completeness_check():
    # synthetic lap: starts and ends at the same phase -> same speed and gear at the line
    check_lap_completeness(validate_lap(synthetic_lap()))


def test_distance_not_starting_at_line_rejected():
    lap = synthetic_lap()
    lap["Distance"] += 1500  # e.g. the second part of a lap with its original distances
    with pytest.raises(LapValidationError, match="start line"):
        check_lap_completeness(validate_lap(lap))


def test_part_lap_with_mismatched_end_rejected():
    lap = synthetic_lap(n=1200, length=8000.0)
    part = lap[lap["Distance"] <= 5000].copy()  # 5 km of an 8 km lap, ends in a slow corner
    part_end, part_start = part["Speed"].iloc[-30:].mean(), part["Speed"].iloc[:30].mean()
    assert abs(part_end - part_start) > 60  # the cut really lands at a very different speed
    validate_lap(part)  # passes the basic checks (length 5 km) ...
    with pytest.raises(LapValidationError, match="does not match its start"):
        check_lap_completeness(validate_lap(part))  # ... but not the completeness heuristic
