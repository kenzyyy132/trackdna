r"""Unit tests for the shared lap validation and feature extraction (src/features.py).
Run from the project root:  .venv\Scripts\python.exe -m pytest -q

Test data: two REAL laps from the TracingInsights archive (FastF1 telemetry), stored in tests/fixtures/
(see tests/fixtures/README.md for their source URLs). They are 2023 development laps, already part of the
training data; the tests only read them and never train or evaluate a model. Invalid-input tests use
deliberately corrupted COPIES of these real laps, created in memory inside each test and never saved.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import (LapValidationError, check_lap_completeness, extract_features,  # noqa: E402
                      feature_names, resample_lap, validate_lap)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def real_lap(name="monza"):
    """A fresh copy of a real recorded lap: 'monza' (2023 Monza Q, SAR lap 8, 5.76 km, 630 readings)
    or 'spa' (2023 Spa-Francorchamps Q, ALO lap 18, 6.96 km, 852 readings)."""
    file = {"monza": "real_lap_2023_monza_SAR_8.csv", "spa": "real_lap_2023_spa_ALO_18.csv"}[name]
    return pd.read_csv(FIXTURES / file)


def test_valid_lap_produces_expected_schema():
    features = extract_features(real_lap())
    assert list(features.columns) == feature_names()
    assert features.shape == (1, 273)
    assert np.isfinite(features.to_numpy()).all()


@pytest.mark.parametrize("config, n_columns", [
    ({"feature_set": "statistical"}, 23),
    ({"feature_set": "segments", "n_segments": 20}, 100),
    ({"feature_set": "segments", "n_segments": 50}, 250),
])
def test_feature_set_sizes(config, n_columns):
    columns = list(extract_features(real_lap(), config).columns)
    assert len(columns) == n_columns
    assert columns == feature_names(config)      # feature_names() lists exactly these columns, in this order


def test_missing_column_is_rejected():
    with pytest.raises(LapValidationError, match="Missing required column"):
        validate_lap(real_lap().drop(columns="RPM"))


def test_text_and_infinite_values():
    lap = real_lap().astype({"Speed": object})
    # corrupted copy of a real lap: text and infinite values injected
    lap.loc[:5, "Speed"] = "fast"          # 6 bad rows of 630 (1 %) -> dropped, lap still valid
    lap.loc[10, "RPM"] = np.inf
    assert len(validate_lap(lap)) == len(lap) - 7
    lap.loc[:100, "Speed"] = "fast"        # 101 of 630 bad rows (16 %) -> rejected
    with pytest.raises(LapValidationError, match="missing, non-numeric or infinite"):
        validate_lap(lap)


def test_out_of_range_values_rejected():
    lap = real_lap()
    lap.loc[3, "Speed"] = 500
    with pytest.raises(LapValidationError, match="outside the valid range"):
        validate_lap(lap)


def test_throttle_artefact_clipped():
    lap = real_lap()
    lap.loc[0, "Throttle"] = 104
    assert validate_lap(lap)["Throttle"].max() == 100


def test_incomplete_lap_rejected():
    lap = real_lap()
    first_1500_m = lap[lap["Distance"] <= 1500]          # corrupted copy: only the first 1.5 km of the lap
    with pytest.raises(LapValidationError, match="incomplete"):
        validate_lap(first_1500_m)


def test_too_few_samples_rejected():
    lap = real_lap()
    sparse = lap.iloc[np.linspace(0, len(lap) - 1, 100).astype(int)]   # corrupted copy: 100 of 630 readings
    with pytest.raises(LapValidationError, match="at least"):
        validate_lap(sparse)


def test_gap_in_coverage_rejected():
    lap = real_lap()
    lap = lap[(lap["Distance"] < 2000) | (lap["Distance"] > 2600)]
    with pytest.raises(LapValidationError, match="gap"):
        validate_lap(lap)


def test_boolean_brake_text_accepted():
    lap = real_lap()
    lap["Brake"] = lap["Brake"].map({0: "False", 1: "True"})
    assert set(validate_lap(lap)["Brake"].unique()) <= {0, 1}


@pytest.mark.parametrize("name", ["monza", "spa"])
def test_resampling_reduces_sampling_rate_dependence(name):
    """Keeping only every 3rd reading of a REAL lap barely changes the lap-level features and the average
    segment, but single segments in heavy braking zones can move more (measured on these fixtures:
    up to 3.6 km/h at Monza and 20 km/h at Spa). Resampling reduces, but does not remove, the effect of a
    different telemetry sampling rate."""
    full = real_lap(name)
    every_third = full.iloc[::3]                          # corrupted copy: 2 of every 3 readings removed
    a, b = extract_features(full), extract_features(every_third)
    assert abs(a["speed_mean"].iloc[0] - b["speed_mean"].iloc[0]) < 0.5
    speed_cols = [c for c in a.columns if c.endswith("mean_speed")]
    diff = (a[speed_cols] - b[speed_cols]).abs().iloc[0]
    assert diff.mean() < 2.0
    assert diff.max() < 25.0


def test_resample_grid_and_unsorted_input():
    shuffled = real_lap().sample(frac=1, random_state=0)
    profile = resample_lap(validate_lap(shuffled))
    assert len(profile) == 1000
    assert profile["RelativeDistance"].between(0, 1).all()
    assert profile["RelativeDistance"].is_monotonic_increasing


@pytest.mark.parametrize("name", ["monza", "spa"])
def test_complete_real_lap_passes_completeness_check(name):
    # a recorded flying lap starts and ends on the same line -> similar speed and gear at the line
    check_lap_completeness(validate_lap(real_lap(name)))


def test_distance_not_starting_at_line_rejected():
    lap = real_lap()
    lap["Distance"] += 1500  # e.g. the second part of a lap with its original distances
    with pytest.raises(LapValidationError, match="start line"):
        check_lap_completeness(validate_lap(lap))


def test_part_lap_with_mismatched_end_rejected():
    lap = real_lap("spa")
    # corrupted copy: the real Spa lap cut in the slowest corner between 4 km and 6 km (a 4-6 km part-lap)
    window = lap[lap["Distance"].between(4000, 6000)]
    cut = window.loc[window["Speed"].idxmin(), "Distance"]
    part = lap[lap["Distance"] <= cut].copy()
    assert part["Speed"].iloc[-1] < 160 < part["Speed"].iloc[0]   # the cut really lands in a slow corner
    validate_lap(part)  # passes the basic checks (length 4.9 km) ...
    with pytest.raises(LapValidationError, match="does not match its start"):
        check_lap_completeness(validate_lap(part))  # ... but not the completeness heuristic
