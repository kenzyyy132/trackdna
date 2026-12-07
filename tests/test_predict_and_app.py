"""Tests for the saved model, the shared prediction function and the Streamlit app.
Requires the notebook to have been executed (models/ and results/ exist).
Run from the project root:  .venv\\Scripts\\python.exe -m pytest -q
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))  # for the showcase package
from features import LapValidationError, feature_names  # noqa: E402
from predict import explain_lap, load_artifact, make_explainer, predict_lap  # noqa: E402

SAMPLES = ROOT / "data" / "samples"
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "track_dna_model.joblib").exists(),
                                reason="run the notebook first")


@pytest.fixture(scope="module")
def artifact():
    return load_artifact()


@pytest.fixture(scope="module")
def samples():
    return pd.read_csv(SAMPLES / "samples_index.csv")


def test_artifact_contents(artifact):
    assert artifact["feature_names"] == feature_names(artifact["feature_config"])
    assert sorted(artifact["classes"]) == ["Bahrain", "Monaco", "Monza", "Silverstone", "Spa-Francorchamps", "Suzuka"]
    assert artifact["test_season"] not in artifact["trained_on_seasons"]


def test_sample_laps_are_predicted_correctly(artifact, samples):
    """All saved sample laps are real 2025 test laps; the notebook reported 0 test errors."""
    for _, row in samples.iterrows():
        result = predict_lap(pd.read_csv(SAMPLES / row["file"]), artifact)
        assert result["prediction"] == row["Circuit"]
        assert np.isclose(result["scores"].sum(), 1.0)
        assert result["scores"].index[0] == result["prediction"]


def test_prediction_is_deterministic_after_reload(samples):
    lap = pd.read_csv(SAMPLES / samples.loc[0, "file"])
    a = predict_lap(lap, load_artifact())["scores"]
    b = predict_lap(lap, load_artifact())["scores"]
    pd.testing.assert_series_equal(a, b)


def test_shap_explanation_is_additive(artifact, samples):
    explainer = make_explainer(artifact)
    result = predict_lap(pd.read_csv(SAMPLES / samples.loc[0, "file"]), artifact)
    table = explain_lap(result["features"], artifact, explainer, result["prediction"])
    k = list(artifact["pipeline"].classes_).index(result["prediction"])
    base = np.atleast_1d(explainer.expected_value)[k]
    assert np.isclose(base + table["shap"].sum(), result["scores"][result["prediction"]], atol=1e-6)


@pytest.mark.parametrize("damage", ["drop_column", "text", "half_lap", "out_of_range", "empty"])
def test_invalid_input_raises_friendly_error(artifact, samples, damage):
    lap = pd.read_csv(SAMPLES / samples.loc[0, "file"])
    if damage == "drop_column":
        lap = lap.drop(columns="nGear")
    elif damage == "text":
        lap["Speed"] = "fast"
    elif damage == "half_lap":
        lap = lap[lap["Distance"] < lap["Distance"].max() / 2]
    elif damage == "out_of_range":
        lap.loc[10, "RPM"] = 99999
    elif damage == "empty":
        lap = lap.iloc[0:0]
    with pytest.raises(LapValidationError):
        predict_lap(lap, artifact)


PAGES = sorted(p.name for p in (ROOT / "showcase").glob("p_*.py"))


def open_demo():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not app.exception
    app.switch_page("showcase/p_demo.py").run()
    assert not app.exception
    return app


def test_app_runs_and_identifies_a_lap():
    app = open_demo()
    assert len(app.tabs) == 2                      # Race Control + Blind Circuit Challenge
    identify = next(b for b in app.button if b.label == "Identify circuit")
    identify.click().run()
    assert not app.exception
    assert any("Predicted circuit" in m.value for m in app.markdown)
    assert any("Recorded circuit of this sample lap" in m.value for m in app.markdown)


def test_demo_hides_the_circuit_before_prediction():
    app = open_demo()
    sample_select = next(s for s in app.selectbox if s.label.startswith("Sample lap"))
    circuits = ["Bahrain", "Monaco", "Monza", "Silverstone", "Spa-Francorchamps", "Suzuka"]
    assert not any(c in option for option in sample_select.options for c in circuits)
    assert not any("Recorded circuit" in m.value for m in app.markdown)


def test_app_blind_challenge_flow():
    app = open_demo()
    next(b for b in app.button if b.label == "Ask TRACK DNA").click().run()
    assert any("TRACK DNA says" in m.value for m in app.markdown)
    next(b for b in app.button if b.label == "Reveal the circuit").click().run()
    assert not app.exception
    assert any("Revealed" in m.value for m in app.markdown)


def test_showcase_has_all_pages():
    assert len(PAGES) == 21   # 20 showcase pages + the ML Notebook page (added 2026-12-07)


@pytest.mark.parametrize("page", PAGES)
def test_every_showcase_page_renders_without_exception(page):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    app.switch_page(f"showcase/{page}").run()
    assert not app.exception, [e.value for e in app.exception]


def test_feature_catalog_matches_the_model_schema(artifact):
    from showcase.common import feature_catalog
    catalog = feature_catalog()
    assert catalog["feature"].tolist() == artifact["feature_names"]
    assert (catalog["group"] == "Whole-lap statistic").sum() == 23
    assert (catalog["group"] == "Circuit DNA segment").sum() == 250


def test_uploaded_csv_with_missing_columns_gets_a_clear_message():
    """An uploaded CSV with only two columns must produce a message naming the missing columns."""
    bad_csv = io.BytesIO(b"Distance,Speed\n0,100\n10,120\n")
    frame = pd.read_csv(bad_csv)
    with pytest.raises(LapValidationError, match="Missing required column"):
        predict_lap(frame, load_artifact())


def test_feature_set_wording_matches_saved_results():
    """Appendix §2 and the app describe the N = 20 decision with the numbers of results/feature_set_comparison.csv."""
    import json
    from showcase.common import FEATURE_CHANGES
    fsc = pd.read_csv(ROOT / "results" / "feature_set_comparison.csv")
    means = fsc.groupby("feature set")[["2024 macro F1", "season-CV accuracy"]].mean()
    n20, n50 = means.loc["Segments N=20 (100)"], means.loc["Segments N=50 (250)"]
    combined = means.loc["Combined: stats + N=50 (273)"]
    assert n20["2024 macro F1"] < n50["2024 macro F1"] == combined["2024 macro F1"]      # no tie for N = 20
    assert n50["season-CV accuracy"] < n20["season-CV accuracy"] < combined["season-CV accuracy"]
    app_reason = FEATURE_CHANGES.set_index("Change").loc["Not selected", "Reason"]
    for value in (n20["2024 macro F1"], combined["2024 macro F1"], n20["season-CV accuracy"],
                  n50["season-CV accuracy"], combined["season-CV accuracy"]):
        assert f"{value:.4f}" in app_reason
    assert app_reason in (ROOT / "notebooks" / "_appendix_cells.py").read_text(encoding="utf-8")
    appendix = (ROOT / "notebooks" / "TRACK_DNA_Academic_Appendix.ipynb").read_text(encoding="utf-8")
    assert app_reason in json.dumps(json.loads(appendix), ensure_ascii=False).replace("\n", "")
    assert "tied with N = 50" not in appendix
