"""
TRACK DNA - reusable prediction and explanation functions.

The Streamlit app and the notebook both call predict_lap(), which uses the SAME
extract_features() function that created the training data, and the saved fitted pipeline.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import check_lap_completeness, extract_features, resample_lap, validate_lap

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "track_dna_model.joblib"


def load_artifact(path=MODEL_PATH):
    """Load the saved model bundle (pipeline + feature configuration + metadata).
    Only load joblib files that you created yourself (joblib can execute code)."""
    return joblib.load(path)


def predict_lap(telemetry, artifact):
    """Validate one lap, extract features and predict the circuit.

    Returns a dict with:
      prediction - predicted circuit name
      scores     - model score for every circuit (sum to 1; NOT calibrated probabilities)
      features   - the one-row feature table given to the model
      profile    - the 1000-point resampled telemetry (for plots)
    Raises features.LapValidationError for unusable input. For uploaded files, the extra
    completeness heuristic (check_lap_completeness) runs first; it is not part of the training
    pipeline, so it does not change the features or the locked model.
    """
    check_lap_completeness(validate_lap(telemetry))
    features = extract_features(telemetry, artifact["feature_config"])
    if list(features.columns) != artifact["feature_names"]:
        raise ValueError("Feature schema does not match the trained model.")
    pipeline = artifact["pipeline"]
    scores = pd.Series(pipeline.predict_proba(features)[0], index=pipeline.classes_)
    return {
        "prediction": pipeline.predict(features)[0],
        "scores": scores.sort_values(ascending=False),
        "features": features,
        "profile": resample_lap(validate_lap(telemetry)),
    }


def make_explainer(artifact):
    """SHAP TreeExplainer for the final tree-based estimator of the pipeline."""
    import shap
    return shap.TreeExplainer(artifact["pipeline"][-1])


def explain_lap(features, artifact, explainer, circuit):
    """SHAP values of one lap for one circuit class.

    Returns a DataFrame (feature, value, shap) sorted by absolute SHAP value. A positive SHAP
    value pushes the model TOWARDS this circuit, a negative value pushes it away.
    """
    transformed = artifact["pipeline"][:-1].transform(features)
    values = np.asarray(explainer.shap_values(transformed))
    class_index = list(artifact["pipeline"].classes_).index(circuit)
    # shap returns (samples, features, classes) for multiclass tree models
    lap_values = values[0, :, class_index]
    table = pd.DataFrame({"feature": artifact["feature_names"],
                          "value": features.iloc[0].to_numpy(), "shap": lap_values})
    return table.reindex(table["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def segment_importance(shap_table, n_segments):
    """Sum absolute SHAP values of all features of each segment -> importance along the lap."""
    seg = shap_table[shap_table["feature"].str.startswith("segment_")].copy()
    seg["segment"] = seg["feature"].str.slice(8, 10).astype(int)
    result = seg.groupby("segment")["shap"].agg(lambda s: s.abs().sum())
    return result.reindex(range(1, n_segments + 1), fill_value=0.0)
