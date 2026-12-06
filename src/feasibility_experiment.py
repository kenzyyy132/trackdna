"""
TRACK DNA - feasibility experiment (development data only).

Question: can default KNN / Decision Tree / Random Forest recognise the circuit from lap
telemetry, and which feature representation works best?

* Uses ONLY seasons 2022-2024. 2025 (final test) is filtered out before features are built.
* Train on 2022-2023, evaluate on 2024 (development validation).
* Also reports leave-one-season-out CV inside 2022-2023.
* Compares: statistical only | 20 segments | 50 segments | combined (stats + 50 segments).

Run:  .venv\\Scripts\\python.exe src\\feasibility_experiment.py
Output: results/feasibility_results_v2.csv (with the current data, i.e. after the coverage fallback).
        results/feasibility_results_v1.csv is the earlier run BEFORE the practice sessions were added
        (kept for the record, see docs/EXPERIMENT_LOG.md E1/E2).
"""

import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from dataset import build_feature_table, flag_eligibility, load_raw_laps, load_raw_telemetry

ROOT = Path(__file__).resolve().parents[1]
DEV_SEASONS = [2022, 2023, 2024]

CONFIGS = {
    "statistical": {"feature_set": "statistical", "n_segments": 50},
    "segments_20": {"feature_set": "segments", "n_segments": 20},
    "segments_50": {"feature_set": "segments", "n_segments": 50},
    "combined_50": {"feature_set": "combined", "n_segments": 50},
}
MODELS = {
    "KNN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "Decision Tree": lambda: DecisionTreeClassifier(random_state=42),
    "Random Forest": lambda: RandomForestClassifier(random_state=42, n_jobs=-1),
}


def main():
    laps = flag_eligibility(load_raw_laps())
    laps = laps[laps["Season"].isin(DEV_SEASONS) & laps["eligible"]]  # 2025 never loaded
    telemetry = load_raw_telemetry(laps["SessionId"].unique())
    print("Eligible development laps:")
    print(laps.groupby(["Circuit", "Season"]).size().unstack(fill_value=0))

    rows = []
    for config_name, config in CONFIGS.items():
        features, rejected = build_feature_table(laps, telemetry, config)
        data = laps.merge(features, on="LapId")
        feature_cols = [c for c in features.columns if c != "LapId"]
        train, valid = data[data["Season"] < 2024], data[data["Season"] == 2024]
        for model_name, make_model in MODELS.items():
            model = make_model()
            cv = cross_val_score(make_model(), train[feature_cols], train["Circuit"],
                                 groups=train["Season"], cv=LeaveOneGroupOut(), scoring="accuracy")
            start = time.perf_counter()
            model.fit(train[feature_cols], train["Circuit"])
            fit_seconds = time.perf_counter() - start
            pred = model.predict(valid[feature_cols])
            rows.append({
                "features": config_name, "n_features": len(feature_cols), "model": model_name,
                "train_laps": len(train), "valid_laps": len(valid), "rejected_laps": len(rejected),
                "season_cv_accuracy": cv.mean(),
                "dev_valid_accuracy": accuracy_score(valid["Circuit"], pred),
                "dev_valid_macro_f1": f1_score(valid["Circuit"], pred, average="macro"),
                "fit_seconds": fit_seconds,
            })
            print(rows[-1])
    results = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    results.to_csv(ROOT / "results" / "feasibility_results_v2.csv", index=False)
    print(results.round(4).to_string())


if __name__ == "__main__":
    main()
