"""
TRACK DNA - prepare the small, pre-computed tables shown by the application's academic pages.

Why: the Dataset Explorer, Data Dictionary, Cleaning and EDA pages must show real data without loading
~120 MB of raw telemetry every time a page opens. This script reads the existing raw / cleaned /
processed files ONCE and writes small summary files to results/showcase/.

Rules:
* Data inspection tables (samples, dtypes, describe, nunique, missing values) and EDA statistics use
  DEVELOPMENT seasons only (2022-2024). No 2025 telemetry or feature values are read here.
* The cleaning counts re-apply the existing, metadata-only eligibility rules (src/dataset.py) to the
  raw LAP TABLE of all seasons, exactly as the main notebook did, and are checked against the documented
  numbers (docs/FINAL_AUDIT.md section 6). No model is trained or evaluated.

Run from the project root:  .venv\\Scripts\\python.exe src\\build_showcase_data.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from dataset import RULES, flag_eligibility, load_raw_laps, load_raw_telemetry
from features import feature_names

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "showcase"
DEV = [2022, 2023, 2024]
SEED = 42
CIRCUITS = ["Bahrain", "Monaco", "Monza", "Silverstone", "Spa-Francorchamps", "Suzuka"]
DOCUMENTED_STEPS = [9917, 6904, 4524, 4522, 4407, 4251, 3654, 3598, 2521, 2519]  # FINAL_AUDIT section 6


def profile(frame):
    """Equivalent of df.info() + nunique() + isnull().sum() + one example value per column."""
    rows = []
    for col in frame.columns:
        s = frame[col]
        example = s.dropna().iloc[0] if s.notna().any() else None
        rows.append({"column": col, "dtype": str(s.dtype), "non-null": int(s.notna().sum()),
                     "missing": int(s.isna().sum()), "missing %": round(s.isna().mean() * 100, 2),
                     "unique": int(s.nunique()), "example": str(example)[:60]})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    overview = {}

    # ---------------------------------------------------------------- 1) raw lap table
    laps_all = load_raw_laps()
    flags = flag_eligibility(laps_all)
    steps, remaining = [{"step": "Raw laps (32 sessions)", "removed": 0, "remaining": len(flags)}], flags
    for rule in RULES:                                  # sequential: each lap counted under its FIRST failed rule
        kept = remaining[remaining[rule]]
        steps.append({"step": RULES[rule], "rule": rule, "removed": len(remaining) - len(kept), "remaining": len(kept)})
        remaining = kept
    clean_ids = set(pd.read_csv(ROOT / "data" / "cleaned" / "clean_laps.csv", usecols=["LapId"])["LapId"])
    steps.append({"step": "Telemetry file missing for the lap", "rule": "telemetry_available",
                  "removed": len(remaining) - len(clean_ids), "remaining": len(clean_ids)})
    steps = pd.DataFrame(steps)
    assert steps["remaining"].tolist() == DOCUMENTED_STEPS, steps
    steps.to_csv(OUT / "cleaning_steps.csv", index=False)
    independent = pd.DataFrame([{"rule": r, "description": RULES[r], "laps failing (independently)": int((~flags[r]).sum())}
                                for r in RULES])
    independent.to_csv(OUT / "cleaning_rule_failures.csv", index=False)
    by_cs = pd.DataFrame({"raw laps": flags.groupby(["Season", "Circuit"]).size(),
                          "eligible": flags.groupby(["Season", "Circuit"])["eligible"].sum()}).reset_index()
    clean_meta = pd.read_csv(ROOT / "data" / "cleaned" / "clean_laps.csv", usecols=["LapId", "Season", "Circuit"])
    by_cs = by_cs.merge(clean_meta.groupby(["Season", "Circuit"]).size().rename("clean").reset_index(), how="left")
    by_cs.to_csv(OUT / "cleaning_by_season_circuit.csv", index=False)
    session_types = pd.DataFrame({"raw": flags.groupby("SessionName").size(),
                                  "eligible": flags.groupby("SessionName")["eligible"].sum()}).reset_index()
    session_types.to_csv(OUT / "cleaning_by_session_type.csv", index=False)
    overview["raw_laps_all_seasons"] = {"rows": int(len(laps_all)), "columns": int(laps_all.shape[1]),
                                        "sessions": int(laps_all["SessionId"].nunique())}

    laps_dev = laps_all[laps_all["Season"].isin(DEV)].reset_index(drop=True)
    profile(laps_dev).to_csv(OUT / "raw_laps_profile.csv", index=False)
    laps_dev.describe().T.round(3).rename_axis("column").reset_index().to_csv(OUT / "raw_laps_describe.csv", index=False)
    laps_dev.sample(300, random_state=SEED).to_csv(OUT / "raw_laps_sample.csv", index=False)
    overview["raw_laps_dev"] = {"rows": int(len(laps_dev)), "columns": int(laps_dev.shape[1]),
                                "duplicated rows": int(laps_dev.duplicated().sum()),
                                "duplicated LapId": int(laps_dev["LapId"].duplicated().sum()),
                                "sessions": int(laps_dev["SessionId"].nunique()),
                                "drivers": int(laps_dev["Driver"].nunique()), "teams": int(laps_dev["Team"].nunique())}

    # ---------------------------------------------------------------- 2) raw telemetry (development sessions only)
    dev_sessions = sorted(laps_dev["SessionId"].unique())
    tel = load_raw_telemetry(dev_sessions)
    profile(tel).to_csv(OUT / "raw_telemetry_profile.csv", index=False)
    tel.describe().T.round(3).rename_axis("column").reset_index().to_csv(OUT / "raw_telemetry_describe.csv", index=False)
    per_lap = tel.groupby("LapId").size()
    overview["raw_telemetry_dev"] = {"rows": int(len(tel)), "columns": int(tel.shape[1]), "laps": int(per_lap.size),
                                     "median samples per lap": float(per_lap.median()),
                                     "duplicated (LapId, Time)": int(tel.duplicated(subset=["LapId", "Time"]).sum()),
                                     "throttle > 100 samples": int((tel["Throttle"] > 100).sum())}

    # one example lap per circuit: clean 2023 qualifying lap with the median lap time of that session
    clean = pd.read_csv(ROOT / "data" / "cleaned" / "clean_laps.csv")
    clean_dev = clean[clean["Season"].isin(DEV)].reset_index(drop=True)
    examples = []
    for circuit in CIRCUITS:
        pool = clean_dev[(clean_dev["Season"] == 2023) & (clean_dev["Circuit"] == circuit)
                         & (clean_dev["SessionName"] == "Qualifying")].copy()
        pool["gap"] = (pool["LapTime_s"] - pool["LapTime_s"].median()).abs()
        examples.append(pool.sort_values(["gap", "LapId"]).iloc[0])
    examples = pd.DataFrame(examples)[["LapId", "Season", "Circuit", "SessionName", "Driver", "Team", "LapTime_s"]]
    examples.to_csv(OUT / "example_laps.csv", index=False)
    tel[tel["LapId"].isin(examples["LapId"])].to_csv(OUT / "example_laps_raw_telemetry.csv", index=False)

    # ---------------------------------------------------------------- 3) cleaned lap table (development rows)
    profile(clean_dev).to_csv(OUT / "clean_laps_profile.csv", index=False)
    clean_dev.sample(300, random_state=SEED).to_csv(OUT / "clean_laps_sample.csv", index=False)
    overview["clean_laps_dev"] = {"rows": int(len(clean_dev)), "columns": int(clean_dev.shape[1])}
    overview["clean_laps_all_seasons"] = {"rows": int(len(clean)), "columns": int(clean.shape[1]),
                                          "sessions": int(clean["SessionId"].nunique()),
                                          "drivers": int(clean["Driver"].nunique()), "teams": int(clean["Team"].nunique())}

    # ---------------------------------------------------------------- 4) processed ML table (metadata of all, values of dev)
    data = pd.read_csv(ROOT / "data" / "processed" / "lap_features.csv.gz")
    meta = data[["LapId", "Season", "Circuit", "SessionId", "Partition", "Driver"]]
    partitions = pd.crosstab(meta["Circuit"], meta["Partition"]).reindex(columns=["train", "validation", "test"])
    partitions.rename_axis("Circuit").reset_index().to_csv(OUT / "partition_class_counts.csv", index=False)
    integrity = {"rows": int(len(data)), "columns": int(data.shape[1]),
                 "duplicated LapId": int(meta["LapId"].duplicated().sum()),
                 "sessions in more than one partition": int((meta.groupby("SessionId")["Partition"].nunique() > 1).sum()),
                 "partition seasons": {p: sorted(meta.loc[meta["Partition"] == p, "Season"].unique().tolist())
                                       for p in ["train", "validation", "test"]},
                 "partition sessions": {p: int(meta.loc[meta["Partition"] == p, "SessionId"].nunique())
                                        for p in ["train", "validation", "test"]},
                 "partition drivers": {p: int(meta.loc[meta["Partition"] == p, "Driver"].nunique())
                                       for p in ["train", "validation", "test"]},
                 "partition laps": {p: int((meta["Partition"] == p).sum()) for p in ["train", "validation", "test"]}}
    overview["processed"] = integrity
    dev = data[data["Season"].isin(DEV)].reset_index(drop=True)
    stat_cols = feature_names({"feature_set": "statistical"})
    profile(dev).to_csv(OUT / "processed_profile.csv", index=False)
    dev[stat_cols].describe().T.round(3).rename_axis("feature").reset_index().to_csv(OUT / "processed_stat_describe.csv", index=False)
    overview["processed_dev"] = {"rows": int(len(dev)), "columns": int(dev.shape[1]),
                                 "duplicated feature rows": int(dev.drop(columns=["LapId"]).duplicated().sum()),
                                 "missing values": int(dev.isna().sum().sum())}

    # VIF exactly as in the main notebook, Section 2.3 E (development data)
    vif_cols = [c for c in stat_cols if c != "speed_range" and not (c.startswith("gear_") and c.endswith("_pct"))]
    X_vif = dev[vif_cols].assign(const=1.0)
    vif = pd.Series([variance_inflation_factor(X_vif.values, i) for i in range(len(vif_cols))], index=vif_cols)
    vif.sort_values(ascending=False).rename("VIF").rename_axis("feature").reset_index().to_csv(OUT / "vif.csv", index=False)

    (OUT / "overview.json").write_text(json.dumps(overview, indent=2))
    print(json.dumps(overview, indent=2))
    print(steps.to_string(index=False))
    print("VIF max:", round(vif.max(), 1), "| > 10:", int((vif > 10).sum()), "of", len(vif))


if __name__ == "__main__":
    main()
