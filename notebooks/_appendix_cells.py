# flake8: noqa  -- cell definitions for TRACK_DNA_Academic_Appendix.ipynb (executed by _build_appendix.py)

md(r"""
# TRACK DNA — Academic Appendix
## Validation, tuning and error-analysis evidence for the three required models (development data 2022–2024 only)

This notebook supplements the main notebook `TRACK_DNA.ipynb`. **It does not replace it, and it does not change anything in it.** The main notebook remains the official project notebook. It holds the locked model, the single final evaluation on 2025, the explainability section and the saved model.

**Why an appendix?** `docs/ACADEMIC_REVIEW.md` compared our notebook with the Task 2 / Task 3 reference notebooks and the requirements PDF. Seven academic details were *computed* in the main notebook but not *shown* in the form the reference notebooks use. Re-executing the main notebook would also re-run its single 2025 test evaluation. So this separate notebook adds the missing evidence and never touches the test season.

| # | Missing / incomplete item (ACADEMIC_REVIEW) | Where it is answered |
|---|---|---|
| 1 | Default hyperparameters of every model | Section 3 |
| 2 | Task 2-style table of **Added / Changed / Removed** features with reasons | Section 2 |
| 3 | Individual CV fold scores and the exact fold definitions | Sections 4 and 5 |
| 4 | CV accuracy and macro F1 as **mean ± SD** | Section 5 |
| 5 | Train-vs-validation gaps and an overfitting analysis per model | Section 5 |
| 6 | Development-only error analysis: out-of-fold predictions, classification reports, confusion matrices | Section 6 |
| 7 | Complete GridSearchCV results, searched parameters, best parameters, default-vs-tuned comparison | Section 7 |
| + | Why 2 season folds instead of 5 random folds, and the limits of 2-fold tuning | Sections 4 and 8 |
| + | *Exploratory* Logistic Regression and SVM comparison (not candidates) | Section 9 |

### Data rules of this appendix (fixed before writing any code)
1. **Only development data (2022–2024).** The 2025 test season is not loaded, evaluated, tuned against or used for any decision. The file reader discards 2025 rows chunk by chunk, before any table is built.
2. **The locked model is not touched.** The final Random Forest (`models/track_dna_model.joblib`), the test predictions and the final metrics are not opened or rewritten. Section 1 records their size and modification time, and Section 10 checks that they did not change.
3. **No new model selection.** Every model here is trained on the same 2022–2023 training seasons with the same pipelines, grids and folds as in the main notebook. The results only **explain** the earlier decision. Logistic Regression and SVM are exploratory only. They are not candidates and never replace the three required algorithms.
4. **Earlier artifacts are reused where possible.** Results are cross-checked against `results/model_comparison.csv`, `results/feature_set_comparison.csv` and `results/academic_review/*.csv`. All of these are development-only files.

### Reference notebooks available for this comparison
The review asked for `task_2_machine.ipynb` and `task_3(2).ipynb`. **Neither file name exists** in the project folder or in the user folders we searched (Downloads, Desktop, Documents, OneDrive and several `D:\` task folders). The reference material that *is* available in `References/`:

| File | Content | Used here as |
|---|---|---|
| `ML_2_FINAL (1).ipynb` | "ML Task 2 — Feature Engineering & Data Preprocessing" (burnout dataset) | Task 2 reference (Added/Changed/Removed table, checks list) |
| `task_3.ipynb` | "Task 3: Model Research, Validation & Comparison" (letter-recognition dataset) | Task 3 reference (default settings, `cross_validate` with train scores, mean ± SD, GridSearchCV tables, default-vs-tuned table) |
| `ML_Project_Requirements_Final.pdf` | official project requirements | requirement list |

We assume these are the files meant by the two names, but we cannot verify that. If the names refer to different versions, those versions should be checked against Sections 2–7.
""")

md(r"""
## 0 · Objectives of this appendix
1. Show **how** every validation number of the three required models was produced: folds, per-fold scores, spread and gaps.
2. Show the **complete** tuning evidence, not only the best result.
3. Analyse the **errors** made during development, which the final test cannot show because it had none.
4. Answer a review question with an **exploratory** experiment: why does a simple linear model (Logistic Regression) also reach perfect development scores?
""")

md(r"""
## 1 · Setup and development data
Same environment, seed, colours and pipeline definition as the main notebook (Sections 0 and 2.4). The code is repeated here on purpose, so every step can be read in this notebook and nothing is hidden in an imported script.
""")

code(r"""
import sys, os, time, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from IPython.display import display

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import (LeaveOneGroupOut, StratifiedKFold, StratifiedGroupKFold,
                                     cross_validate, cross_val_predict, GridSearchCV)
from sklearn.metrics import (accuracy_score, f1_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from features import feature_names, extract_features
from dataset import load_raw_telemetry

SEED = 42
np.random.seed(SEED)
warnings.filterwarnings("ignore", category=FutureWarning)
# Very shallow trees (Section 5.3) and folds that miss some circuits (Section 4.2) make precision/recall of
# absent classes undefined; scikit-learn then scores them 0 and warns. This is expected and explained in the text.
from sklearn.exceptions import UndefinedMetricWarning
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)
pd.set_option("display.max_rows", 120)
sns.set_theme(style="whitegrid")
FIG = ROOT / "results" / "figures"
OUT = ROOT / "results" / "academic_review"
FIG.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)

CIRCUITS = ["Bahrain", "Monaco", "Monza", "Silverstone", "Spa-Francorchamps", "Suzuka"]
PALETTE = dict(zip(CIRCUITS, ["#E10600", "#F5A623", "#2E86DE", "#10AC84", "#8E44AD", "#7F8C8D"]))
MODEL_COLORS = {"KNN": "#2E86DE", "Decision Tree": "#F5A623", "Random Forest": "#E10600",
                "Logistic Regression": "#10AC84", "SVM (RBF)": "#8E44AD", "SVM (linear)": "#7F8C8D"}

print("pandas", pd.__version__, "| scikit-learn", sklearn.__version__, "| numpy", np.__version__)
""")

md(r"""
**Preservation record.** The next cell records the size and last-modified time of the locked model and the final-evaluation artifacts. It reads **file metadata only** (`os.stat`): the files are not opened, so no test result is read. Section 10 repeats the check.
""")

code(r"""
PROTECTED = ["models/track_dna_model.joblib", "results/test_predictions.csv", "results/final_metrics.json",
             "results/classification_report.csv", "results/confusion_matrix.csv", "results/evaluation_stages.csv",
             "results/model_comparison.csv"]

def file_state(rel_path):
    info = os.stat(ROOT / rel_path)
    return info.st_size, info.st_mtime_ns

state_before = {p: file_state(p) for p in PROTECTED}
display(pd.DataFrame([{"file": p, "bytes": s, "last modified": pd.Timestamp(m, unit="ns").strftime("%Y-%m-%d %H:%M:%S")}
                      for p, (s, m) in state_before.items()]))
""")

code(r"""
DATA_FILE = ROOT / "data" / "processed" / "lap_features.csv.gz"   # created by the main notebook, Section 2.2
DEV_SEASONS = {2022, 2023, 2024}

# Read the file in chunks and keep only the development seasons: rows of the 2025 test season are
# discarded inside every chunk and are never stored in a table, displayed or used.
dev = pd.concat([chunk[chunk["Season"].isin(DEV_SEASONS)]
                 for chunk in pd.read_csv(DATA_FILE, chunksize=500)], ignore_index=True)
assert set(dev["Season"]) == DEV_SEASONS, "only 2022-2024 may be present"
assert set(dev["Partition"]) == {"train", "validation"}, "no test partition may be present"

FEATURE_CONFIG = {"feature_set": "combined", "n_segments": 50}        # the configuration of the locked model
FEATURES = feature_names(FEATURE_CONFIG)
META_COLS = ["LapId", "Season", "Circuit", "SessionId", "SessionName", "Driver", "Team", "Partition"]
assert list(dev.columns) == META_COLS + FEATURES

train = dev[dev["Partition"] == "train"].reset_index(drop=True)      # 2022-2023
valid = dev[dev["Partition"] == "validation"].reset_index(drop=True) # 2024 (development validation season)
X_train, y_train = train[FEATURES], train["Circuit"]
X_valid, y_valid = valid[FEATURES], valid["Circuit"]

print(f"Development laps: {len(dev):,} | train 2022-23: {len(train):,} | validation 2024: {len(valid):,} | features: {len(FEATURES)}")
display(pd.crosstab(dev["Circuit"], dev["Season"], margins=True, margins_name="total"))
""")

code(r"""
def make_pipeline(model_name, **params):
    # IDENTICAL to the main notebook (Section 2.4): same preprocessing for every model; only KNN gets a scaler.
    steps = [("impute", SimpleImputer(strategy="median"))]
    if model_name == "KNN":
        steps += [("scale", StandardScaler()), ("model", KNeighborsClassifier(**params))]
    elif model_name == "Decision Tree":
        steps += [("model", DecisionTreeClassifier(random_state=SEED, **params))]
    else:
        steps += [("model", RandomForestClassifier(random_state=SEED, n_jobs=-1, **params))]
    return Pipeline(steps)

MODEL_NAMES = ["KNN", "Decision Tree", "Random Forest"]
SCORING = {"accuracy": "accuracy", "precision_macro": "precision_macro",
           "recall_macro": "recall_macro", "f1_macro": "f1_macro"}

def mean_sd(values):
    # mean ± SD of the fold scores; SD with ddof=0, exactly like GridSearchCV's std_test_score
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.4f} ± {values.std():.4f}"
""")

md(r"""
## 2 · Feature engineering summary — Added / Changed / Removed (Task 2 format)
The Task 2 reference notebook summarises preprocessing in a `changes` table with the columns *Feature · Change · Reason*. The table below does the same for TRACK DNA. The full explanation and formulas are in Sections 1.3, 1.4 and 2.2 of the main notebook.

One difference from a typical tabular Task 2: our raw data is a **time series** (hundreds of telemetry samples per lap), not one row per sample. So "Changed" mostly means *transformed before aggregation*, and "Added" covers every model input, since all 273 inputs are engineered.
""")

code(r"""
changes = pd.DataFrame([
    # ---- Added: every model input is engineered ----
    ("speed_mean, speed_median", "Added", "overall circuit speed (Monza fast, Monaco slow)"),
    ("speed_max, speed_min, speed_range", "Added", "longest straight / slowest corner of the lap"),
    ("speed_std", "Added", "stop-and-go vs. flowing circuit"),
    ("rpm_mean, rpm_std", "Added", "engine-load pattern"),
    ("throttle_mean, full_throttle_pct", "Added", "share of the lap at full power ('power circuit')"),
    ("braking_pct", "Added", "number / length of braking zones"),
    ("gear_changes, gear_mean, gear_1_pct ... gear_8_pct", "Added", "twistiness and corner-speed mix"),
    ("high_speed_pct, low_speed_pct", "Added", "share of fast (>= 250 km/h) and slow (< 120 km/h) sections"),
    ("segment_01..50_mean_speed", "Added", "Circuit DNA: WHERE in the lap the car is fast or slow (50 x 2 % of the lap)"),
    ("segment_01..50_mean_rpm", "Added", "Circuit DNA: engine load at each position of the lap"),
    ("segment_01..50_mean_throttle", "Added", "Circuit DNA: where the driver accelerates"),
    ("segment_01..50_braking_pct", "Added", "Circuit DNA: where the braking zones are"),
    ("segment_01..50_mean_gear", "Added", "Circuit DNA: corner type at each position"),
    # ---- Changed: transformations of the raw telemetry ----
    ("Distance -> RelativeDistance (0-1)", "Changed", "aligns laps of different drivers; hides the absolute circuit length (a trivial give-away)"),
    ("all signals -> 1000 equally spaced points", "Changed", "removes irregular sampling (4-9 Hz) so every lap has the same length"),
    ("Throttle 100-105 %", "Changed", "clipped to 100 % (known sensor artefact; same rule in training and app)"),
    ("Brake True/False or text", "Changed", "converted to 1/0 so it can be averaged (braking %)"),
    ("nGear", "Changed", "rounded after interpolation so gear shares count whole gears"),
    ("repeated Distance values", "Changed", "averaged into one sample (interpolation needs increasing distance)"),
    # ---- Removed: never given to the model ----
    ("raw telemetry samples (variable length)", "Removed", "replaced by the fixed-length features above"),
    ("Time, Distance (absolute)", "Removed", "only used for alignment; absolute length / lap time would reveal the circuit"),
    ("DRS", "Removed", "DRS zones are set per event and the encoding changed between seasons"),
    ("LapTime_s", "Removed", "lap time ~ circuit length / speed -> proxy of the target (leakage)"),
    ("EventName, SourceURL, SessionId, LapId", "Removed", "direct identifiers of the circuit (target leakage)"),
    ("Driver, DriverNumber, Team", "Removed", "not telemetry; kept only for robustness/error analysis"),
    ("Season, LapStart_s, LapEnd_s", "Removed", "used only to split the data by season"),
    ("TrackTemp, AirTemp, TyreLife, Compound, Rainfall", "Removed", "weather/context would identify a location; Compound/Rainfall used only for cleaning"),
    ("IsAccurate, Deleted, TrackStatus, PitOutLap, PitInLap", "Removed", "cleaning flags (lap eligibility rules), not features"),
    # ---- Evaluated but not selected ----
    ("segment features with N = 20 (100 features)", "Not selected", "lower mean 2024 macro F1 than N = 50 and the combined set (0.9988 vs 0.9992), the first selection criterion; its mean season-CV accuracy (0.9888) is higher than N = 50 (0.9819) but lower than the combined set (0.9926) (Section 2.5 of the main notebook)"),
], columns=["Feature", "Change", "Reason"])

pd.set_option("display.max_colwidth", 120)
display(changes.style.hide(axis="index").set_properties(**{"text-align": "left"}))
print(changes["Change"].value_counts().to_string())
""")

md(r"""
**Checks on the table (Task 2 style).** The final feature list must contain exactly 23 statistical and 5 × 50 segment features, and none of the removed columns.
""")

code(r"""
STAT_FEATURES = feature_names({"feature_set": "statistical"})
SEG_FEATURES = [f for f in FEATURES if f.startswith("segment_")]
removed = {"Time", "Distance", "DRS", "LapTime_s", "EventName", "SourceURL", "SessionId", "LapId", "Driver",
           "DriverNumber", "Team", "Season", "LapStart_s", "LapEnd_s", "TrackTemp", "AirTemp", "TyreLife",
           "Compound", "Rainfall", "IsAccurate", "Deleted", "TrackStatus", "PitOutLap", "PitInLap", "Circuit"}
suffixes = pd.Series([f.split("_", 2)[2] for f in SEG_FEATURES]).value_counts()

checks = [
    ("23 statistical features", len(STAT_FEATURES) == 23 and set(STAT_FEATURES) <= set(FEATURES)),
    ("250 segment features = 5 signals x 50 segments", len(SEG_FEATURES) == 250 and (suffixes == 50).all() and len(suffixes) == 5),
    ("273 model inputs in total", len(FEATURES) == 273 == len(STAT_FEATURES) + len(SEG_FEATURES)),
    ("no removed / metadata column among the inputs", not removed & set(FEATURES)),
    ("no missing or infinite values (development data)", bool(np.isfinite(dev[FEATURES].to_numpy()).all())),
]
for name, ok in checks:
    print(("✅ " if ok else "❌ ") + name)
assert all(ok for _, ok in checks)
""")

md(r"""
**Validation results with and without the new features.** The Task 2 reference asked for this comparison. The main notebook computed it in Section 2.5 and saved it to `results/feature_set_comparison.csv`, a development-only file (season CV on 2022–2023 + 2024 validation). We reuse it here instead of recomputing.
""")

code(r"""
feature_comparison = pd.read_csv(ROOT / "results" / "feature_set_comparison.csv")
assert not feature_comparison.columns.str.contains("2025|test", case=False).any()
display(feature_comparison.pivot(index="feature set", columns="model", values="2024 macro F1").round(4))
display(feature_comparison.groupby("feature set")[["season-CV accuracy", "2024 macro F1"]].mean().round(4)
        .sort_values("2024 macro F1"))
""")

md(r"""
**Interpretation.** The engineered segment features are what make the task solvable at this level. With the 23 whole-lap statistics alone, the Decision Tree reaches only 0.916 macro F1 on 2024 (mean of the three models 0.965). Every representation that includes Circuit DNA segments brings KNN and Random Forest to 1.000. The statistics stay in the final set because they help the single Decision Tree in season CV (the pre-defined tie-break).
""")

md(r"""
## 3 · Default hyperparameters (Task 3 format)
The Task 3 reference prints `model.get_params()` for every model *before* tuning. The next cell does the same with the exact pipelines of the main notebook. The **default Random Forest is the locked final model**, so its row is the configuration that was saved and tested.
""")

code(r"""
PARAM_GRIDS = {   # copied unchanged from the main notebook, Section 3.3
    "KNN": {"model__n_neighbors": [1, 3, 5, 7, 11, 15], "model__weights": ["uniform", "distance"],
            "model__metric": ["euclidean", "manhattan"]},
    "Decision Tree": {"model__criterion": ["gini", "entropy"], "model__max_depth": [None, 5, 10, 20],
                      "model__min_samples_split": [2, 10], "model__min_samples_leaf": [1, 5]},
    "Random Forest": {"model__n_estimators": [100, 300], "model__max_depth": [None, 15],
                      "model__min_samples_split": [2, 5], "model__min_samples_leaf": [1, 3],
                      "model__max_features": ["sqrt", "log2"]},
}
default_rows = []
for name in MODEL_NAMES:
    pipe = make_pipeline(name)
    for step_name, step in pipe.steps:
        for param, value in step.get_params().items():
            key = f"{step_name}__{param}"
            default_rows.append({"model": name, "step": step_name, "estimator": type(step).__name__,
                                 "parameter": param, "default value": repr(value),
                                 "tuned in grid": key in PARAM_GRIDS[name],
                                 "grid values": PARAM_GRIDS[name].get(key, "")})
default_params = pd.DataFrame(default_rows)
display(default_params[default_params["step"] == "model"].drop(columns="step").set_index(["model", "parameter"]))
""")

code(r"""
print("Preprocessing steps (defaults, identical for every model where present):")
display(default_params[default_params["step"] != "model"].drop_duplicates(["step", "parameter"])
        [["step", "estimator", "parameter", "default value"]].set_index(["step", "parameter"]))

locked = pd.read_csv(ROOT / "results" / "model_comparison.csv").iloc[0]   # development-only file of the main notebook
print(f"Locked final model in the main notebook: {locked['model']} ({locked['stage']}) -> "
      "the 'Random Forest' rows above are exactly its settings.")
""")

md(r"""
**Key defaults in plain words** (scikit-learn 1.9.1):

| Model | Important defaults | What they mean here |
|---|---|---|
| KNN | `n_neighbors=5`, `weights='uniform'`, `metric='minkowski'`, `p=2` | the 5 nearest training laps vote equally. Minkowski with p = 2 **is** Euclidean distance, so the default is the grid candidate *(euclidean, 5, uniform)* |
| Decision Tree | `criterion='gini'`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=None`, `random_state=42` | grow until every leaf is pure. No depth limit, so the tree could memorise the training laps |
| Random Forest | `n_estimators=100`, `criterion='gini'`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features='sqrt'`, `bootstrap=True`, `random_state=42` | 100 fully grown trees, each on a bootstrap sample. Each split considers √273 ≈ 16 random features |

Every default value lies **inside** the searched grid. Section 7 can therefore show where each default ranks among all candidates.
""")

md(r"""
## 4 · Exact cross-validation folds — and why season folds
### 4.1 Fold definition
The main notebook uses `LeaveOneGroupOut` with **season as the group** on the training partition (2022–2023). It produces exactly two folds. The season is used only to build the folds, never as a feature. 2024 is a separate development validation season, and 2025 is the untouched test season.
""")

code(r"""
season_cv = list(LeaveOneGroupOut().split(X_train, y_train, groups=train["Season"]))
FOLD_LABELS = []
fold_rows = []
for i, (tr_idx, va_idx) in enumerate(season_cv, 1):
    tr_s, va_s = sorted(train.loc[tr_idx, "Season"].unique()), sorted(train.loc[va_idx, "Season"].unique())
    FOLD_LABELS.append(f"fold {i}: {tr_s[0]}→{va_s[0]}")
    fold_rows.append({"fold": i, "train season": tr_s[0], "train laps": len(tr_idx),
                      "validation season": va_s[0], "validation laps": len(va_idx),
                      "validation sessions": train.loc[va_idx, "SessionId"].nunique(),
                      "validation drivers": train.loc[va_idx, "Driver"].nunique(),
                      "drivers also in training fold": len(set(train.loc[va_idx, "Driver"]) & set(train.loc[tr_idx, "Driver"])),
                      "overlapping laps": len(set(train.loc[tr_idx, "LapId"]) & set(train.loc[va_idx, "LapId"]))})
fold_table = pd.DataFrame(fold_rows).set_index("fold")
display(fold_table)
assert (fold_table["overlapping laps"] == 0).all() and fold_table["train laps"].sum() == len(train)

per_circuit = pd.concat({lbl: train.iloc[va]["Circuit"].value_counts() for lbl, (_, va) in zip(FOLD_LABELS, season_cv)}, axis=1)
print("Laps per circuit in each validation fold:")
display(per_circuit.reindex(CIRCUITS))
print("Sessions in each validation fold:")
display(pd.DataFrame({lbl: pd.Series(sorted(train.iloc[va]["SessionId"].unique())) for lbl, (_, va) in zip(FOLD_LABELS, season_cv)}))

# Save the exact fold membership of every training lap (reproducibility evidence)
fold_assignment = train[["LapId", "Season", "Circuit", "SessionId", "Driver"]].copy()
for lbl, (_, va) in zip(FOLD_LABELS, season_cv):
    fold_assignment.loc[va, "validation fold"] = lbl
fold_assignment.to_csv(OUT / "cv_fold_assignment.csv", index=False)
print("Saved results/academic_review/cv_fold_assignment.csv", fold_assignment.shape)
""")

md(r"""
### 4.2 Why 2 season folds instead of 5 random folds?
The Task 3 reference uses **5 grouped stratified folds**. We use **2 season folds** for these reasons:

1. **The real question is a new season.** The model will be used on laps from future race weekends. A season fold trains on one year and validates on a *different* year, with other cars (2022 vs 2023 regulations evolved), other drivers, other weather and other track surfaces. This is the same kind of shift the 2025 test season contains.
2. **Random folds leak near-duplicates.** Laps from the same driver in the same session are almost identical fingerprints. A random split puts some of them in training and their "twins" in validation, so validation measures memory rather than generalisation.
3. **There are only two training seasons.** With season as the group, `LeaveOneGroupOut` can only create two folds. 2024 is deliberately *not* added to the CV, because it is the separate validation season used for model selection.

The experiment below makes point 2 visible. It compares three CV schemes on the *same* 2022–2023 laps with the *default* models. **It is illustrative only. It does not change any setting or choice.**
""")

code(r"""
cv_schemes = {
    "2 season folds (used)": season_cv,
    "5 random stratified folds": list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_train, y_train)),
    "5 folds grouped by session": list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                                       .split(X_train, y_train, groups=train["SessionId"])),
}
scheme_rows = []
for scheme, folds in cv_schemes.items():
    circuits_missing = sum(len(set(CIRCUITS) - set(y_train.iloc[tr])) for tr, _ in folds)
    fewest_in_validation = min(y_train.iloc[va].nunique() for _, va in folds)
    for name in MODEL_NAMES:
        scores = cross_validate(make_pipeline(name), X_train, y_train, cv=folds, scoring=SCORING)
        scheme_rows.append({"CV scheme": scheme, "model": name, "folds": len(folds),
                            "accuracy (mean ± SD)": mean_sd(scores["test_accuracy"]),
                            "macro F1 (mean ± SD)": mean_sd(scores["test_f1_macro"]),
                            "mean accuracy": scores["test_accuracy"].mean(),
                            "lowest fold accuracy": scores["test_accuracy"].min(),
                            "circuits missing from a training fold": circuits_missing,
                            "fewest circuits in a validation fold": fewest_in_validation})
scheme_table = pd.DataFrame(scheme_rows)
display(scheme_table.drop(columns="mean accuracy").set_index(["model", "CV scheme"]).sort_index().round(4))
""")

code(r"""
fig, ax = plt.subplots(figsize=(10, 3.8))
sns.barplot(data=scheme_table, x="model", y="mean accuracy", hue="CV scheme",
            palette=["#E10600", "#BBBBBB", "#555555"], ax=ax)
for c in ax.containers: ax.bar_label(c, fmt="%.4f", fontsize=8)
ax.set_ylim(0.95, 1.004); ax.set_ylabel("mean CV accuracy")
ax.set_title("Same laps, same default models: random folds look better than season folds")
ax.legend(loc="lower left", fontsize=8); plt.tight_layout()
plt.savefig(FIG / "A01_cv_schemes.png", dpi=120); plt.show()
""")

md(r"""
**Interpretation.** Random folds make the weakest model look much better than it is:

* **Decision Tree:** 0.9794 accuracy with season folds, but **0.9992** with 5 random folds. With random folds, laps from the 2023 Spa weekend are in every training fold, so the tree learns the 2023 speed level at Spa. With season folds the 2023 laps are truly unseen, and 18 of them are misclassified (Section 6). The random-fold estimate is about 2 percentage points too optimistic and hides the model's real weakness.
* **Session-grouped folds** are better but still not ideal. Each session belongs to one circuit, so a validation fold can contain as few as **2 circuits**. Macro F1 then becomes unstable: KNN's lowest fold macro F1 is 0.498 while its lowest fold accuracy is 0.989, because predicted circuits that are absent from a validation fold count with F1 = 0. In addition, the two 2023 Spa sessions (Qualifying and Sprint Shootout) can end up on different sides of the split, so the same weekend still leaks into training.
* **KNN and Random Forest** hardly change. Their scores are at or near the ceiling under every scheme.

Season folds are therefore the strictest and the most realistic estimate for "a new season". Section 8 explains their price: only two folds.
""")

md(r"""
## 5 · Per-fold scores, mean ± SD and the train–validation gap
### 5.1 Every fold of every default model
`cross_validate(..., return_train_score=True)` is run exactly like in the Task 3 reference. For each fold the table shows the score on the **training seasons** (what the model has seen) and on the **held-out season**. *Gap = train accuracy − validation accuracy.* A large gap means overfitting: the model fits its training laps much better than a new season.
""")

code(r"""
default_cv = {}
rows = []
for name in MODEL_NAMES:
    cv = cross_validate(make_pipeline(name), X_train, y_train, cv=season_cv, scoring=SCORING, return_train_score=True)
    default_cv[name] = cv
    for i, label in enumerate(FOLD_LABELS):
        rows.append({"model": name, "fold": label,
                     "train accuracy": cv["train_accuracy"][i], "validation accuracy": cv["test_accuracy"][i],
                     "gap (accuracy)": cv["train_accuracy"][i] - cv["test_accuracy"][i],
                     "train macro F1": cv["train_f1_macro"][i], "validation macro F1": cv["test_f1_macro"][i],
                     "validation macro precision": cv["test_precision_macro"][i],
                     "validation macro recall": cv["test_recall_macro"][i],
                     "fit seconds": cv["fit_time"][i]})
per_fold = pd.DataFrame(rows)
display(per_fold.set_index(["model", "fold"]).round(4))

# Cross-check with the evidence file created for docs/ACADEMIC_REVIEW.md (same code, separate run)
saved = pd.read_csv(OUT / "default_cv_folds.csv")
saved = saved[saved["model"].isin(MODEL_NAMES)]
assert np.allclose(saved["validation accuracy"].to_numpy(), per_fold["validation accuracy"].to_numpy())
assert np.allclose(saved["validation macro F1"].to_numpy(), per_fold["validation macro F1"].to_numpy())
print("✅ identical to results/academic_review/default_cv_folds.csv")
""")

md(r"""
### 5.2 Mean ± SD (Task 3 format)
""")

code(r"""
summary_rows = []
for name in MODEL_NAMES:
    cv = default_cv[name]
    summary_rows.append({"model": name,
                         "CV accuracy (mean ± SD)": mean_sd(cv["test_accuracy"]),
                         "CV macro F1 (mean ± SD)": mean_sd(cv["test_f1_macro"]),
                         "CV macro precision (mean ± SD)": mean_sd(cv["test_precision_macro"]),
                         "CV macro recall (mean ± SD)": mean_sd(cv["test_recall_macro"]),
                         "train accuracy (mean of folds)": round(cv["train_accuracy"].mean(), 4),
                         "mean gap (accuracy)": round(cv["train_accuracy"].mean() - cv["test_accuracy"].mean(), 4),
                         "largest fold gap": round((cv["train_accuracy"] - cv["test_accuracy"]).max(), 4)})
default_summary = pd.DataFrame(summary_rows).set_index("model")
display(default_summary)
for name in MODEL_NAMES:
    cv = default_cv[name]
    print(f"{name:14s} accuracy = {cv['test_accuracy'].mean():.4f} +/- {cv['test_accuracy'].std():.4f} | "
          f"macro F1 = {cv['test_f1_macro'].mean():.4f} +/- {cv['test_f1_macro'].std():.4f}")
largest = default_summary["mean gap (accuracy)"].idxmax()
print(f"\nLargest train-validation gap: {largest} ({default_summary.loc[largest, 'mean gap (accuracy)']:.4f})")
""")

md(r"""
**About the SD.** The SD is computed from only **two** fold scores. With two values, SD (ddof = 0) is simply half their difference. It describes how different the two held-out seasons were, and it is **not** a confidence interval. Section 8 discusses this limitation.
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
for ax, name in zip(axes, MODEL_NAMES):
    part = per_fold[per_fold["model"] == name].melt(id_vars="fold", value_vars=["train accuracy", "validation accuracy"])
    sns.barplot(data=part, x="fold", y="value", hue="variable", palette=["#333333", MODEL_COLORS[name]], ax=ax)
    for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=8)
    ax.set_title(name); ax.set_xlabel(""); ax.set_ylabel("accuracy"); ax.set_ylim(0.90, 1.01)
    ax.legend(fontsize=7, loc="lower right")
fig.suptitle("Default models: training-season vs held-out-season accuracy per fold (gap = overfitting)", y=1.02)
plt.tight_layout(); plt.savefig(FIG / "A02_fold_gaps.png", dpi=120, bbox_inches="tight"); plt.show()
""")

md(r"""
### 5.3 Overfitting check with a complexity curve (Decision Tree)
Training accuracy of 1.000 alone does not prove overfitting. Overfitting is a *gap* that grows with model complexity. The Decision Tree is the only model whose validation score changes noticeably, so we vary its `max_depth` on the same season folds. This is a diagnostic only; tuning is done by GridSearchCV in Section 7.
""")

code(r"""
depth_rows = []
for depth in [1, 2, 3, 4, 5, 6, 8, 10, None]:
    cv = cross_validate(make_pipeline("Decision Tree", max_depth=depth), X_train, y_train, cv=season_cv,
                        scoring=SCORING, return_train_score=True)
    depth_rows.append({"max_depth": "None" if depth is None else depth,
                       "train macro F1": cv["train_f1_macro"].mean(), "validation macro F1": cv["test_f1_macro"].mean(),
                       "validation SD": cv["test_f1_macro"].std(),
                       "gap": cv["train_f1_macro"].mean() - cv["test_f1_macro"].mean()})
depth_curve = pd.DataFrame(depth_rows)
display(depth_curve.round(4).set_index("max_depth"))

fold_trees = [make_pipeline("Decision Tree").fit(X_train.iloc[tr], y_train.iloc[tr])[-1] for tr, _ in season_cv]
for label, tree in zip(FOLD_LABELS, fold_trees):
    print(f"Default tree of {label}: depth {tree.get_depth()}, {tree.get_n_leaves()} leaves")

fig, ax = plt.subplots(figsize=(9, 3.6))
x = depth_curve["max_depth"].astype(str)
ax.plot(x, depth_curve["train macro F1"], "o-", color="#333333", label="training seasons")
ax.errorbar(x, depth_curve["validation macro F1"], yerr=depth_curve["validation SD"], fmt="o-", color="#F5A623",
            capsize=4, label="held-out season (mean ± SD of 2 folds)")
ax.set(xlabel="max_depth", ylabel="macro F1", title="Decision Tree: complexity vs. season-CV macro F1")
ax.legend(loc="lower right"); plt.tight_layout(); plt.savefig(FIG / "A03_dt_complexity_curve.png", dpi=120); plt.show()
""")

md(r"""
### 5.4 Overfitting analysis per model
| Model | Train acc. | Season-CV acc. (mean ± SD) | Gap | Diagnosis |
|---|---|---|---|---|
| **KNN** | 1.000 | 0.9983 ± 0.0003 | 0.0017 | No meaningful overfitting. Training accuracy is 1.000 by construction, because each training lap finds itself among its neighbours. The small gap is caused by **2 laps** (Section 6), and the two seasons agree almost perfectly (SD 0.0003). |
| **Decision Tree** | 1.000 | 0.9794 ± 0.0206 | 0.0206 (fold 2: 0.0412) | **Variance, not excessive depth.** The complexity curve shows that depths 1–4 *underfit* badly: a tree of depth 2 has only 4 leaves for 6 circuits, so training F1 is only 0.40. Depth 5 is the first depth at which every training lap is classified correctly, and the default tree stops there by itself (depth 5, **6 leaves = one leaf per circuit**). Deeper limits change nothing. So the tree is already minimal and still loses 4 % on 2023. Its 5 thresholds were placed at the very edge of one season's data (Section 6), so the problem is the high variance of single split points. Limiting depth cannot fix this, but averaging many different trees can. |
| **Random Forest** | 1.000 | 1.0000 ± 0.0000 | 0.0000 | No measurable overfitting. Its 100 trees are grown on bootstrap samples and use different random feature subsets, so they put their thresholds on different features and positions. The fragile threshold of a single tree is outvoted. *Limitation:* a gap of 0 at the ceiling means "no overfitting that these folds can detect", not proof that none exists. |

**Bias–variance summary.** All three models have almost no bias on these features (training accuracy 1.000 is reached with very simple models). The differences between them are differences in **variance across seasons**: Decision Tree ≫ KNN > Random Forest.
""")

md(r"""
## 6 · Development error analysis (out-of-fold predictions)
The final test of the main notebook had no errors, so it could not show *where* the models struggle. The development folds can.

**Out-of-fold (OOF) predictions.** `cross_val_predict` with the season folds predicts every 2022–2023 lap exactly once, using a model that did **not** see that lap's season. That gives one honest prediction per lap: 1,231 predictions per model. We also list the errors on the 2024 validation season (models trained on 2022–2023).
""")

code(r"""
oof = {name: cross_val_predict(make_pipeline(name), X_train, y_train, cv=season_cv) for name in MODEL_NAMES}
oof_summary = pd.DataFrame([{"model": name, "OOF accuracy": accuracy_score(y_train, pred),
                             "OOF macro F1": f1_score(y_train, pred, average="macro"),
                             "OOF errors": int((pred != y_train).sum()), "laps": len(pred)}
                            for name, pred in oof.items()]).set_index("model")
display(oof_summary.round(4))

per_class = pd.DataFrame({name: pd.DataFrame(classification_report(y_train, pred, output_dict=True, zero_division=0))
                          .T.loc[CIRCUITS, "f1-score"] for name, pred in oof.items()})
print("Out-of-fold F1 per circuit:")
display(per_class.round(4).style.background_gradient(cmap="Reds_r", axis=None, vmin=0.9, vmax=1).format("{:.4f}"))
""")

code(r"""
for name, pred in oof.items():
    print(f"=== {name} — out-of-fold classification report (2022-2023, season folds) ===")
    print(classification_report(y_train, pred, digits=4, zero_division=0))
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, name in zip(axes, MODEL_NAMES):
    ConfusionMatrixDisplay(confusion_matrix(y_train, oof[name], labels=CIRCUITS), display_labels=CIRCUITS).plot(
        ax=ax, cmap="Reds", colorbar=False, xticks_rotation="vertical")
    ax.set_title(f"{name}\nOOF errors: {(oof[name] != y_train).sum()} of {len(y_train)}")
fig.suptitle("Out-of-fold confusion matrices (every 2022-2023 lap predicted by a model that never saw its season)", y=1.02)
plt.tight_layout(); plt.savefig(FIG / "A04_oof_confusion_matrices.png", dpi=120, bbox_inches="tight"); plt.show()
""")

code(r"""
lap_info = ["LapId", "Season", "SessionName", "Driver", "Team", "Circuit"]
oof_errors = pd.concat([train.loc[oof[n] != y_train, lap_info].assign(model=n, predicted=oof[n][oof[n] != y_train])
                        for n in MODEL_NAMES], ignore_index=True)
print(f"Out-of-fold errors (2022-2023): {len(oof_errors)}")
display(oof_errors)
print("Errors per (true circuit -> predicted circuit):")
display(oof_errors.groupby(["model", "Circuit", "predicted"]).size().rename("laps").to_frame())

valid_pred = {name: make_pipeline(name).fit(X_train, y_train).predict(X_valid) for name in MODEL_NAMES}
valid_errors = pd.concat([valid.loc[valid_pred[n] != y_valid, lap_info].assign(model=n, predicted=valid_pred[n][valid_pred[n] != y_valid])
                          for n in MODEL_NAMES], ignore_index=True)
print(f"\nErrors on the 2024 validation season (models trained on 2022-2023): {len(valid_errors)}")
display(valid_errors)
""")

md(r"""
**Why does the Decision Tree fail?** A single tree uses only a few thresholds. The tree of fold 2 (trained on 2022, validated on 2023) is printed below, followed by the decision path of its misclassified laps.
""")

code(r"""
tree_2 = fold_trees[1]
print(f"Decision Tree of {FOLD_LABELS[1]} (trained on {len(season_cv[1][0])} laps of 2022):\n")
print(export_text(tree_2, feature_names=FEATURES, decimals=1))

dt_wrong = train.index[(oof["Decision Tree"] != y_train) & train.index.isin(season_cv[1][1])]
node_ids = tree_2.decision_path(X_train.loc[dt_wrong].to_numpy())
last_split = []
for row, lap_idx in enumerate(dt_wrong):
    path = node_ids.indices[node_ids.indptr[row]:node_ids.indptr[row + 1]]
    for node in path[:-1]:
        f, thr = tree_2.tree_.feature[node], tree_2.tree_.threshold[node]
        last_split.append({"LapId": train.loc[lap_idx, "LapId"], "true": y_train[lap_idx],
                           "predicted": oof["Decision Tree"][lap_idx], "node": node, "feature": FEATURES[f],
                           "threshold": round(thr, 2), "lap value": round(X_train.loc[lap_idx, FEATURES[f]], 2),
                           "went": "left (<=)" if X_train.loc[lap_idx, FEATURES[f]] <= thr else "right (>)"})
paths = pd.DataFrame(last_split)
print(f"\nDecision paths of the {len(dt_wrong)} misclassified 2023 laps (fold 2), first two laps shown:")
display(paths[paths["LapId"].isin(paths["LapId"].unique()[:2])])
decisive = paths.groupby("LapId").tail(1)   # the last split before the (wrong) leaf
print("Last split before the wrong leaf, per misclassified lap:")
display(decisive.groupby(["true", "predicted", "feature", "threshold"]).size().rename("laps").to_frame())
""")

code(r"""
key = decisive.groupby(["feature", "threshold"]).size().idxmax()
key_feature, key_threshold = key
pair = decisive[(decisive["feature"] == key_feature)][["true", "predicted"]].iloc[0]
subset = train[train["Circuit"].isin([pair["true"], pair["predicted"]])]

fig, ax = plt.subplots(figsize=(10, 3.6))
sns.stripplot(data=subset, x=key_feature, y="Circuit", hue="Season", palette={2022: "#BBBBBB", 2023: "#E10600"},
              dodge=True, size=3, alpha=0.7, ax=ax, order=[pair["true"], pair["predicted"]])
ax.axvline(key_threshold, color="black", ls="--", lw=1.2, label=f"tree threshold {key_threshold}")
ax.set_title(f"Season shift on the decisive feature {key_feature}: the 2022 threshold does not fit all 2023 laps")
ax.legend(fontsize=8, loc="best"); plt.tight_layout()
plt.savefig(FIG / "A05_dt_error_season_shift.png", dpi=120); plt.show()

shift = train[train["Circuit"].isin([pair["true"], pair["predicted"]])].groupby(["Circuit", "Season"])[key_feature]
summary = shift.describe()[["count", "min", "50%", "max"]].rename(columns={"50%": "median"})
summary[f"share <= {key_threshold}"] = shift.apply(lambda v: (v <= key_threshold).mean())
display(summary.round(2))
""")

md(r"""
**Error-analysis findings.** 1. **Random Forest: no development errors.** It has 0 out-of-fold errors on 2022–2023 and 0 errors on 2024. Its error analysis is therefore empty on development data, just as on the 2025 test.
2. **KNN: 2 out-of-fold errors.** Both are Silverstone laps predicted as Bahrain (one from 2022 Practice 3, the fallback session for the wet 2022 qualifying, and one from 2023 qualifying). KNN makes no errors on 2024.
3. **Decision Tree: 21 out-of-fold errors, all in fold 2 (trained on 2022, predicting 2023).** 18 of them are **2023 Spa laps predicted as Suzuka**, from both 2023 Spa sessions. Spa recall drops to 0.847 and Suzuka precision to 0.894. The other 3 errors pass through the braking split `segment_36_braking_pct ≤ 5.14`.
4. **Root cause: a razor-thin threshold.** The 2022 tree separates Spa from Suzuka with `segment_30_mean_speed ≤ 285.25 km/h`, the mean speed at 58–60 % of the lap. In 2022 the slowest Spa lap had 285.29 km/h there and the fastest Suzuka lap 285.21 km/h, so the margin is only **0.08 km/h**. In 2023, Spa laps were about 5 km/h slower at this point (median 287.1 vs 292.5 km/h), and **35 %** of them fell below the threshold. Our data cannot identify the cause of this difference (car development, conditions or setup). It is a typical season shift, and a single learned threshold cannot absorb it.
5. **2024:** the only development-validation error of the three models is one Decision Tree lap (`2024_Monza_Qualifying_SAI_2`, Monza → Suzuka).
6. *Note:* the pooled out-of-fold accuracy (0.9829) differs from the mean of the two fold accuracies (0.9794) because the folds have different sizes (721 vs 510 laps). The pooled value weights every lap equally.

These findings explain the model ranking of the main notebook *with evidence*. The Random Forest is robust because it does not depend on any single threshold.
""")

md(r"""
## 7 · Complete GridSearchCV results
### 7.1 What was searched
Same grids, folds, scoring and `refit="f1_macro"` as the main notebook (Section 3.3). The grids are small on purpose. Each one varies the parameters that control the bias–variance trade-off of its model.
""")

code(r"""
model_defaults = default_params[default_params["step"] == "model"].set_index(["model", "parameter"])["default value"]
grid_overview = pd.DataFrame([{"model": n, "parameter": k.replace("model__", ""), "values searched": v,
                               "default": model_defaults[(n, k.replace("model__", ""))]}
                              for n, g in PARAM_GRIDS.items() for k, v in g.items()])
display(grid_overview.set_index(["model", "parameter"]))
for n, g in PARAM_GRIDS.items():
    print(f"{n}: {int(np.prod([len(v) for v in g.values()]))} candidates x {len(season_cv)} folds = "
          f"{int(np.prod([len(v) for v in g.values()])) * len(season_cv)} fits")
""")

md(r"""
### 7.2 Running the searches and showing every candidate
The tables list **all** candidates, sorted by rank. They show the two fold scores, mean, SD, training score and fit time.
""")

code(r"""
searches = {}
for name in MODEL_NAMES:
    start = time.perf_counter()
    searches[name] = GridSearchCV(make_pipeline(name), PARAM_GRIDS[name], cv=season_cv, scoring=SCORING,
                                  refit="f1_macro", n_jobs=1, return_train_score=True).fit(X_train, y_train)
    print(f"{name}: {len(searches[name].cv_results_['params'])} candidates in {time.perf_counter() - start:.1f} s")

def grid_table(search):
    res = pd.DataFrame(search.cv_results_)
    params = pd.DataFrame(list(res["params"]), dtype=object).rename(columns=lambda c: c.replace("model__", ""))  # keeps None as None
    scores = res[["split0_test_f1_macro", "split1_test_f1_macro", "mean_test_f1_macro", "std_test_f1_macro",
                  "mean_train_f1_macro", "mean_test_accuracy", "mean_fit_time", "rank_test_f1_macro"]]
    scores.columns = [f"F1 {FOLD_LABELS[0]}", f"F1 {FOLD_LABELS[1]}", "mean CV F1", "SD CV F1", "mean train F1",
                      "mean CV accuracy", "fit s", "rank"]
    return pd.concat([params, scores], axis=1).sort_values(["rank", "fit s"])

grid_tables = {name: grid_table(s) for name, s in searches.items()}

# Cross-check with the evidence files of docs/ACADEMIC_REVIEW.md (same code, separate run)
for name in MODEL_NAMES:
    saved = pd.read_csv(OUT / f"grid_{name.lower().replace(' ', '_')}.csv")
    assert np.allclose(saved["mean_test_f1_macro"], searches[name].cv_results_["mean_test_f1_macro"])
print("✅ every candidate score is identical to results/academic_review/grid_*.csv")
""")

code(r"""
print("KNN — all 24 candidates")
display(grid_tables["KNN"].round(4).style.hide(axis="index").background_gradient(subset=["mean CV F1"], cmap="Reds"))
""")

code(r"""
print("Decision Tree — all 32 candidates")
display(grid_tables["Decision Tree"].round(4).style.hide(axis="index").background_gradient(subset=["mean CV F1"], cmap="Oranges"))
""")

code(r"""
print("Random Forest — all 32 candidates")
display(grid_tables["Random Forest"].round(4).style.hide(axis="index"))
""")

md(r"""
### 7.3 Effect of each hyperparameter
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
knn = grid_tables["KNN"]
sns.lineplot(data=knn.astype({"n_neighbors": int}), x="n_neighbors", y="mean CV F1", hue="metric", style="weights", markers=True, ax=axes[0],
             palette=["#2E86DE", "#E10600"])
axes[0].set_title("KNN: season-CV macro F1 vs k"); axes[0].set_xticks(PARAM_GRIDS["KNN"]["model__n_neighbors"])

dt = grid_tables["Decision Tree"].assign(max_depth=lambda d: d["max_depth"].map(lambda v: "None" if v is None else str(v)))
sns.pointplot(data=dt, x="max_depth", y="mean CV F1", hue="criterion", order=["5", "10", "20", "None"],
              palette=["#F5A623", "#333333"], errorbar=("pi", 100), capsize=0.1, ax=axes[1])
axes[1].set_title("Decision Tree: season-CV macro F1 (every split/leaf setting gives the same value)")
plt.tight_layout(); plt.savefig(FIG / "A06_grid_parameter_effects.png", dpi=120); plt.show()

rf = grid_tables["Random Forest"]
print(f"Random Forest: mean CV F1 of all {len(rf)} candidates: min {rf['mean CV F1'].min():.4f}, max {rf['mean CV F1'].max():.4f} "
      "-> no parameter has a measurable effect on these folds (no plot needed).")
""")

md(r"""
### 7.4 Best parameters, ties, and where the default ranks
""")

code(r"""
DEFAULT_CANDIDATE = {   # the default settings expressed as a grid candidate (minkowski p=2 == euclidean)
    "KNN": {"metric": "euclidean", "n_neighbors": 5, "weights": "uniform"},
    "Decision Tree": {"criterion": "gini", "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1},
    "Random Forest": {"n_estimators": 100, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt"},
}
best_rows = []
for name in MODEL_NAMES:
    res = pd.DataFrame(searches[name].cv_results_)
    params = res["params"].apply(lambda p: {k.replace("model__", ""): v for k, v in p.items()})
    d = params.apply(lambda p: p == DEFAULT_CANDIDATE[name]).to_numpy().nonzero()[0][0]
    b = searches[name].best_index_
    best_rows.append({"model": name, "candidates": len(res),
                      "best params (refit choice)": str(params[b]),
                      "best mean CV F1": mean_sd([res.loc[b, "split0_test_f1_macro"], res.loc[b, "split1_test_f1_macro"]]),
                      "candidates tied at best": int((res["rank_test_f1_macro"] == 1).sum()),
                      "default mean CV F1": mean_sd([res.loc[d, "split0_test_f1_macro"], res.loc[d, "split1_test_f1_macro"]]),
                      "default rank": int(res.loc[d, "rank_test_f1_macro"]),
                      "worst candidate F1": round(res["mean_test_f1_macro"].min(), 4)})
best_table = pd.DataFrame(best_rows).set_index("model")
display(best_table)
""")

md(r"""
**How GridSearchCV picks among ties.** When several candidates share the best mean score, `GridSearchCV` keeps the **first one in grid order**. For KNN, the reported best (k = 15) is therefore one of many equally good settings, not a uniquely superior one. This is why the main notebook's selection rule prefers the default version when scores tie.
""")

md(r"""
### 7.5 Default vs tuned (Task 3 comparison table)
Each tuned model is refitted with its best parameters on 2022–2023 and checked on 2024, exactly like the main notebook (Section 3.4).
""")

code(r"""
def complexity(pipeline):
    model = pipeline.named_steps["model"]
    if isinstance(model, KNeighborsClassifier):
        return f"stores {model.n_samples_fit_} laps"
    if isinstance(model, DecisionTreeClassifier):
        return f"depth {model.get_depth()}, {model.get_n_leaves()} leaves"
    return f"{len(model.estimators_)} trees, {sum(t.tree_.node_count for t in model.estimators_):,} nodes"

dvt_rows = []
for name in MODEL_NAMES:
    best = {k.replace("model__", ""): v for k, v in searches[name].best_params_.items()}
    b = searches[name].best_index_
    res = searches[name].cv_results_
    for stage, params in [("Default", {}), ("Tuned", best)]:
        start = time.perf_counter(); fitted = make_pipeline(name, **params).fit(X_train, y_train); fit_s = time.perf_counter() - start
        pred = fitted.predict(X_valid)
        if stage == "Default":
            cv_acc, cv_f1 = default_cv[name]["test_accuracy"], default_cv[name]["test_f1_macro"]
        else:
            cv_acc = [res["split0_test_accuracy"][b], res["split1_test_accuracy"][b]]
            cv_f1 = [res["split0_test_f1_macro"][b], res["split1_test_f1_macro"][b]]
        dvt_rows.append({"model": name, "stage": stage, "parameters": "defaults" if stage == "Default" else str(best),
                         "train accuracy": accuracy_score(y_train, fitted.predict(X_train)),
                         "CV accuracy (mean ± SD)": mean_sd(cv_acc), "CV macro F1 (mean ± SD)": mean_sd(cv_f1),
                         "CV macro F1": float(np.mean(cv_f1)),
                         "2024 accuracy": accuracy_score(y_valid, pred), "2024 macro F1": f1_score(y_valid, pred, average="macro"),
                         "2024 errors": int((pred != y_valid).sum()), "fit seconds": fit_s, "complexity": complexity(fitted)})
default_vs_tuned = pd.DataFrame(dvt_rows)
display(default_vs_tuned.drop(columns="CV macro F1").set_index(["model", "stage"]).round(4))

# Cross-check with the main notebook's saved comparison (development metrics only)
main_comparison = pd.read_csv(ROOT / "results" / "model_comparison.csv").set_index(["model", "stage"])
check = default_vs_tuned.set_index(["model", "stage"])
assert np.allclose(check["2024 macro F1"], main_comparison.loc[check.index, "2024 macro F1"])
assert np.allclose(check["CV macro F1"], main_comparison.loc[check.index, "CV macro F1"])
print("✅ 2024 macro F1 and CV macro F1 identical to results/model_comparison.csv (main notebook)")
""")

code(r"""
plot_df = default_vs_tuned.melt(id_vars=["model", "stage"], value_vars=["CV macro F1", "2024 macro F1"])
g = sns.catplot(data=plot_df, x="model", y="value", hue="stage", col="variable", kind="bar",
                palette=["#555555", "#E10600"], height=3.6, aspect=1.25)
for ax in g.axes.ravel():
    ax.set_ylim(0.95, 1.004)
    for c in ax.containers: ax.bar_label(c, fmt="%.4f", fontsize=8)
g.figure.suptitle("Default vs tuned — development data only (season CV on 2022-23, validation 2024)", y=1.04)
plt.savefig(FIG / "A07_default_vs_tuned.png", dpi=120, bbox_inches="tight"); plt.show()
""")

md(r"""
**Interpretation.** * **KNN:** only the **distance metric** matters. All 12 Manhattan candidates reach 1.000. Euclidean candidates need k = 15 to reach 1.000 (k = 1–11: 0.9968–0.9989). The default (Euclidean, k = 5, uniform) ranks 17th of 24 with 0.9982, because one lap per fold is wrong. GridSearchCV reports `euclidean, k = 15, uniform` only because it is the **first** of 14 tied candidates in grid order. Tuning improves season CV from 0.9982 to 1.000, while the 2024 score stays 1.000 for both versions.
* **Decision Tree:** only the **criterion** matters. All 16 entropy candidates tie at 0.9883 and all 16 gini candidates at 0.9694. `max_depth`, `min_samples_split` and `min_samples_leaf` never bind, because the tree has just 6 leaves with many laps each. Entropy fixes the 2023 fold (1.000) but **breaks the 2022 fold** (0.9767): the two folds disagree. On the 2024 validation season the tuned tree is **worse** than the default (4 errors vs 1, macro F1 0.9936 vs 0.9977). The best CV result did not carry over to the next season. This is direct evidence that 2-fold tuning is noisy.
* **Random Forest:** all 32 candidates score 1.000 on both folds, so tuning has nothing to optimise. The reported "best" parameters are exactly the defaults, and the tuned forest is identical to the default one (same 1,228 nodes).
* **Consistency with the main notebook:** all CV and 2024 values above are identical to `results/model_comparison.csv`. The selection there, *Random Forest (Default)* chosen by the fixed tie-break rule, is reproduced and does not change.
""")

md(r"""
## 8 · Limitations of 2-fold season tuning and of the generalisation estimates
The main notebook's model choice rests on 2-fold season CV plus one 2024 validation season. Its limits must be stated clearly:

1. **Two numbers per estimate.** Every CV mean is the average of only two fold scores, and the "SD" is half their difference. It shows how different 2022 and 2023 were, not how uncertain the estimate is. No meaningful confidence interval or significance test can be computed from two values.
2. **Ceiling effect and ties.** 14 of 24 KNN candidates, 16 of 32 Decision Tree candidates and all 32 Random Forest candidates share the best score. When most candidates tie, GridSearchCV's "best parameters" are simply the first tied candidate in grid order. The choice is then made by the pre-defined tie-break rule, not by evidence of superiority.
3. **Folds disagree.** For the Decision Tree, the criterion that fixes one season breaks the other (Section 7.5), and 2024 contradicted the CV winner. With two folds, a tuning result can depend on which kind of season shift happens to appear.
4. **Small, unequal training folds.** Each fold model is trained on a *single* season (510 or 721 laps). The final model is trained on 1,899 laps from three seasons, so fold scores describe a weaker model than the one finally used.
5. **Laps are not independent.** Laps of the same driver and session are very similar. The real number of independent "situations" per fold is about 7 sessions, not 500–700 laps. This is the same clustering issue the main notebook discusses for the test confidence bounds (Section 3.6.1).
6. **2024 was used for selection.** The 2024 scores of the *selected* model are therefore slightly optimistic. The only unbiased estimate is the single 2025 test in the main notebook, and this appendix deliberately adds nothing to it.
7. **What would be better (future work):** more seasons, giving more season folds and repeated leave-one-season-out validation. Nested CV would also help, as would harder validation cases (other circuits, wet or incomplete laps) that move the scores away from the ceiling so that models and settings can actually be ranked.

**Why it is still acceptable here.** The decision did not depend on small differences. The Random Forest was perfect on *every* fold, every grid candidate and 2024, and the default was chosen by a rule fixed before tuning. The noisy tuning results (KNN, Decision Tree) did not affect the final choice.
""")

md(r"""
## 9 · Exploratory comparison: Logistic Regression and SVM (not candidates)
**Status: exploratory only.** The course requires KNN, Decision Tree and Random Forest. The final model was locked and tested in the main notebook, so it cannot be re-chosen now: choosing after seeing the test result would be test-guided selection. Nothing in this section changes the model, the GUI or any conclusion of the main notebook. It answers one review question: *the Circuit DNA features are so informative that even a linear model is perfect on development data. Why, and what does that mean?*

Both models get a `StandardScaler`, because they are sensitive to feature scale, just like KNN.
""")

code(r"""
def make_exploratory(model_name, **params):
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if model_name == "Logistic Regression":
        steps += [("model", LogisticRegression(max_iter=5000, **params))]
    elif model_name == "SVM (RBF)":
        steps += [("model", SVC(kernel="rbf", random_state=SEED, **params))]
    else:  # "SVM (linear)"
        steps += [("model", SVC(kernel="linear", random_state=SEED, **params))]
    return Pipeline(steps)

EXPLORATORY = ["Logistic Regression", "SVM (RBF)", "SVM (linear)"]
def build(name, **params):
    return make_pipeline(name, **params) if name in MODEL_NAMES else make_exploratory(name, **params)

explore_rows = []
for name in MODEL_NAMES + EXPLORATORY:
    cv = default_cv[name] if name in default_cv else cross_validate(build(name), X_train, y_train, cv=season_cv,
                                                                    scoring=SCORING, return_train_score=True)
    fitted = build(name).fit(X_train, y_train)
    pred = fitted.predict(X_valid)
    explore_rows.append({"model": name, "role": "required" if name in MODEL_NAMES else "exploratory",
                         "fold 1 F1": cv["test_f1_macro"][0], "fold 2 F1": cv["test_f1_macro"][1],
                         "CV macro F1 (mean ± SD)": mean_sd(cv["test_f1_macro"]),
                         "train accuracy": accuracy_score(y_train, fitted.predict(X_train)),
                         "2024 accuracy": accuracy_score(y_valid, pred), "2024 macro F1": f1_score(y_valid, pred, average="macro"),
                         "2024 errors": int((pred != y_valid).sum())})
explore_table = pd.DataFrame(explore_rows).set_index("model")
display(explore_table.round(4))
""")

md(r"""
### 9.1 Is the perfect linear result caused by the Circuit DNA features?
If the segment features make the six circuits **linearly separable**, then Logistic Regression should be perfect with them and clearly worse with only the 23 whole-lap statistics. We use the same laps, folds and 2024 validation, and change only the feature set.
""")

code(r"""
representations = {"Statistical (23)": STAT_FEATURES, "Segments N=50 (250)": SEG_FEATURES, "Combined (273)": FEATURES}
rep_rows = []
for rep, cols in representations.items():
    for name in ["Logistic Regression", "Random Forest", "Decision Tree"]:
        cv = cross_validate(build(name), train[cols], y_train, cv=season_cv, scoring=SCORING)
        pred = build(name).fit(train[cols], y_train).predict(valid[cols])
        rep_rows.append({"features": rep, "model": name, "CV macro F1 (mean ± SD)": mean_sd(cv["test_f1_macro"]),
                         "CV macro F1": cv["test_f1_macro"].mean(), "2024 macro F1": f1_score(y_valid, pred, average="macro"),
                         "2024 errors": int((pred != y_valid).sum())})
rep_table = pd.DataFrame(rep_rows)
display(rep_table.drop(columns="CV macro F1").set_index(["features", "model"]).round(4))

fig, ax = plt.subplots(figsize=(10, 3.6))
sns.barplot(data=rep_table, x="features", y="2024 macro F1", hue="model",
            palette=[MODEL_COLORS[m] for m in ["Logistic Regression", "Random Forest", "Decision Tree"]], ax=ax)
for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=8)
ax.set_ylim(0.8, 1.01); ax.set_title("A linear model becomes perfect only when the Circuit DNA segments are added (2024 validation)")
ax.legend(fontsize=8, loc="lower right"); plt.tight_layout()
plt.savefig(FIG / "A08_lr_feature_representation.png", dpi=120); plt.show()
""")

md(r"""
### 9.2 How robust is the linear separation? (regularisation and SVM kernel width)
If the classes are far apart, Logistic Regression should stay perfect even under **very strong regularisation** (small `C` = simpler, flatter boundary). An RBF-SVM with a **small `gamma`** behaves almost linearly, while a large `gamma` gives very local, wiggly boundaries.
""")

code(r"""
lr_search = GridSearchCV(make_exploratory("Logistic Regression"), {"model__C": [0.0001, 0.001, 0.01, 0.1, 1, 10]},
                         cv=season_cv, scoring="f1_macro", return_train_score=True).fit(X_train, y_train)
lr_grid = pd.DataFrame(lr_search.cv_results_)[["param_model__C", "split0_test_score", "split1_test_score",
                                                "mean_test_score", "mean_train_score"]]
print("Logistic Regression — season-CV macro F1 for each C:")
display(lr_grid.rename(columns=lambda c: c.replace("param_model__", "").replace("_score", " F1")).round(4))

svm_search = GridSearchCV(make_exploratory("SVM (RBF)"), {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 1e-3, 1e-4]},
                          cv=season_cv, scoring="f1_macro", return_train_score=True).fit(X_train, y_train)
svm_grid = pd.DataFrame(svm_search.cv_results_)
svm_grid["gamma"] = svm_grid["param_model__gamma"].astype(str).replace({"scale": f"scale (≈{1 / (len(FEATURES) * X_train.pipe(lambda x: StandardScaler().fit_transform(x)).var()):.4f})"})
svm_heat = svm_grid.pivot(index="gamma", columns="param_model__C", values="mean_test_score")
display(svm_heat.round(4))

fig, ax = plt.subplots(figsize=(6.5, 3.2))
sns.heatmap(svm_heat, annot=True, fmt=".4f", cmap="Reds", vmin=0.95, vmax=1, ax=ax, cbar_kws={"label": "season-CV macro F1"})
ax.set(xlabel="C", ylabel="gamma", title="RBF-SVM: smoother kernels (small gamma) reach 1.000")
plt.tight_layout(); plt.savefig(FIG / "A09_svm_c_gamma.png", dpi=120); plt.show()
""")

md(r"""
### 9.3 How large are the margins?
A model can be correct but barely. For every 2024 lap we compute the predicted probability of the chosen circuit. We compare Logistic Regression with the Random Forest (same training data, 2022–2023).
""")

code(r"""
conf_rows = []
for name in ["Logistic Regression", "Random Forest", "KNN"]:
    fitted = build(name).fit(X_train, y_train)
    proba = fitted.predict_proba(X_valid)
    top2 = np.sort(proba, axis=1)[:, -2:]
    conf_rows.append(pd.DataFrame({"model": name, "top probability": top2[:, 1], "margin to 2nd circuit": top2[:, 1] - top2[:, 0]}))
conf = pd.concat(conf_rows, ignore_index=True)
display(conf.groupby("model").describe(percentiles=[0.01, 0.05, 0.5]).T.round(3))

fig, ax = plt.subplots(figsize=(9, 3.4))
sns.histplot(data=conf, x="margin to 2nd circuit", hue="model", bins=40, element="step", stat="percent", common_norm=False,
             palette=[MODEL_COLORS[m] for m in ["Logistic Regression", "Random Forest", "KNN"]], ax=ax)
ax.set_title("2024 validation laps: probability margin between the chosen and the second circuit")
plt.tight_layout(); plt.savefig(FIG / "A10_probability_margins.png", dpi=120); plt.show()
""")

md(r"""
### 9.4 What does the linear model look at?
Logistic Regression learns one weight per feature and circuit, on standardised features. The largest positive weights show which lap positions are typical for each circuit.
""")

code(r"""
lr = make_exploratory("Logistic Regression").fit(X_train, y_train)
coef = pd.DataFrame(lr[-1].coef_, index=lr[-1].classes_, columns=FEATURES)
top = pd.DataFrame({c: coef.loc[c].sort_values(ascending=False).head(5).index.tolist() for c in CIRCUITS})
top.index = [f"#{i}" for i in range(1, 6)]
print("Five largest positive LR weights per circuit (standardised features):")
display(top)
block = {"mean_speed": "speed", "mean_rpm": "rpm", "mean_throttle": "throttle", "braking_pct": "braking", "mean_gear": "gear"}
share = coef.abs().T.assign(group=[("statistic" if f in STAT_FEATURES else block[f.split("_", 2)[2]]) for f in FEATURES]).groupby("group").sum()
display((share / share.sum()).round(3).T.style.format("{:.1%}").background_gradient(cmap="Greens", axis=1))
""")

md(r"""
### 9.5 Is the lower runtime meaningful?
Runtimes are measured as the **median of 7 repeats** on this computer. We compare them with the work the app must do anyway for one uploaded lap: feature extraction from raw telemetry. Extraction is timed on 30 real development laps of one 2024 session.
""")

code(r"""
def median_time(fn, repeats=7):
    times = []
    for _ in range(repeats):
        start = time.perf_counter(); fn(); times.append(time.perf_counter() - start)
    return float(np.median(times))

one_lap = X_valid.iloc[[0]]
runtime_rows = []
for name in MODEL_NAMES + ["Logistic Regression", "SVM (RBF)"]:
    fitted = build(name).fit(X_train, y_train)
    runtime_rows.append({"model": name,
                         "fit on 1,231 laps (s)": median_time(lambda: build(name).fit(X_train, y_train)),
                         "predict 668 laps, per lap (ms)": median_time(lambda: fitted.predict(X_valid)) / len(X_valid) * 1000,
                         "predict ONE lap (ms)": median_time(lambda: fitted.predict(one_lap), repeats=25) * 1000})
    if name == "Random Forest":   # same forest settings, prediction on one thread (explains the start-up cost)
        single = clone(fitted).set_params(model__n_jobs=1).fit(X_train, y_train)
        runtime_rows.append({"model": "Random Forest (n_jobs=1)",
                             "fit on 1,231 laps (s)": median_time(lambda: clone(single).fit(X_train, y_train)),
                             "predict 668 laps, per lap (ms)": median_time(lambda: single.predict(X_valid)) / len(X_valid) * 1000,
                             "predict ONE lap (ms)": median_time(lambda: single.predict(one_lap), repeats=25) * 1000})
runtime = pd.DataFrame(runtime_rows).set_index("model")

session = sorted(valid["SessionId"].unique())[0]
telemetry = load_raw_telemetry([session])
lap_ids = valid.loc[valid["SessionId"] == session, "LapId"].head(30).tolist()
laps = [telemetry[telemetry["LapId"] == lid] for lid in lap_ids]
stored = valid.set_index("LapId").loc[lap_ids, FEATURES].to_numpy()
assert np.allclose(pd.concat([extract_features(lap, FEATURE_CONFIG) for lap in laps])[FEATURES].to_numpy(), stored)
print(f"✅ re-extracted features of {len(laps)} laps are identical to the stored feature table")
extract_ms = median_time(lambda: [extract_features(lap, FEATURE_CONFIG) for lap in laps], repeats=3) / len(laps) * 1000
print(f"Feature extraction from raw telemetry: {extract_ms:.1f} ms per lap (median, 30 laps of {session})")
runtime["predict ONE lap + extraction (ms)"] = runtime["predict ONE lap (ms)"] + extract_ms
display(runtime.round(3))
""")

md(r"""
### 9.6 What the exploratory comparison means
**1 — Why is Logistic Regression perfect?** Because the **Circuit DNA representation makes the six circuits linearly separable.**
* With only the 23 whole-lap statistics, Logistic Regression makes **6 errors** on 2024 (macro F1 0.9910, CV 0.9896 ± 0.0053). With the 250 segment features it makes **0** (CV 1.000 on both folds). The jump comes from the representation, not from the algorithm.
* The separation has a **wide margin**. LR stays perfect for every `C` from 10 down to 0.0001, which is a very strong penalty that keeps the weights small. On 2024 its smallest top-class probability is 0.995. A linear SVM is also perfect.
* LR acts like a **template matcher**. Its largest weights sit on *where* each circuit brakes or is fast. Examples: Bahrain `segment_38_braking_pct`, Monza `segment_18_braking_pct` and `segment_30_mean_speed`, Silverstone `segment_09_braking_pct`, Spa `segment_49_braking_pct`; Monaco uses `low_speed_pct` and `gear_1_pct`. The weight is spread over all five signals (about 15–24 % each), while the 23 statistics carry only 5–12 %. A weighted sum over the whole lap is therefore enough. Every circuit has a unique ordered pattern of straights and braking zones.

**2 — Do simpler decision boundaries benefit from these features?** Yes, and the results show a consistent pattern:
* every model with a **smooth or global** boundary is perfect on development data: LR, linear SVM, KNN with Manhattan distance or a large k, RBF-SVM with a small `gamma` (1e-4) and the Random Forest, which averages many trees;
* models with **local or brittle** boundaries make errors: the single Decision Tree (5 axis-aligned thresholds, 21 OOF errors) and the RBF-SVM with the default `gamma ≈ 0.0037` (4 errors on 2024), whose kernel is more local. Making the RBF kernel smoother removes the errors (1.000). Making it smoother *and* strongly regularised (C = 0.1, gamma = 1e-4) underfits completely (0.19).
* So the class structure is a **global, whole-lap pattern**. Models that combine many features at once generalise across seasons. A model that relies on a few single thresholds does not.

**3 — Is the lower runtime meaningful?** **No, not for this application.**
* LR fits in under 0.1 s versus about 0.3 s for the Random Forest, and batch prediction costs hundredths of a millisecond per lap for every model.
* For one uploaded lap, the Random Forest's prediction time is mostly thread start-up (`n_jobs=-1`). With one thread it is clearly faster (see the table; exact timings vary between runs). Feature extraction alone takes about 17–20 ms per lap. Every model answers in **well under 0.1 s** in total, which a user cannot notice.
* Runtime would matter only for millions of laps or very small devices. It is not a sensible reason to change the model here.

**4 — What this means for the project.**
* **No change to the final model.** LR and RF are tied at the ceiling on development data, so these results cannot rank them. Choosing now, after the 2025 test was seen, would be test-guided selection, which is not allowed. The course also requires KNN, Decision Tree and Random Forest. The locked Random Forest additionally provides exact TreeSHAP explanations, which the app uses.
* **Caution about confidence.** LR's probabilities are extreme (≥ 0.995 on every 2024 lap). The forest's are more moderate (minimum 0.86). Very high confidence is a risk for laps that do not belong to any of the six circuits, for which every model must still output one of the six. That case was not tested here.
* **For the report:** the exploratory result strengthens the main conclusion. The main contribution of TRACK DNA is the **Circuit DNA representation**, and a well-designed feature representation can make even a linear model sufficient.
""")

md(r"""
### 9.7 Saving the appendix tables
The tables above are saved as CSV files in `results/academic_review/appendix_*.csv`. The TRACK DNA application displays these saved files and does not recompute the experiments. All of them come from development data (2022–2024).
""")

code(r"""
def to_frame_mean_sd(table):
    return table.reset_index() if table.index.name or isinstance(table.index, pd.MultiIndex) else table

saved_tables = {
    "appendix_cv_schemes": scheme_table,
    "appendix_default_summary": default_summary.reset_index(),
    "appendix_dt_depth_curve": depth_curve,
    "appendix_oof_summary": oof_summary.reset_index(),
    "appendix_oof_per_class_f1": per_class.rename_axis("Circuit").reset_index(),
    "appendix_oof_errors": oof_errors,
    "appendix_valid_2024_errors": valid_errors,
    "appendix_dt_error_paths": paths,
    "appendix_dt_threshold_shift": summary.reset_index(),
    "appendix_grid_best": best_table.reset_index(),
    "appendix_default_vs_tuned": default_vs_tuned,
    "appendix_exploratory_models": explore_table.reset_index(),
    "appendix_lr_feature_representation": rep_table,
    "appendix_lr_c_grid": lr_grid.rename(columns=lambda c: c.replace("param_model__", "")),
    "appendix_svm_grid": svm_grid[["param_model__C", "gamma", "split0_test_score", "split1_test_score", "mean_test_score", "mean_train_score"]]
                         .rename(columns={"param_model__C": "C"}),
    "appendix_probability_margins": conf.groupby("model").describe(percentiles=[0.01, 0.05, 0.5]).stack(level=0, future_stack=True).reset_index(),
    "appendix_lr_top_weights": top.rename_axis("rank").reset_index(),
    "appendix_lr_weight_share": (share / share.sum()).T.rename_axis("Circuit").reset_index(),
    "appendix_runtime": runtime.reset_index(),
    "appendix_fold_definition": fold_table.reset_index(),
}
for name in MODEL_NAMES:
    saved_tables[f"appendix_oof_confusion_{name.lower().replace(' ', '_')}"] = (
        pd.DataFrame(confusion_matrix(y_train, oof[name], labels=CIRCUITS), index=CIRCUITS, columns=CIRCUITS)
        .rename_axis("true").reset_index())
for name, table in saved_tables.items():
    table.to_csv(OUT / f"{name}.csv", index=False)
with open(OUT / "appendix_threshold_case.json", "w") as handle:
    json.dump({"feature": key_feature, "threshold": float(key_threshold), "true": pair["true"],
               "predicted": pair["predicted"], "fold": FOLD_LABELS[1]}, handle, indent=2)
print(f"Saved {len(saved_tables)} tables + appendix_threshold_case.json to results/academic_review/")
""")

md(r"""
## 10 · Conclusions of the appendix
1. **All seven academic items are now shown with executed code and output, using development data only.**

| # | Item | Evidence in this notebook |
|---|---|---|
| 1 | Default hyperparameters | Section 3: full `get_params()` table for every model and preprocessing step |
| 2 | Added / Changed / Removed table | Section 2: 29 entries with reasons, plus automatic checks and the with/without comparison |
| 3 | Individual fold scores and fold definitions | Section 4.1 (seasons, laps, sessions, drivers, circuits per fold; `results/academic_review/cv_fold_assignment.csv`) and Section 5.1 |
| 4 | Mean ± SD of accuracy and macro F1 | Section 5.2 |
| 5 | Train–validation gaps and overfitting analysis | Sections 5.1–5.4, including the Decision Tree complexity curve |
| 6 | Development error analysis | Section 6: out-of-fold predictions, classification reports, confusion matrices, error lists and the decision path |
| 7 | Complete GridSearchCV results and default vs tuned | Section 7: all 88 candidates, parameter effects, ranks of the defaults, comparison table |

2. **The earlier results are reproduced exactly.** Per-fold scores, every grid candidate, and the CV and 2024 values of the main notebook are identical (automatic checks ✅).
3. **The model choice is explained, not changed.** The Random Forest is the only required model with zero development errors. The Decision Tree fails because of one fragile threshold under a season shift. Tuning mostly reshuffles ties at the ceiling.
4. **Season folds are the right but limited choice.** They are stricter and more realistic than random folds, which would overstate the Decision Tree by about 2 points. With only two folds, however, they cannot provide precise uncertainty estimates.
5. **The exploratory LR/SVM results support the main claim.** The engineered Circuit DNA features make the problem almost linearly separable. This is a property of the representation, not a reason to replace the locked model.

The last cell checks that the locked model and every final-evaluation artifact are unchanged, and that only seasons 2022–2024 were used.
""")

code(r"""
state_after = {p: file_state(p) for p in PROTECTED}
unchanged = all(state_after[p] == state_before[p] for p in PROTECTED)
for p in PROTECTED:
    print(("✅ unchanged  " if state_after[p] == state_before[p] else "❌ CHANGED    ") + p)
assert unchanged, "a protected file changed"
print("\nSeasons used in this appendix:", sorted(dev["Season"].unique().tolist()), "| test partition present:", "test" in set(dev["Partition"]))
""")
