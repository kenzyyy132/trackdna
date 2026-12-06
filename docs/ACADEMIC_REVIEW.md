# TRACK DNA — Academic Review against our previous tasks

**Date:** 2026-12-05 · **Updated:** 2026-12-05, after the Academic Appendix was added (Section 9) · **Purpose:** an accurate picture of what the ML implementation actually contains, compared with the techniques of our earlier course tasks and the official requirements, before any further change.

**Rules followed in this review:**
- The locked model was **not** changed or retrained.
- The 2025 test results were **not** used to select or tune anything.
- The GUI was not touched.
- A status is "Correct" only when there is code **and** an executed output.

## 0. Sources compared

| Requested file | Found? | Used instead |
|---|---|---|
| `task_2_machine.ipynb` | **Not found** in the project, Downloads, Desktop, Documents, OneDrive or the likely D:\ folders | `References/ML_2_FINAL (1).ipynb`: "ML Task 2 — Feature Engineering & Data Preprocessing" (burnout dataset) |
| `task_3(2).ipynb` | **Not found** | `References/task_3.ipynb`: "Task 3: Model Research, Validation & Comparison" (letter recognition) |
| `ML_Project_Requirements_Final.pdf` | ✔ `References/` | — |

**Caveat.** `task_3.ipynb` loads artifacts of a *letter-recognition* Task 2 (`task2_artifacts/preparation.joblib`, `project_features.py`, "five grouped stratified training folds from feature validation (seed 43)", a "box-area" feature decision). That Task 2 is **not** the burnout `ML_2_FINAL` notebook, and it is not available. Its techniques are only known through what Task 3 reuses. If `task_2_machine.ipynb` is that notebook, please copy it into `References/` and this review can be extended.

**Evidence used:**
- the executed notebook `notebooks/TRACK_DNA.ipynb` (outputs quoted verbatim);
- the saved files in `results/`;
- a new **development-data-only** script, `src/academic_review_cv.py`. It recomputes the CV details the notebook summarises but does not print, using identical pipelines, grids and folds; 2025 rows are removed first. Outputs are in `results/academic_review/`.

**Status key:**
- **Correct**: implemented, executed, appropriate;
- **Incomplete**: implemented, but a part shown in our earlier tasks or required by the PDF is missing or only summarised;
- **Missing**: not implemented;
- **N/A (justified)**: not applicable to this data, with the reason given.

---

## 1. Summary

| Status | At review (before the appendix) | **Now (after the Academic Appendix)** |
|---|---|---|
| Correct | 45 | **52** |
| Incomplete | 5 (rows 19, 37, 38, 40, 43) | **0** |
| Missing | 2 (rows 32, 34) | **0** |
| N/A (justified) | 4 (rows 23, 54, 55, 56) | 4 (rows 23, 54, 55, 56) |
| **Total** | **56** | **56** |

**Count reconciliation.** The table has **56** items. A first draft had 57 rows, but one of them (a second "encoding" row) duplicated row 23 and was removed. The N/A rows kept the numbers 55–57, which left a gap at 54. An earlier progress note therefore said "57 items". The N/A rows are now renumbered 54–56, so the items are numbered 1–56 without a gap, and every status count adds up to 56.

*The rest of this section describes the state at review time. Section 9 describes what the appendix added.*

The core methodology is in place and executed: leakage-safe features, season-aware split, pipelines, three models, defaults → GridSearchCV → selection, the full metric set, SHAP, and save/reload.

**The real gaps** are mostly about *showing* evidence the way our Task 3 did:
- default hyperparameters not displayed;
- per-fold scores not printed;
- full GridSearchCV tables not saved;
- no explicit train−CV gap column;
- no Task 2-style feature change log;
- no validation-stage confusion matrix or prediction analysis.

**Methodological weaknesses:**
- only 2 CV folds;
- the validation scores sit at the ceiling (1.000), so the data cannot rank the best models;
- an exploratory, simpler Logistic Regression reaches the same development scores (Section 6).

---

## 2. Comparison table

NB = `notebooks/TRACK_DNA.ipynb`, cited by notebook section; the cell index is given where useful.

### 2.1 Dataset inspection and feature roles (Task 2 §0–1.1, PDF 01)

| # | Requirement / technique (source) | In TRACK DNA? | Where | Actual code | Executed output | Status | Recommendation |
|---|---|---|---|---|---|---|---|
| 1 | Load data, shape, missing count, head (T2 §0) | Yes | NB 1.3 (cells 7, 12) | `laps_raw = load_raw_laps(); print(laps_raw.shape); display(laps_raw.sample(5, random_state=SEED))` | `Lap table shape: (9917, 29)`; `Telemetry table shape: (5450678, 11)`; 5 random rows | Correct | — |
| 2 | Dtypes, non-null, unique counts (PDF 01) | Yes | NB 1.3 (cell 8) | `pd.DataFrame({"dtype":…, "non-null":…, "unique": laps_raw.nunique()})` | table of 29 columns (e.g. Driver 31 unique, LapTime_s 6,904 non-null) | Correct | — |
| 3 | Numerical vs categorical split + statistics (T2 §1.1) | Yes | NB 1.3 (cell 10) | `numeric_cols = laps_raw.select_dtypes("number")…; describe()` | 11 numeric / 18 categorical columns; describe table | Correct | — |
| 4 | Feature roles: ID / target / leakage / predictors (T2 §1.1) | Yes | NB 1.3 "Feature roles" (markdown table) + NB 2.4 schema check (cell 62) | markdown role table; `forbidden = {"Circuit","EventName","SessionId","LapId","Driver","Team","Season","LapTime_s","SourceURL"}; assert not forbidden & set(cols)` | "Schema checks passed: no metadata columns, no missing or infinite values in any feature set ✔" | Correct | The roles live in markdown, not in Python lists like T2's `LEAKAGE_COLS`. Optional: define `ID_COLS`/`LEAKAGE_COLS` in code and reuse them in the assert. |
| 5 | Target and class frequencies (PDF 01) | Yes | NB 1.3 crosstab, NB 2.3 A (cell 38) | `pd.crosstab(Circuit, Season)`; class shares | shares 11.7–23.3 %, "imbalance ratio max/min: 1.99" | Correct | — |

### 2.2 Data cleaning and EDA (PDF 02–03)

| # | Requirement / technique | In TRACK DNA? | Where | Actual code | Executed output | Status | Recommendation |
|---|---|---|---|---|---|---|---|
| 6 | Missing values with justification | Yes | NB 1.4.1 | `laps_raw.isna().sum()` | LapTime_s 3,013 (30.4 %) → laps removed; telemetry 0 missing | Correct | — |
| 7 | Duplicates | Yes | NB 1.4.2 | `laps_raw.duplicated().sum(); telemetry_raw.duplicated(subset=["LapId","Time"])` | "Duplicated lap rows: 0 … duplicated (LapId, Time) samples: 0" | Correct | — |
| 8 | Invalid values / types | Yes | NB 1.4.3 + `src/features.py::validate_lap` | range table against `VALID_RANGES` | Throttle > 100: 624 samples in 59 laps → clipped | Correct | — |
| 9 | Cleaning rules + before/after evidence | Yes | NB 1.4.4–1.4.7, figure 01 | `flag_eligibility(laps_raw)`; rule table | 9,917 → 2,521 eligible → 2,519 clean | Correct | Per-reason breakdown in `docs/FINAL_AUDIT.md` §6. Optional: copy it into the notebook. |
| 10 | Outliers (IQR) + keep/remove justification | Yes | NB 2.3 C (cell 45) | `iqr_outliers(group, col)` within circuit | 0.11–1.84 % of laps flagged; decision: keep | Correct | Z-scores not used. Optional, since IQR is accepted by the PDF. |
| 11 | Histograms, boxplots, count plots, skew/kurtosis | Yes | NB 2.3 A–B | `sns.histplot`, `sns.boxplot`, `sns.countplot`; `.skew()`, `.kurt()` | figures 03–06; skew table (e.g. braking_pct 1.18) | Correct | — |
| 12 | Correlation heatmap, scatter, GroupBy, feature vs target | Yes | NB 2.3 D–E | `dev[STAT_FEATURES].corr()`; `sns.scatterplot`; `groupby("Circuit")` | figures 07–08; top pair r = 0.993; circuit summary table | Correct | — |
| 13 | VIF | Yes | NB 2.3 E (cell 52) | `variance_inflation_factor` on 14 statistics | VIF up to 607.5; "Features with VIF > 10: 9 of 14" | Correct | — |
| 14 | PCA, rare categories, unusual patterns | Yes | NB 2.3 G, NB 1.4.4 | `PCA(n_components=2)`; laps per driver | figure 12; "COL 1 lap"; wet-session crosstab | Correct | — |
| 15 | ≥ 3 evidence-based EDA findings linked to features and risks | Yes | NB 2.3 H | markdown | 5 findings with numbers | Correct | — |

### 2.3 Feature engineering (Task 2 §1.2–1.3, PDF 04)

| # | Requirement / technique | In TRACK DNA? | Where | Actual code | Executed output | Status | Recommendation |
|---|---|---|---|---|---|---|---|
| 16 | New, justified, leakage-free features (T2 §1.2) | Yes | NB 2.2 (cells 35–36), `src/features.py` | `extract_features(lap, config)`: relative distance → 1000-point resample → 23 statistics + 50 × 5 segments | "Statistical: 23 \| 20 segments: 100 \| 50 segments: 250 \| combined: 273"; 0 laps rejected; 91.9 s | Correct | — |
| 17 | Before/after view of a transformation (T2: skew 1.61 → −0.09) | Yes (different form) | NB 2.2 (cell 35), figure 02 | one raw lap vs its resampled profile | "602 raw samples -> 1000 profile points" + plot | Correct | — |
| 18 | Compare validation **with vs without** new features (PDF 04) | Yes | NB 2.5 (cells 65–66) | `cross_validate(make_pipeline(m), tr[cols], y_train, cv=season_cv)` for 4 feature sets × 3 models | Statistical 0.9646 mean 2024 F1 vs Combined 0.9992; DT 0.9163 → 0.9977 | Correct | — |
| 19 | **Change log table** Added / Changed / Removed + reason (T2 §1.3 `changes` DataFrame) | Yes (Appendix) | Appendix §2 (+ role table NB 1.3, NB 2.2) | `changes = pd.DataFrame([(feature, "Added"/"Changed"/"Removed"/"Not selected", reason), …])` + `checks` list | 29-row table; "✅ 23 statistical features … ✅ no removed / metadata column among the inputs" | **Correct** *(at review: Incomplete)* | Done: `changes` DataFrame with 29 entries (13 Added, 6 Changed, 9 Removed, 1 Not selected) and reasons, plus a ✅ check list (23 + 250 = 273 inputs, no removed column among them). |

### 2.4 X and y, preprocessing and pipelines (Task 2 §2–4, PDF 04)

| # | Requirement / technique | In TRACK DNA? | Where | Actual code | Executed output | Status | Recommendation |
|---|---|---|---|---|---|---|---|
| 20 | Define X and y | Yes | NB 2.4 (cells 62, 66) | `X_train, X_valid = train[FEATURES], valid[FEATURES]`; `y_train = train["Circuit"]` | "Train: 1231 laps \| Validation: 668 laps" | Correct | — |
| 21 | Imputation fitted on train only (T2 `SimpleImputer`) | Yes | NB 2.4 `make_pipeline` (cell 63) | `Pipeline([("impute", SimpleImputer(strategy="median")), …])` inside every CV fit | no missing values in features (assert), so the imputer is a safety net | Correct | — |
| 22 | Scaling (T2 `StandardScaler`) | Yes (KNN only) | cell 63 | `("scale", StandardScaler())` for KNN | — | Correct | Trees need no scaling (stated in NB 2.4). |
| 23 | Encoding (T2 `OrdinalEncoder`/`OneHotEncoder` in `ColumnTransformer`) | No | — | — | — | N/A (justified) | All 273 inputs are numeric telemetry features, so there is nothing to encode. |
| 24 | Final data checks list (T2 §4: no NaN/inf, same columns, rows match, no leakage columns) | Yes | cell 62; NB 2.1 asserts (cell 33); `predict_lap` schema check | `assert not forbidden & set(cols)`; `assert X.isna().sum().sum()==0 and np.isfinite(...)`; `assert …groupby("SessionId")["Partition"].nunique().max()==1` | "Schema checks passed …"; "Every session belongs to exactly one partition ✔" | Correct | — |
| 25 | Save processed data + fitted preprocessor (T2 §4) | Yes | NB 2.2 (cell 36), NB 3.10 | `data.to_csv("data/processed/lap_features.csv.gz")`; the imputer is saved inside the pipeline | "Saved data/processed/lap_features.csv.gz (2519, 281)" | Correct | — |
| 26 | Class imbalance handled only if needed | Yes | NB 2.3 A, 2.4 | ratio check | 1.99 → no resampling; macro metrics | Correct | — |

### 2.5 Splitting and integrity (Task 2 §2, Task 3 §03, PDF 04)

| # | Requirement / technique | In TRACK DNA? | Where | Actual code | Executed output | Status | Recommendation |
|---|---|---|---|---|---|---|---|
| 27 | Split strategy appropriate to the structure (T2: stratified 80/20; T3: grouped folds) | Yes, group/time-aware | NB 2.1 (cell 33) | `Partition` by season: train 2022–23, validation 2024, test 2025 | train 1,231 · validation 668 · test 620; sessions 14 / 7 / 7 | Correct | Stratification is not possible with whole-season groups; the class shares are shown instead (row 28). |
| 28 | Class shares per partition (T2 train% vs test%) | Yes | cell 62 | `value_counts(normalize=True)` | Silverstone 30.4 % train vs 10.3 % validation; Spa 10.1 % vs 34.7 % | Correct | The shift is discussed in EDA finding 5; macro metrics are used. |
| 29 | Integrity: no unit in two partitions (T3: "identical patterns never cross a fold boundary") | Yes | cell 33; NB 3.6.1 | `assert …groupby("SessionId")["Partition"].nunique().max()==1`; duplicate-row merge | "Every session belongs to exactly one partition ✔"; "Identical feature rows shared by development and test: 0" | Correct | — |

### 2.6 Model research and baselines (Task 3 §01–02, PDF 05)

| # | Requirement / technique | In TRACK DNA? | Where | Actual code | Executed output | Status | Recommendation |
|---|---|---|---|---|---|---|---|
| 30 | Research table: how / suitability / strength / limitation / parameters / reference (T3 §01) | Yes | NB 3.1 | markdown table + scikit-learn links | — | Correct | — |
| 31 | Same pipeline structure for all models (T3 `pipelines = {name: Pipeline([...])}`) | Yes | cell 63 `make_pipeline` | see Section 3 | — | Correct | — |
| 32 | **Display the default settings** (T3 `default_settings = model.get_params()` table) | Yes (Appendix) | Appendix §3 | `step.get_params()` for every pipeline step | table, e.g. KNN `n_neighbors 5, weights 'uniform', metric 'minkowski', p 2`; RF `n_estimators 100, max_features 'sqrt', bootstrap True` | **Correct** *(at review: Missing)* | Done: full `get_params()` table for every model and preprocessing step, with columns 'tuned in grid' and 'grid values'. The locked model = the Random Forest defaults. |
| 33 | Default baselines before tuning with scores, runtime, complexity | Yes | NB 3.2 (cell 69) | `evaluate(name, "Default", make_pipeline(name))` | see Section 3.2 | Correct | — |
| 34 | Baseline predictions for error analysis before testing (T3 `cross_val_predict`) | Yes (Appendix) | Appendix §6 | `oof = {name: cross_val_predict(make_pipeline(name), X_train, y_train, cv=season_cv)}`; `classification_report`; `ConfusionMatrixDisplay` | "OOF errors KNN 2 / DT 21 / RF 0"; DT Spa recall 0.8468; 1 error on 2024 (DT) | **Correct** *(at review: Missing)* | Done: `cross_val_predict` on the season folds (out-of-fold accuracy KNN 0.9984 / DT 0.9829 / RF 1.0000), classification reports, 3 confusion matrices, error lists, the 2024 error (`2024_Monza_Qualifying_SAI_2`) and the DT decision path. |

### 2.7 Validation, cross-validation and overfitting (Task 3 §03, PDF 05)

| # | Requirement / technique | In TRACK DNA? | Where | Actual code | Executed output | Status | Recommendation |
|---|---|---|---|---|---|---|---|
| 35 | Pre-validation (T3: validate on training folds before the holdout is read) | Yes | NB 3.2–3.4: season CV on 2022–23 + a separate 2024 development-validation season | `cross_validate(..., cv=season_cv)`; 2024 scored before 2025 was used | see Section 3 | Correct | — |
| 36 | CV strategy appropriate to the structure | Yes | cell 63 | `season_cv = list(LeaveOneGroupOut().split(train, y_train, groups_train))` | "Fold 1: train 2023 (510) → validate 2022 (721) … Fold 2: train 2022 (721) → validate 2023 (510)", 6 circuits in each fold | Correct | — |
| 37 | **Number of folds and the actual fold scores** (T3 prints per model) | Yes (Appendix) | Appendix §4.1, §5.1, §4.2 | `season_cv = list(LeaveOneGroupOut().split(X_train, y_train, groups=train["Season"]))`; `cross_validate(..., return_train_score=True)` | fold table (510→721, 721→510 laps; 0 overlap); per-fold rows, e.g. DT fold 2 validation accuracy 0.9588 | **Correct** *(at review: Incomplete)* | Done: exact fold membership (`results/academic_review/cv_fold_assignment.csv`), per-fold train/validation scores, and a comparison with 5 random and 5 session-grouped folds. Session-grouped folds were **not** adopted, because some validation folds contain only 2 circuits (Appendix §4.2). |
| 38 | Mean **± SD** of CV scores (T3 "93.38 % +/- 0.25 %") | Yes (Appendix) | Appendix §5.2 | `mean_sd(cv["test_f1_macro"])` (ddof = 0, like `std_test_score`) | "Decision Tree  accuracy = 0.9794 +/- 0.0206 \| macro F1 = 0.9694 +/- 0.0306" | **Correct** *(at review: Incomplete)* | Done: mean ± SD for accuracy, macro F1, macro precision and macro recall, printed in the T3 format. The note says that an SD of 2 folds is half their difference. |
| 39 | Training vs validation accuracy | Yes | cell 69, figure 13 | `"train accuracy"`, `"CV train-fold accuracy"`, `"2024 accuracy"` | train 1.0 for all; CV 0.9983 / 0.9794 / 1.0000; 2024 1.0 / 0.9985 / 1.0 | Correct | — |
| 40 | **Overfitting analysis** (T3: explicit train−CV gap, "Largest train-CV gap: …") | Yes (Appendix) | Appendix §5.1–5.4 | `cv["train_accuracy"] - cv["test_accuracy"]`; DT `max_depth` curve | "Largest train-validation gap: Decision Tree (0.0206)"; figures A02, A03 | **Correct** *(at review: Incomplete)* | Done: gap per fold and per model, plus a DT complexity curve. The DT gap is variance from one razor-thin threshold, not excessive depth. |

### 2.8 Hyperparameter tuning and selection (Task 3 §04–05, PDF 05)

| # | Requirement / technique | In TRACK DNA? | Where | Actual code | Executed output | Status | Recommendation |
|---|---|---|---|---|---|---|---|
| 41 | GridSearchCV for **all three** algorithms on training data | Yes | NB 3.3 (cell 72) | Section 4.1 | "KNN: 24 candidates … DT: 32 … RF: 32 candidates" | Correct | — |
| 42 | Best hyperparameters reported | Yes | cell 72 | `search.best_params_` | KNN euclidean/15/uniform; DT entropy/None/1/2; RF None/sqrt/1/2/100 | Correct | — |
| 43 | Full tuning results saved / per-candidate scores (T3 saves `*_grid.csv`) | Yes (Appendix) | Appendix §7.1–7.5 | `GridSearchCV(..., return_train_score=True)`; `grid_table(search)` shows every candidate | 24 + 32 + 32 candidates; "✅ every candidate score is identical to results/academic_review/grid_*.csv" | **Correct** *(at review: Incomplete)* | Done: all 88 candidates with both fold scores, mean, SD, train score and rank. Also: parameter-effect plots, rank of each default, and the default-vs-tuned table with SD. Automatic checks show they are identical to `grid_*.csv` and `results/model_comparison.csv`. |
| 44 | Default vs tuned comparison (table + chart) | Yes | NB 3.4 (cells 76–77), figure 14 | `pd.concat([baseline_table, tuned_table])` | 6-row table (Section 4.2) | Correct | — |
| 45 | Selection criterion fixed in advance and justified | Yes (differs from T3) | NB 3.4 | `sort_values(["2024 macro F1","CV macro F1","stage_order","fit seconds"])` | "Selected: Random Forest (Default)" | Correct, **with a caveat** | T3 selects by CV only; TRACK DNA ranks by the 2024 hold-out first, then CV. Both are valid. Three candidates tie at 1.000, so the validation data **cannot** distinguish them, and the tie-break decides. *Now stated explicitly in Appendix §7.4 and §8 (ties and the ceiling effect).* |

### 2.9 Evaluation and XAI (Task 3 §06, PDF 06–07)

| # | Requirement / technique | In TRACK DNA? | Where | Actual code | Executed output | Status | Recommendation |
|---|---|---|---|---|---|---|---|
| 46 | Refit the selected pipeline, evaluate the untouched test once | Yes | NB 3.5–3.6 (cells 80, 82) | `final_pipeline.fit(X_dev, y_dev)`; `predict(X_test)` | "Final model fitted on 1899 laps (2022-2024)"; see FINAL_AUDIT §3 for the accidental, unobserved execution | Correct | — |
| 47 | Accuracy, macro P/R/F1, ROC-AUC (OvR), classification report, confusion matrix | Yes | cell 82, figure 15 | `accuracy_score`, `precision_score(average="macro")`, `roc_auc_score(multi_class="ovr")`, `classification_report`, `ConfusionMatrixDisplay` | all 1.0; 620 laps; 0 errors; diagonal matrix | Correct | — |
| 48 | Error analysis | Yes (no errors → least confident laps) | NB 3.7 | top-score / runner-up table | lowest top score 0.90 (Suzuka), Spa vs Silverstone | Correct | Validation-stage error analysis now in Appendix §6 (row 34). |
| 49 | Reliability / score interpretation | Yes | NB 3.8.1 | `calibration_curve`; score bins | 619/620 laps > 0.9 | Correct | — |
| 50 | Global XAI | Yes | NB 3.9, figures 18–21 | `shap.TreeExplainer(final_pipeline[-1])`; mean \|SHAP\| | top features, signal shares 36/28/15 %, segment maps; additivity True | Correct | — |
| 51 | Local XAI | Yes | NB 3.9, figure 22 | waterfall for the predicted class | Monaco lap 0.99, Spa lap 0.94 with top contributions | Correct | — |
| 52 | Save and reload complete model + check (T3 §07 `assert np.array_equal`) | Yes | NB 3.10 (cell 109) | `joblib.dump(artifact)`; `assert np.array_equal(loaded["pipeline"].predict(X_test), test_pred)` | "Reloaded model reproduces all 620 test predictions and scores exactly ✔" | Correct | T3 also stored `cv_splits`, `baselines` and `tuning_results` in the artifact; TRACK DNA stores only summary metrics. Optional. |
| 53 | Limitations section (T3 "Limitations") | Yes | NB 4, FINAL_REPORT §13, FINAL_AUDIT §14 | markdown | 7 limitations | Correct | — |

### 2.10 Not applicable

| # | Technique | Status | Reason |
|---|---|---|---|
| 54 | Stratified random split (T2) | N/A (justified) | replaced by a season-group split (sessions are correlated) |
| 55 | Log / skew transformation (T2 `log1p`) | N/A (justified) | KNN uses scaling; trees are invariant to monotone transforms; features are multi-modal by circuit, not skewed nuisance variables |
| 56 | Regression / clustering metrics (PDF 06) | N/A (justified) | classification task |

(Encoding is row 23.)

---

## 3. Cross-validation: actual code and results

### 3.1 Code (NB 2.4, cell 63 — executed)

```python
def make_pipeline(model_name, **params):
    # Same preprocessing for every model; only KNN gets a scaler.
    steps = [("impute", SimpleImputer(strategy="median"))]
    if model_name == "KNN":
        steps += [("scale", StandardScaler()), ("model", KNeighborsClassifier(**params))]
    elif model_name == "Decision Tree":
        steps += [("model", DecisionTreeClassifier(random_state=SEED, **params))]
    else:
        steps += [("model", RandomForestClassifier(random_state=SEED, n_jobs=-1, **params))]
    return Pipeline(steps)

season_cv = list(LeaveOneGroupOut().split(train, y_train, groups_train))   # groups = Season
```
Output: `Fold 1: train season [2023] (510 laps) -> validate season [2022] (721 laps), circuits in validation fold: 6` · `Fold 2: train season [2022] (721 laps) -> validate season [2023] (510 laps), circuits in validation fold: 6`

Baseline evaluation (NB 3.2, cell 69): `cv = cross_validate(pipeline, X_train, y_train, cv=season_cv, scoring=SCORING, return_train_score=True)`, with `SCORING` = accuracy, precision_macro, recall_macro and f1_macro.

### 3.2 Default models — per-fold scores

Recomputed by `src/academic_review_cv.py` with the identical code; the means equal the notebook's to 4 decimals. File: `results/academic_review/default_cv_folds.csv`.

| Model | Fold | Train acc | Validation acc | Validation macro F1 |
|---|---|---|---|---|
| KNN | 1 (2023 → 2022) | 1.0000 | 0.9986 | 0.9987 |
| KNN | 2 (2022 → 2023) | 1.0000 | 0.9980 | 0.9977 |
| Decision Tree | 1 (2023 → 2022) | 1.0000 | 1.0000 | 1.0000 |
| Decision Tree | 2 (2022 → 2023) | 1.0000 | **0.9588** | **0.9387** |
| Random Forest | 1 (2023 → 2022) | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 2 (2022 → 2023) | 1.0000 | 1.0000 | 1.0000 |

| Model | CV acc mean ± SD | CV macro F1 mean ± SD | Train-fold acc | **Train − CV gap** | 2024 acc / F1 (errors) | Notebook reported |
|---|---|---|---|---|---|---|
| KNN | 0.9983 ± 0.0003 | 0.9982 ± 0.0005 | 1.0 | 0.0017 | 1.0000 / 1.0000 (0) | CV 0.9983, SD 0.0003, F1 0.9982 ✔ |
| Decision Tree | 0.9794 ± 0.0206 | 0.9694 ± 0.0306 | 1.0 | **0.0206** | 0.9985 / 0.9977 (1) | CV 0.9794, SD 0.0206, F1 0.9694 ✔ |
| Random Forest | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0 | 0.0000 | 1.0000 / 1.0000 (0) | CV 1.0000 ✔ |

Notes:
- The SD of 2 folds is only a rough spread (`np.std`, population form).
- **Overfitting:** all three reach training accuracy 1.0. Only the single Decision Tree loses accuracy on an unseen season: 4.1 points in fold 2, with 0 in fold 1. This is the classic high-variance behaviour of one tree; the forest removes it.
- **Pre-test 3-fold CV on 2022–2024** (NB 3.5, cell 80, selected model only): `{'accuracy': [1.0, 1.0, 1.0], 'f1_macro': [1.0, 1.0, 1.0]}`.

---

## 4. Hyperparameter tuning: actual code and results

### 4.1 Code (NB 3.3, cell 72 — executed)

```python
param_grids = {
    "KNN": {"model__n_neighbors": [1, 3, 5, 7, 11, 15], "model__weights": ["uniform", "distance"],
            "model__metric": ["euclidean", "manhattan"]},                                   # 24 candidates
    "Decision Tree": {"model__criterion": ["gini", "entropy"], "model__max_depth": [None, 5, 10, 20],
                      "model__min_samples_split": [2, 10], "model__min_samples_leaf": [1, 5]},  # 32
    "Random Forest": {"model__n_estimators": [100, 300], "model__max_depth": [None, 15],
                      "model__min_samples_split": [2, 5], "model__min_samples_leaf": [1, 3],
                      "model__max_features": ["sqrt", "log2"]},                              # 32
}
for name in MODEL_NAMES:
    search = GridSearchCV(make_pipeline(name), param_grids[name], cv=season_cv, scoring=SCORING,
                          refit="f1_macro", n_jobs=1, return_train_score=True)
    search.fit(X_train, y_train)           # 2022-2023 only
```

### 4.2 Results

The notebook printed the best parameters and the comparison. Per-fold values were recomputed: `results/academic_review/grid_best.csv` and `grid_*.csv`.

| Model | Candidates | Best parameters | Fold 1 F1 | Fold 2 F1 | Mean ± SD CV F1 | Train F1 | Tied at best | Worst candidate |
|---|---|---|---|---|---|---|---|---|
| KNN | 24 | metric = euclidean, k = 15, weights = uniform | 1.0000 | 1.0000 | 1.0000 ± 0.0000 | 1.0 | 14 | 0.9968 |
| Decision Tree | 32 | criterion = entropy, max_depth = None, leaf = 1, split = 2 | 0.9767 | 1.0000 | 0.9883 ± 0.0117 | 1.0 | 16 | 0.9694 |
| Random Forest | 32 | max_depth = None, max_features = sqrt, leaf = 1, split = 2, n_estimators = 100 (= defaults) | 1.0000 | 1.0000 | 1.0000 ± 0.0000 | 1.0 | 32 | 1.0000 |

**Default vs tuned** (notebook cell 76 output, `results/model_comparison.csv`):

| Model | Stage | CV acc | CV macro F1 | 2024 acc | 2024 macro F1 | Fit s | Complexity |
|---|---|---|---|---|---|---|---|
| Random Forest | Default | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.42 | 100 trees, 1,228 nodes |
| KNN | Tuned | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.08 | stores 1,231 × 273 |
| Random Forest | Tuned | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.33 | same as default |
| KNN | Default | 0.9983 | 0.9982 | 1.0000 | 1.0000 | 0.05 | stores 1,231 × 273 |
| Decision Tree | Default | 0.9794 | 0.9694 | 0.9985 | 0.9977 | 0.17 | depth 5, 6 leaves |
| Decision Tree | Tuned | 0.9924 | 0.9883 | 0.9940 | 0.9936 | 0.14 | depth 3, 6 leaves |

**Observations:**
1. Tuning helped KNN (CV 0.998 → 1.000) and the DT's CV score (0.969 → 0.988 macro F1). The tuned DT is *worse* on 2024 (0.9936 vs 0.9977): tuning on 2 folds is noisy.
2. For the RF, all 32 candidates tie at 1.000, so GridSearchCV returns the first candidate, which equals the default. **Tuning gave no information** for the RF.
3. **Selection:** rule = 2024 macro F1 → CV macro F1 → default before tuned → fit time. Three configurations tie at 1.000/1.000, and "default before tuned" picks the RF default. This follows the predefined rule, but the evidence **does not show that the RF is better** than tuned KNN; they are indistinguishable on this validation data.

---

## 5. Model selection criteria: Task 3 vs TRACK DNA

| | Task 3 | TRACK DNA |
|---|---|---|
| Primary criterion | mean CV accuracy (5 grouped folds) | 2024 hold-out macro F1 |
| Tie-breaks | default preferred, then fit time | CV macro F1 → default preferred → fit time |
| Metric | accuracy | macro F1 (class shares shift between seasons) |
| Fixed in advance | yes | yes (same rule text and code before and after the incident; FINAL_AUDIT §3) |
| Weakness | — | 2 folds; ceiling effect (three-way tie) |

---

## 6. Would SVM or Logistic Regression be simpler, faster or more reliable?

**Exploratory evidence** (`results/academic_review/default_cv_summary.csv`): defaults only, with the same imputer + StandardScaler pipeline, the same folds, and **development data only**. These models are not candidates, nothing was selected, and 2025 was not used.

| Model | Fold 1 / fold 2 accuracy | CV macro F1 | 2024 acc / F1 (errors) | Fit s (2022–23) | Predict ms/lap |
|---|---|---|---|---|---|
| Logistic Regression (`max_iter=5000`) | 1.0000 / 1.0000 | 1.0000 | 1.0000 / 1.0000 (0) | 0.08 | 0.02 |
| SVM, RBF kernel (defaults C = 1, gamma = "scale") | 0.9903 / 0.9922 | 0.9913 | 0.9940 / 0.9926 (4) | 0.08 | 0.04 |
| Random Forest (selected, default) | 1.0000 / 1.0000 | 1.0000 | 1.0000 / 1.0000 (0) | 0.32 | 0.08 |

**Interpretation:**
- **Logistic Regression** matches the selected Random Forest on every development score. It fits about 4× faster and has 273 × 6 coefficients that can be read directly. With the Circuit DNA features the classes are (almost) **linearly separable**. The difficulty of the task lies in the *representation*, not in the classifier.
  - It would be **simpler**.
  - It would not be more *accurate*: there is no room above 1.000, so the data cannot show it is more reliable.
  - Its probabilities come from a likelihood model and are often better calibrated than forest vote shares. That would have to be checked; it is not shown here.
  - Drawbacks: it needs scaling and regularisation tuning (`C`). Correlated features (VIF up to 607) make single coefficients unstable to interpret, although predictions are unaffected. SHAP for linear models (`LinearExplainer`) is available.
- **SVM (RBF)** with default settings is slightly worse (4 errors on 2024). It would need tuning of `C` and `gamma` on 273 dimensions, and it gives no native probabilities (`probability=True` uses internal CV, i.e. Platt scaling). It is not simpler or more reliable here.
- **Course fit:** our Task 3 and the project use KNN, Decision Tree and Random Forest. Logistic Regression and SVM can be mentioned as a **supplementary finding**, not as replacements.
- **Selection rules:** switching the final model now, after the 2025 test was seen, would break the rule we set ourselves ("do not select after the test"). The correct academic use of this result is a discussion sentence: "a linear model reaches the same development scores, which confirms that the engineered representation, not model complexity, solves the task."

---

## 7. What was missing or needed improvement (prioritised at review time; status updated)

None of the following requires retraining or changing the locked model. All of it uses development data only.

| Priority | Item | Why | Effort | Status (2026-12-05) |
|---|---|---|---|---|
| 1 | Show the **per-fold scores, mean ± SD (accuracy and macro F1) and train−CV gap** in NB 3.2 and 3.3 (rows 37, 38, 40) | Task 3 standard. The DT's fold-2 drop (0.959) is the most informative overfitting evidence and is currently hidden. | small (print the existing `cv`) | ✅ Appendix §5 |
| 2 | **Default-settings table** (row 32) | Task 3 standard; the defaults are currently implicit | small | ✅ Appendix §3 |
| 3 | **Save the full GridSearchCV tables** and show the tuned SD / train score (row 43) | reproducible tuning evidence (copies now exist in `results/academic_review/`) | small | ✅ Appendix §7 |
| 4 | **Validation-stage error analysis**: `cross_val_predict` + a confusion matrix on 2024, and which lap the DT got wrong (row 34) | error analysis before the test, as in Task 3 | small | ✅ Appendix §6 |
| 5 | **Feature change log** table Added / Changed / Removed (row 19) | Task 2 standard | small | ✅ Appendix §2 |
| 6 | **More CV folds**: supplementary `StratifiedGroupKFold(groups=SessionId)` on 2022–23 (row 37) | 2 folds give almost no spread information | medium | ✅ Appendix §4.2 as a comparison. Not adopted: session-grouped validation folds can contain only 2 circuits (macro F1 unstable), and the 2023 Spa weekend has 2 sessions, so it still leaks. The 2 season folds stay; their limits are in Appendix §8. |
| 7 | State the **ceiling-effect caveat** at the selection step (row 45), and add the Logistic Regression finding as a discussion point (Section 6) | honest model comparison | small | ✅ Appendix §7.4, §8, §9; main notebook §3.4.1 (markdown reference) |

**Chosen approach (approved): a separate appendix notebook.** The main notebook was not re-executed; only one markdown reference (§3.4.1) and an introduction note were added, with all code cells and outputs byte-identical. *Original note:* new cells after Section 3.2 / 3.3 that only *report* development results. The test section stays unchanged. The notebook must then be re-executed in full, which re-runs the 2025 evaluation with the identical locked configuration (deterministic, same result). That run would be a reproduction, not a new evaluation, and should be described as such. Alternatively, keep the notebook as executed and present these items from `src/academic_review_cv.py` in an appendix notebook. That is the cleaner option with respect to the "test used once" rule.

---

## 8. Evidence files

| File | Content |
|---|---|
| `notebooks/TRACK_DNA.ipynb` | executed notebook (source of every "executed output" above) |
| `src/academic_review_cv.py` | review script (development data only) |
| `results/academic_review/default_cv_folds.csv` | per-fold train / validation scores of 5 default models |
| `results/academic_review/default_cv_summary.csv` | mean ± SD, train−CV gap, 2024 scores, timings |
| `results/academic_review/grid_knn.csv`, `grid_decision_tree.csv`, `grid_random_forest.csv` | full GridSearchCV tables (per-candidate, per-fold) |
| `results/academic_review/grid_best.csv` | best candidate per model with fold scores |
| `results/model_comparison.csv`, `feature_set_comparison.csv` | notebook outputs |
| `notebooks/TRACK_DNA_Academic_Appendix.ipynb` | **executed appendix** (development data only), source of every "Appendix §" reference |
| `notebooks/_appendix_cells.py`, `notebooks/_build_appendix.py` | source and builder of the appendix (same pattern as the main notebook) |
| `results/academic_review/cv_fold_assignment.csv` | validation fold of each of the 1,231 training laps |
| `results/figures/A01–A10_*.png` | appendix figures |

---

## 9. Update — Academic Appendix (2026-12-05)

`notebooks/TRACK_DNA_Academic_Appendix.ipynb` was created after this review, with the approved separate-appendix approach. It has 75 cells, was executed top to bottom with `jupyter nbconvert --execute` without errors (about 2.5 minutes), and has numbered sections 0–10.

**Data rules that were verified in the notebook itself:**
- The file reader discards 2025 rows inside each chunk. An `assert` checks that only seasons {2022, 2023, 2024} and only the partitions {train, validation} are present. The final cell prints `Seasons used: [2022, 2023, 2024] | test partition present: False`.
- The locked model and 6 final-evaluation files are checked via `os.stat` (size and modification time, without opening them) at the start and at the end. All 7 are unchanged ✅.
- Every recomputed number is checked **automatically** against existing artifacts: per-fold scores against `default_cv_folds.csv`, all 88 grid candidates against `grid_*.csv`, and CV and 2024 macro F1 against the main notebook's `model_comparison.csv`. All checks pass ✅.

**Main findings (development data only):**

| Topic | Finding |
|---|---|
| Fold definition | fold 1: train 2023 (510 laps) → validate 2022 (721 laps, 7 sessions, 22 drivers); fold 2: train 2022 (721) → validate 2023 (510, 7 sessions, 21 drivers); 0 overlapping laps |
| Season vs random folds | DT accuracy: season folds 0.9794 ± 0.0206, **5 random folds 0.9992 ± 0.0016**, 5 session-grouped folds 0.9964 ± 0.0072. Random folds overstate the DT by ≈ 2 points; season folds are the strictest. |
| Mean ± SD (default) | KNN acc 0.9983 ± 0.0003 / F1 0.9982 ± 0.0005; DT acc 0.9794 ± 0.0206 / F1 0.9694 ± 0.0306; RF 1.0000 ± 0.0000 |
| Train–validation gap | KNN 0.0017, DT 0.0206 (fold 2: 0.0412), RF 0.0000. DT depth ≤ 4 underfits; the default tree stops at depth 5 with 6 leaves. Its gap is **variance** (one threshold), not excess depth. |
| Out-of-fold errors | KNN 2 (Silverstone → Bahrain), **DT 21** (18 × 2023 Spa → Suzuka), RF 0. 2024: only 1 DT error. |
| DT root cause | `segment_30_mean_speed ≤ 285.25`: 2022 margin between Suzuka max (285.21) and Spa min (285.29) = 0.08 km/h; in 2023, 35 % of Spa laps fall below it |
| GridSearchCV | KNN: only the metric matters (all Manhattan = 1.000; default ranks 17/24); DT: only the criterion matters (entropy 0.9883 vs gini 0.9694), and tuned DT is **worse** on 2024 (4 errors vs 1); RF: all 32 candidates = 1.000, best = defaults |
| Exploratory LR / SVM | LR and linear SVM: 1.000 CV and 2024. LR with only the 23 statistics: 6 errors on 2024 → the **Circuit DNA segments make the classes linearly separable**. LR is perfect for every C from 0.0001 to 10. RBF-SVM: default gamma 4 errors, gamma 1e-4 → 1.000. Runtime differences are sub-0.1 s and not meaningful. |

**What was not changed:** the locked Random Forest, its predictions, the final metrics, the 2025 evaluation, the GUI, and every code cell and output of the main notebook.
