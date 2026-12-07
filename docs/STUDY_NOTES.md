# TRACK DNA — Study Notes

Every concept used in the project, explained simply: **what** it is, **why** we used it, **how** it is done in our code (function and parameters). Numbers are our real results.

---

## 1. The problem

- **What:** given the telemetry of one complete lap, predict on which of six circuits it was driven.
- **Type:** *supervised* (we know the correct circuit for every training lap), *multiclass classification* (6 classes), *tabular* (one row of numbers per lap).
- **Why ML and not a rule?** Writing rules by hand ("if top speed > 340 → Monza") works for the extreme circuits but fails for similar ones (Silverstone vs Spa vs Suzuka). A model learns the combination of many signals automatically.
- **What the model must NOT see:** anything that names or locates the track: circuit/event name, country, GPS, file names, session/driver/team IDs, season, timestamps, lap time, absolute lap length. Otherwise the task is trivial, which is called **target leakage**.

## 2. Data

| Concept | Explanation |
|---|---|
| **Telemetry** | Car sensor data sampled many times per second: Speed (km/h), RPM, Throttle (%), Brake (on/off), nGear, Distance (m). |
| **FastF1** | Python library that downloads official F1 timing data. Since version 3.10 the archive needs an F1 account → we downloaded the same FastF1-processed data from the public **TracingInsights** archive on GitHub (`src/collect_data.py`). |
| **Qualifying laps** | Each driver tries to go as fast as possible → consistent, comparable laps. Race laps are affected by traffic, fuel and tyre saving. |
| **Seasons 2022–2025** | Same car regulations since 2022 → comparable cars. |

## 3. Cleaning

| Step | What / why | Code |
|---|---|---|
| Missing values | 3,013 laps had no lap time (aborted or not timed) → removed; inventing a lap time would invent data. | `laps_raw.isna().sum()`, rule `has_lap_time` |
| Duplicates | None found (0 duplicated laps or samples). | `DataFrame.duplicated()` |
| Invalid values | 624 throttle samples were 100–104 % (sensor artefact) → clipped to 100. Values outside physical limits reject the lap. | `features.validate_lap`, `VALID_RANGES` |
| Eligibility rules | Keep only "representative push laps": not pit lap, accurate timing, not deleted, green flag, dry tyres, no rain, ≤ 107 % of the fastest clean lap. | `dataset.flag_eligibility` |
| **107 % rule** | The official F1 rule for "a real attempt": lap time ≤ 1.07 × session's fastest clean lap. Removes cool-down laps. | `push_lap` |
| Coverage fallback | Silverstone 2022 and Spa 2024 qualifying were wet → 0 dry laps. Rule fixed in advance: if a circuit-season has < 30 eligible qualifying laps, add the practice sessions of the same event. | `collect_data.py --sessions "Practice 1" ...` |
| Outliers (IQR) | A value is an outlier if < Q1 − 1.5·IQR or > Q3 + 1.5·IQR (IQR = Q3 − Q1). Computed **inside each circuit** (otherwise every Monaco lap would be an outlier). 0.1–1.8 % of laps flagged → **kept**, because they are valid real laps (slipstream, small mistake). | `quantile([0.25, 0.75])` |

Result: 9,917 raw laps → **2,519 clean laps**.

## 4. Feature engineering ("Circuit DNA")

1. **Relative distance** = (Distance − start) / (end − start), from 0 to 1. Removes the absolute track length, which would leak the circuit.
2. **Resampling** to 1000 equally spaced points with linear interpolation (`np.interp`). Every lap now has the same shape regardless of how many samples it had.
3. **Statistical features (23):** whole-lap numbers like mean/max/min speed, share of lap at full throttle (≥ 98 %), share braking, number of gear changes, share in each gear.
4. **Segment features (250):** cut the lap into 50 equal parts; for each part compute mean speed, mean RPM, mean throttle, braking share, mean gear. This keeps **where** on the lap things happen: the position of the braking zones and slow corners is the circuit's "DNA".
5. **Combined = 273 features** (selected). The same function `extract_features()` is used in the notebook and in the app, so training and prediction can never disagree.

Why it matters: with only the 23 statistics the Decision Tree reaches 0.916 macro F1 on 2024; with the segments 0.998.

## 5. EDA tools

| Tool | What it shows | Our use |
|---|---|---|
| Histogram / countplot | distribution of one variable | features are multi-modal: one peak per circuit |
| Boxplot | median, quartiles, outliers per group | feature vs circuit |
| Scatter plot | relation of two variables | Monza and Monaco separate; Bahrain/Silverstone/Suzuka/Spa overlap |
| Correlation heatmap (Pearson r) | linear relation between pairs, −1…+1 | speed_median vs high_speed_pct r = 0.993 |
| **VIF** (variance inflation factor) | how well one feature is explained by the others; VIF > 10 = strong multicollinearity | 9 of 14 statistics > 10 → harmless for trees and KNN (no coefficients), but means single-feature importance must be read with care |
| **PCA** | projects many features to 2 axes of maximum variance | visual check that circuits form clusters (exploration only, not in the model) |
| Skewness / kurtosis | asymmetry / tail weight | reported, but features are multi-modal, so they are less informative |

## 6. Splitting and validation

- **Why not a random split?** Laps from the same session are almost identical (same day, track, cars). A random split puts session-mates in train and test → too optimistic score. This is **group leakage**.
- **Season split:** train 2022–2023 (1,231 laps), development validation 2024 (668), final test 2025 (620). The test season is a completely new year: new drivers, new cars, new track conditions.
- **Leave-One-Group-Out CV** (`LeaveOneGroupOut`, groups = season): train on 2022 → test on 2023, and the other way round. Every fold is a different season.
  - Fold 1: train 2023 (510 laps) → validate 2022 (721). Fold 2: train 2022 (721) → validate 2023 (510). There are only 2 folds because there are only 2 training seasons; 2024 is kept as a separate validation season.
  - **Why not 5 random folds?** On the same laps, random folds give the Decision Tree 0.9992 accuracy instead of 0.9794. With random folds the model has already seen laps of the "new" season, so the score measures memory, not generalisation (Appendix §4.2).
  - **Price of 2 folds:** a mean of 2 numbers, and an SD that is just half their difference. It is not a confidence interval, and many tuning candidates tie (Appendix §8).
- **Out-of-fold (OOF) predictions** (`cross_val_predict`): every training lap is predicted once by a model that did not see its season. This allows error analysis before the test. OOF errors: KNN 2, Decision Tree 21 (18 are 2023 Spa laps called Suzuka), Random Forest 0.
- **Test set never used for a decision:** the model and all choices were locked before 2025 was evaluated. Using the test set to choose would make its score optimistic. (Strictly, the test laps were evaluated more than once — see DISCUSSION_QUESTIONS Q39 — but never to choose anything.)
- **Refit on 2022–2024** before the test: standard practice — more data, same locked configuration.

## 7. Preprocessing

- **Pipeline** (`sklearn.pipeline.Pipeline`): chains steps (imputer → [scaler] → model). The steps are fitted only on training data inside each CV fold → no information from validation data leaks into preprocessing.
- **SimpleImputer(strategy="median")**: fills missing values with the training median. Our features have none, but the app might receive odd data, so it is a safety net.
- **StandardScaler** (only for KNN): (x − mean) / std. KNN measures distances, so a feature in RPM (thousands) would dominate one in gear (1–8). Trees do not need scaling (they only compare a feature with a threshold).
- **Class imbalance:** largest/smallest class ratio 1.99 → mild; no resampling needed. We use **macro** metrics so every circuit counts equally.

## 8. The three models

| Model | Idea | Key parameters (sklearn) |
|---|---|---|
| **KNN** `KNeighborsClassifier` | find the k most similar training laps (distance), take the majority circuit | `n_neighbors` (k), `weights` ("uniform" or "distance"), `metric` ("euclidean", "manhattan") |
| **Decision Tree** `DecisionTreeClassifier` | a sequence of yes/no questions on single features ("segment_10 speed < 210?"), chosen to make groups pure | `criterion` ("gini", "entropy"), `max_depth`, `min_samples_split`, `min_samples_leaf` |
| **Random Forest** `RandomForestClassifier` | many trees, each on a bootstrap sample (random rows with replacement) and random feature subsets; trees **vote** | `n_estimators` (trees), `max_features` ("sqrt"), `max_depth`, `min_samples_*` |

- **Gini / entropy:** measures of how mixed the classes in a node are; the tree picks the split that reduces them most.
- **Bagging** (bootstrap aggregating) + random features make the trees different; averaging many different trees reduces **variance** (overfitting) of a single tree.
- **Overfitting:** high training score, lower score on new data. All models had training accuracy 1.0; what counts is the score on unseen seasons.
- **Train–validation gap (season CV):** KNN 0.0017, Decision Tree 0.0206 (fold 2: 0.041), Random Forest 0.
  - The Decision Tree's gap is **variance**, not too much depth. A tree of depth ≤ 4 underfits, while the default tree has only depth 5 and 6 leaves.
  - One of its thresholds (`segment_30_mean_speed ≤ 285.25 km/h`) separated Spa and Suzuka in 2022 by only 0.08 km/h and failed in 2023.
  - A forest averages many trees with different thresholds, so one bad threshold is outvoted.

## 9. Tuning

- **GridSearchCV:** tries every combination in a parameter grid, scores each with CV, refits the best. We used `cv` = season folds, `scoring` = several metrics, `refit="f1_macro"`.
- Results: KNN 24 combinations (best k = 15), DT 32 (best entropy), RF 32 (**all tied at 1.000**).
- **Selection rule fixed in advance:** best 2024 macro F1 → best CV macro F1 → prefer the *default* model (fewer choices made on the data) → faster fit. → **Random Forest with default settings**.
- **What the full grids show (Appendix §7):**
  - KNN: only the distance metric matters (all Manhattan candidates = 1.000).
  - DT: only the criterion matters (entropy 0.9883 vs gini 0.9694), but the tuned tree is *worse* on 2024 (4 errors vs 1). The best CV result did not carry over to the next season, so 2-fold tuning is noisy.
  - RF: all 32 candidates = 1.000, and its "best" parameters are exactly the defaults.
  - When candidates tie, `GridSearchCV` simply takes the **first** one in grid order.
- **Exploratory Logistic Regression (Appendix §9):** it is also perfect on development data (CV and 2024 = 1.000), but only with the Circuit DNA segments; with the 23 statistics alone it makes 6 errors. The segment features make the circuits (almost) **linearly separable**: a weighted sum of "where does the car brake / go fast" is enough.
  - This is not a reason to switch models. LR and RF are tied at the ceiling, the test was already used, and the course requires KNN/DT/RF.
  - Runtime differences are below 0.1 s per lap, so they do not matter here.

## 10. Metrics

| Metric | Formula / meaning |
|---|---|
| Accuracy | correct / all |
| Precision (per class) | of the laps predicted as Monza, how many were Monza: TP / (TP + FP) |
| Recall (per class) | of the real Monza laps, how many were found: TP / (TP + FN) |
| F1 | harmonic mean 2·P·R / (P + R) |
| **Macro** average | simple average over the 6 classes (each circuit equally important) |
| Confusion matrix | rows = true circuit, columns = predicted; perfect = only the diagonal |
| ROC-AUC (one-vs-rest) | for each circuit, how well its score ranks its laps above the others (1.0 perfect, 0.5 random); averaged |
| Clopper-Pearson interval | exact confidence interval for a proportion, assuming **independent** trials. 620/620 correct → lower bound 0.994. But a driver's laps in one session are near-identical, and the test has only 7 sessions: counting 140 driver-sessions gives 0.974, counting 7 sessions 0.59. So the lap-level bound is optimistic. 100 % on a sample does not mean the model is never wrong. |

## 11. Checking a perfect score

A perfect score is suspicious, so we checked:
1. **Duplicates:** no test lap is identical to a development lap; no session is shared.
2. **Distances:** test laps are on average *further* from their nearest training lap (4.95) than training laps from each other (4.13) → the model is not just finding copies.
3. **Permutation test:** shuffle the training labels and retrain → accuracy 0.166 ≈ 1/6 (chance). So the pipeline has no hidden leak; the signal is in the real labels.
4. **Feature list:** contains no identifying column.
5. **Baselines:** most-frequent-class 0.142, depth-3 tree on statistics 0.689. The task is not trivial without the Circuit DNA.

Why it is still plausible: each circuit has a fixed, unique sequence of corners. Every lap at Monaco brakes at the same places. The six chosen circuits are very different from each other.

## 12. Reliability

- `predict_proba` of a Random Forest = **share of trees voting** for each circuit. Sums to 1, but is **not a calibrated probability** (0.9 does not mean "correct 90 % of the time").
- **Calibration curve / reliability diagram** (`calibration_curve`): compares scores with observed accuracy. Our scores are, if anything, under-confident (laps with 0.9 were always correct).
- **Robustness:** unseen rookies, half sampling rate, Gaussian noise and 431 wet laps — all 1.000. Half a lap is rejected by validation instead of predicted. Limits: the noise is averaged out by the segment means, and the wet laps come from 2022–2024 events whose dry laps were in training.
- **Complete laps:** telemetry cannot prove that a file is a complete lap. The app checks the length (3.0–7.5 km), that `Distance` starts at the line, and that speed/gear at the end match the start (`check_lap_completeness`, thresholds set on 2022–2024 laps). This catches many, not all, part-laps.

## 13. Explainable AI — SHAP

- **SHAP** (SHapley Additive exPlanations) uses Shapley values from game theory: each feature is a "player"; its SHAP value is its average contribution to the prediction over all possible orders of adding features.
- **Additive:** base value (average score) + sum of all SHAP values = the model's score for that circuit. We checked this (`True`).
- **TreeExplainer:** exact and fast algorithm for tree models (`shap.TreeExplainer(model).shap_values(X)` → array laps × features × circuits).
- **Global:** mean |SHAP| over all test laps → which features matter overall (speed ≈ 36 %, gear ≈ 28 %, throttle ≈ 15 %). Segment importance can be drawn on the track map.
- **Local:** one lap → waterfall plot; e.g. a Monaco lap is recognised by a small high-speed share and very low speed/heavy braking near the end of the lap (segments 41–45).
- **Caveat:** SHAP explains the *model*, not physics. Correlated features share credit, so the exact ranking among similar features is not meaningful.

## 14. Saving and the app

- **joblib** (`joblib.dump` / `joblib.load`): saves the fitted pipeline together with the feature configuration, feature order, class names and metrics.
- **`predict_lap()`** (`src/predict.py`): validate → extract features → check feature order → `predict_proba`. Used by the app and the tests.
- **Streamlit:** Python framework for data apps. `@st.cache_resource` loads the model once; `st.session_state` remembers the Blind Circuit Challenge between clicks; `st.file_uploader` reads the CSV.
- **Input validation:** missing columns, text, out-of-range values, too short/long or gaps → a friendly message instead of a crash.
- **Tests:** `pytest` (59 tests since 2026-12-07; the feature tests use real recorded laps, not generated data), including Streamlit's `AppTest` that clicks the buttons of the real app.

## 15. Data integrity and provenance (checked 2026-12-07)

- **No dummy data in the ML system.** Training, validation, test, demo laps and app charts are real F1 telemetry or calculations on it. The only generated data was a sine-wave lap in the unit tests; it was replaced by two real laps (`tests/fixtures/`). "Dummy" in the notebook means scikit-learn's `DummyClassifier`: a chance-level baseline evaluated on the real test laps (`docs/REAL_DATA_AUDIT.md`).
- **Provenance chain:** F1 live timing → FastF1 (merges and interpolates channels; `Distance` = speed integrated over time) → TracingInsights archive (one JSON file per lap) → `src/collect_data.py` → `data/raw/`.
- **Proof that the data is real:** `src/build_provenance_manifest.py --remote` downloaded all 2,519 used laps again from the archive. All match, the SHA-256 of every original file is stored, and re-extracting the features reproduces the processed table exactly (difference 0.0). `results/provenance/dataset_manifest.csv.gz` lists every one of the 9,917 raw laps with its URL, eligibility and partition.
- **Reproduced result:** `src/reproduce_evaluation.py` re-runs the saved model: 620/620, identical predictions, all metrics 1.000. This repeats the same test; it is not new evidence.
- **Closed set:** a real 2024 Austrian GP lap is classified as "Silverstone" (score 0.46). The model cannot say "unknown".
- **Sampling rate:** resampling to 1,000 points reduces, but does not remove, the effect of the telemetry rate. With a third of the readings, single segments in braking zones moved by up to 20 km/h on a real Spa lap; the lap average moved by less than 0.1 km/h.
