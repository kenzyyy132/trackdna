# TRACK DNA
## An Explainable Machine Learning System for Formula 1 Circuit Recognition from Car Telemetry

Kenzy Amir Mahmoud (692400300) · Mohammad Mostafa Shalaby (692400135) · Group F1 · Instructor: Noha Yehia · Teaching assistant: Doha Khaled

---

### Abstract

We built a supervised classifier that identifies which of six Formula 1 circuits (Bahrain, Monaco, Monza, Silverstone, Spa-Francorchamps, Suzuka) a complete lap was driven on. It uses only the lap's car telemetry: speed, RPM, throttle, brake and gear along the lap. Real 2022–2025 F1 timing data (9,917 laps, 5.45 million telemetry samples) were cleaned with eight eligibility rules fixed in advance, giving 2,519 representative dry push laps. Each lap is converted to relative distance, resampled to 1,000 points and described by 273 features: 23 whole-lap statistics plus a "Circuit DNA" of 50 lap segments × 5 signals. K-Nearest Neighbors, a Decision Tree and a Random Forest were compared with leave-one-season-out cross-validation on 2022–2023 and validated on 2024. A default Random Forest was selected by a rule fixed in advance. On the 2025 season, held out until the model was locked, it classified **620 of 620 laps correctly** (accuracy and macro F1 = 1.000; lap-level 95 % CI 0.994–1.000, optimistic because laps from the same session are not independent). Leakage, duplicate and permutation checks found no flaw in the evaluation. SHAP explanations show that the model relies on circuit-specific places in the lap, such as hairpins, chicanes and long straights. A Streamlit application makes the model usable with uploaded laps and explains each prediction.

---

## 1. Problem definition

**Problem.** Telemetry archives (merged exports, renamed files, simulator data) can have missing or wrong circuit labels. Engineers and analysts would benefit from a tool that recognises the circuit from the driving data alone and shows *why*. The project also answers a general question: *does the way a car is driven around a lap contain a unique, recognisable fingerprint of the place?*

**Task.** Supervised multiclass classification on tabular data. One complete lap = one sample; target = `Circuit` (6 classes).

**Users and use.** Students, analysts and fans upload a lap (CSV) or choose a sample lap in the app. They receive the predicted circuit, a score for each circuit and an explanation on the track map.

**Objectives and success criteria (set before modelling).**
1. Build a leakage-free dataset from real telemetry with documented cleaning.
2. Show that segment features ("Circuit DNA") add value over whole-lap statistics.
3. Reach high accuracy and macro F1 (target ≥ 0.97) on a season the model has never seen.
4. Explain predictions globally and locally, and deploy a validated application.

**Excluded information (leakage prevention).** Circuit/event names, country, GPS/x-y position, file names, session/driver/team identifiers, season, timestamps, lap time and absolute circuit length are never model inputs.

## 2. Data

### 2.1 Source, collection and licence
The data are official Formula 1 timing and car telemetry, processed by the open-source FastF1 library. Since FastF1 3.10, the official archive requires a Formula 1 account (anonymous requests returned HTTP 401). We therefore downloaded the same FastF1-processed data from the public TracingInsights archive (`github.com/TracingInsights/<season>`) with our own resume-safe, logged script (`src/collect_data.py`). Collection: 32 sessions on 2026-12-05.
- 26 qualifying-type sessions: 24 Qualifying, the 2023 Spa Sprint Shootout and the 2025 Spa Sprint Qualifying.
- 6 practice sessions, added by the coverage fallback (Section 3).

Licence and terms (checked 2026-12-07): F1 data © Formula One World Championship Ltd, obtained via FastF1 / TracingInsights (unofficial). The TracingInsights archive is MIT/Apache-2.0-licensed and names academic work as an encouraged use, but it does not own the data. Formula 1's own Guidelines state that its timing data is protected by copyright and database rights, that it may not be used for text and data mining or with AI technology without an express licence, and that limited educational use excludes public postings. We have **no licence from Formula 1**. The full raw dataset is not redistributed, but this public repository and app do contain recorded telemetry (24 demo laps, 6 example laps, 2 test laps, 6 track outlines) and derived features of 2,519 laps. Details and sources: `docs/DATASET_PROVENANCE.md` §6 (checked 2026-12-07).

### 2.2 Data understanding
- **Lap table:** 9,917 laps × 29 columns (metadata: driver, team, compound, track status, accuracy flag, deletion, rainfall, pit flags, lap time…). Used only for cleaning, grouping and provenance, never as features.
- **Telemetry table:** 5,450,678 rows × 11 columns (Time, Distance, Speed, RPM, Throttle, Brake, nGear, DRS, keys); median 788 samples per lap.
- 31 drivers, 13 team names (10 teams; some were renamed), 4 seasons.

The full column list is in `docs/DATA_DICTIONARY.md`.

## 3. Data cleaning (notebook Task 1.4)

| Issue | Finding | Decision |
|---|---|---|
| Missing values | `LapTime_s` missing for 3,013 laps (30.4 %); `DeletedReason`/`QualifyingPart` missing by design; telemetry complete | laps without time removed (not imputed) |
| Duplicates | 0 duplicated laps, 0 duplicated telemetry samples | none |
| Invalid values | Throttle 100–104 % in 624 samples (59 laps); all other signals within physical limits | clip 100–105 % to 100 inside `validate_lap` |
| Non-representative laps | pit laps, inaccurate timing, deleted laps, yellow/SC/red flags, wet tyres, rain, slow laps | 8 eligibility rules (fixed before modelling) |
| Coverage | Silverstone 2022 and Spa 2024 qualifying were wet → 0 dry laps | pre-registered fallback: add FP1–FP3 of these two events with the same rules |
| Telemetry quality | `validate_lap`: columns, numeric types, ≤ 5 % bad rows, ranges, ≥ 150 samples, lap 3.0–7.5 km, no gap > 5 % | 2 laps rejected (telemetry file missing) |
| Outliers (IQR within circuit) | 0.1–1.8 % of laps per feature | kept: valid real laps (slipstream, small mistakes) |

Laps remaining after each rule: 6,904 → 4,524 → 4,522 → 4,407 → 4,251 → 3,654 → 3,598 → **2,521** (push-lap rule) → **2,519** clean laps (figure `results/figures/01_laps_before_after.png`).

## 4. Season-aware split (decided before EDA)

Laps from the same session are strongly correlated, so a random split would overestimate performance. We split by season:

| Partition | Seasons | Laps | Sessions | Drivers |
|---|---|---|---|---|
| Training (+ season CV) | 2022–2023 | 1,231 | 14 | 25 |
| Development validation | 2024 | 668 | 7 | 21 |
| Final test (held out) | 2025 | 620 | 7 | 21 |

Every session belongs to exactly one partition (checked). The 2025 data were excluded from EDA, feature selection and tuning.

## 5. Feature engineering

1. **Relative distance** (0–1) removes absolute lap length.
2. **Resampling** to 1,000 equally spaced points (`np.interp`) gives every lap the same shape.
3. **23 statistical features:** speed mean/median/max/min/std/range, RPM mean/std, throttle mean, full-throttle share, braking share, gear changes, mean gear, share of lap in each gear, high-speed (≥ 250 km/h) and low-speed (< 120 km/h) shares.
4. **Circuit DNA:** the lap is cut into N equal segments; per segment we compute mean speed, mean RPM, mean throttle, braking share and mean gear (N = 20 → 100 features; N = 50 → 250 features).
5. **Combined** = statistics + 50 segments = **273 features**.

The same function (`src/features.py::extract_features`) is used for training, the app and the tests.

**Feature-set comparison** (default models trained on 2022–23; `results/feature_set_comparison.csv`):

| Feature set | KNN 2024 F1 | DT 2024 F1 | RF 2024 F1 | mean 2024 F1 | mean season-CV acc |
|---|---|---|---|---|---|
| Statistical (23) | 0.9895 | 0.9163 | 0.9881 | 0.9646 | 0.9792 |
| Segments N=20 (100) | 1.0000 | 0.9965 | 1.0000 | 0.9988 | 0.9888 |
| Segments N=50 (250) | 1.0000 | 0.9977 | 1.0000 | 0.9992 | 0.9819 |
| **Combined (273)** | 1.0000 | 0.9977 | 1.0000 | **0.9992** | **0.9926** |

The Circuit DNA clearly improves on whole-lap statistics, most of all for the Decision Tree (0.916 → 0.998). The combined set was selected: it ties with N=50 on 2024 macro F1 and has the highest season-CV accuracy.

## 6. Exploratory data analysis (development data 2022–2024)

The notebook (Section 2.3) contains univariate and bivariate plots, IQR outliers, a correlation heatmap, VIF, circuit fingerprints, a "DNA barcode", season variation and PCA (figures 03–12). Main findings:

1. **Speed level separates the extreme circuits.** Monza: mean speed ≈ 275 km/h, top speed ≈ 344 km/h, ≈ 80 % full throttle. Monaco: mean ≈ 190 km/h, braking ≈ 23 % of the lap, ≈ 18 % of the lap below 120 km/h. Bahrain, not Monaco, has the most gear changes (≈ 50 vs ≈ 44).
2. **The middle four circuits overlap in whole-lap statistics.** Bahrain, Silverstone, Suzuka and Spa have similar mean speed and throttle use. This motivates the segment features.
3. **Event positions along the lap are circuit-specific and stable.** Braking zones and straights appear at the same relative positions in every season. The variation band across laps is narrow.
4. **Strong multicollinearity:** speed_median vs high_speed_pct r = 0.993; 9 of 14 statistics have VIF > 10 (max 607). This is harmless for KNN and trees but relevant to how importance is read.
5. **Generalisation risks:**
   - Mean circuit speed shifts 3–10 km/h between seasons.
   - One driver has a single development lap.
   - Class shares differ between partitions: Silverstone is 30 % of training (practice fallback) and Spa 35 % of validation.
   - Laps within a session are correlated.

   These risks justify season-based validation and macro metrics.

Class balance: largest/smallest class ratio 1.99, so no resampling was applied.

## 7. Preprocessing

`X` = the 273 features only, and `y` = `Circuit`. A schema check confirms that X contains no metadata and no missing or infinite values. Each model is wrapped in a scikit-learn `Pipeline`:
- `SimpleImputer(median)`, a safety net for new data;
- `StandardScaler` for KNN only;
- the classifier.

All steps are fitted only on training folds. Cross-validation uses `LeaveOneGroupOut` with season as the group (2 folds: 2023→2022 and 2022→2023).

## 8. Models and tuning

| Model | Principle | Default result: season-CV acc / 2024 macro F1 | Complexity |
|---|---|---|---|
| KNN | majority vote of the k most similar laps | 0.9983 / 1.0000 | stores 1,231 laps × 273 features |
| Decision Tree | sequence of threshold questions | 0.9794 / 0.9977 | depth 5, 6 leaves |
| Random Forest | 100 bagged trees with random feature subsets, majority vote | 1.0000 / 1.0000 | 1,228 nodes, mean depth 5.1 |

All three reach training accuracy 1.0; the relevant number is performance on unseen seasons.

**GridSearchCV** (season folds, refit on macro F1; `results/model_comparison.csv`):

| Model | Candidates | Best parameters | CV macro F1 | 2024 macro F1 |
|---|---|---|---|---|
| KNN | 24 | euclidean, k = 15, uniform | 1.0000 | 1.0000 |
| Decision Tree | 32 | entropy, unlimited depth | 0.9883 | 0.9936 |
| Random Forest | 32 | all 32 tie; best = defaults | 1.0000 | 1.0000 |

**Selection rule (fixed in advance):**
1. highest 2024 macro F1;
2. then the higher season-CV macro F1;
3. then the default configuration over a tuned one;
4. then the shorter fit time.

The default Random Forest, the tuned Random Forest and the tuned KNN tie at 1.000, so the **default Random Forest** (100 trees, `random_state = 42`) was selected. Before testing, a 3-fold leave-one-season-out CV on 2022–2024 gave 1.000 in every fold. The model was then refit on all 1,899 development laps and locked.

**Detailed validation evidence (Academic Appendix).** The companion notebook `notebooks/TRACK_DNA_Academic_Appendix.ipynb` uses development data (2022–2024) only. It shows every number behind this section:

| Model (default) | Fold 1: 2023→2022 acc. | Fold 2: 2022→2023 acc. | CV accuracy (mean ± SD) | CV macro F1 (mean ± SD) | Train–CV gap | Out-of-fold errors (of 1,231) |
|---|---|---|---|---|---|---|
| KNN | 0.9986 | 0.9980 | 0.9983 ± 0.0003 | 0.9982 ± 0.0005 | 0.0017 | 2 |
| Decision Tree | 1.0000 | 0.9588 | 0.9794 ± 0.0206 | 0.9694 ± 0.0306 | 0.0206 | 21 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 | 0 |

The findings:

* **Decision Tree.** 18 of its 21 out-of-fold errors are 2023 Spa laps classified as Suzuka. The cause is one threshold (`segment_30_mean_speed ≤ 285.25 km/h`) that separated the two circuits in 2022 by only 0.08 km/h. This is a variance problem that limiting the depth cannot fix: trees of depth ≤ 4 underfit.
* **Grid search.** All 88 candidates are listed in the appendix. Most of them tie at the ceiling: 14/24 KNN, 16/32 DT and 32/32 RF. The tuned Decision Tree is better in CV (0.9883) but worse on 2024 (4 errors vs 1). With only two folds, tuning results are noisy, and the appendix (§8) discusses this limitation.
* **Season folds.** On the same laps, 5 random folds would have reported 0.9992 accuracy for the Decision Tree instead of 0.9794. Season folds are the stricter and more realistic test.

## 9. Final evaluation on 2025 (decisions locked before the test)

| Metric | Value |
|---|---|
| Accuracy | **1.000** (620 / 620) |
| Macro precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| One-vs-rest ROC-AUC (macro) | 1.000 |
| 95 % Clopper-Pearson interval for accuracy (laps treated as independent) | [0.9941, 1.0000] |

Every circuit has precision and recall 1.000, and the confusion matrix is diagonal (figure 15).

**Baselines on the same test laps:**

| Model | Accuracy | Macro F1 |
|---|---|---|
| Most frequent class | 0.1419 | 0.0414 |
| Stratified random guess | 0.1919 | 0.1892 |
| Depth-3 tree on 23 statistics | 0.6887 | 0.5558 |
| **TRACK DNA (RF, 273 features)** | **1.0000** | **1.0000** |

**Checks because the score is perfect** (notebook 3.6.1):
1. **No duplicates:** 0 identical feature rows and 0 shared sessions between development and test data.
2. **Test laps are not near-copies of training laps:** a test lap is on average further from its nearest development lap than development laps are from each other (median distance 4.95 vs 4.13).
3. **Label-permutation test:** a model trained on shuffled labels reaches 0.166 on 2024 (chance level).
4. **Feature list:** no identifying column among the features.

The perfect score is therefore not explained by leakage. It is plausible because every circuit has a fixed and unique sequence of corners, and the six selected circuits differ strongly. The interval treats the 620 laps as independent, which they are not: a driver's laps in one session are near-identical, and all test laps come from 7 sessions on 6 weekends. Counting units instead of laps, the 95 % lower bound is 0.974 for 140 driver-sessions and only 0.59 for 7 sessions (`docs/FINAL_AUDIT.md` §9). The honest conclusion: no error was observed on a full new season, which is strong evidence for these six circuits, but not "never wrong", and the lap-level bound is optimistic.

**Process integrity.** During development, one automated run of an unfinished notebook executed the test cell by accident (a guard that should stop development runs before the test section had not been installed). It computed predictions in memory and crashed in the next cell; nothing was printed, saved or viewed, and no decision changed. The sanity checks above were added after the first official test run; they are diagnostics and changed nothing. Full account: `docs/FINAL_AUDIT.md` §3. Strictly, the test laps were therefore evaluated more than once: the accidental unobserved run, the official run, and an identical re-run after adding text. On 2026-12-07 the saved model was run again on the same laps to reproduce the numbers (`src/reproduce_evaluation.py`: identical). No choice was made or changed after any test result; the requirements checklist marks this item PARTIAL.

## 10. Error analysis, reliability and robustness

**Error analysis.** There are no misclassified test laps, so we studied the least confident predictions (figure 16).
- The weakest prediction is a 2025 Suzuka lap with a top score of 0.90 (runner-up Silverstone, 0.08).
- The next weakest are several Spa laps at 0.92–0.93, also with Silverstone as runner-up.
- These circuits are fast and flowing with similar speed levels, and the 2024 Spa training laps come partly from practice.
- Even these laps follow the average fingerprint of their true circuit closely.
- Accuracy is 1.0 for every team and for sprint qualifying laps.

**Reliability.**
- Model scores are the share of trees voting for each circuit. They are labelled "model scores" because they are **not calibrated probabilities**.
- 619 of 620 test laps have a top score > 0.9, and the smallest margin over the runner-up is ≈ 0.82.
- The reliability diagram (figure 17) shows that the scores are, if anything, under-confident.

**Robustness** (descriptive; the model was not changed; `results/robustness.csv`):

| Check | Laps | Accuracy |
|---|---|---|
| Drivers never seen in 2022–2024 (ANT, BEA, BOR, DOO, HAD) | 123 | 1.000 |
| Every 2nd telemetry sample (≈ 4 Hz) | 620 | 1.000 |
| Gaussian sensor noise (speed σ 5 km/h, RPM σ 200, throttle σ 3 %) | 620 | 1.000 |
| Wet-weather laps (intermediates/rain; the laps themselves were never used for training) | 431 | 1.000 |
| Half lap (2,689 m) | 1 | rejected by validation |

These checks are descriptive and limited. The noise is independent per sample and is largely averaged out by the segment means. The wet-weather check covers only Silverstone and Spa, and all wet laps come from 2022–2024 events whose dry laps are in the final model's training data. Details: `docs/FINAL_AUDIT.md` §11.

## 11. Explainable AI

We used SHAP `TreeExplainer`, which is exact for tree ensembles. The additivity check confirms that base value + sum of SHAP values = model score. Figures 18–22 show the results.

- **Global, by signal:** speed ≈ 36 %, gear ≈ 28 %, throttle ≈ 15 %, lap statistics ≈ 8 %, braking ≈ 7 %, RPM ≈ 6 % of the mean |SHAP|. Speed and gear in a segment describe the corner type at that position.
- **Top features:** `segment_10_mean_speed`, `speed_min`, `segment_22_mean_throttle`, `segment_25_mean_speed`, `segment_09_mean_throttle`. The built-in impurity importance agrees on 13 of the top 15 features.
- **Position on track** (most important segments per circuit):

  | Circuit | Segments | Corresponding place |
  |---|---|---|
  | Spa | 3 and 49 | La Source hairpin after the line; final chicane |
  | Suzuka | 47 | final chicane |
  | Monaco | 17–19 and 41 | the hairpin, ≈ 50 km/h |
  | Monza | 3, 9, 22 | long full-throttle straights |

  These places match well-known characteristics of the circuits.
- **Local:** a 2025 Monaco lap (score 0.99) is recognised by its small high-speed share (22.5 % of the lap above 250 km/h), very low speed in segment 45 (≈ 98 km/h) and heavy braking in segment 43. A Spa lap (0.94) is recognised by low RPM in segment 49, 8th gear in segment 9 and a minimum speed of ≈ 80 km/h.

**Limitations of the explanations.**
- SHAP explains the model's associations, not physical causes.
- Correlated neighbouring features share credit.
- The explanations depend on the training data, which are mostly qualifying laps.

**Possible bias in the explanations** (added 2026-12-07; counts from `data/processed/lap_features.csv.gz`, 1,899 laps of 2022–2024 used by the final model):
- **Session mix differs by circuit.** All 302 Silverstone 2022 laps and all 232 Spa 2024 laps are practice laps; every other circuit-season is qualifying-type. For these two circuits, part of what SHAP shows was learned from practice driving (more fuel, mixed programmes), and the classes differ in more than layout alone.
- **Unequal class shares.** The classes range from Silverstone 23.3 % to Suzuka 11.7 % of the training laps. SHAP values start from each class's base value (the average training score), so the explanations of different classes do not start from the same point.
- **Unequal driver and team shares.** Top teams reach Q3 and drive more laps: Mercedes has 249 laps, Kick Sauber 42; the top 5 of 26 drivers have 32 % of the laps; one driver (COL) has 1 lap. The fingerprints are therefore weighted towards fast drivers' lines.
- **One era of cars.** The explanations describe 2022–2025 cars and dry, maximum-attack laps; for other conditions they are untested.

## 12. Application and deployment

- **Saved model:** `models/track_dna_model.joblib` holds the complete fitted pipeline, the feature configuration, the feature order, the class labels and the real metrics. Reloading it reproduces all 620 test predictions exactly.
- **Shared prediction code:** `src/predict.py::predict_lap` validates the lap, extracts the features with the shared function, checks the schema and predicts. The app and the tests use it.
- **Streamlit app** (`app.py`, launched locally; dark racing theme). Its tabs:
  - **Race Control:** choose a sample lap or upload a CSV → predicted circuit, scores for all circuits, an evidence map on the track outline, telemetry vs the circuit average, and a local SHAP explanation in plain sentences.
  - **Blind Circuit Challenge:** the user guesses the circuit of a hidden real lap, then the model answers.
  - **Circuit Lab:** fingerprints and statistics of the six circuits.
  - **Model Performance:** real metrics, comparison of models and stages, confusion matrix, robustness.
  - **Explainable AI:** global SHAP and segment maps.
  - **About:** project information and team placeholders.
- **Input validation:** missing columns, text, out-of-range values, too short/long laps and gaps produce a clear message, not a crash. After the final evaluation, a completeness heuristic was added on the app path only (`check_lap_completeness`): `Distance` must start at the line, and speed/gear at the end must match the start. Its thresholds were set on 2022–2024 laps, and it rejects none of 1,899 complete development laps. It catches about one third of part-laps cut from real development laps (6,489 cuts) that pass the length check, plus all part-laps that keep their original distances. It is not part of the evaluated pipeline. Scores are labelled as uncalibrated.
- **Testing:**
  - `pytest`: 29 tests pass. They cover feature extraction, the completeness check, five kinds of invalid input, the artifact contents, sample-lap predictions, determinism, SHAP additivity, and the Streamlit identify and blind-challenge flows (`AppTest`).
  - A headless-browser check opened every tab and uploaded valid and invalid files, with no exceptions.

## 13. Limitations and ethical considerations

1. **Closed set of six circuits.** A lap from another circuit is always assigned to one of the six; there is no "unknown" class.
2. **The circuits are very different.** Similar layouts would be harder to tell apart.
3. **Mostly qualifying laps.** Race laps (traffic, fuel and tyre saving) and new regulations (2026 cars) were not tested and may require retraining.
4. **Incomplete-lap detection is limited.** Telemetry alone cannot prove that a lap is complete. The length range (3.0–7.5 km) plus the start/end heuristic catch many, but not all, part-laps, and the heuristic would reject 1 of 620 genuine 2025 laps. Users must upload complete laps.
5. **The data source is unofficial** (an archive of FastF1-processed timing data), and the signals are coarse: ≈ 4–8 Hz and on/off brake.
6. **Scores are vote shares,** not probabilities.
7. **Validation with only two season folds.** Each CV estimate is the mean of two scores. Many tuning candidates tie at 1.000, so the validation data cannot rank the best models; the choice was made by a tie-break rule fixed in advance (Academic Appendix §8).
8. **Ethics.** Driver codes are public sports data and are used only for cleaning and robustness analysis, never as features. No personal data beyond public race results are processed. Data rights are an open issue: Formula 1's Guidelines reserve text and data mining and AI use and exclude public postings from educational use, and we hold no F1 licence (`docs/DATASET_PROVENANCE.md` §6).

## 14. Conclusion

A complete lap of car telemetry contains enough information to identify these six Formula 1 circuits reliably, without circuit name, GPS, lap time or track length. The key step is the representation: aligning laps by relative distance and describing *where* the car brakes, accelerates and changes gear. Whole-lap statistics alone are much weaker. A simple, default Random Forest generalised from 2022–2024 to the unseen 2025 season without a single error, and SHAP shows that it relies on the same corners an engineer would point at. An exploratory check on development data supports the importance of the representation: a plain Logistic Regression is also perfect with the Circuit DNA features but makes 6 errors on 2024 with the whole-lap statistics alone. The segment features make the six circuits almost linearly separable (Academic Appendix §9). This was not used to change the locked model.

**Future work:**
- more circuits and an "unknown circuit" option, e.g. a distance or score threshold validated on held-out circuits;
- race and simulator laps;
- recognition of partial laps;
- score calibration.

## References

1. Course material: *ML_Project_Requirements_Final.pdf*; project proposal *TRACK_DNA_Project_Proposal.pdf*.
2. FastF1 — Python package for accessing Formula 1 timing and telemetry data. https://github.com/theOehrly/Fast-F1
3. TracingInsights — public archives of FastF1-processed F1 data. https://github.com/TracingInsights
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
5. Breiman, L. (2001). Random Forests. *Machine Learning* 45(1), 5–32.
6. Breiman, L., Friedman, J., Olshen, R., Stone, C. (1984). *Classification and Regression Trees*. Wadsworth.
7. Cover, T., Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory* 13(1), 21–27.
8. Lundberg, S. M., Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS* 30.
9. Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence* 2, 56–67.
10. Clopper, C. J., Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika* 26(4), 404–413.
11. Ojala, M., Garriga, G. C. (2010). Permutation tests for studying classifier performance. *JMLR* 11, 1833–1863.
12. Streamlit documentation. https://docs.streamlit.io

## Appendix A — Reproduction

See `README.md`: create the virtual environment, run `src/collect_data.py` (plus the two practice-session commands), execute `notebooks/TRACK_DNA.ipynb` (and optionally `notebooks/TRACK_DNA_Academic_Appendix.ipynb`, development data only, about 2.5 minutes), run `pytest`, and launch the app with `python -m streamlit run app.py`.

## Appendix B — Suggested demo script (≈ 3 minutes)

Recording instructions, including the ML Notebook page: `docs/DEMO_RECORDING.md`.

1. **Race Control:** pick a sample lap → *Identify circuit* → show the verdict, scores, evidence map and explanation sentences.
2. Upload an invalid CSV (e.g. only two columns) → friendly error message.
3. **Blind Circuit Challenge:** guess a hidden lap, then reveal the model's answer.
4. **Model Performance:** the season split, the 1.000 test result with its confidence interval, and the baselines.
5. **Explainable AI:** the signal shares and the segment map per circuit.
