# TRACK DNA — Experiment Log

Each entry: date, goal, data, configuration, actual results, conclusion. Results are copied from files in `results/` produced by the code — never typed by hand.

---

## E0 — Decisions fixed BEFORE any model was trained (2026-12-05)

**Sample definition:** one complete lap = one sample. Target = `Circuit` (6 classes).

**Data scope:** qualifying-type sessions (Qualifying, Sprint Shootout 2023, Sprint Qualifying 2025) of the 6 events, seasons 2022–2025. Source: TracingInsights archive of FastF1 data (see PROJECT_PROGRESS checkpoint 2).

**Lap eligibility rules** (metadata only, never model output; `src/dataset.py::flag_eligibility`):

| Rule | Reason |
|---|---|
| has lap time | incomplete laps have no time |
| not pit-out / pit-in lap | out-laps and in-laps are slow, not representative |
| IsAccurate (FastF1) | timing/telemetry synchronisation reliable |
| not deleted | track-limit / deleted laps |
| TrackStatus only green ("1") | yellow / SC / VSC / red-flag laps are disturbed |
| slick compound (SOFT/MEDIUM/HARD) | dry conditions |
| no rainfall during the lap | dry conditions |
| lap time ≤ 107 % of the session's fastest clean lap | removes cool-down / aborted laps (official 107 % rule) |
| telemetry passes `validate_lap` | coverage 3–7.5 km, ≥150 samples, gaps ≤5 %, valid ranges |

Coverage fallback policy (decided in advance): if any circuit-season had fewer than 30 eligible laps, practice sessions of the same event would be added with the same rules. (Checked after collection — see E1.)

**Evaluation design:**
- 2022–2023 = training (+ leave-one-season-out CV = 2 folds, every fold contains all 6 circuits).
- 2024 = development validation (model / feature selection).
- 2025 = final test, used exactly once after the model is locked. Not used for EDA, feature selection or tuning.
- Final model is refit on 2022–2024 before the single test evaluation.
- Features never include: circuit/event names, country, GPS/x-y position, file names, session IDs, driver/team IDs, season, timestamps, lap time, absolute circuit length.

**Metrics:** accuracy and macro F1 (primary), macro precision/recall, confusion matrix, one-vs-rest ROC-AUC.

---

## E1 — Feasibility experiment v1 (2026-12-05) — `src/feasibility_experiment.py`

**Data:** qualifying-type sessions 2022–2024 only (2025 filtered out before feature extraction). Train 2022–2023 (929 laps), validate 2024 (436 laps). Default models.

Eligible laps per circuit-season:

| Circuit | 2022 | 2023 | 2024 |
|---|---|---|---|
| Bahrain | 81 | 75 | 83 |
| Monaco | 107 | 137 | 137 |
| Monza | 78 | 104 | 76 |
| Silverstone | **0** | 72 | 69 |
| Spa-Francorchamps | 72 | 52 | **0** |
| Suzuka | 81 | 70 | 73 |

**Results (actual, `results/feasibility_results_v1.csv`):**

| features | KNN val acc | DT val acc | RF val acc | season-CV acc (KNN/DT/RF) |
|---|---|---|---|---|
| statistical (23) | 1.0000 | 0.9862 | 1.0000 | 0.923 / 0.903 / 0.928 |
| segments N=20 (100) | 1.0000 | 0.9656 | 1.0000 | 0.929 / 0.889 / 0.929 |
| segments N=50 (250) | 0.9977 | 0.9977 | 1.0000 | 0.929 / 0.881 / 0.929 |
| combined (273) | 0.9977 | 1.0000 | 1.0000 | 0.929 / 0.912 / 0.929 |

**Diagnosis:** Silverstone 2022 and Spa 2024 qualifying were wet → 0 eligible laps. Consequences: (1) the 2023 CV fold contains Silverstone but its training fold (2022) does not → ~7 % of the CV fold is impossible, capping season-CV at ≈0.93; (2) the 2024 validation set has only 5 classes (no Spa), so it cannot validate Spa at all.

**Conclusion:** the task is clearly feasible (≥ 99.8 % on 5 validation classes for RF), but class coverage is broken. Apply the pre-registered coverage fallback (E0): add **practice sessions** (FP1–FP3) of every event with < 30 eligible qualifying laps, using exactly the same eligibility rules. Affected: 2022 British GP, 2024 Belgian GP (2025 to be checked with the same rule once collected — rule depends only on lap counts, not on results).

## E2 — Coverage fallback + feasibility v2 (2026-12-05)

Collected FP1–FP3 for 2022 British GP and 2024 Belgian GP (`collect_data.py --sessions "Practice 1" "Practice 2" "Practice 3"`). FP1 2022 Silverstone and FP3 2024 Spa were wet → 0 eligible laps (rules work as intended). Eligible laps added: Silverstone 2022 = 302 (FP2 173 + FP3 129), Spa 2024 = 232 (FP1 135 + FP2 97). 2025 already had ≥ 76 laps for every circuit → no fallback for the test season.

Eligible laps per circuit-season (final): Bahrain 81/75/83/76, Monaco 107/137/137/132, Monza 78/104/76/99, Silverstone 302/72/69/88, Spa 72/52/232/131, Suzuka 81/70/73/94 (2022/2023/2024/2025).

**Results v2** (`results/feasibility_results_v2.csv`; train 1231 laps 2022–23, validate 668 laps 2024, default models):

| features | season-CV acc KNN / DT / RF | 2024 val acc KNN / DT / RF |
|---|---|---|
| statistical (23) | 0.9937 / 0.9494 / 0.9944 | 0.9895 / 0.9371 / 0.9880 |
| segments N=20 (100) | 1.0000 / 0.9665 / 1.0000 | 1.0000 / 0.9970 / 1.0000 |
| segments N=50 (250) | 0.9976 / 0.9482 / 1.0000 | 1.0000 / 0.9985 / 1.0000 |
| combined (273) | 0.9983 / 0.9794 / 1.0000 | 1.0000 / 0.9985 / 1.0000 |

**Conclusions:** (1) the coverage fix removed the artificial 0.93 CV ceiling; (2) segment fingerprints clearly beat whole-lap statistics (all models; DT +6 points on validation); (3) KNN and RF are already perfect on 2024 with defaults; the single Decision Tree is the weakest and least stable. Proceed to the full notebook. 2025 not touched.

## E3 — Notebook: feature-set selection, baselines, tuning, model selection (dev data only)

Train 1231 laps (2022–23), validation 668 laps (2024). Season folds: train 2023→val 2022 (721), train 2022→val 2023 (510).

**Feature sets** (avg of 3 default models, 2024 macro F1 / season-CV acc): Combined 0.9992 / 0.9926 · Seg50 0.9992 / 0.9819 · Seg20 0.9988 / 0.9888 · Statistical 0.9646 / 0.9792 → **Combined (273)** selected (tie on F1, higher CV).

**Defaults (combined features):** KNN CV 0.9983, 2024 1.0000 · DT CV 0.9794 (SD 0.021), 2024 0.9985 (macro F1 0.9977), depth 5, 6 leaves · RF CV 1.0000, 2024 1.0000, 100 trees, mean depth 5.1.

**GridSearchCV (season folds, refit macro F1):** KNN 24 cand. → euclidean, k=15, uniform: CV 1.0000, 2024 1.0000 · DT 32 cand. → entropy, depth None: CV 0.9924, 2024 0.9940 · RF 32 cand. → all 32 tie at 1.0000; best = defaults (100 trees, sqrt): 2024 1.0000.

**Selection (rule fixed in advance):** RF Default (tie with RF Tuned and KNN Tuned at 1.0000; default preferred). 3-fold LOSO-CV on 2022–2024: 1.0/1.0/1.0. Final model refit on 1899 laps (2022–2024), locked before test.

## E4 — Final test, robustness and explainability (2025 season, used once)

**Final model:** Random Forest, default settings (100 trees, `random_state=42`), combined features (273), median imputer, refit on 1,899 laps 2022–2024.

**Final test 2025** (620 laps, 7 sessions, 21 drivers; `results/final_metrics.json`): accuracy 1.000, macro precision 1.000, macro recall 1.000, macro F1 1.000, one-vs-rest ROC-AUC 1.000, **0 errors**. Exact 95 % Clopper-Pearson interval for accuracy: [0.9941, 1.0000].

**Baselines on the same test laps** (`results/baselines.csv`): most frequent class 0.1419 (F1 0.0414) · stratified guess 0.1919 (F1 0.1892) · depth-3 tree on 23 statistics 0.6887 (F1 0.5558).

**Integrity checks for a perfect score:** 0 identical feature rows between development and test; 0 shared sessions; median distance test → nearest development lap 4.95 vs development → nearest other development lap 4.13 (min 2.27); model trained on shuffled labels → 2024 accuracy 0.166 (≈ chance); no identifying columns among the features.

**Error / reliability analysis:** no errors → least confident laps studied. Lowest top score 0.90 (2025 Suzuka, LAW lap 2, runner-up Silverstone 0.08); the next ones are Spa laps at 0.92–0.93 with Silverstone runner-up. 619/620 laps have a top score > 0.9.

**Robustness** (`results/robustness.csv`, model unchanged): unseen drivers ANT, BEA, BOR, DOO, HAD (123 laps) 1.000 · every 2nd sample 1.000 · Gaussian noise (speed σ 5 km/h, RPM σ 200, throttle σ 3 %) 1.000 · 431 wet laps (Silverstone + Spa, never used in training) 1.000 · half lap (2,689 m) rejected by validation.

**SHAP (TreeExplainer, additivity verified):** signal shares speed ≈ 36 %, gear ≈ 28 %, throttle ≈ 15 %, lap statistics ≈ 8 %, braking ≈ 7 %, RPM ≈ 6 %. Top features: segment_10_mean_speed, speed_min, segment_22_mean_throttle, segment_25_mean_speed, segment_09_mean_throttle. Top segments per circuit: Bahrain 47/21/3, Monaco 41/17/19, Monza 3/9/22, Silverstone 10/25/22, Spa 3/49/9, Suzuka 47/3/19. Impurity importance vs SHAP: 13 of the top 15 agree.

**Deployment check:** saved artifact reloaded → reproduces all 620 test predictions and scores exactly; `predict_lap()` on the 24 saved sample laps agrees with the notebook; `pytest` 26 passed.

## E5 — Final audit: post-evaluation software changes (2026-12-05) — NO model change

The locked model and every reported result are unchanged. Full audit: `docs/FINAL_AUDIT.md`.

- **Completeness heuristic for uploaded laps** (`features.check_lap_completeness`, app path via `predict_lap`; not used to build the training data):
  - rules: `Distance` must start within 50 m of 0; speed (≤ 60 km/h) and gear (≤ 2) differences between the first and last 1 % of the lap;
  - calibration on **2022–2024 laps only**: maxima over 1,899 complete laps were 6.5 m, 54 km/h and 1.5 gears → 0 false rejections; 33.4 % of 6,489 simulated part-laps (re-zeroed) detected; 100 % of part-laps that keep their original distances.
- **Software regression** on all 2,519 clean laps, after the thresholds were fixed: 1 complete 2025 lap rejected (`2025_Monaco_Qualifying_BEA_12`). Thresholds were not changed (no test-guided tuning).
- **Regression of the saved evaluation:** the saved model + saved features reproduce all 620 saved test predictions exactly; SHAP recomputation equals `results/shap_global.csv` exactly.
- **Clustered confidence bounds** (reporting only): 95 % lower bound 0.994 (620 laps), 0.974 (140 driver-sessions), 0.59 (7 sessions).
- `pytest`: 29 passed (3 new completeness tests).

## E6 — Academic appendix (2026-12-05) — development data only, NO model change, NO selection
Notebook `notebooks/TRACK_DNA_Academic_Appendix.ipynb` (75 cells, executed without errors). It reads only the 2022–2024 rows (2025 rows are discarded inside each 500-row chunk while reading, and an assert checks this). Every experiment below is **descriptive**: nothing was tuned, selected or changed because of it.
- **Reproduction checks:** per-fold scores, all 88 grid candidates, and the CV and 2024 macro F1 of `results/model_comparison.csv` are reproduced exactly (automatic asserts). The locked model and 6 final-evaluation files are unchanged (os.stat before and after).
- **CV-scheme comparison** (default models, 2022–23): Decision Tree accuracy season folds 0.9794 ± 0.0206 vs 5 random stratified folds 0.9992 ± 0.0016 vs 5 session-grouped folds 0.9964 ± 0.0072. KNN and Random Forest are almost unchanged. Session-grouped folds can contain only 2 circuits per validation fold, so they were not adopted.
- **Decision Tree complexity curve** (`max_depth` 1–10, None): underfits at depth ≤ 4 (validation macro F1 0.23–0.79); from depth 5 onwards identical to the default (0.9694). The default tree has depth 5 and 6 leaves.
- **Out-of-fold errors:** KNN 2, Decision Tree 21 (18 × 2023 Spa → Suzuka at `segment_30_mean_speed ≤ 285.25`), Random Forest 0.
- **Exploratory Logistic Regression / SVM** (not candidates):
  - LR and linear SVM reach CV 1.000 and 2024 1.000; LR is perfect for every C from 0.0001 to 10;
  - with only the 23 statistical features, LR makes 6 errors on 2024;
  - RBF-SVM: default gamma gives 4 errors on 2024, gamma = 1e-4 (C ≥ 1) gives CV 1.000;
  - runtime: every model takes < 0.1 s per uploaded lap including feature extraction (≈ 17–20 ms).
