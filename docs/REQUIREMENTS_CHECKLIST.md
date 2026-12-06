# TRACK DNA — Requirements Checklist

Source: `References/ML_Project_Requirements_Final.pdf` (pages 1–5). "NB §" = section of `notebooks/TRACK_DNA.ipynb`. All items verified on 2026-12-05 by executing the notebook end-to-end (0 errors) and `pytest` (29 passed after the audit). Independent audit with evidence: `docs/FINAL_AUDIT.md`.

## 01 Problem definition & data understanding
| Requirement | Implementation | Evidence |
|---|---|---|
| Real-world problem, users, why ML | NB §1.1, README, FINAL_REPORT §1 | text |
| Objectives, expected output, measurable success criteria | NB §1.1 (target 97–100 % accuracy / macro F1 on unseen season) | text |
| Dataset source, collection method, licence, limitations | NB §1.2, DATA_DICTIONARY §1, `src/collect_data.py` | collection log table (32 sessions) |
| Load data, random records, shape, dtypes | NB §1.3 | lap table 9,917 × 29; telemetry 5.45 M rows |
| Column names, statistics, unique counts | NB §1.3 | `describe()`, `nunique()` tables |
| Task type | NB header: supervised multiclass classification | text |
| Target and meaningful inputs | NB §1.3 feature-role table | table |
| Target balance / class frequencies | NB §1.3 crosstab, §2.3 A | max/min class ratio 1.99 |
| Flag IDs, personal identifiers, leakage | NB §1.3 role table, §2.4 schema check, §3.6.1 check (4) | assert: no forbidden columns |
| Who benefits, how the app is used | NB §1.1 | text |

## 02 Data cleaning
| Requirement | Implementation | Evidence |
|---|---|---|
| Missing values + justified handling | NB §1.4.1 | LapTime missing 3,013 → removed (no imputation of laps) |
| Duplicates | NB §1.4.2 | 0 duplicate laps / telemetry rows |
| Invalid values, types, misleading labels | NB §1.4.3, `validate_lap` | 624 throttle samples > 100 % → clipped; range table |
| Outliers (IQR / z / plots) | NB §2.3 C (IQR within circuit), boxplots §2.3 B | outlier table (0.1–1.8 % of laps) |
| Justify keeping/removing outliers | NB §2.3 C | kept: valid real laps |
| Before/after evidence | NB §1.4.4 waterfall, §1.4.7 table + figure 01 | 9,917 → 2,519 laps |

## 03 EDA
| Requirement | Implementation | Evidence |
|---|---|---|
| Histograms / density | NB §2.3 A | figures 04, 05 |
| Boxplots | NB §2.3 B | figure 06 |
| Count plots | NB §2.3 A | figures 03, 05 (brake, gear) |
| Skewness / kurtosis (optional) | NB §2.3 A | table |
| Correlation heatmap | NB §2.3 E | figure 08 |
| Scatter plots | NB §2.3 D | figure 07 |
| Feature vs target | NB §2.3 B, D | boxplots by circuit, scatter |
| GroupBy summaries | NB §2.3 D | circuit summary table |
| VIF | NB §2.3 E | VIF table |
| Unusual patterns / invalid combinations | NB §1.4.4 (weather/tyre), §2.3 C | tables |
| PCA (optional) | NB §2.3 G | figure 12 |
| Rare categories | NB §2.3 G | COL 1 lap; smallest cells |
| ≥ 3 evidence-based findings | NB §2.3 H (5 findings) | text |
| Explain important figures, link to features/risks | interpretations after figures | text |
| F1-specific plots | NB §2.3 F | figures 09, 10, 11 |

## 04 Preprocessing
| Requirement | Implementation | Evidence |
|---|---|---|
| Define X and y | NB §2.4 | code |
| Appropriate split (group/time-aware) | NB §2.1 season split + LeaveOneGroupOut | split table, integrity asserts |
| Fit transforms on training only | Pipelines (imputer, scaler) inside CV | NB §2.4 `make_pipeline` |
| New features justified | NB §2.2 feature tables | text |
| Record created/modified/removed features | NB §2.2, §1.3 roles, DATA_DICTIONARY §4 | tables |
| Compare with/without new features | NB §2.5 | `results/feature_set_comparison.csv` |
| Class imbalance only if needed | NB §2.3 A, §2.4 (ratio 1.99 → no resampling) | text |

## 05 Build & train models
| Requirement | Implementation | Evidence |
|---|---|---|
| Three different algorithms, researched | KNN, DT, RF — NB §3.1 | research table |
| Consistent features and pipelines | NB §2.4/§3.2 same X, same folds | code |
| Default baselines before tuning | NB §3.2; default hyperparameters listed in Appendix §3 | baseline table; `get_params()` table |
| Validation scores, runtime, complexity | NB §3.2 | fit s, predict ms/lap, depth/leaves/nodes |
| Appropriate CV | leave-one-season-out (2 folds); 3 folds on 2022–24 | NB §2.4, §3.5. Appendix §4–5: exact folds, per-fold scores, mean ± SD (accuracy and macro F1), train–validation gaps, and why season folds rather than random folds (`results/academic_review/cv_fold_assignment.csv`, figures A01–A03) |
| Tune documented hyperparameters on training data | GridSearchCV, NB §3.3 | 24/32/32 candidates; all 88 candidates with fold scores in Appendix §7 (`results/academic_review/grid_*.csv`) |
| Default vs tuned, justify selection | NB §3.4; Appendix §7.4–7.5 (ranks of the defaults, ties, default-vs-tuned with SD) | `results/model_comparison.csv`, figures 14 and A07 |

## 06 Evaluation, error analysis, reliability
| Requirement | Implementation | Evidence |
|---|---|---|
| Accuracy, precision, recall, F1 | NB §3.6 | all 1.000 on 620 test laps |
| ROC-AUC (if suitable) | NB §3.6 one-vs-rest | 1.000, figure 15 |
| Confusion matrix | NB §3.6 | figure 15, `results/confusion_matrix.csv` |
| Error analysis | NB §3.7 (0 test errors → least confident laps studied); development-stage error analysis in Appendix §6 (out-of-fold predictions, classification reports, confusion matrices, DT decision path) | figures 16, A04, A05 |
| Reliability: score interpretation, no calibrated claims | NB §3.8.1, app labels "model score" | figure 17 |
| Select by validation, test once | NB §3.4–3.6, EXPERIMENT_LOG E3 | selection fixed before test; one accidental, unobserved execution documented in FINAL_AUDIT §3 |
| Extra checks for a perfect score | NB §3.6.1 (CI, duplicates, permutation test) | outputs |
| Robustness | NB §3.8.2 | `results/robustness.csv` |

## 07 Explainable AI
| Requirement | Implementation | Evidence |
|---|---|---|
| Suitable method | SHAP TreeExplainer (exact for RF); additivity verified | NB §3.9 |
| Global behaviour | top-20 features, signal shares, segment importance, track maps | figures 18–21 |
| Local behaviour | waterfall plots for two test laps; app explanations | figures 22 |
| Plain-language explanation | NB §3.9 interpretations, app sentences | text |
| Compare with domain knowledge; bias & limitations | NB §3.9 global interpretation | text |

## 08 Application & deployment
| Requirement | Implementation | Evidence |
|---|---|---|
| Save & reload full fitted pipeline | `models/track_dna_model.joblib`; reload check | NB §3.10 asserts; test_predict_and_app |
| Streamlit interface matching the use case | `app.py` + `showcase/` (20-page academic showcase; Live Demo · Race Control with step-by-step prediction and the blind challenge; circuit labels hidden until after the prediction) | AppTest (every page renders, demo flows), Playwright browser check (2026-12-06) |
| Validate fields, types, ranges, missing entries, unknown categories | `features.validate_lap` + `check_lap_completeness` (app path); no categorical inputs; an unknown circuit cannot be detected (stated in the app) | tests (17 + 5 invalid-input cases) |
| Friendly errors, no crash | app error messages | browser test: missing columns, half lap, binary file, part-laps (FINAL_AUDIT §12) |
| Same feature schema as trained pipeline | `predict_lap` asserts feature order | test_artifact_contents |
| Prediction + XAI output | Live Demo steps 1–6: raw telemetry → fingerprint → 273-value feature vector → scores → SHAP explanation → reveal; Explainable AI page (global + local) | screenshot, AppTest |
| Scores labelled (not calibrated probabilities) | app note under scores | text |
| Local launch instructions | README §4 | — |
| GUI complements the notebook | every app page names its notebook / appendix section and saved files; Requirements & Evidence page parses this checklist | `showcase/p_requirements.py` |

## Final submission
| Requirement | Evidence |
|---|---|
| Organised code, provenance, dependency file | folder structure, DATA_DICTIONARY, `requirements.txt` |
| Written workflow (objectives, EDA, cleaning, features) | notebook, FINAL_REPORT |
| Baseline/tuned comparison, error analysis, reliability, XAI | notebook §3, FINAL_REPORT |
| Saved model, working app, launch guide | `models/`, `app.py`, README |
| Short demo | *to be recorded by the team* (suggested script in FINAL_REPORT §9) |

## Academic appendix (added 2026-12-05, development data 2022–2024 only)
`notebooks/TRACK_DNA_Academic_Appendix.ipynb` was executed top to bottom without errors. It closes every incomplete or missing item of `docs/ACADEMIC_REVIEW.md`, which now has 56 items: 52 Correct, 4 N/A.

| Item from the review | Where | Evidence (executed output) |
|---|---|---|
| Default hyperparameters | Appendix §3 | `get_params()` table for KNN, DT, RF and the preprocessing steps |
| Added / Changed / Removed feature table | Appendix §2 | 29-row `changes` table + ✅ checks (23 + 250 = 273 inputs, no metadata) |
| Individual fold scores + exact folds | Appendix §4.1, §5.1 | fold table (2023→2022, 2022→2023, 0 overlap), per-fold train/validation scores |
| Mean ± SD of accuracy and macro F1 | Appendix §5.2 | e.g. DT 0.9794 ± 0.0206 / 0.9694 ± 0.0306 |
| Train–validation gap, overfitting | Appendix §5.1–5.4 | KNN 0.0017, DT 0.0206, RF 0; DT complexity curve |
| Development error analysis | Appendix §6 | out-of-fold errors KNN 2 / DT 21 / RF 0; reports, confusion matrices |
| Complete GridSearchCV results, default vs tuned | Appendix §7 | 88 candidates, identical to the saved files (automatic check) |
| Why 2 season folds; limits of 2-fold tuning | Appendix §4.2, §8 | random 5-fold overstates DT accuracy (0.9992 vs 0.9794) |
| Exploratory LR / SVM (not candidates) | Appendix §9 | LR 1.000 with segments, 6 errors on 2024 with statistics only |

The locked model, the test predictions and the final metrics were not changed (checked in the appendix's last cell).
