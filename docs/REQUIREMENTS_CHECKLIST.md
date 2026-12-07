# TRACK DNA — Requirements Checklist

**Source:** `References/ML_Project_Requirements_Final.pdf`, all 5 pages, re-read on 2026-12-07. Each row uses the PDF's own wording.
**Status values:** PASS (executed evidence exists) · PARTIAL (met only in part; the gap is stated) · FAIL · NOT APPLICABLE · UNVERIFIED (cannot be checked from the repository).
**Evidence rule:** "NB §" = section of the executed `notebooks/TRACK_DNA.ipynb` (114 cells, 62 code cells, all executed, 0 errors); "Appendix §" = `notebooks/TRACK_DNA_Academic_Appendix.ipynb` (77 cells, all executed, 0 errors). All 21 figures the notebook saves exist in `results/figures/`. The app's *Requirements & Evidence* page reads the Status column of this file.

**Summary (2026-12-07, counted from the tables below):** 71 rows: 64 PASS, 2 PARTIAL, 0 FAIL, 4 NOT APPLICABLE (regression/clustering alternatives), 1 UNVERIFIED (demo video).

## 01 Problem Definition & Data Understanding
| Requirement | Status | Implementation | Notebook / appendix | Evidence | Remaining issue / correction |
|---|---|---|---|---|---|
| State the real-world problem, intended users and why ML is useful | PASS | README, FINAL_REPORT §1, app *Scientific Problem* | NB §1.1 | problem/users/why-ML text | — |
| Define objectives, expected output and measurable success criteria | PASS | FINAL_REPORT §1 | NB §1.1 | target ≥ 97 % accuracy and macro F1 on an unseen season | — |
| Describe the dataset source, collection method, license and limitations | PASS | `src/collect_data.py`, `docs/DATASET_PROVENANCE.md`, DATA_DICTIONARY | NB §1.2 | collection log (32 sessions); `docs/DATASET_PROVENANCE.md` §6 quotes the authoritative terms (2026-12-07) | the archive is MIT/Apache-2.0, but Formula 1 reserves text and data mining and AI use and excludes public postings; we hold no F1 licence (disclosed; decision left to team and instructor) |
| Load the data, inspect random records and report shape and data types | PASS | `src/dataset.py` | NB §1.3 | `.sample()` tables; lap table 9,917 × 29; telemetry 5,450,678 rows; dtypes | — |
| Review column names, statistics and unique-value counts | PASS | — | NB §1.3 | `describe()`, `nunique()`, column role table | — |
| Identify the task type: classification, regression or clustering | PASS | — | NB §1.1 | supervised multiclass classification (6 classes) | — |
| Define the target (if supervised) and meaningful input features | PASS | `src/features.py` | NB §1.3, NB §2.2 | target = Circuit; inputs = 273 telemetry features | — |
| Inspect target balance and class frequencies when applicable | PASS | — | NB §1.3, NB §2.3 A | class counts; ratio 1.99 (development) / 1.69 (all seasons) | — |
| Flag IDs, personal identifiers and potential target leakage | PASS | `src/features.py` (no metadata used) | NB §1.3, NB §2.4, NB §3.6.1 | role table; assert: no forbidden column; FINAL_AUDIT §4 and §16 (0 shared sessions, imputer fitted on 2022–24 only) | — |
| Explain who benefits and how the application will be used | PASS | app *Live Demo* intro, FINAL_REPORT §1 | NB §1.1 | decision support for telemetry with missing/doubtful circuit metadata | — |

## 02 Data Cleaning
| Requirement | Status | Implementation | Notebook / appendix | Evidence | Remaining issue / correction |
|---|---|---|---|---|---|
| Find missing values and justify imputation, retention or removal | PASS | `src/dataset.py`, `validate_lap` | NB §1.4.1 | 3,013 laps without lap time removed (not imputed); median imputer in the pipeline (0 NaN in final features) | — |
| Detect duplicates and drop only genuinely duplicated records | PASS | — | NB §1.4.2 | 0 duplicate laps / telemetry rows; nothing dropped; re-checked FINAL_AUDIT §16 | — |
| Correct invalid values, inconsistent types or misleading labels | PASS | `features.validate_lap` | NB §1.4.3 | range table; 624 throttle readings > 100 % clipped; Brake/True-False types unified | — |
| Detect outliers with IQR, Z-scores or suitable visualizations | PASS | — | NB §2.3 B, NB §2.3 C | IQR within circuit (0.1–1.8 % of laps); boxplots (figure 06) | Z-scores not used (IQR is one of the PDF's options) |
| Justify keeping, capping, transforming or removing outliers | PASS | — | NB §2.3 C | kept: real, rule-compliant laps; reasoning in the notebook | — |
| Show before/after data-quality evidence and cleaning choices | PASS | `src/build_showcase_data.py` (counts asserted) | NB §1.4.4, NB §1.4.7 | waterfall 9,917 → 2,519; figure 01; `docs/DATASET_PROVENANCE.md` §3 | — |

## 03 Exploratory Data Analysis
| Requirement | Status | Implementation | Notebook / appendix | Evidence | Remaining issue / correction |
|---|---|---|---|---|---|
| Show numerical distributions (histograms / density plots) | PASS | — | NB §2.3 A | figures 04, 05 | — |
| Use boxplots to inspect spread and unusual values | PASS | — | NB §2.3 B | figure 06 | — |
| Use count plots for important categorical features | PASS | — | NB §2.3 A | figure 03 (circuit), figure 05 (brake, gear) | — |
| Optional: skewness, kurtosis or useful transformations | PASS | — | NB §2.3 A | skewness/kurtosis table | optional |
| Use correlations / heatmaps where statistically meaningful | PASS | — | NB §2.3 E | figure 08 | — |
| Use scatter plots for numerical feature relationships | PASS | — | NB §2.3 D | figure 07 | — |
| Compare features to targets with suitable plots | PASS | — | NB §2.3 B, NB §2.3 D, NB §2.3 F | boxplots by circuit, scatter, fingerprints (figures 09–11) | — |
| Use GroupBy summaries to explain meaningful differences | PASS | — | NB §2.3 D | circuit summary table | — |
| Check multicollinearity (e.g., VIF) if relevant | PASS | `results/showcase/vif.csv` | NB §2.3 E | VIF table (max 607.5; 9 of 14 > 10) | — |
| Investigate unusual patterns and invalid combinations | PASS | `src/check_invalid_combinations.py` (supplementary, 2026-12-07) | NB §1.4.3, NB §1.4.4, NB §2.3 C | single-signal checks in the notebook; cross-signal check `results/quality/invalid_combination_check.csv`: impossible combinations (< 50 km/h in gear ≥ 7; RPM < 4,000 above 150 km/h) = 0; brake + full throttle 0.26 % of readings (pedal transitions; channels sampled at different times) | the cross-signal check was added after the locked evaluation; descriptive only, nothing removed |
| Optional: pairplots, PCA or cluster visualization | PASS | — | NB §2.3 G | figure 12 (PCA) | optional |
| Identify rare categories that may affect generalization | PASS | — | NB §2.3 G | drivers with < 10 laps (COL: 1 lap); smallest circuit-season cells | — |
| Write at least 3 evidence-based findings from the EDA | PASS | — | NB §2.3 H | 5 findings | — |
| Explain what each important figure demonstrates | PASS | — | NB §2.3 A–G | interpretation under each figure | — |
| Relate findings to feature design and possible risks | PASS | — | NB §2.3 H, NB §2.5 | finding 2 → segment features; finding 5 → season validation | — |
| Optional: automated EDA report or visual dashboard | PASS | app *EDA Lab* | — | interactive dashboard | optional |

## 04 Data Preprocessing
| Requirement | Status | Implementation | Notebook / appendix | Evidence | Remaining issue / correction |
|---|---|---|---|---|---|
| Define input X and target y for supervised learning; use X only for clustering | PASS | — | NB §2.4 | X = 273 features, y = Circuit | — |
| Create an appropriate train/test or group/time-aware split where needed | PASS | — | NB §2.1 | 2022–23 train · 2024 validation · 2025 test; 0 sessions in two partitions | — |
| Fit imputation, encoding, scaling and learned transforms on training data only | PASS | `Pipeline` (imputer, scaler for KNN) | NB §2.4, Appendix §3 | fitted inside each CV fold; the saved imputer equals the 2022–24 medians (FINAL_AUDIT §16) | — |
| Create useful new features (e.g., ratios, counts, date components) if justified | PASS | `src/features.py` | NB §2.2 | 23 statistical + 250 segment features, with reasons | — |
| Record which features were created, modified or removed and explain why | PASS | DATA_DICTIONARY | NB §2.2, Appendix §2 | 29-row Added/Changed/Removed table | — |
| Compare validation results with and without new features where feasible | PASS | `results/feature_set_comparison.csv` | NB §2.5 | statistical 0.9646 vs combined 0.9992 mean 2024 macro F1 | — |
| Address class imbalance only if needed, without leaking into validation data | PASS | — | NB §2.3 A, NB §2.4 | ratio 1.99 → no resampling; macro metrics reported | — |

## 05 Build & Train Models
| Requirement | Status | Implementation | Notebook / appendix | Evidence | Remaining issue / correction |
|---|---|---|---|---|---|
| Research and justify three suitable, meaningfully different ML algorithms | PASS | app *Algorithm Encyclopedia* | NB §3.1 | KNN (distance), Decision Tree (rules), Random Forest (ensemble) | — |
| Use consistent feature definitions and model pipelines for fair comparison | PASS | — | NB §2.4, NB §3.2 | same X, same folds, same `make_pipeline` | — |
| Train default baselines before any hyperparameter tuning | PASS | — | NB §3.2, Appendix §3 | default table; `get_params()` | — |
| Record validation scores, relevant runtime and model complexity | PASS | `results/academic_review/appendix_runtime.csv` | NB §3.2, Appendix §5 | fit s, predict ms/lap, depth/leaves/nodes | — |
| Use cross-validation appropriate to the problem and dataset structure | PASS | `LeaveOneGroupOut` (groups = season) | NB §2.4, Appendix §4, Appendix §5 | per-fold scores, mean ± SD; random folds overstate DT (0.9992 vs 0.9794) | only 2 folds: SD is a rough indication (stated) |
| Tune a sensible, documented set of hyperparameters using training data | PASS | GridSearchCV | NB §3.3, Appendix §7 | 88 candidates (24/32/32) on 2022–23 season folds | — |
| Compare default versus tuned models and justify the candidate selected | PASS | `results/model_comparison.csv` | NB §3.4, Appendix §7.4–7.5 | pre-registered rule; RF default, KNN tuned and RF tuned tie at 1.000 → tie-break to the default; app says "not uniquely superior" | — |

## 06 Model Evaluation, Error Analysis & Reliability
| Requirement | Status | Implementation | Notebook / appendix | Evidence | Remaining issue / correction |
|---|---|---|---|---|---|
| Classification: Accuracy, Precision, Recall, F1, ROC-AUC; confusion matrix | PASS | `src/reproduce_evaluation.py` | NB §3.6 | all 1.000 on 620 laps; figure 15; reproduced independently (`results/reproduction/`) | — |
| Regression: MAE, RMSE, R²; residual and actual-vs-predicted plots | NOT APPLICABLE | — | — | classification task | — |
| Clustering: Silhouette, Davies-Bouldin, Calinski-Harabasz | NOT APPLICABLE | — | — | classification task | — |
| Error analysis: study misclassifications | PASS | — | NB §3.7, Appendix §6 | 0 test errors (stated, none invented) → least-confident test laps; development errors KNN 2 / DT 21 / RF 0 analysed | — |
| Reliability: check confidence / score interpretation; do not assume raw scores are calibrated | PASS | app score notes | NB §3.8.1 | figure 17; scores labelled "vote share, not calibrated" | — |
| Select by validation evidence; use untouched test data once at the end | PARTIAL | — | NB §3.4–3.6 | selection fixed before the test | the test cell ran more than once: one accidental, unobserved run, the official run, and one re-run with identical output (FINAL_AUDIT §3). The 2026-12-07 reproduction also re-reads the test laps. No decision changed; disclosed in NB §3.6 and DISCUSSION_QUESTIONS Q12 |

## 07 Explainable AI (XAI)
| Requirement | Status | Implementation | Notebook / appendix | Evidence | Remaining issue / correction |
|---|---|---|---|---|---|
| Select SHAP, LIME or an explanation method suitable for the trained model | PASS | `src/predict.py` | NB §3.9 | SHAP TreeExplainer (exact for RF); additivity checked in tests | — |
| Show global behavior: key features that influence predictions overall | PASS | app *Explainable AI* | NB §3.9 | figures 18–21, `results/shap_global.csv` | — |
| Show local behavior: why one or more individual outputs were produced | PASS | app *Live Demo* step 5 | NB §3.9 | figure 22 (Monaco, Spa); live SHAP for each lap | — |
| Use clear charts and explain important factors in plain language | PASS | `explanation_sentences()` | NB §3.9 | plain-language sentences | — |
| Compare explanations with domain knowledge; note bias and limitations | PASS | FINAL_REPORT §11, app *Explainable AI* (bias expander, 2026-12-07) | NB §3.9 | domain match (La Source, Monaco hairpin, Monza straights); association ≠ causation; training-data bias (practice-lap circuits, class/driver/team shares) | the bias note was added to the report and app on 2026-12-07; the locked notebook text is unchanged |
| For clustering, use cluster profiles / representative examples | NOT APPLICABLE | — | — | classification task | — |

## 08 Application & Deployment (Streamlit)
| Requirement | Status | Implementation | Notebook / appendix | Evidence | Remaining issue / correction |
|---|---|---|---|---|---|
| Save and reload the complete fitted model with its preprocessing steps | PASS | `models/track_dna_model.joblib` | NB §3.10 | reload reproduces every test prediction (assert); `tests/test_predict_and_app.py` | — |
| Build a Streamlit interface that matches the project use case | PASS | `app.py`, `showcase/` | — | 20 pages; live and local browser checks 2026-12-07 (REAL_DATA_AUDIT §9) | — |
| Validate required fields, types, ranges, missing entries and unknown categories | PARTIAL | `features.validate_lap`, `check_lap_completeness` | — | `tests/test_features.py` (corrupted copies of real laps) | there are no categorical inputs; an unknown **circuit** cannot be detected (closed-set model) — stated in the app; completeness is only heuristic |
| Show clear, user-friendly errors for invalid input instead of crashing | PASS | `showcase/p_demo.py` | — | browser tests: missing columns, half lap, part-laps (FINAL_AUDIT §12) | — |
| Confirm the app uses the same feature schema as the trained pipeline | PASS | `src/predict.py` | NB §3.10 | `feature_names()` == artifact order (test) | — |
| Show an understandable prediction / estimate and corresponding XAI output | PASS | Live Demo steps 1–6 | — | live check 10/10 interactions | — |
| For classification, show calibrated probabilities only when justified; otherwise label scores | PASS | app notes | NB §3.8.1 | "model score … not calibrated probabilities" | — |
| For regression, include uncertainty information if it can be supported | NOT APPLICABLE | — | — | classification task | — |
| Deploy online or provide reproducible local launch instructions | PASS | https://machine-project.streamlit.app/, README, `docs/REPRODUCIBILITY.md` | — | live app verified 2026-12-07 (commit `9367573`) | — |

## Final Project Submission
| Requirement | Status | Implementation | Notebook / appendix | Evidence | Remaining issue / correction |
|---|---|---|---|---|---|
| Organized source code, dataset provenance and environment/dependency file | PASS | `src/`, `showcase/`, `requirements.txt`, `docs/DATASET_PROVENANCE.md` | — | 2,519/2,519 laps traced to the archive | — |
| Written workflow: objectives, EDA findings, cleaning and feature choices | PASS | FINAL_REPORT | NB §1–2 | — | — |
| Baseline/tuned comparison, error analysis, reliability and XAI findings | PASS | FINAL_REPORT §8–11 | NB §3 | — | — |
| Saved model, working app, deployment link or launch guide and short demo | UNVERIFIED | model, app, link, guide present | — | demo script in FINAL_REPORT Appendix B | **short demo video not found in the repository**; the team must record it (≈ 3 min) and add the link |

## Status counts
The 2 PARTIAL items are disclosed limitations: of the design (closed-set model, heuristic completeness check) and of the history (the test was evaluated more than once). None can be "fixed" without new data or a new model, and changing the model after the test would itself break the requirements.
