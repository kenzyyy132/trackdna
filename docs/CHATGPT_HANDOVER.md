# TRACK DNA: Full Project Handover for ChatGPT (continue with Part 2)

> **How to use this file.** Paste this whole document into ChatGPT as the first message. Then describe the Part 2 task under "Section 0".
> The document is self-contained. It explains:
> - what the project is and what was done;
> - every result;
> - where everything lives in the repository;
> - the rules that must not be broken.
>
> Repository: `https://github.com/kenzyyy132/trackdna` (public since 2026-12-06). Every number below comes from saved, executed project outputs.

---

## 0. Part 2: what the teammate wants to do next

*(Teammate: write the Part 2 task here before sending, e.g. "prepare the presentation", "record the demo", "deploy the app", "write the oral-exam answers".)*

**Instructions to ChatGPT:**
1. Work only from the facts in this document and the repository files.
2. If something is not written here, ask, or read the named file. Do **not** invent numbers, columns, results, citations or personal details.
3. Respect every rule in Section 9.

---

## 1. Project in one paragraph

**Team and course:**
- **Team (Group F1):** Kenzy Amir Mahmoud (692400300) and Mohammad Mostafa Shalaby (692400135).
- **Instructor:** Noha Yehia. **Teaching assistant:** Doha Khaled.

**TRACK DNA** is a supervised **multiclass classification** project. Given the car telemetry of **one complete Formula 1 lap**, it identifies which of six circuits the lap was driven on: Bahrain, Monaco, Monza, Silverstone, Spa-Francorchamps or Suzuka.

- The model sees only Speed, RPM, Throttle, Brake and nGear along the lap distance. It never sees the circuit name, GPS position, lap time, track length, weather, driver or team.
- The three required algorithms (KNN, Decision Tree, Random Forest) were compared with **season-aware validation**: train 2022–2023, validate 2024, test 2025 once.
- The final model is a **default Random Forest**. It is explained with **SHAP** and deployed in a **Streamlit** application.

**Use case:** a decision-support check for telemetry records whose circuit metadata is missing or wrong. It is an academic project, not an official F1 tool.

---

## 2. Data

| Item | Value |
|---|---|
| Source | Official F1 live timing, processed by the FastF1 library and downloaded from the public **TracingInsights** GitHub archive. Since FastF1 3.10 the official archive needs an F1 account. |
| Seasons / sessions | 2022–2025; Qualifying of 6 events per season, plus the 2023 Spa Sprint Shootout and the 2025 Spa Sprint Qualifying. Practice FP1–FP3 were added only for the 2022 British GP and 2024 Belgian GP, whose qualifying was wet (a fallback rule fixed in advance). |
| Downloaded | 32 sessions, **9,917 raw laps**, 5,450,678 telemetry rows |
| Clean dataset | **2,519 laps**, 31 drivers, 13 team names (10 teams), 28 sessions with eligible laps |
| Licence | F1 data © Formula One World Championship Ltd. Non-commercial academic use. The raw/cleaned telemetry is **not redistributed** (git-ignored; re-created by `src/collect_data.py`). The public repo contains derived features, 24 sample laps and results. |

**Cleaning:** 8 metadata-only eligibility rules plus a telemetry check. Laps remaining after each rule:

| Rule | Laps remaining |
|---|---|
| Raw | 9,917 |
| Has a lap time | 6,904 |
| Not a pit lap | 4,524 |
| Accurate timing | 4,522 |
| Not deleted | 4,407 |
| Green flag | 4,251 |
| Slick tyres | 3,654 |
| No rain | 3,598 |
| Within 107 % of the session's best | 2,521 |
| Telemetry available | **2,519** |

Extreme but real F1 values (354 km/h, 13,000+ RPM) are kept. Within-circuit IQR outliers are 0.1–1.8 % of laps and are genuine laps.

**Split by season, decided before EDA:**

| Partition | Seasons | Laps | Sessions | Drivers |
|---|---|---|---|---|
| Train (+ 2 season CV folds) | 2022–2023 | 1,231 | 14 | 25 |
| Development validation | 2024 | 668 | 7 | 21 |
| Final test (used once) | 2025 | 620 | 7 | 21 |

Laps per circuit (train / validation / test):

| Circuit | Train | Validation | Test |
|---|---|---|---|
| Bahrain | 156 | 83 | 76 |
| Monaco | 244 | 136 | 132 |
| Monza | 182 | 76 | 99 |
| Silverstone | 374 | 69 | 88 |
| Spa | 124 | 232 | 131 |
| Suzuka | 151 | 72 | 94 |

---

## 3. Feature engineering (`src/features.py`, shared by the notebook and the app)

1. **Validate** the lap:
   - required columns, Brake converted to 0/1, Throttle 100–105 clipped to 100;
   - ranges: Speed 0–400, RPM 0–16,000, Throttle 0–100, nGear 0–8;
   - ≥ 150 rows, lap length 3–7.5 km, no gap above 5 %.
2. **Relative distance** = (Distance − first) / (last − first). This removes the absolute track length, which would leak the circuit.
3. **Resample** every signal with `np.interp` onto 1000 points (k + 0.5)/1000.
4. **23 whole-lap statistics:**
   - speed mean/max/min/median/std/range;
   - RPM mean/std;
   - throttle mean, full-throttle % (≥ 98);
   - braking % (Brake ≥ 0.5);
   - gear changes, gear mean, gear 1–8 %;
   - % of the lap ≥ 250 km/h and < 120 km/h.
5. **250 "Circuit DNA" segment features:** 50 segments × 20 points × 5 signals (mean speed, mean RPM, mean throttle, braking % = 100 × mean of the interpolated brake, mean gear).
6. **Total: 23 + 250 = 273 features.**

**Feature-set comparison** (mean of the three default models; `results/feature_set_comparison.csv`):

| Feature set | Mean 2024 macro F1 | Mean season-CV accuracy | Decision |
|---|---|---|---|
| **Combined (273)** | **0.9992** | **0.9926** | **selected** |
| Segments N = 50 (250) | 0.9992 (tie) | 0.9819 | lost the tie-break on CV |
| Segments N = 20 (100) | 0.9988 | 0.9888 | out at the 1st criterion (lower 2024 F1) |
| Statistical (23) | 0.9646 | 0.9792 | — |

With the statistics alone, the Decision Tree scores only 0.916 macro F1 on 2024. *Where* in the lap the car brakes and accelerates matters more than *how much* it does overall. This is an association on validation data, not a causal claim.

---

## 4. Models, validation, tuning, selection

- **Pipeline:**
  - `SimpleImputer(median)`, a safety net (0 missing values), plus `StandardScaler` for KNN only, plus the model;
  - fitted inside cross-validation on the training folds only;
  - no encoding (all inputs are numerical) and no resampling (class ratio 1.99 on development data).
- **Season CV:** `LeaveOneGroupOut` with groups = Season on 2022–2023, giving 2 folds:
  - fold 1: train 2023 (510 laps) → validate 2022 (721 laps);
  - fold 2: train 2022 (721 laps) → validate 2023 (510 laps);
  - 0 overlap; all 6 circuits in every fold.

**Default models** (season-CV accuracy as mean ± SD; train accuracy 1.0 for all):

| Model | CV accuracy | CV macro F1 | 2024 accuracy | 2024 macro F1 | Mean train–CV gap |
|---|---|---|---|---|---|
| KNN | 0.9983 ± 0.0003 | 0.9982 | 1.0000 | 1.0000 | 0.0017 |
| Decision Tree | 0.9794 ± 0.0206 | 0.9694 | 0.9985 | 0.9977 | 0.0206 |
| Random Forest | 1.0000 ± 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |

- **Random vs season folds:** 5 random folds would overstate the Decision Tree (0.9992 vs 0.9794), because near-identical laps of one session land on both sides.
- **GridSearchCV** (same season folds, `refit="f1_macro"`): KNN 24, Decision Tree 32, Random Forest 32 → **88 configurations**.
  - **Tuned KNN:** euclidean, k = 15, uniform → CV 1.000, 2024 1.000.
  - **Tuned Decision Tree:** entropy, `max_depth=None` → CV F1 0.9883 (better), but 2024 F1 0.9936 with 4 errors (worse than the default's 1 error).
  - **Random Forest:** all 32 candidates tie at 1.000; the refit choice equals the defaults.
- **Selection rule, fixed in advance:** highest 2024 macro F1 → higher CV macro F1 → **default before tuned** → faster fit.
  - Default RF, tuned RF and tuned KNN all tie at 1.000. The tie-break locks the **default Random Forest** (100 trees, Gini, `max_features="sqrt"`).
  - This is a tie-break. It does **not** prove that RF is uniquely better.
- **Locked model:** refit on all 2022–2024 laps (1,899) → `models/track_dna_model.joblib` (43 KB). The 3-fold season CV on 2022–2024 gives 1.0.

**Development error analysis** (out-of-fold, Academic Appendix §6):
- out-of-fold errors: KNN 2, Decision Tree 21, Random Forest 0 (of 1,231 laps);
- 18 of the Decision Tree's 21 errors are 2023 Spa laps sent to Suzuka by one threshold, `segment_30_mean_speed ≤ 285.25`. In 2022 the two circuits were only 0.08 km/h apart at that threshold (≈ 0.04 km/h on each side), and 34.6 % of the 2023 Spa laps fell below it.

**Exploratory, not candidates** (Appendix §9): Logistic Regression is also 1.000 with the segment features (0.990 with the statistics only); SVM-RBF reaches 0.991 CV.

---

## 5. Final evaluation (2025, evaluated once)

**620/620 correct.** Accuracy, macro precision, recall, F1 and ROC-AUC (OvR) are all **1.000**, with 0 errors.

**Baselines on the same laps:**

| Baseline | Accuracy | Macro F1 |
|---|---|---|
| Most frequent class | 0.142 | 0.041 |
| Stratified random | 0.192 | 0.189 |
| Depth-3 tree on the 23 statistics | 0.689 | 0.556 |

**Interpretation (important).** The exact Clopper-Pearson 95 % interval [0.9941, 1] assumes 620 independent laps. They are not independent: all 620 laps come from 7 sessions on 6 weekends. Conservative lower bounds, counting clusters instead of laps:

| Unit of independence | n | 95 % lower bound for accuracy |
|---|---|---|
| Driver-session | 140 | 0.974 |
| Session | 7 | 0.59 |
| Weekend | 6 | 0.54 |

A perfect score is **not a guarantee**.

**Robustness** (descriptive, model unchanged), all at 1.000:
- unseen rookie drivers (123 laps);
- every 2nd sample only;
- Gaussian noise;
- 431 wet laps.

A half lap is rejected by validation instead of predicted.

**XAI** (SHAP TreeExplainer, exact; additivity verified):
- importance by signal: speed ≈ 36 %, gear ≈ 28 %, throttle ≈ 15 %, the 23 whole-lap statistics ≈ 8 %;
- the model looks at specific lap positions per circuit;
- scores are tree-vote shares, **not calibrated probabilities**;
- SHAP describes associations, not causes.

**Evaluation-history disclosure** (`docs/FINAL_AUDIT.md` §3). On 2026-12-05 a development run executed the 2025 test cell once by accident, because a stop guard had not been installed.
- The run crashed in the next cell.
- No metric, prediction or figure was written, printed or viewed.
- Grids, selection rule and selection code are identical before and after.
- Always disclose this honestly if asked.

---

## 6. Repository map

```
app.py                      Streamlit entry point (st.navigation, 20 pages in 6 groups)
showcase/common.py          styling, CSS animations, cached loaders, chart helpers, feature catalogue,
                            official circuit facts, lap-replay animations
showcase/p_*.py             the 20 pages (home, f1, problem, circuits, dataset, dictionary, cleaning, eda,
                            features, preprocessing, models, cv, tuning, errors, evaluation, xai, demo,
                            limitations, requirements, conclusion)
src/features.py             validate_lap, check_lap_completeness, resample_lap, statistical/segment features
src/predict.py              load_artifact, predict_lap, make_explainer, explain_lap, segment_importance
src/dataset.py              raw loading + eligibility RULES
src/collect_data.py         data download (TracingInsights)
src/build_showcase_data.py  small dev-only tables for the app → results/showcase/
notebooks/TRACK_DNA.ipynb   MAIN DELIVERABLE (executed; source _cells.py + _build_notebook.py)
notebooks/TRACK_DNA_Academic_Appendix.ipynb   validation/tuning/error evidence (dev data only)
models/track_dna_model.joblib   locked pipeline + metadata
results/                    final metrics, predictions, SHAP tables, figures/, academic_review/, showcase/
data/processed/lap_features.csv.gz   2,519 × 281 (273 features + 8 metadata)
data/samples/               24 real 2025 test laps for the demo
assets/                     circuit_outlines.csv, circuits/ (CC BY-SA photos + maps), team/team.json
tests/                      pytest: 58 tests (features, model, SHAP, demo flows, every page renders)
docs/                       FINAL_REPORT, FINAL_AUDIT, STUDY_NOTES, DISCUSSION_QUESTIONS, REQUIREMENTS_CHECKLIST,
                            DATA_DICTIONARY, EXPERIMENT_LOG, ACADEMIC_REVIEW, ASSET_CREDITS, PROJECT_PROGRESS,
                            SESSION_HANDOVER, this file
```

**Useful documents for Part 2:**

| File | Use it for |
|---|---|
| `docs/FINAL_REPORT.md` | the written report (Appendix B has a 3-minute demo script) |
| `docs/STUDY_NOTES.md` | simple explanations of every concept |
| `docs/DISCUSSION_QUESTIONS.md` | likely examiner questions with answers |
| `docs/REQUIREMENTS_CHECKLIST.md` | requirement → evidence |

---

## 7. How to run (Windows, Python 3.13)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py      # http://localhost:8501
.venv\Scripts\python.exe -m pytest -q                 # 58 tests
```

The app needs only the files in the repository: model, results, `data/processed`, `data/samples`, assets. Re-running the notebook needs the raw data (`src/collect_data.py`, ~20 min, ~120 MB).

---

## 8. The application (what each page shows)

**On opening:** a race-start loading screen (five lights, lights out, the car launches; once per session).

**Start:**
- story and team (with an animated six-circuit lap replay);
- 3D showroom: an embedded Sketchfab model, "2026 Ferrari SF-26" by Dave Love SketchFab, CC BY 4.0, credited under the viewer;
- Formula 1 primer;
- problem definition.

**Data:**
- circuit encyclopedia (official facts, licensed photos and maps, animated lap replay, fingerprints);
- dataset explorer;
- searchable data dictionary;
- cleaning waterfall;
- EDA lab.

**Features & preparation:**
- feature engineering lab (all 273 features, a worked example, the code);
- preprocessing and season split (including the incident disclosure).

**Models & validation:**
- algorithm encyclopedia;
- cross-validation;
- all 88 GridSearchCV configurations;
- overfitting and errors.

**Results:**
- final evaluation;
- explainable AI;
- **Live Demo · Race Control**: 6 steps from raw telemetry to the reveal, with a Plotly lap-replay animation and the Blind Circuit Challenge.

**Integrity & wrap-up:**
- limitations;
- requirements and evidence;
- conclusion and references.

**How the app works:**
- Every number is read from saved files.
- Every page names the notebook section behind it.
- Team details are in `assets/team/team.json`.

---

## 9. Rules that must not be broken (academic integrity)

1. Do **not** retrain, tune, replace or re-select the locked model. Do **not** run new experiments on the 2025 test data.
2. Do **not** change `results/` evaluation files, `models/` or the executed notebook outputs.
3. Do **not** invent data, columns, formulas, metrics, findings, citations, research papers or personal details.
4. Present the 100 % honestly, with the dependence caveat and the limitations:
   - six circuits only;
   - mostly qualifying laps;
   - only 2 CV folds;
   - correlated laps;
   - heuristic incomplete-lap detection;
   - uncalibrated scores.
5. Do not claim that TRACK DNA is used by Formula 1 teams.
6. Never add the raw or cleaned telemetry (`data/raw`, `data/cleaned`) to the public repository, and keep the F1 copyright / non-commercial note.

---

## 10. Deployment note (Vercel). Full steps: `docs/DEPLOYMENT.md`

**Vercel cannot host this app as it is.** Streamlit needs a long-running Python server with a WebSocket connection; Vercel runs static sites and short serverless functions.

| Option | Notes |
|---|---|
| **Streamlit Community Cloud** (recommended) | share.streamlit.io → "New app" → repo `kenzyyy132/trackdna`, branch `main`, main file `app.py`; choose Python 3.13 under Advanced settings (or the closest available version). The repo is public, so the default deploy flow works directly. |
| Hugging Face Spaces (Streamlit SDK), Render, Railway | other hosts that run a Python web server |
| Vercel | only usable for a separate static landing page that links to the Streamlit app |

The team decided on 2026-12-06 to make the repository public. Keep the non-commercial academic-use note visible in the app (it is on the Dataset Explorer and Conclusion pages).

---

## 11. Open items for the team

- Course name: optional; currently empty in `assets/team/team.json`.
- Record the demo video (script: `docs/FINAL_REPORT.md` Appendix B).
- Deployment: see Section 10.
- Part 2 tasks: see Section 0.
