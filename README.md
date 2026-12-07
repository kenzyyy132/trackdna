# TRACK DNA
### An Explainable Machine Learning System for Formula 1 Circuit Recognition from Car Telemetry

TRACK DNA identifies **which of six Formula 1 circuits** a complete lap was driven on — Bahrain, Monaco, Monza, Silverstone, Spa-Francorchamps or Suzuka — using **only the car telemetry** of the lap (speed, RPM, throttle, brake, gear along the lap). No circuit name, GPS position, lap time or track length is given to the model.

| | |
|---|---|
| Task | supervised multiclass classification (tabular), one lap = one sample |
| Data | real 2022–2025 F1 qualifying telemetry (FastF1 data, TracingInsights archive) — 2,519 clean laps |
| Features | "Circuit DNA": 50 lap segments × 5 signals + 23 lap statistics = 273 features |
| Models | K-Nearest Neighbors, Decision Tree, Random Forest (selected: Random Forest, default settings) |
| Evaluation | train 2022–2023 · validate 2024 · **final test 2025, held out until the model was locked** |
| Result | **2025 test: 620/620 laps correct — accuracy 1.000, macro F1 1.000** (lap-level 95 % CI 0.994–1.000; laps are not independent, see `docs/FINAL_AUDIT.md` §9) |
| Explainability | SHAP TreeExplainer — global and local |
| App | Streamlit dashboard: Race Control, Blind Circuit Challenge, Circuit Lab, Model Performance, Explainable AI, About |

> Academic project. Not an official Formula 1 product. Non-commercial academic coursework. F1 data © Formula One World Championship Ltd, obtained via FastF1 / TracingInsights (unofficial). The TracingInsights archive is MIT/Apache-2.0-licensed and names academic work as an encouraged use, but it does not own the data. Formula 1's own Guidelines state that its timing data is protected by copyright and database rights, that it may not be used for text and data mining or with AI technology without an express licence, and that limited educational use excludes public postings. We have **no licence from Formula 1**. The full raw dataset is not redistributed, but this public repository and app do contain recorded telemetry (24 demo laps, 6 example laps, 2 test laps, 6 track outlines) and derived features of 2,519 laps. Details and sources: `docs/DATASET_PROVENANCE.md` §6 (checked 2026-12-07). `src/collect_data.py` re-creates the raw data.

---

## 1. Project structure

```
track dna/
├── app.py                      Streamlit entry point (navigation + brand header)
├── showcase/                   the 21 application pages (p_*.py) + common.py (styling, loaders, helpers),
│                               notebook_view.py / ml_notebook.py (read-only ML Notebook page), notebook_links.json
├── requirements.txt            exact package versions used
├── notebooks/
│   ├── TRACK_DNA.ipynb         MAIN DELIVERABLE: full ML workflow with outputs
│   ├── TRACK_DNA_Academic_Appendix.ipynb   companion: detailed CV/tuning/error evidence (2022–2024 data only)
│   ├── _cells.py               notebook source (cell texts)
│   ├── _build_notebook.py      regenerates TRACK_DNA.ipynb from _cells.py
│   └── _appendix_cells.py, _build_appendix.py   source + builder of the appendix notebook
├── src/
│   ├── collect_data.py         downloads the raw data (resume-safe, logged)
│   ├── features.py             lap validation + feature extraction (shared by notebook AND app)
│   ├── dataset.py              loading raw files, lap eligibility rules, feature table
│   ├── predict.py              predict_lap() and SHAP explanation helpers (used by the app)
│   ├── feasibility_experiment.py   early feasibility study (development data only)
│   ├── academic_review_cv.py   CV/grid evidence for docs/ACADEMIC_REVIEW.md (development data only)
│   └── build_showcase_data.py  small summary tables for the app's data pages (development data only)
├── data/
│   ├── raw/                    downloaded data (git-ignored, re-created by collect_data.py)
│   ├── cleaned/clean_laps.csv  eligible laps (metadata)
│   ├── processed/lap_features.csv.gz   one row per lap, 273 features + metadata
│   └── samples/                24 real 2025 test laps for the app + samples_index.csv
├── models/track_dna_model.joblib   saved pipeline + feature config + metadata + metrics
├── results/                    saved metrics/tables (CSV/JSON), figures/ (PNG), academic_review/, showcase/
├── assets/                     circuit_outlines.csv (display only), circuits/ (licensed photos + maps,
│                               see docs/ASSET_CREDITS.md), team/ (team.json + your illustrations)
├── tests/                      pytest tests (features, model, app)
├── docs/                       report, study notes, checklist, logs
└── References/                 course material (unchanged)
```

## 2. Installation (Windows + VS Code)

Requires **Python 3.13** (3.11+ should work) and internet access for the data download.

```powershell
cd "D:\track dna"                      # the project folder
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

In VS Code: *File → Open Folder* → the project folder, then *Python: Select Interpreter* → `.venv\Scripts\python.exe`. Open `notebooks/TRACK_DNA.ipynb` and select the same interpreter as the kernel.

## 3. Reproduce the results

**Step 1 — collect the data** (~20 min, ~120 MB in `data/raw/`; can be interrupted and restarted):

```powershell
python src\collect_data.py
python src\collect_data.py --seasons 2022 --circuits Silverstone --sessions "Practice 1" "Practice 2" "Practice 3"
python src\collect_data.py --seasons 2024 --circuits Spa-Francorchamps --sessions "Practice 1" "Practice 2" "Practice 3"
```

The two practice-session commands implement the pre-registered *coverage fallback*: qualifying at Silverstone 2022 and Spa 2024 was wet, so practice laps of those two events are added with the same rules (see the notebook, Section 1.4.5).

> Why not FastF1 directly? Since FastF1 3.10 the official F1 live-timing archive requires a Formula 1 account (anonymous requests return HTTP 401). The script therefore downloads the same FastF1-processed data from the public TracingInsights archive (`github.com/TracingInsights/<season>`).

**Step 2 — optional feasibility study:** `python src\feasibility_experiment.py`

**Step 3 — run the notebook** (cleaning, EDA, features, models, tuning, final test, SHAP, saving; ~10 min). Either *Run All* in VS Code/Jupyter, or:

```powershell
cd notebooks
python -m jupyter nbconvert --to notebook --execute TRACK_DNA.ipynb --inplace --ExecutePreprocessor.timeout=3600
cd ..
```

This creates `models/track_dna_model.joblib`, all files in `results/` and the sample laps in `data/samples/`.

**Step 3b — optional academic appendix** (development data 2022–2024 only, about 2.5 min; never reads the 2025 test season and does not change the model):

```powershell
cd notebooks
python -m jupyter nbconvert --to notebook --execute TRACK_DNA_Academic_Appendix.ipynb --inplace --ExecutePreprocessor.timeout=1800
cd ..
```

**Step 3c — summary tables for the app's data pages** (development data only for samples/EDA; ~20 s):

```powershell
python src\build_showcase_data.py
```

It writes `results/showcase/` (cleaning counts — checked against the documented 9,917 → 2,519 — column profiles, small development samples, VIF). No model is trained or evaluated.

**Step 4 — tests:** `python -m pytest -q` (72 tests, on real recorded laps — no synthetic data: feature extraction, invalid inputs, lap-completeness check, saved model, SHAP additivity, the demo and blind-challenge flows, hidden labels before prediction, the 273-feature catalogue, every one of the 21 app pages rendering without an exception, and the ML Notebook page: every notebook cell shown exactly once, HTML outputs sanitised, notebook outputs equal to the saved result files).

## 4. Launch the app

```powershell
python -m streamlit run app.py
```

Then open http://localhost:8501. The app loads the saved model and uses the same `extract_features` function as the notebook.

The application is an **academic showcase** with 21 pages in seven groups (sidebar): *Start* (our story & academic journey, Formula 1 primer, problem definition) · *Academic notebook* (**ML Notebook**: the complete executed workflow of both notebooks on one scrolling page, Colab-style, read-only, in the order of the requirements PDF — https://machine-project.streamlit.app/ml-notebook) · *Data* (circuit encyclopedia, dataset explorer, data dictionary, cleaning, EDA lab) · *Features & preparation* (feature engineering lab with all 273 features, preprocessing & season split) · *Models & validation* (algorithms, cross-validation, all 88 GridSearchCV configurations, overfitting & errors) · *Results* (final evaluation, explainable AI, **Live Demo · Race Control** with the Blind Circuit Challenge) · *Integrity & wrap-up* (limitations, requirements & evidence, conclusion & references). Every number is read from saved files; every page names the notebook section behind it. Team names, IDs, course details and illustrations are set in `assets/team/team.json` and `assets/team/*.png`.

**Uploading your own lap:** a CSV with one row per telemetry sample of one complete lap and the columns `Distance` (m), `Speed` (km/h), `RPM`, `Throttle` (0–100), `Brake` (0/1 or True/False), `nGear`. A FastF1 export works directly:

```python
lap = session.laps.pick_fastest()
lap.get_car_data().add_distance()[["Distance", "Speed", "RPM", "Throttle", "Brake", "nGear"]].to_csv("lap.csv", index=False)
```

Invalid files (missing columns, text values, out-of-range values, too short/long laps, gaps, `Distance` not starting at the line, end of lap not matching its start) are rejected with a clear message. **Limitation:** telemetry alone cannot prove that a file is one complete lap. These checks catch many part-laps, but not all, so upload complete laps only.

## 5. Key results (all from `results/`)

| Stage | Accuracy | Macro F1 |
|---|---|---|
| Season CV 2022–2023 (2 folds) | 1.000 | 1.000 |
| Development validation 2024 | 1.000 | 1.000 |
| **Final test 2025 (held out)** | **1.000** | **1.000** |
| Baseline: most frequent class | 0.142 | 0.041 |
| Baseline: depth-3 tree on lap statistics | 0.689 | 0.556 |

Feature engineering matters: with whole-lap statistics only, the Decision Tree reaches 0.916 macro F1 on 2024; with the Circuit DNA segments 0.998. Robustness checks (new drivers, half sampling rate, sensor noise, 431 wet laps from training-season events) all stayed at 1.000; they are descriptive and limited (see `docs/FINAL_AUDIT.md` §11). A perfect score was checked for leakage (no shared sessions or duplicate laps; label-permutation test → chance level) and reproduced independently from the saved model (`src/reproduce_evaluation.py`, FINAL_AUDIT §16).

**Limitations:** only six known circuits (no "unknown" class); mostly qualifying laps; the 620 test laps come from 7 sessions, so the lap-level confidence interval is optimistic; completeness of an uploaded lap can only partly be checked; scores are vote shares, not calibrated probabilities. See `docs/FINAL_REPORT.md` and `docs/FINAL_AUDIT.md`.

## 6. Documentation

| File | Content |
|---|---|
| `docs/FINAL_REPORT.md` | full academic report |
| `docs/STUDY_NOTES.md` | every concept explained simply, for the oral discussion |
| `docs/DISCUSSION_QUESTIONS.md` | likely examiner questions with answers based on our results |
| `docs/REQUIREMENTS_CHECKLIST.md` | course requirements → implementation → evidence |
| `docs/REAL_DATA_AUDIT.md` | 2026-12-07 audit: no dummy/synthetic data; published laps checked against the original archive |
| `docs/DATASET_PROVENANCE.md` | full provenance: all 2,519 laps traced to the TracingInsights archive, features reproduced exactly; manifest in `results/provenance/` |
| `docs/REPRODUCIBILITY.md` | how to reproduce everything, with or without the raw data |
| `docs/FINAL_AUDIT.md` | final academic/technical audit: requirement evidence, leakage audit, test-cell incident, issues and fixes |
| `docs/ACADEMIC_REVIEW.md` | comparison with the Task 2/Task 3 reference notebooks and the requirements PDF (56 items) |
| `notebooks/TRACK_DNA_Academic_Appendix.ipynb` | per-fold CV, mean ± SD, train–validation gaps, out-of-fold error analysis, full GridSearchCV tables, exploratory LR/SVM (development data only) |
| `docs/DATA_DICTIONARY.md` | columns, units, roles |
| `docs/DEPLOYMENT.md` | how to deploy the app (Streamlit Community Cloud; why not Vercel) |
| `docs/CHATGPT_HANDOVER.md` | self-contained project report to continue the work with ChatGPT (Part 2), incl. deployment notes |
| `docs/ASSET_CREDITS.md` | sources, creators and licences of the circuit photos and maps |
| `docs/EXPERIMENT_LOG.md` | all experiments and decisions in order |
| `docs/PROJECT_PROGRESS.md`, `docs/SESSION_HANDOVER.md` | development log |

## 7. Team

| Name | Student ID | Group |
|---|---|---|
| Kenzy Amir Mahmoud | 692400300 | F1 |
| Mohammad Mostafa Shalaby | 692400135 | F1 |

Instructor: **Noha Yehia** · Teaching assistant: **Doha Khaled**
