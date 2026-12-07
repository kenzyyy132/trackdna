# TRACK DNA — Session Handover

> Read this first if you are a new session with no chat history. Then read the LAST checkpoint in `docs/PROJECT_PROGRESS.md` and `docs/EXPERIMENT_LOG.md`.

## Project in one paragraph
Two CS students' final ML project: classify which of 6 F1 circuits (Bahrain, Monaco, Monza, Silverstone, Spa-Francorchamps, Suzuka) a complete lap came from, using only car telemetry (Speed, RPM, Throttle, Brake, nGear, Distance). Models: KNN, Decision Tree, Random Forest only. Season-aware evaluation: 2022–2023 train, 2024 development validation, 2025 untouched final test (used once). SHAP explainability. Streamlit GUI (`app.py`). Rules: no leakage, no fabricated results, test used once, student-level code, notebook is the main deliverable, update docs after every step.

## Environment
- Windows 11, project root `D:\track dna`, Python 3.13 venv `.venv` -> always `.venv\Scripts\python.exe`.
- Data source: TracingInsights GitHub archive (FastF1 data) because the official F1 live-timing API now needs an F1 account (HTTP 401). See PROJECT_PROGRESS checkpoint 2.

## Key files
| File | Purpose |
|---|---|
| `src/collect_data.py` | downloads raw data -> `data/raw/` (done; resume-safe) |
| `src/features.py` | validate_lap, resample_lap, statistical/segment features (shared by notebook + app) |
| `src/dataset.py` | load raw files, eligibility rules, build feature table |
| `src/predict.py` | predict_lap, SHAP explain_lap (used by app + notebook) |
| `src/feasibility_experiment.py` | feasibility study (dev data only) |
| `notebooks/_cells.py` + `_build_notebook.py` | notebook source/generator -> `notebooks/TRACK_DNA.ipynb` |
| `notebooks/_appendix_cells.py` + `_build_appendix.py` | source/generator -> `notebooks/TRACK_DNA_Academic_Appendix.ipynb` (companion notebook, development data 2022–2024 only) |
| `app.py` | Streamlit entry point (navigation + header); needs `models/track_dna_model.joblib` + `results/*` created by the notebook |
| `showcase/` | the 20 app pages `p_*.py` + `common.py` (styling, loaders, helpers, feature catalogue, official circuit facts) |
| `src/build_showcase_data.py` | creates `results/showcase/` (dev-only samples/profiles/EDA, verified cleaning counts) — run after the notebook |
| `assets/circuits/`, `docs/ASSET_CREDITS.md` | licensed circuit photos/maps and their credits |
| `assets/team/team.json` | team names/IDs/course — empty values show placeholders; put illustrations next to it |
| `tests/` | pytest (58 tests, incl. every app page and the appendix/app/CSV wording check); `tests/fixtures/` = 2 real archived laps |
| `docs/FINAL_AUDIT.md` | final audit: evidence, incident timeline, fixes, limitations, verdict |
| `docs/ACADEMIC_REVIEW.md` + `src/academic_review_cv.py` | comparison with Task 2/3 techniques (56 items: 52 Correct, 4 N/A); per-fold CV and grid evidence (dev data only) in `results/academic_review/`; §9 = appendix summary |

## Commands
- Build notebook: `cd notebooks; ..\.venv\Scripts\python.exe _build_notebook.py`
- Execute: `..\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute TRACK_DNA.ipynb --inplace --ExecutePreprocessor.timeout=3600` (~10 min)
- Showcase tables: `.venv\Scripts\python.exe src\build_showcase_data.py` (~20 s, dev data only)
- App: `.venv\Scripts\python.exe -m streamlit run app.py`
- Tests: `.venv\Scripts\python.exe -m pytest -q`
- Appendix: `cd notebooks; ..\.venv\Scripts\python.exe _build_appendix.py; ..\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute TRACK_DNA_Academic_Appendix.ipynb --inplace --ExecutePreprocessor.timeout=1800` (~2.5 min, no test data)
- Text-only change in the MAIN notebook (no re-execution): copy `TRACK_DNA.ipynb` to `notebooks/_executed_backup.ipynb`, run `_build_notebook.py` with env `COPY_OUTPUTS_FROM=_executed_backup.ipynb`, delete the backup, and verify that the code cells are identical.

## Current state / exact next step
**Complete and audited** (Checkpoint 7, `docs/FINAL_AUDIT.md`), academic appendix added (Checkpoint 9), the GUI turned into a 20-page **academic showcase** (Checkpoint 10), and the last appendix/app inconsistency resolved (Checkpoint 11: the N = 20 row of Appendix §2 now matches `results/feature_set_comparison.csv`; wording only, appendix not re-executed). The model and all evaluation files are unchanged (SHA-256 checked); 53 tests pass; all pages were checked in a browser. No known inconsistency between notebooks, docs and app remains. Checkpoint 12: team details filled in, CSS/SVG/Plotly animations added, `docs/CHATGPT_HANDOVER.md` written for the teammate (Part 2), and the project pushed to the private GitHub repo `kenzyyy132/trackdna` (branch `main`). Vercel cannot host Streamlit; use Streamlit Community Cloud (see the handover §10). Checkpoint 13: race-start loading screen (`intro_overlay()`). Checkpoint 14: 3D car showroom on the home page (Sketchfab embed, CC BY 4.0). All pushed to `kenzyyy132/trackdna` (main). Checkpoint 15: fresh clone passes all 53 tests; deployment steps in `docs/DEPLOYMENT.md` (Streamlit Community Cloud). Checkpoint 16: the GitHub repo is now **public** (team decision); raw/cleaned telemetry and References/ are still excluded. Never commit them.
**Checkpoint 17 (2026-12-07): real-data audit** — see `docs/REAL_DATA_AUDIT.md`. A new instruction set (Priorities 1–9) authorises commits, pushes and redeploys of the existing repo/app; the URLs stay unchanged and history is never rewritten. Progress per priority is in the last checkpoint of `docs/PROJECT_PROGRESS.md`. New: `src/verify_provenance.py`, `tests/fixtures/` (real laps, no synthetic data).
**Checkpoints 18–22 (2026-12-07): Priorities 1–9 of the real-data / integrity instruction set are complete and verified live.** Results:
- no dummy data in the ML system (`docs/REAL_DATA_AUDIT.md`);
- full provenance: 2,519/2,519 laps match the archive, features reproduced exactly (`docs/DATASET_PROVENANCE.md`, `results/provenance/`);
- evaluation reproduced (`results/reproduction/`, FINAL_AUDIT §16);
- requirements checklist with real statuses: 64 PASS, 2 PARTIAL, 4 N/A, 1 UNVERIFIED (demo video);
- QA (Checkpoint 20); fresh clone passes 59 tests; live app verified.
New scripts: `src/verify_provenance.py`, `src/build_provenance_manifest.py`, `src/reproduce_evaluation.py`, `src/check_invalid_combinations.py`. How to re-run: `docs/REPRODUCIBILITY.md`.
**Checkpoint 23 (2026-12-07):** data terms verified (no F1 licence; F1 reserves data-mining/AI use and public postings, see DATASET_PROVENANCE §6). 2026 external test NOT run by team decision (protocol in `docs/EXTERNAL_VALIDATION_2026.md`). Model frozen (`results/frozen/`, enforced by a test); never run the 2026 protocol without written permission.
**Checkpoint 24 (2026-12-07):** new read-only **ML Notebook** page (`/ml-notebook`): every cell of both executed notebooks on one page in the requirements-PDF order, plus labelled artifacts and verification. Renderer `showcase/notebook_view.py`; page plan `showcase/ml_notebook.py`; Colab link setting `showcase/notebook_links.json` (null = pending). Development is **frozen** after this checkpoint.
Remaining work belongs to the team:
- record the demo video (`docs/DEMO_RECORDING.md`), then set the checklist row to PASS;
- the teammate adds the Colab link (`docs/COLAB_HANDOVER.md`);
- ask the instructor about the data terms (DATASET_PROVENANCE §6);
- optional: add the course name in `assets/team/team.json`.

Rules that still apply:
- If anything changes in `_cells.py`, rebuild and re-execute the notebook, re-run `src/build_showcase_data.py`, then pytest.
- A wording-only change inside an executed appendix code cell: patch `_appendix_cells.py`, the cell source and its stored output with the same replacement (see Checkpoint 11), and keep CRLF/indent-1 JSON so nothing else changes.
- Do not re-tune or re-select after seeing the 2025 test results.
- Pushes/redeploys of the existing repo and app are authorised since 2026-12-07 (no URL changes, no history rewrite). Never publish raw/cleaned telemetry.
