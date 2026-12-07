# TRACK DNA — Project Progress Log

Newest entries at the bottom. Every entry records what was done, files touched, commands, actual results, problems and the next step.

---

## Checkpoint 1 — Workspace inspection & setup (2026-12-05)

**Completed**
- Read all references in `References/`:
  - `ML_Project_Requirements_Final.pdf` (5 pages, official requirements 01–08) — primary source.
  - `TRACK_DNA_Project_Proposal.pdf` (3 pages) — our approved concept: 6 circuits, 2022–2023 train / 2024 validation / 2025 test, KNN + DT + RF, SHAP, Streamlit.
  - `ML_Project_Ideas.pdf` (13 pages) — idea book; TRACK DNA is our own idea.
  - `ML_2_FINAL (1).ipynb` (Task 2: feature engineering + ColumnTransformer preprocessing).
  - `task_3.ipynb` (Task 3: KNN/DT/RF pipelines, `cross_validate`, `GridSearchCV`, default vs tuned, single final test, joblib save/reload).
  - `Cardiovascular_ML_Project (1).rar` — extracted to a temporary folder (not into the project) with Windows `tar`; notebook read for style (Task 1–3 full workflow, IQR outlier flags, plausibility bounds, EDA, pipelines).
- Note: the prompt mentions `task_2_machine.ipynb` and `task_3(2).ipynb`; the actual files are `ML_2_FINAL (1).ipynb` and `task_3.ipynb`. Reference files left unchanged.
- Created folder structure: `data/{raw,cleaned,processed,samples}`, `src/`, `models/`, `results/figures/`, `assets/`, `tests/`, `docs/`, `notebooks/`, `cache/` (FastF1 cache, git-ignored).
- Created a local virtual environment `.venv` (Python 3.13.7) and installed dependencies.

**Commands**
- `python -m venv .venv`
- `.venv/Scripts/python.exe -m pip install fastf1 pandas numpy scikit-learn matplotlib seaborn plotly streamlit shap statsmodels joblib jupyter nbconvert ipykernel pytest`

**Next step**: audit FastF1 session availability / weather / lap eligibility for 6 circuits × 2022–2025, then write the collection script.

## Checkpoint 2 — Data source audit & collector (2026-12-05)

**Finding (blocker resolved):** FastF1 3.10.0 now signs in to a Formula 1 account; the official live-timing archive returns **HTTP 401** to anonymous requests (`curl https://livetiming.formula1.com/static/2024/Index.json` -> 401). FastF1 asks for `F1_USERNAME`/`F1_PASSWORD`.
- OpenF1 (`api.openf1.org`) works anonymously but only from 2023 (2022 -> 404), which would break the 2022–2023 training design.
- **Decision:** use the public TracingInsights archive (`github.com/TracingInsights/<season>`, MIT / Apache-2.0 repos, "Public F1 telemetry files"). It stores the FastF1-processed lap table (`laptimes.json`: lap time, compound, IsAccurate, Deleted, TrackStatus, pit in/out, weather) and per-lap FastF1 telemetry (`<lap>_tel.json`) for 2018–2026. Same underlying F1 timing data, same FastF1 processing, consistent schema 2022–2025 (verified).
- Event audit: all 6 events exist in all 4 seasons. Sprint qualifying sessions: 2023 Spa (Sprint Shootout), 2025 Spa (Sprint Qualifying). 26 qualifying-type sessions in total.
- `src/collect_data.py` rewritten for TracingInsights: threaded download, retries, resume (skip finished sessions), log `data/raw/collection_log.csv`, circuit outline (x/y, display only) to `assets/circuit_outlines.csv` from 2024 qualifying.
- Test: `src/collect_data.py --seasons 2024 --circuits Monaco --sessions Qualifying` -> 426 laps, 20 drivers, 344 laps with telemetry, 33 s. Telemetry ~9 samples/s (merged car + position timing). Throttle max = 104 (known FastF1 sensor artefact, handled in cleaning).
- Also written: `src/features.py` (validation + statistical + segment features), `src/dataset.py` (eligibility rules, feature table), `src/feasibility_experiment.py`.

**Next step:** full collection (running in background), then feasibility experiment.

## Checkpoint 3 — Data collected, feasibility done, notebook + app drafted (2026-12-05)

**Completed**
- Full collection: 26 qualifying-type sessions OK, 0 failures (`data/raw/collection_log.csv`, stdout in `data/raw/collection_stdout.txt`). Then pre-registered coverage fallback: FP1–FP3 of 2022 British GP and 2024 Belgian GP (6 sessions). Total 32 sessions in `data/raw/`.
- Feasibility v1/v2 (`results/feasibility_results_v1.csv`, `_v2.csv`, EXPERIMENT_LOG E1/E2): segment fingerprints 100 % on 2024 validation with KNN/RF.
- `tests/test_features.py`: 14 tests pass (`.venv\Scripts\python.exe -m pytest -q`). Fixed: pandas 3 string dtype for True/False brake text.
- Notebook source: `notebooks/_cells.py` (cell definitions) + `notebooks/_build_notebook.py` (generator) -> `notebooks/TRACK_DNA.ipynb`. Dev runs use `STOP_BEFORE="## 3.6"` to build only up to the model lock.
- `src/predict.py` (shared prediction + SHAP), `app.py` (Streamlit, 5 tabs), `.streamlit/config.toml` (dark theme).

**Problems & fixes**
- Feature tables N=20 and N=50 share column names -> kept as two tables (`data`, `data20`).
- `RocCurveDisplay(color=...)` not supported in sklearn 1.9 -> manual `roc_curve` plot.
- GridSearchCV n_jobs=-1 produced a Windows joblib memmapping KeyError -> n_jobs=1 (RF itself uses all cores).
- Integrity note: one development run of the full notebook (before the STOP_BEFORE guard was actually in place) executed the test-evaluation cell and then crashed on the ROC plot; nbconvert saved nothing and no test output was ever displayed or read. No decision has been informed by test data. Model selection is fully programmatic and fixed in the notebook before section 3.6.

**Next step:** verify the notebook up to 3.5 (selection), then run the full notebook once, write interpretations, then test the app.

## Checkpoint 4 — Model locked on development data (2026-12-05)
- Dev-only notebook run (up to 3.5): feature set = Combined (23 stats + 50 segments = 273 features); selected **Random Forest (Default)** by the pre-defined rule (RF default, RF tuned and KNN tuned all 1.000 season-CV and 1.000 2024 macro F1 -> tie-break "default first"). 3-fold leave-one-season-out CV 2022–2024 = 1.0/1.0/1.0. Details in EXPERIMENT_LOG E3.
- Fixed before the full run: VIF cell, EDA finding text (Bahrain has most gear changes, not Monaco), pandas-3 groupby.apply issues.
- Next: single full notebook run (final 2025 test), then write test interpretations without re-running, then GUI testing.

## Checkpoint 5 — Final evaluation, XAI, app tested (2026-12-05)
- Full notebook executed end-to-end (`nbconvert --execute --inplace`, ~9 min, 113 cells, 62 code cells, 0 errors). Re-executed once after adding sanity checks and interpretations; all metrics identical to the first full run (deterministic, model/decisions unchanged). Final text-only wording fix applied with `COPY_OUTPUTS_FROM` (outputs copied, no re-execution).
- **Final test 2025 (620 laps): accuracy 1.0000, macro P/R/F1 1.0000, ROC-AUC 1.0000, 0 errors.** 95 % Clopper-Pearson CI [0.9941, 1.0]. Sanity checks: 0 duplicate feature rows, 0 shared sessions, permutation test 0.166 (= chance), no metadata in features.
- Robustness (after lock): unseen drivers 123 laps 1.0; every 2nd sample 1.0; noise 1.0; 431 wet laps (Silverstone/Spa) 1.0; half lap rejected.
- SHAP: speed 36 %, gear 28 %, throttle 15 %, lap stats 8 %, braking 7 %, RPM 6 %; top feature segment_10_mean_speed.
- Saved: `models/track_dna_model.joblib`, `results/*.csv|json`, `results/figures/*.png`, `data/samples/lap_01..24.csv` + `samples_index.csv`, `data/processed/lap_features.csv.gz`, `data/cleaned/clean_laps.csv`.
- App (`app.py`) tested in headless Chromium (Playwright): 5 tabs, 0 exceptions; prediction, SHAP map, blind challenge; uploads: valid lap -> Monza (correct), missing columns / half lap / binary file -> friendly errors. Fixed: Plotly margin kwarg clash, title/legend overlap, reversed heatmap order, clipped labels, header hidden by toolbar (`toolbarMode = "minimal"`).
- Tests: `pytest -q` -> 26 passed (14 feature tests + 12 model/app tests incl. Streamlit AppTest).
- Next: documentation (README, data dictionary, requirements checklist, study notes, discussion questions, final report), cleanup.

## Checkpoint 6 — Documentation and cleanup (2026-12-05) — PROJECT COMPLETE
- Written: `README.md`, `docs/DATA_DICTIONARY.md`, `docs/REQUIREMENTS_CHECKLIST.md`, `docs/STUDY_NOTES.md`, `docs/DISCUSSION_QUESTIONS.md`, `docs/FINAL_REPORT.md`; EXPERIMENT_LOG E4 added. All numbers were checked against the executed notebook outputs and `results/` files.
- Fixed in docs: EXPERIMENT_LOG E1 file name (`feasibility_results_v1.csv`).
- Cleanup: removed `cache/` (FastF1 HTTP cache from the abandoned FastF1 attempt; nothing referenced it).
- Final verification: `pytest -q` -> 26 passed (after the last app edit).
- Not done (by design / needs the team): student names/IDs/course details (placeholders in README, FINAL_REPORT, app About tab); demo video; nothing pushed to GitHub or deployed.

## Checkpoint 7 — Final academic and technical audit (2026-12-05)
- New: `docs/FINAL_AUDIT.md` covers the requirement evidence, the leakage audit, the test-cell incident timeline (reconstructed from the session transcript and task logs), the 620/620 verification, the model table, the cleaning breakdown, CI dependence, robustness, validation, XAI, the app check, issues and fixes, limitations and the verdict.
- **Integrity note (corrects Checkpoint 3):**
  - the stop guard was not "in place but failing": it had never been installed, because the shell chain that should add it aborted at `.venv=../.venv`;
  - run `b69y6nlr5` (19:31 UTC) executed the 3.6 test cell, which computed predictions and metrics in memory, then crashed in the ROC cell. nbconvert wrote nothing, and the console showed only 3 error lines;
  - the grids, feature-set selection and selection rule are identical in the source from before and after.
- Fixes, without touching the model or results:
  - `check_lap_completeness` (app path) + 3 tests + app format help and limitation text;
  - the app shows the CI with its independence caveat;
  - notebook text-only corrections (integrity note, CI dependence, completeness note, wet-lap caveat), rebuilt with `COPY_OUTPUTS_FROM`: 62 code cells and outputs byte-identical, not re-executed;
  - `feasibility_experiment.py` output name;
  - docs updated (README, FINAL_REPORT, CHECKLIST, STUDY_NOTES, DISCUSSION_QUESTIONS, EXPERIMENT_LOG E5).
- Verified: `pytest -q` → 29 passed; browser check (headless Chromium): 5 tabs + prediction, 0 exceptions, 6 uploads (valid → MONZA; 5 invalid → clear messages).
- Verdict: ready for submission after the team fills in names/IDs/course and records the demo. Keep the derived F1 data private (no public repo or deployment).

## Checkpoint 8 — Academic review against earlier tasks (2026-12-05) — review only, no model change
- New: `docs/ACADEMIC_REVIEW.md` compares 56 items (first reported as 57; see Checkpoint 9) of the Task 2/Task 3 reference notebooks and the requirements PDF with the executed notebook (code + output + status).
- The named files `task_2_machine.ipynb` and `task_3(2).ipynb` were not found. Used `References/ML_2_FINAL (1).ipynb` (Task 2) and `References/task_3.ipynb` (Task 3). The letter-recognition Task 2 that Task 3 depends on is not available.
- New script `src/academic_review_cv.py` (development data 2022–2024 only) → `results/academic_review/`: per-fold CV scores, mean ± SD, train−CV gap, full GridSearchCV tables. It reproduces the notebook means exactly. It also runs an exploratory LR/SVM check: Logistic Regression reaches 1.000 CV and 1.000 on 2024; SVM-RBF reaches 0.991 CV and 0.994 on 2024. These are not selection candidates.
- Status: 45 correct, 5 incomplete (change-log table, per-fold scores, SD of F1, explicit train−CV gap, saved grid tables), 2 missing (default-settings table, validation-stage error analysis / `cross_val_predict`), 4 N/A.
- Nothing changed in the notebook, model, results or app. Next step: the team decides which improvements from ACADEMIC_REVIEW §7 to add, and how (re-execute the notebook vs. an appendix notebook).

## Checkpoint 9 — Academic appendix notebook (2026-12-05) — development data only, no model change
- New: `notebooks/TRACK_DNA_Academic_Appendix.ipynb` (75 cells, sections 0–10; source `notebooks/_appendix_cells.py`, builder `notebooks/_build_appendix.py`). Executed top to bottom with nbconvert: 0 errors, 0 warnings in the outputs, ≈ 2.5 min.
- **All seven review items are done:** default hyperparameters (§3), Added/Changed/Removed table (§2), exact folds + per-fold scores (§4–5), mean ± SD of accuracy and macro F1 (§5.2), train–validation gaps + DT complexity curve (§5), out-of-fold error analysis (§6), and complete GridSearchCV tables + default vs tuned (§7). Also covered: the season-vs-random-fold explanation (§4.2), the limits of 2-fold tuning (§8), and the exploratory LR/SVM comparison (§9).
- **Data rules verified in the notebook:** only 2022–2024 rows are kept (assert, final print `test partition present: False`). The locked model + 6 final-evaluation files are unchanged (os.stat before/after). Every recomputed number matches the existing artifacts (asserts).
- New artifacts: `results/academic_review/cv_fold_assignment.csv` and `results/figures/A01–A10_*.png`. No existing result file was rewritten.
- Main notebook: a markdown reference was added (intro note + new §3.4.1) and rebuilt with `COPY_OUTPUTS_FROM`. It now has 114 cells; all 62 code cells, outputs and execution counts are byte-identical, and nothing was re-executed.
- `docs/ACADEMIC_REVIEW.md`: count reconciled. There are 56 items, not 57: a duplicate "encoding" row (54) was removed in the first draft without renumbering. The N/A rows are renumbered 54–56. Status now: 52 Correct, 0 Incomplete, 0 Missing, 4 N/A (at review time: 45 / 5 / 2 / 4). §7 has a status column and §9 summarises the appendix.
- Reference files: `task_2_machine.ipynb` and `task_3(2).ipynb` still do not exist anywhere we searched. The available references are `References/ML_2_FINAL (1).ipynb` (Task 2) and `References/task_3.ipynb` (Task 3) (appendix §0).
- Docs updated: REQUIREMENTS_CHECKLIST, STUDY_NOTES, FINAL_REPORT (§8 evidence table, limitation 7, conclusion), EXPERIMENT_LOG E6, DISCUSSION_QUESTIONS (Q11, Q33–35), README, SESSION_HANDOVER.
- GUI not modified. Nothing pushed or deployed.

## Checkpoint 10 — Academic showcase application (2026-12-06) — GUI only, no model or result change
- **App restructured, not rebuilt.**
  - `app.py` is now a short entry point: page config, the same brand header, and `st.navigation` with 20 pages in 6 groups.
  - The pages live in `showcase/p_*.py`. `showcase/common.py` holds the original CSS and helpers, moved unchanged (plot style, KPIs, score bar, track outline, telemetry figure, SHAP figure/sentences, `run_prediction`), plus new components:
    - a What/Why/How/Result/Learned card;
    - notebook/appendix evidence lines;
    - a flow diagram;
    - loaders for `results/academic_review/` and `results/showcase/`;
    - the 273-feature catalogue, built from `features.feature_names()`.
- **Pages:**
  - Story & journey, with editable team placeholders in `assets/team/team.json` and illustration slots;
  - F1 primer (official formula1.com links), problem definition, circuit encyclopedia, dataset explorer, data dictionary, cleaning, EDA lab;
  - feature engineering lab (all 273 features, a worked segment example, the exact code), preprocessing & split (including the test-cell incident disclosure);
  - algorithms, cross-validation, GridSearchCV (all 88 configurations), overfitting & errors (DT threshold case study);
  - final evaluation (dependence-aware CI table), XAI, live demo, limitations, requirements & evidence (parses REQUIREMENTS_CHECKLIST), conclusion & references.
- **Live demo:** the old Race Control flow and the Blind Challenge are kept, now as steps 1–6. The circuit of a sample lap is hidden in the selector and shown only after the prediction. The label never enters the pipeline.
- **New data script:** `src/build_showcase_data.py` → `results/showcase/` (development seasons only for samples, profiles and EDA).
  - The cleaning counts re-apply the metadata rules to all raw laps and are **asserted** equal to 9,917 → 6,904 → 4,524 → 4,522 → 4,407 → 4,251 → 3,654 → 3,598 → 2,521 → 2,519.
  - VIF matches notebook §2.3 E (max 607.5; 9 of 14 > 10).
- **Assets:** 6 aerial photos (Planet Labs SkySat, CC BY-SA 4.0) and 6 layout maps (ごひょううべこ, CC BY-SA 3.0/4.0) from Wikimedia Commons in `assets/circuits/`; credits in `docs/ASSET_CREDITS.md`.
  - The team's cartoon illustrations were not found on this machine, so placeholders are shown until `assets/team/member_1.png`, `member_2.png` and `together.png` are added.
- **Discrepancies documented in the app:**
  - the appendix §2 says N = 20 "tied with N = 50 on 2024 F1", but the saved results show N = 20 slightly lower (0.9988 vs 0.9992); the app uses the corrected wording, and the appendix code cell was not changed;
  - DATA_DICTIONARY's segment `braking_pct` wording vs the code (mean of the interpolated brake signal);
  - 788 (all seasons) vs 798 (development) median samples per lap;
  - 624 (all seasons) vs 572 (development) throttle readings above 100 %;
  - 32 downloaded vs 28 sessions with eligible laps;
  - 13 team names vs 10 teams;
  - the class-imbalance ratio 1.99 refers to development data (1.69 over all seasons).
- **Tests:** `tests/test_predict_and_app.py` updated for the navigation, with new tests for hidden labels, the feature catalogue and every page rendering. `pytest -q` → **52 passed**.
- **Browser check** (headless Chromium, Playwright, 2026-12-06):
  - all 20 pages load with 0 exceptions;
  - prediction and Blind Challenge work;
  - the only console 404s are Streamlit's own `/<page>/_stcore/health` probes on deep links.
- **Academic appendix (preparation for the app):**
  - new §9.7 saves the appendix tables to `results/academic_review/appendix_*.csv` and `appendix_threshold_case.json`;
  - re-executed: 77 cells, 0 errors, development data only, preservation check ✅;
  - the §9.5 runtime sentence was made timing-agnostic (markdown only), because timings vary between runs.
- **Not changed:** the model, the `results/*` evaluation files, the main notebook, `src/features.py`, `src/predict.py`. Nothing pushed or deployed.

## Checkpoint 11 — N = 20 vs N = 50 wording resolved (2026-12-06) — wording only, nothing re-executed
- **Saved evidence** (`results/feature_set_comparison.csv`, mean of the three default models; selection order: 2024 macro F1 → season-CV accuracy → fewer features):

  | Rank | Feature set | Mean 2024 macro F1 | Mean season-CV accuracy |
  |---|---|---|---|
  | 1 | Combined (273) | 0.9992 | 0.9926 |
  | 2 | Segments N = 50 (250) | 0.9992, exactly tied with Combined | 0.9819 |
  | 3 | Segments N = 20 (100) | 0.9988 | 0.9888 |
  | 4 | Statistical (23) | 0.9646 | 0.9792 |

  N = 20 drops out at the **first** criterion: its Decision Tree reaches 0.9965 vs 0.9977. Its season-CV accuracy is *higher* than N = 50.
- **Corrected:** Academic Appendix §2, row "segment features with N = 20". The old wording, "tied with N = 50 on 2024 F1 but lower season-CV accuracy", was wrong on both counts. New wording: "lower mean 2024 macro F1 than N = 50 and the combined set (0.9988 vs 0.9992), the first selection criterion; its mean season-CV accuracy (0.9888) is higher than N = 50 (0.9819) but lower than the combined set (0.9926)".
  - Applied identically to `notebooks/_appendix_cells.py`, to the code-cell source and to its stored rendered table (text/html output) in `TRACK_DNA_Academic_Appendix.ipynb`.
  - The notebook was **not re-executed**, because re-running would refit the development models. Verified: only cell 9 of 77 changed, the execution count and metadata are unchanged, and the JSON/CRLF format is byte-identical apart from the two string replacements.
- **App aligned:**
  - `showcase/common.py` (Added/Changed/Removed table) now uses the appendix wording verbatim; the "corrected here" note was removed;
  - the Data Dictionary caption was updated;
  - the Feature Engineering Lab now explains why N = 20 drops out. The chart and ranking table were already read from the CSV.
- **Checked, already consistent, not changed:** main notebook §2.5 (interpretation: N = 50 and Combined tie, Combined wins on CV 0.993 vs 0.982), FINAL_REPORT §5, EXPERIMENT_LOG E2/E3, DISCUSSION_QUESTIONS Q8, STUDY_NOTES, ACADEMIC_REVIEW item 19 (29 rows, 1 "Not selected"), DATA_DICTIONARY.
- **New test** `test_feature_set_wording_matches_saved_results` ties the appendix source, the executed appendix, the app table and the CSV together. `pytest -q` → **53 passed**.
- **Locked artifacts:** SHA-256 of the model, all `results/` CSV/JSON (including `academic_review/`) and the main notebook were identical before and after (48 files). Nothing retrained, no test run, nothing pushed or deployed.
- This supersedes the Checkpoint 10 note "the appendix code cell was not changed".

## Checkpoint 12 — Team details, animations, ChatGPT handover, GitHub (2026-12-06)
- **Team:** Kenzy Amir Mahmoud (692400300) and Mohammad Mostafa Shalaby (692400135), Group F1; instructor Noha Yehia; TA Doha Khaled.
  - Set in `assets/team/team.json`, the README and the FINAL_REPORT header.
  - University, academic year and the illustration slots were removed at the team's request.
- **Visuals and animations** (CSS + SVG SMIL + Plotly frames; no new libraries):
  - F1 start lights, an animated header stripe, shimmer hero text, staggered fade-in cards, hover lifts and a pulsing verdict;
  - `prefers-reduced-motion` is respected;
  - **SVG lap replays:** dots drive the real track outlines with the timing of the real 2023 example laps (10× faster). They appear on the home page, in each circuit tab and on the Blind Challenge reveal;
  - **Plotly lap-replay animation**, speed-coloured, on the F1 page and in Live Demo step 2.
  - Display only; nothing is used by the model.
- **New:** `docs/CHATGPT_HANDOVER.md`, a self-contained project report for the teammate to paste into ChatGPT for Part 2. It includes the rules and a Vercel note: Streamlit cannot run on Vercel, so Streamlit Community Cloud is recommended.
- **Git:** repository initialised and pushed to the **private** GitHub repo `kenzyyy132/trackdna`, at the team's request.
  - `.gitignore` additionally excludes `References/` (course material).
  - It un-ignores `data/raw/collection_log.csv`, which is metadata only and needed by the Dataset page.
  - Raw and cleaned telemetry stay local.
- `pytest -q` → 53 passed. Browser check: all animations render, 0 exceptions. Model and evaluation files unchanged.

## Checkpoint 13 — Race-start loading screen (2026-12-06)
- New intro overlay (`showcase/common.py` → `intro_overlay()`, called in `app.py`), shown once per browser session for about 4 s. Pure CSS/SVG, no libraries.
- Sequence:
  - the TRACK/DNA wordmark appears;
  - the five start lights come on one by one while a loading bar fills ("Loading telemetry …");
  - lights out: "Lights out and away we go";
  - the original TRACK/DNA car drawing launches off screen with speed lines;
  - the overlay fades and leaves no layout gap.
- Hidden for users with `prefers-reduced-motion`.
- Browser check (Playwright, frames at 1.0 / 3.1 / 6.0 s): animation correct, the overlay is hidden afterwards, 0 exceptions. `pytest -q` → 53 passed.

## Checkpoint 14 — 3D car showroom (2026-12-06)
- **Home page:** new section "The machine behind the telemetry — 3D showroom". It embeds the Sketchfab model "2026 Ferrari SF-26" by Dave Love SketchFab (CC BY 4.0, checked via the Sketchfab API) with Sketchfab's official viewer (auto-spin, dark theme).
  - The model is streamed and not stored in the repo.
  - Credit and licence appear under the viewer, on the Conclusion page and in `docs/ASSET_CREDITS.md`.
  - Beside it, a short explanation of the five telemetry signals.
- **Fix:** long KPI values (e.g. "Random Forest") now wrap in a smaller font instead of being cut off.

## Checkpoint 15 — Deployment readiness (2026-12-06)
- **Fresh-clone check:** the committed repository (cloned to a clean folder) passes all **53 tests**, including every app page. No file the app needs is missing from git.
- **New `docs/DEPLOYMENT.md`:**
  - step-by-step for **Streamlit Community Cloud**: repo `kenzyyy132/trackdna`, branch `main`, file `app.py`, Python 3.13, private / invite-only viewers;
  - Hugging Face Spaces as the alternative;
  - why Vercel cannot run Streamlit.
- The deploy itself needs the repo owner's GitHub login at share.streamlit.io, so it cannot be done from the command line. It is left for the team, following the guide.

## Checkpoint 16 — GitHub repository made public (2026-12-06, team decision)
- The team asked to make `kenzyyy132/trackdna` **public**, after a clarifying question that pointed out the derived F1 data in the repo.
- **What is published:**
  - code, notebooks (with outputs), docs, the model and `results/`;
  - `data/processed/lap_features.csv.gz` (derived per-lap features of 2,519 laps);
  - `data/samples/` (24 real 2025 laps);
  - `data/raw/collection_log.csv` (metadata).
- **Not published:** `data/raw` and `data/cleaned` telemetry (git-ignored) and `References/` (course material).
- **Secret scan of all tracked files:** no tokens, passwords, e-mail addresses or personal paths.
- **Wording updated:** README, CHATGPT_HANDOVER (rule 6, deployment), DEPLOYMENT (public app by default), the app's Dataset Explorer and Limitations pages, and a dated note in FINAL_AUDIT §8. The non-commercial academic-use and F1-copyright notes stay everywhere. The executed main notebook is unchanged; its text speaks only of the raw dataset.

## Checkpoint 17 — Real-data audit and production correction (2026-12-07) — Priority 1 done
- **Instruction set of 2026-12-07** (Priorities 1–9: real-data audit → publish → provenance → leakage → accuracy check → requirements → QA → docs → final publish). It supersedes earlier rules on push/deploy approval: the team has authorised commits, pushes and redeploys of the existing repo/app. URLs must not change, history must not be rewritten.
- **Report:** `docs/REAL_DATA_AUDIT.md` (all occurrences, classification, actions, evidence).
- **Found and fixed:**
  - synthetic sine-wave unit-test lap → 2 real laps in `tests/fixtures/` (+ README with source URLs); invalid-input tests use in-memory corrupted copies;
  - `features.feature_names()` no longer builds a constant "dummy" frame; output verified identical (23/100/250/273 and the saved model);
  - live Final Evaluation showed "Most frequent class (Dummy)" → relabelled "Majority-class baseline" / "Random-guess baseline" plus a caption (CSV unchanged);
  - "simulated part-laps" → "part-laps cut from real 2022–2024 laps" (Limitations page, FINAL_REPORT);
  - Live Demo stale-result bug: switching sample ↔ upload or uploading another CSV now clears the old prediction.
- **Real-data finding:** on real laps, resampling reduces but does not remove sampling-rate dependence (at every 3rd reading, single segments move by up to 20 km/h at Spa). The test and the docstring were corrected; the notebook's half-rate accuracy result is unaffected.
- **New provenance check:** `src/verify_provenance.py` → `results/provenance/published_telemetry_provenance.csv`. 24/24 demo laps, 6/6 example laps and 6/6 outlines match the original TracingInsights archive and the local raw data.
- **Tests:** `pytest -q` → 55 passed. Local browser: 20/20 pages, 10/10 demo interaction checks, 0 exceptions.
- **Unchanged:** model, `results/` evaluation files, both notebooks, `data/`.
- **Next exact action:** commit + push (Priority 2), wait for Streamlit Cloud to redeploy, re-scrape the live app, record the hash in REAL_DATA_AUDIT §9. Then Priority 3: full provenance manifest of all 2,519 laps plus feature re-extraction compared with `data/processed/lap_features.csv.gz`.

## Checkpoint 18 — Published + verified live; Priorities 3, 4, 5 verified (2026-12-07)
- **Priority 2 done:** commit `9367573` pushed to `main` (fast-forward). Streamlit Cloud redeployed automatically. The live app was checked with a headless browser: 20/20 pages, 10/10 demo interactions (incl. CSV upload and stale-result clearing), new labels present, old "(Dummy)" / "simulated" gone. The deployment logs were not inspected (owner login needed). Record: REAL_DATA_AUDIT §9.
- **Priority 3 done:** `src/build_provenance_manifest.py --remote` → `results/provenance/` (manifest of 9,917 laps, session checksums, summary). The counts reproduce exactly; 2,519/2,519 used laps match the original archive; re-extracted features are identical (diff 0.0). Doc: `docs/DATASET_PROVENANCE.md` (collection, FastF1/TracingInsights role, interpolation, exclusions, coverage, licensing).
- **Priority 4 verified:** 0 sessions/events across partitions, 0 duplicates, no test lap is a copy of a dev lap (NN distances), the imputer was fitted on 2022–24 only, inputs contain no metadata. The earlier test-cell incident was already disclosed (FINAL_AUDIT §3). No flaw found.
- **Priority 5 verified:** `src/reproduce_evaluation.py` → `results/reproduction/`. 620/620 equal the saved predictions; all metrics 1.000; baselines 0.142 / 0.192 / 0.689 reproduced; shuffled labels 0.166; 7/7 sessions; unseen drivers 123/123; minimum top score 0.90. FINAL_AUDIT §16 explains why the score is high and its limits.
- New: `docs/REPRODUCIBILITY.md`, `tests/test_provenance.py`. README/handover test counts → 58. `pytest -q` → **58 passed**.
- **Unchanged:** model (SHA-256 1e18d245…), evaluation results, notebooks.
- **Next exact action:** commit + push this checkpoint and re-verify live. Then Priority 6: re-read `References/ML_Project_Requirements_Final.pdf` (5 pages) and rebuild `docs/REQUIREMENTS_CHECKLIST.md` with PASS/PARTIAL/FAIL/N/A/UNVERIFIED + file + notebook section + evidence for every item. Then Priority 7 (full page-by-page QA of hardcoded numbers) and Priority 8 (docs consistency: STUDY_NOTES, DISCUSSION_QUESTIONS, FINAL_REPORT).

## Checkpoint 19 — Priority 6: requirements audit (2026-12-07)
- Re-read `References/ML_Project_Requirements_Final.pdf` (5 pages). Machine-checked the executed notebooks: main 114 cells / 62 code cells, appendix 77 / 39, all executed, 0 errors; all 21 cited figures exist.
- `docs/REQUIREMENTS_CHECKLIST.md` rewritten in the PDF's wording, with Status / file / notebook section / evidence / remaining issue. **71 rows: 64 PASS, 2 PARTIAL, 0 FAIL, 4 N/A, 1 UNVERIFIED**:
  - PARTIAL: the test was evaluated more than once (disclosed incident); input validation cannot detect an unknown circuit (closed set);
  - UNVERIFIED: the short demo video is not in the repo; the team must record it.
- **Found and fixed:**
  - the app's Requirements page hardcoded "✅ met" for every row; it now reads the Status column (new test `test_requirements_checklist_has_a_real_status_for_every_row`);
  - XAI "note bias" was missing → an evidence-based bias note was added to FINAL_REPORT §11 and the Explainable AI page (practice-lap circuits, class/driver/team shares); the locked notebook is unchanged;
  - "invalid combinations" check: new `src/check_invalid_combinations.py` → `results/quality/` (development data only; 0 physically impossible combinations).
- `pytest -q` → 59 passed. Local browser: Requirements and XAI pages render, 0 errors.
- **Next exact action:** commit/push, then Priority 7 (page-by-page check of every hardcoded number against the saved CSVs, plus mobile layout) and Priority 8 (STUDY_NOTES, DISCUSSION_QUESTIONS, FINAL_REPORT consistency with REAL_DATA_AUDIT / FINAL_AUDIT §16).

## Checkpoint 20 — Priority 7: application QA (2026-12-07)
- **Hardcoded numbers:** every numeric literal in the text of the 20 pages (612 occurrences) was matched against an evidence corpus (all `results/` CSV/JSON, executed notebook outputs and markdown, FINAL_AUDIT, DATASET_PROVENANCE). Only 2 were unmatched, both legitimate: the 7,500 m validation constant and the "13,000+ RPM" domain text. Caveat: small integers can match by coincidence; key decimals and counts were also spot-checked by hand (CV means, feature-set table, 21 drivers / 140 driver-sessions).
- **Invalid uploads** (local browser): binary file, empty file, missing RPM, half lap and out-of-range speed each show a friendly error; no crash; 0 page exceptions.
- **Unsupported circuit:** a real 2024 Austrian GP qualifying lap (VER lap 17, from the archive, used only for this test and not stored in the repo) → "Silverstone", score 0.46 (the lowest top score on the 620 test laps is 0.90). Added as a factual note to the demo's upload result and to Limitations item 1. No threshold or detector was added (that would be a new, untested method).
- **State bugs:** fixed earlier (Checkpoint 17); re-verified live 10/10.
- **Mobile:** 390 px viewport, home/demo/evaluation/requirements: no horizontal overflow, readable.
- `pytest -q` → 59 passed.
- **Next exact action:** commit/push; Priority 8 docs (STUDY_NOTES, DISCUSSION_QUESTIONS, FINAL_REPORT/README consistency); Priority 9 final fresh-clone test + live re-verification.

## Checkpoint 21 — Priority 8: documentation consistency (2026-12-07)
- STUDY_NOTES §15 (data integrity and provenance), test count 59; DISCUSSION_QUESTIONS Q36–Q42 (dummy data, proof of real data, unknown circuit, test used more than once, why 100 %, unmet requirements, data rights).
- **Wording:** "test used once" / "evaluated once" is now "held out until the model was locked" / "decisions locked beforehand" in the app (home, problem, preprocessing, evaluation, limitations, conclusion), README, FINAL_REPORT (abstract, §9 title and table, process-integrity note) and CHATGPT_HANDOVER. Reason: strictly, the test laps were evaluated more than once (accidental unobserved run, official run, identical re-run, 2026-12-07 reproduction); none of these runs informed a decision. The incident disclosure itself is unchanged.
- Main notebook unchanged (its own "used once" text is part of the locked, executed evidence; FINAL_AUDIT §3 and §16 give the precise account).
- `pytest -q` → 59 passed.
- **Next exact action:** commit/push → Priority 9: fresh clone in a temp folder + new venv, full tests, local app, live re-verification of all pages.

## Checkpoint 22 — Priority 9: final verification and publication (2026-12-07)
- **Fresh clone** of `main` (commit `e6baaea`) into an empty folder; new Python 3.13 venv; `pip install -r requirements.txt` OK; `pytest -q` → **59 passed**; `src/reproduce_evaluation.py` works without the raw data.
- **Live app** (https://machine-project.streamlit.app/, same URL) serves `e6baaea`:
  - 20/20 pages, 0 page exceptions; no stale labels;
  - Requirements page 64 PASS / 2 PARTIAL / 4 N/A / 1 UNVERIFIED; XAI bias note present;
  - demo interactions 10/10; invalid uploads give friendly errors; unsupported-circuit note shown.
- **GitHub** https://github.com/kenzyyy132/trackdna, `main`, fast-forward pushes only (no history rewrite). Audit commits: `9367573`, `6b0e84d`, `6bb8656`, `5eb4306`, `e6baaea`, then this documentation commit.
- **Not done / blockers:**
  - Streamlit Cloud deployment logs were not inspected (owner login at share.streamlit.io); the live version was verified from outside instead;
  - the **short demo video** is still to be recorded by the team (script: FINAL_REPORT Appendix B), the only UNVERIFIED requirement;
  - optional: a genuinely new external test (for example 2026 laps, new regulations) was not run.
- **Unchanged throughout:** model (SHA-256 `1e18d245…`), all evaluation results, both notebooks, `data/processed`, `data/samples`.

## Checkpoint 23 — Final scientific validation: data terms, freeze, 2026 decision (2026-12-07)
- **Terms verified from the sources:** Formula 1 Guidelines and Legal Notices (rights holder), the TracingInsights data page, terms and repo licences, and the FastF1 notice. Result: we hold no F1 licence. F1 reserves text and data mining and AI use and excludes public postings from educational use. → `docs/DATASET_PROVENANCE.md` §6, FINAL_AUDIT §17.
- **Team decisions (asked 2026-12-07):**
  1. 2026 test: do not run; document it.
  2. Published files: keep them; disclose the terms accurately.
- **Freeze:** `results/frozen/frozen_model_manifest.json` (model SHA-256, schema, pipeline, code, rules, criteria, 2025 result files) + test `test_frozen_model_manifest_still_matches`.
- **2026:** data exists for all six circuits (listing only); nothing downloaded; protocol and regulation hypotheses in `docs/EXTERNAL_VALIDATION_2026.md`. No replacement data.
- **Claims corrected:** "no open licence" and "derived data only" (README, app Dataset Explorer and Limitations, FINAL_REPORT §2.1 and §13, DISCUSSION Q42, new Q43, checklist licence row). Limitations now says the 2026 cars are untested.
- `pytest -q` → 60 passed. Original 2025 results unchanged (hash-checked).
- **Open for the team:** ask the instructor and/or F1 (brandprotection@f1.com) about the data terms; record the demo video.
- **Published and verified (Checkpoint 23):** commit `645402f` pushed (fast-forward). Fresh clone: provenance and freeze tests 5/5 pass, so the line-ending-independent hashes hold. Live app serves `645402f`: 20/20 pages, 0 page errors; the Dataset Explorer shows the new terms wording and Limitations lists the 2026 cars as untested. URLs unchanged.

## Checkpoint 24 — ML Notebook page and submission closure (2026-12-07)
- **New page "ML Notebook"** (`showcase/p_notebook.py`, sidebar group *Academic notebook*, URL path `/ml-notebook`). It shows the complete executed workflow on one scrolling page, in 19 groups that follow the requirements PDF (01–08).
  - **Every cell of both executed notebooks appears exactly once**: 114 main and 77 appendix cells, with saved source, execution numbers and saved outputs (text, tables, all 33 figures). Four text cells are split in two at a heading so each half sits in its group; a test checks that the halves cover the whole cell.
  - Groups 10–12 show each algorithm's rows from the saved result files; the shared training loops are shown once, in Group 13.
  - The page also shows the real source of the functions the notebooks import (`src/features.py`, `src/dataset.py`, `src/predict.py`, `showcase/common.py`) and saved artifacts, each labelled with its file and the cell that wrote it.
- **Renderer:** `showcase/notebook_view.py`. It reads the `.ipynb` JSON and never executes notebook code. HTML outputs pass through a whitelist sanitiser (no scripts, styles, links, event handlers). Long tables scroll; they are not collapsed. The page plan is in `showcase/ml_notebook.py`.
- **Verification on page load:**
  - model and 2025 result files are compared with the freeze record (SHA-256);
  - 620/620 is shown only when `test_predictions.csv`, `final_metrics.json` and the reproduction agree;
  - one real 2025 sample lap is predicted with the frozen model and compared with the saved notebook prediction.
  - Nothing is trained.
- **Page notes** (labelled as not part of the notebooks) correct superseded notebook text:
  - data terms (DATASET_PROVENANCE §6);
  - the test was evaluated more than once (read live from the checklist);
  - resampling reduces, but does not remove, the sampling-rate dependence (REAL_DATA_AUDIT §4);
  - closed set; 2026 not evaluated.
- **Links:** Main notebook and Appendix → GitHub. Colab → `showcase/notebook_links.json`, `colab_url: null`, so the button shows "link pending" (no fake link).
- **Handover docs:** `docs/COLAB_HANDOVER.md` (teammate: share the executed notebooks; do not re-run the main notebook) and `docs/DEMO_RECORDING.md` (≈ 3 min script, then flip the checklist row).
- **Tests:** `tests/test_ml_notebook.py` (11), covering:
  - coverage of every cell;
  - outputs kept complete;
  - sanitiser;
  - page runs, shows the verified 620/620 and the matching live prediction;
  - saved notebook outputs equal the result files (test metrics, class supports, baselines, best parameters, mean ± SD).
  - Page-count test updated to 21. `pytest -q` → **72 passed**.
- Browser check (local, Playwright): 19 groups, 33/33 figures, 192 code blocks, 0 exceptions, 0 error or warning boxes; checked at 1400 px and 400 px (mobile).
- **Unchanged:** model, schema, partitions, selection rule, 2025 results, notebooks (hash-checked). No new algorithm, no 2026 experiment.
- **Mandatory requirements still open:** only the short demo video (team task; instructions written). Team items: Colab link, data-terms question to the instructor.
- **Published and verified (Checkpoint 24):** commit `ee30596` pushed (fast-forward). Live https://machine-project.streamlit.app/ml-notebook was served on the first check:
  - 19 groups, 192 code blocks, 33/33 figures loaded, 0 exceptions, 0 error boxes, 0 browser page errors;
  - "Verified on page load … 620/620 correct" and the live-prediction match are shown;
  - the Colab button shows "link pending".
  - URLs unchanged. **Development frozen.**
