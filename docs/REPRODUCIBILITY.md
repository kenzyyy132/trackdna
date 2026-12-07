# TRACK DNA — Reproducibility Guide

All commands run from the project root on Windows with the project's virtual environment (`.venv\Scripts\python.exe`; Python 3.13; packages pinned in `requirements.txt`). On macOS/Linux use `.venv/bin/python`.

## 1. Without the raw data (fresh clone)
The repository contains everything the app and the tests need: the saved model, `results/`, the processed feature table, 24 demo laps and 2 test-fixture laps.

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q                     # 58 tests, ~1-2 min
.venv\Scripts\python.exe -m streamlit run app.py          # the application
.venv\Scripts\python.exe src\reproduce_evaluation.py      # re-runs the saved model on the 620 test laps
.venv\Scripts\python.exe src\verify_provenance.py --offline  # needs data/raw; without it use the remote mode below
```

`src/reproduce_evaluation.py` checks the predictions, metrics and baselines against the saved results. It runs the existing evaluation again; it is not a new test.

## 2. With the raw data (full pipeline)
Raw telemetry is not in git (redistribution, see `docs/DATASET_PROVENANCE.md` §6). It is re-created from the original archive:

| Step | Command | Time | Output |
|---|---|---|---|
| 1. Download | `.venv\Scripts\python.exe src\collect_data.py` | ~20 min | `data/raw/` (32 sessions) |
| 2. Provenance | `.venv\Scripts\python.exe src\build_provenance_manifest.py --remote` | ~5 min | `results/provenance/` (asserts every count and feature value) |
| 3. Published files | `.venv\Scripts\python.exe src\verify_provenance.py` | ~1 min | `results/provenance/published_telemetry_provenance.csv` |
| 4. Main notebook | see SESSION_HANDOVER "Commands" (`nbconvert --execute`) | ~10 min | model, `results/`, `data/processed/`, `data/samples/` |
| 5. Showcase tables | `.venv\Scripts\python.exe src\build_showcase_data.py` | ~20 s | `results/showcase/` |
| 6. Appendix | see SESSION_HANDOVER "Commands" | ~2.5 min | `results/academic_review/` |

**Important:** re-executing the main notebook re-runs the final 2025 test. The locked results were produced once (FINAL_AUDIT §3), so the notebook should not be re-executed to "check" the result; use step 2 and `reproduce_evaluation.py` instead. If the archive changes (TracingInsights can update files), step 2 reports the differing laps instead of silently producing a different dataset.

## 3. Determinism
- Seed 42 everywhere (`random_state=42`, `np.random.seed(42)`).
- Saved versions: Python 3.13.7, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.5 (stored in the model artifact). A different scikit-learn version may load the model with a warning.
- Model file SHA-256: `1e18d245802cb5af7bd008f2674e701fe7c52fccc81396adf3a1a64b8e4c88cc` (checked by `reproduce_evaluation.py`).
