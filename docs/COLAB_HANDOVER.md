# Google Colab version: handover

**For:** the teammate preparing the Colab version. **Written:** 2026-12-07.

## 1. What the Colab version is, and what it must not be
- It is the **same two executed notebooks** in Colab:
  - `notebooks/TRACK_DNA.ipynb` (main);
  - `notebooks/TRACK_DNA_Academic_Appendix.ipynb` (appendix).
- It is **not** a new or rewritten notebook. Do not change code, outputs, numbers or wording.
- The app already shows both notebooks, read-only, on the **ML Notebook** page: https://machine-project.streamlit.app/ml-notebook. The Colab link complements that page.
- The model is frozen (`results/frozen/frozen_model_manifest.json`, checked by `tests/test_provenance.py`).

## 2. Recommended: share the executed notebooks with their saved outputs
1. Open the main notebook from the public repository:
   `https://colab.research.google.com/github/kenzyyy132/trackdna/blob/main/notebooks/TRACK_DNA.ipynb`
2. **File → Save a copy in Drive.**
3. **Share → General access: "Anyone with the link" → Viewer.** Copy the link.
4. Do the same for the appendix (`.../notebooks/TRACK_DNA_Academic_Appendix.ipynb`) if the instructor wants both.
5. Open each link in a private browser window. Check that the outputs and figures are visible without running anything.

## 3. Do NOT "Run all" on the main notebook
- It needs the raw telemetry (`data/raw/`), which is not in the repository. Downloading it again falls under the data terms in `docs/DATASET_PROVENANCE.md` §6: we hold no licence from Formula 1.
- It would retrain the model and **evaluate the 2025 test set again**. That is another use of the test set, which the course rules forbid.
- If the instructor needs executable code, the **appendix** is the only candidate. It reads `data/processed/lap_features.csv.gz` (in the repository) and never the 2025 season.
  - Setup in Colab: `!git clone https://github.com/kenzyyy132/trackdna`, then `%cd trackdna/notebooks`, then `!pip install -r ../requirements.txt`.
  - One appendix cell (In [37], §9.5 runtime) reads raw telemetry of 30 laps from `data/raw/`. It **will fail** in Colab, because the raw data is not in the repository. Do not replace it with other data; its saved output stays the reference.
  - **This has not been tested in Colab.** The pinned versions (Python 3.13, pandas 3.1.2, scikit-learn 1.9.1) may not install there.
  - If installation fails, do not change versions or code to make it run. Share the executed copy from §2 instead.
  - Its last cell checks that the model and the result files are unchanged.

## 4. Put the link into the app
1. Edit `showcase/notebook_links.json` and replace `"colab_url": null` with `"colab_url": "<your shared link>"`, in quotes.
2. Commit and push to `main`. Streamlit Community Cloud redeploys automatically; the URL does not change.
3. Open the ML Notebook page. The button now reads **Open in Google Colab** instead of "link pending". Click it once to test.

## 5. Checklist
- [ ] Shared link opens without signing in, with outputs visible.
- [ ] No cell was edited; the notebook was not re-run.
- [ ] `colab_url` set, pushed, and the button checked on the live app.
- [ ] Optional: the same link added to the README.
