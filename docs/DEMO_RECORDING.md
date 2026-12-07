# Short demo video: recording instructions

**For:** the team. The requirements PDF asks for a "short demo". It is the last open requirement: **UNVERIFIED** in `docs/REQUIREMENTS_CHECKLIST.md`.

## Before recording
- Open https://machine-project.streamlit.app/ a few minutes early. If it shows "This app has gone to sleep", click **Yes, get this app back up!** and wait until it loads.
- Recorder: Xbox Game Bar (**Win + G**, then the record button) or OBS. Use full-screen browser, 1080p, and a microphone if you narrate.
- Have one invalid CSV ready for step 4: any CSV with only two columns works.
- Target length: about **3 minutes**.

## Script (show only what the app really does)
1. **ML Notebook** (sidebar → *Academic notebook*), about 60 s:
   - point at the green "Verified on page load" box;
   - jump via the contents to **15 · Complete accuracy and evaluation**: the 620/620 result, the classification report, the confusion matrix and the baselines;
   - jump to **13** (season-fold cross-validation and the GridSearchCV tables) and **17** (SHAP plots).
2. **Live Demo · Race Control:** pick a sample lap → *Identify circuit*. Show the prediction, the model scores (say "model score, not a probability") and the explanation.
3. **Blind Circuit Challenge:** guess a hidden lap, then reveal the answer.
4. **Upload the invalid CSV** → the app shows a readable error instead of crashing.
5. **Limitations & Integrity:**
   - the model only knows six circuits;
   - the 2026 cars are untested;
   - the data-terms disclosure.

Do not claim more than the evidence supports. Say "620 of 620 laps of the 2025 test season were correct", not "the model is always right".

## After recording
1. Upload the video, unlisted on YouTube or as a Drive link with "Anyone with the link".
2. Add the link to `README.md`.
3. In `docs/REQUIREMENTS_CHECKLIST.md`, last row:
   - change the status to **PASS** only once the link works;
   - update the evidence cell;
   - update the summary line, which is enforced by `tests/test_provenance.py`.
4. Commit, push and run `python -m pytest -q`.
