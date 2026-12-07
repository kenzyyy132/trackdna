"""
ML Notebook page: the complete executed academic workflow on ONE scrolling page, Colab-style.

Content sources (nothing is invented, nothing is executed from the notebooks, no model is trained):
  notebooks/TRACK_DNA.ipynb, notebooks/TRACK_DNA_Academic_Appendix.ipynb  -> saved source + saved outputs
  results/**.csv / *.json                                                  -> saved, verified artifacts
  src/*.py, showcase/common.py                                             -> the actual source code (read as text)
  models/track_dna_model.joblib                                            -> the frozen model (read only)
The order follows References/ML_Project_Requirements_Final.pdf (sections 01-08).

GROUPS is the page plan. Every cell of both notebooks appears in it exactly once
(tests/test_ml_notebook.py checks this), so no notebook code or output is left out.
"""

import ast
import hashlib
import inspect
import json
import re

import pandas as pd
import streamlit as st

from showcase.notebook_view import (CSS, NOTEBOOKS, REPO_BLOB, ROOT, cell_href, cell_link, escape_pipes_in_math,
                                    notebook, render_cell)

LINKS_FILE = ROOT / "showcase" / "notebook_links.json"
NOTE_LABEL = "📝 Page note — written for this page on 2026-12-07; not part of the notebooks"


# ============================================================================ small building blocks
def note(text):
    with st.container(border=True):
        st.caption(NOTE_LABEL)
        st.markdown(text)


def _label(text, css="nb-src"):
    st.markdown(f'<div class="{css}">{text}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _csv(rel, mtime, **kwargs):
    return pd.read_csv(ROOT / rel, **kwargs)


def read_csv(rel, **kwargs):
    path = ROOT / rel
    if not path.exists():
        return None
    return _csv(rel, path.stat().st_mtime, **kwargs)


def read_json(rel):
    path = ROOT / rel
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def unavailable(rel):
    st.warning(f"Unavailable: `{rel}` was not found, so this output cannot be shown. Nothing is substituted.")


def artifact(rel, produced_by, frame=None, caption=None, height=None, **kwargs):
    """Show a saved result file (or a documented filter of it) with its origin."""
    if frame is None:
        frame = read_csv(rel, **kwargs)
    if frame is None:
        unavailable(rel)
        return
    _label(f"📁 Saved artifact · {rel} · produced by {produced_by}")
    st.dataframe(frame, hide_index=True, width="stretch", height=height or "auto")
    if caption:
        st.caption(caption)


def source(rel, names, why):
    """Show the real source of functions/constants from a project file (read as text, never executed here)."""
    path = ROOT / rel
    if not path.exists():
        unavailable(rel)
        return
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    parts = []
    for node in tree.body:
        name = getattr(node, "name", None)
        if name is None and isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        if name in names:
            start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            parts.append((names.index(name), "\n".join(text.splitlines()[start - 1:node.end_lineno])))
    missing = set(names) - {names[i] for i, _ in parts}
    _label(f"📄 Source file · {rel} · {', '.join(names)} — {why}")
    st.code("\n\n\n".join(p for _, p in sorted(parts)), language="python", line_numbers=True)
    if missing:
        st.warning(f"Not found in `{rel}`: {', '.join(sorted(missing))}")


def quote_md(key, index, start, stop_pattern):
    """Quote one passage of a notebook text cell (from `start` to the next `stop_pattern`), labelled with its cell."""
    text = notebook(key)["cells"][index]["source"]
    pos = text.find(start)
    if pos < 0:
        st.warning(f"Passage not found in {NOTEBOOKS[key]['label']} cell {index}.")
        return
    rest = text[pos + len(start):]
    match = re.search(stop_pattern, rest)
    passage = start + (rest[:match.start()] if match else rest)
    _label(f"Quoted from {NOTEBOOKS[key]['label']} · text cell {index} ({cell_href(key, index, 'full cell')})", "nb-label")
    st.markdown(passage.strip())


def table_row(key, index, row_start):
    """Header + the one row of a markdown table in a notebook text cell that starts with `row_start`."""
    lines = notebook(key)["cells"][index]["source"].splitlines()
    for i, line in enumerate(lines):
        if line.startswith(row_start):
            head = i
            while head > 0 and lines[head - 1].startswith("|"):
                head -= 1
            _label(f"Row quoted from {NOTEBOOKS[key]['label']} · text cell {index} "
                   f"({cell_href(key, index, 'full table')})", "nb-label")
            st.markdown(escape_pipes_in_math("\n".join([lines[head], lines[head + 1], line])))
            return
    st.warning(f"Row {row_start!r} not found in {NOTEBOOKS[key]['label']} cell {index}.")


def sha256_lf(rel):
    data = (ROOT / rel).read_bytes()
    return hashlib.sha256(data.replace(bytes([13, 10]), bytes([10]))).hexdigest()


def frozen_artifact():
    """The saved model bundle, loaded once by the app (showcase.common.load_model, cached)."""
    from showcase.common import load_model
    return load_model()[0]


# ============================================================================ verification (computed from files)
@st.cache_data(show_spinner=False)
def verification():
    """Compare the model and the original 2025 result files with the freeze record; recount the test result."""
    frozen = read_json("results/frozen/frozen_model_manifest.json")
    rows = []
    if frozen is None:
        return None
    model_sha = hashlib.sha256((ROOT / "models" / "track_dna_model.joblib").read_bytes()).hexdigest()
    rows.append({"file": "models/track_dna_model.joblib", "frozen SHA-256": frozen["model_file_sha256"][:16] + "…",
                 "current": model_sha[:16] + "…", "unchanged": model_sha == frozen["model_file_sha256"]})
    for rel, digest in frozen["original_2025_results_sha256"].items():
        now = sha256_lf(rel) if (ROOT / rel).exists() else "missing"
        rows.append({"file": rel, "frozen SHA-256": digest[:16] + "…", "current": now[:16] + "…",
                     "unchanged": now == digest})
    preds = read_csv("results/test_predictions.csv")
    metrics = read_json("results/final_metrics.json")
    repro = read_json("results/reproduction/evaluation_reproduction.json")
    correct = int(preds["Correct"].sum()) if preds is not None else None
    recount = (preds["Predicted"] == preds["Circuit"]).sum() if preds is not None else None
    consistent = (preds is not None and metrics is not None and repro is not None
                  and correct == recount == len(preds) - metrics["test_metrics"]["errors"]
                  and len(preds) == metrics["test_metrics"]["test_laps"] == repro["test_laps"]
                  and repro["metrics"]["correct"] == correct and repro["all_checks_pass"])
    return {"rows": rows, "all_unchanged": all(r["unchanged"] for r in rows), "correct": correct,
            "laps": None if preds is None else len(preds), "consistent": bool(consistent),
            "metrics": metrics, "repro": repro, "frozen": frozen}


def verification_badge():
    v = verification()
    if v is None:
        st.warning("Freeze record `results/frozen/frozen_model_manifest.json` not found: results cannot be verified.")
        return
    if v["all_unchanged"] and v["consistent"]:
        st.success(f"Verified on page load: the model file and the 5 original 2025 result files match the freeze "
                   f"record (SHA-256), and the saved test predictions, `final_metrics.json` and the 2026-12-07 "
                   f"reproduction agree ({v['correct']}/{v['laps']} correct).")
    else:
        st.error("Verification failed: a frozen file changed or the saved results disagree. Treat the evaluation "
                 "numbers on this page as unverified.")


# ============================================================================ custom blocks per group
def g01_terms_note():
    note("""The *Licence / terms* row above was written on 2026-12-05, **before** the rights holder's own terms were
checked. The verified position (2026-12-07, [`docs/DATASET_PROVENANCE.md` §6](""" + REPO_BLOB + """docs/DATASET_PROVENANCE.md)):
- Formula 1's Guidelines protect timing data by copyright and database rights, reserve text-and-data mining and use
  with AI technology for holders of an express licence, and exclude public postings from limited educational use.
- TracingInsights publishes its archive under MIT / Apache-2.0 but states that it does not own the data, so these
  licences cannot grant what Formula 1 reserves. **We hold no licence from Formula 1.**
- The full raw dataset is not redistributed. The public repository and app do contain recorded telemetry
  (24 demo laps, 6 example laps, 2 test laps, 6 track outlines) and derived features of 2,519 laps.

This page renders only outputs that are already saved in the public notebooks and result files; it publishes no
additional data.""")


def g02_environment():
    path = ROOT / "requirements.txt"
    if not path.exists():
        unavailable("requirements.txt")
        return
    _label("📄 Source file · requirements.txt — the exact package versions used for the reported results")
    st.code(path.read_text(encoding="utf-8"), language="text")


def g03_dimensions():
    summary = read_json("results/provenance/manifest_summary.json")
    metrics = read_json("results/final_metrics.json")
    profiles = {k: read_csv(f"results/showcase/{k}.csv") for k in
                ("raw_laps_profile", "raw_telemetry_profile", "clean_laps_profile", "processed_profile")}
    if summary is None or metrics is None or any(p is None for p in profiles.values()):
        unavailable("results/provenance/manifest_summary.json or results/showcase/*_profile.csv")
        return
    found, ds = summary["found"], metrics["dataset"]
    frame = pd.DataFrame([
        ("Raw lap table (all collected laps)", found["raw laps"], len(profiles["raw_laps_profile"]), "rows = laps"),
        ("Raw telemetry table", ds["telemetry_rows_raw"], len(profiles["raw_telemetry_profile"]), "rows = samples"),
        ("Cleaned lap table (final ML samples)", found["clean laps"], len(profiles["clean_laps_profile"]),
         "after eligibility + telemetry validation"),
        ("Processed ML table (lap_features.csv.gz)", found["clean laps"], len(profiles["processed_profile"]),
         f"{found['features']} model features + metadata columns"),
    ], columns=["table", "rows", "columns", "note"])
    artifact("results/provenance/manifest_summary.json + results/showcase/*_profile.csv",
             "src/build_provenance_manifest.py and src/build_showcase_data.py", frame,
             "Dimensions read from the saved provenance summary and column profiles (they match the notebook "
             "outputs above: lap table (9917, 29), telemetry (5450678, 11), processed table (2519, 281)).")
    artifact("results/showcase/processed_stat_describe.csv", "src/build_showcase_data.py",
             caption="describe() of the 23 statistical features on the development seasons 2022–2024.")
    artifact("results/showcase/partition_class_counts.csv", "src/build_showcase_data.py",
             caption="Target classes and class distribution per partition (laps).")


def g04_cleaning_tables():
    artifact("results/showcase/cleaning_steps.csv", "src/build_showcase_data.py",
             caption="Raw collected laps → eligible laps → final ML samples, one rule at a time.")
    artifact("results/showcase/cleaning_rule_failures.csv", "src/build_showcase_data.py",
             caption="Laps failing each rule when every rule is checked independently (a lap can fail several).")


def whole_file(rel, why):
    path = ROOT / rel
    if not path.exists():
        unavailable(rel)
        return
    _label(f"📄 Source file · {rel} (complete) — {why}")
    st.code(path.read_text(encoding="utf-8"), language="python", line_numbers=True)


def g07_invalid_combinations():
    whole_file("src/check_invalid_combinations.py",
               "supplementary cross-signal check on development data (added 2026-12-07, descriptive only)")
    artifact("results/quality/invalid_combination_check.csv", "src/check_invalid_combinations.py",
             caption="Unusual or invalid signal combinations in the clean development laps; nothing was removed.")


def g08_sampling_note():
    note("""**Correction to the resampling claim above (from the real-data audit, `docs/REAL_DATA_AUDIT.md` §4).**
Tests on two real laps show that resampling *reduces* the sampling-rate dependence but does not remove it. Keeping
every 3rd reading changes the lap mean speed by less than 0.1 km/h and the average segment by 0.6 km/h (Monza) and
1.7 km/h (Spa), but single segments in heavy braking zones by up to 3.6 km/h (Monza) and 20 km/h (Spa). The
notebook's prediction-level robustness result (Group 16: accuracy unchanged at half the sampling rate) is a separate
experiment and is unaffected.""")


def g08_schema():
    art = frozen_artifact()
    names = art["feature_names"]
    rows = []
    for i, name in enumerate(names, 1):
        m = re.match(r"segment_(\d+)_(.+)", name)
        if m:
            seg = int(m.group(1))
            rows.append((i, name, "segment (Circuit DNA)", m.group(2), seg,
                         f"{(seg - 1) * 2}–{seg * 2} % of the lap"))
        else:
            rows.append((i, name, "statistical (whole lap)", "—", None, "whole lap"))
    frame = pd.DataFrame(rows, columns=["#", "feature", "block", "signal", "segment", "lap position"])
    frozen = read_json("results/frozen/frozen_model_manifest.json")
    same = frozen and hashlib.sha256("\n".join(names).encode()).hexdigest() == frozen["feature_names_sha256"]
    _label("🔒 Frozen model · models/track_dna_model.joblib · artifact['feature_names'] (read only)")
    st.dataframe(frame, hide_index=True, width="stretch", height=360)
    counts = frame["block"].value_counts()
    st.caption(f"Complete schema in model input order: {len(names)} features = "
               f"{counts.get('statistical (whole lap)', 0)} statistical + {counts.get('segment (Circuit DNA)', 0)} "
               f"segment features. Feature-name hash {'matches' if same else 'does NOT match'} the freeze record.")


def g09_test_reuse_note():
    issue = checklist_issue("Select by validation evidence")
    note("**Test-set usage — disclosure.** The text above says the 2025 test season is evaluated *once*. The "
         "requirements checklist records what actually happened (read live from "
         "`docs/REQUIREMENTS_CHECKLIST.md`, status **PARTIAL**):\n\n> " + (issue or "row not found"))


def checklist_rows():
    path = ROOT / "docs" / "REQUIREMENTS_CHECKLIST.md"
    if not path.exists():
        return None, None
    text = path.read_text(encoding="utf-8")
    rows, area = [], None
    for line in text.splitlines():
        if line.startswith("## "):
            area = line[3:].strip()
        elif line.startswith("| ") and not line.startswith("| Requirement"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 6:
                rows.append({"area": area, "requirement": cells[0], "status": cells[1],
                             "notebook / appendix": cells[3], "evidence": cells[4], "remaining issue": cells[5]})
    summary = re.search(r"\*\*Summary[^\n]*", text)
    return pd.DataFrame(rows), (summary.group(0) if summary else None)


def checklist_issue(requirement_start):
    frame, _ = checklist_rows()
    if frame is None:
        return None
    hit = frame[frame["requirement"].str.startswith(requirement_start)]
    return None if hit.empty else hit.iloc[0]["remaining issue"]


# ----------------------------------------------------------------------------- algorithm groups 10-12
MODEL_KEYS = {"KNN": "knn", "Decision Tree": "decision_tree", "Random Forest": "random_forest"}
RESEARCH_ROW = {"KNN": "| **K-Nearest", "Decision Tree": "| **Decision Tree", "Random Forest": "| **Random Forest"}
DEFAULTS_ROW = {"KNN": "| KNN", "Decision Tree": "| Decision Tree", "Random Forest": "| Random Forest"}
OVERFIT_ROW = {"KNN": "| **KNN**", "Decision Tree": "| **Decision Tree**", "Random Forest": "| **Random Forest**"}


def shared_code_note(model):
    links = ", ".join([cell_link("A", 7, "pipelines (Appendix In [4])"), cell_link("M", 69, "default baselines (Main In [38])"),
                       cell_link("A", 26, "per-fold CV (Appendix In [13])"), cell_link("M", 72, "GridSearchCV (Main In [40])"),
                       cell_link("A", 56, "default vs tuned (Appendix In [30])")])
    note(f"**Where the {model} code is.** The notebooks train KNN, Decision Tree and Random Forest in the *same* loops "
         f"(`for name in MODEL_NAMES`), so each shared code cell is shown once, in full and with its complete output, "
         f"in Groups 09 and 13: {links}. This group shows the {model} rows of the saved files those cells wrote, plus "
         f"the cells that concern only this model.")


def algorithm_evidence(model):
    key = MODEL_KEYS[model]
    rev = "results/academic_review/"
    st.markdown(f"**{model} — what it is and why it was chosen**")
    table_row("M", 68, RESEARCH_ROW[model])
    st.markdown("**Default hyperparameters**")
    table_row("A", 18, DEFAULTS_ROW[model])

    def only(rel, column="model"):
        frame = read_csv(rel)
        return None if frame is None else frame[frame[column] == model]

    st.markdown("**Cross-validation: individual fold scores (default model, season folds on 2022–2023)**")
    artifact(rev + "default_cv_folds.csv", "Appendix In [13]", only(rev + "default_cv_folds.csv"),
             "Fold 1 trains on 2023 and validates on 2022; fold 2 trains on 2022 and validates on 2023.")
    st.markdown("**Mean ± SD and the training–validation gap**")
    artifact(rev + "appendix_default_summary.csv", "Appendix In [14]", only(rev + "appendix_default_summary.csv"))
    artifact(rev + "default_cv_summary.csv", "src/academic_review_cv.py (development data only)",
             only(rev + "default_cv_summary.csv"),
             "Also contains the 2024 development-validation scores, fit time and prediction time of the default model.")
    table_row("A", 33, OVERFIT_ROW[model])
    st.markdown("**GridSearchCV: search space, best parameters and where the default ranks**")
    artifact(rev + "appendix_grid_best.csv", "Appendix In [29]", only(rev + "appendix_grid_best.csv"))
    artifact(rev + "grid_best.csv", "Main In [40] / Appendix In [24]", only(rev + "grid_best.csv"))
    grid = read_csv(rev + f"grid_{key}.csv")
    if grid is not None:
        keep = [c for c in ["rank_test_f1_macro", "params", "split0_test_f1_macro", "split1_test_f1_macro",
                            "mean_test_f1_macro", "std_test_f1_macro", "mean_train_f1_macro", "mean_fit_time"]
                if c in grid.columns]
        artifact(rev + f"grid_{key}.csv", "Appendix In [24]",
                 grid[keep].sort_values(keep[0]) if keep else grid, height=300,
                 caption=f"All {len(grid)} candidates (the complete notebook table is in Group 13).")
    st.markdown("**Default vs tuned (development data: season CV 2022–2023 and the 2024 validation season)**")
    artifact("results/model_comparison.csv", "Main In [42]", only("results/model_comparison.csv"))
    artifact(rev + "appendix_default_vs_tuned.csv", "Appendix In [30]", only(rev + "appendix_default_vs_tuned.csv"))
    st.markdown("**Runtime**")
    artifact(rev + "appendix_runtime.csv", "Appendix In [37]", only(rev + "appendix_runtime.csv"),
             "Median of 7 repeats on the development computer; timings vary between runs.")
    st.markdown("**Error analysis (development data only: out-of-fold 2022–2023 and validation 2024)**")
    artifact(rev + "appendix_oof_summary.csv", "Appendix In [17]", only(rev + "appendix_oof_summary.csv"))
    artifact(rev + f"appendix_oof_confusion_{key}.csv", "Appendix In [19]",
             caption="Out-of-fold confusion matrix (rows = true circuit, columns = predicted).")
    errors = only(rev + "appendix_oof_errors.csv")
    if errors is not None:
        artifact(rev + "appendix_oof_errors.csv", "Appendix In [20]", errors,
                 caption=f"{len(errors)} out-of-fold error(s) for {model}." if len(errors) else
                 f"No out-of-fold error for {model}: the saved error list contains no {model} row.")
    v24 = only(rev + "appendix_valid_2024_errors.csv")
    if v24 is not None:
        artifact(rev + "appendix_valid_2024_errors.csv", "Appendix In [20]", v24,
                 caption=f"{len(v24)} error(s) on the 2024 validation season." if len(v24) else
                 f"No {model} error on the 2024 validation season.")
    start, stop = {"KNN": ("2. **KNN", r"\n3\. "), "Decision Tree": ("3. **Decision Tree", r"\n6\. "),
                   "Random Forest": ("1. **Random Forest", r"\n2\. ")}[model]
    quote_md("A", 42, start, stop)
    st.markdown("**Default vs tuned — interpretation**")
    quote_md("A", 58, f"* **{model}:**", r"\* \*\*")


def rf_model_facts():
    art = frozen_artifact()
    forest = art["pipeline"][-1]
    trees = forest.estimators_
    facts = pd.DataFrame([
        ("estimator", type(forest).__name__), ("trees", len(trees)),
        ("total nodes", sum(t.tree_.node_count for t in trees)),
        ("mean depth", round(sum(t.tree_.max_depth for t in trees) / len(trees), 1)),
        ("max depth", max(t.tree_.max_depth for t in trees)),
        ("max_features", str(forest.max_features)), ("input features", forest.n_features_in_),
        ("training laps (refit)", art.get("training_laps")), ("trained on seasons", art.get("trained_on_seasons")),
    ], columns=["property", "value"])
    facts["value"] = facts["value"].astype(str)
    _label("🔒 Frozen model · models/track_dna_model.joblib · read-only attributes of the fitted forest (no training)")
    st.dataframe(facts, hide_index=True, width="stretch")
    imp = pd.DataFrame({"feature": art["feature_names"], "impurity importance": forest.feature_importances_})
    imp = imp.sort_values("impurity importance", ascending=False).head(15).reset_index(drop=True)
    imp.insert(0, "rank", range(1, len(imp) + 1))
    _label("🔒 Frozen model · feature_importances_ (mean decrease in impurity) — top 15 of 273")
    st.dataframe(imp, hide_index=True, width="stretch")
    st.caption("Impurity importance is the forest's built-in ranking; Group 17 compares it with SHAP "
               "(13 of the top-15 features agree, Main In [58]).")


def rf_selection_note():
    comp = read_csv("results/model_comparison.csv")
    if comp is None:
        unavailable("results/model_comparison.csv")
        return
    top = comp[(comp["2024 macro F1"] == comp["2024 macro F1"].max()) & (comp["CV macro F1"] == comp["CV macro F1"].max())]
    tied = ", ".join(f"{r.model} ({r.stage})" for r in top.itertuples())
    note(f"**Selection rule and what it does not claim.** Rule fixed before tuning ({cell_link('M', 75, 'Main text cell 75')}): "
         f"highest 2024 macro F1 → higher season-CV macro F1 → the *default* version → shorter fit time. "
         f"In `results/model_comparison.csv`, **{len(top)} configurations tie at the top** on both criteria: {tied}. "
         f"The default Random Forest was chosen by the tie-break, **not** because it is uniquely superior; on these "
         f"validation data the tied models cannot be ranked.")


# ----------------------------------------------------------------------------- groups 13-19
def g13_partition_note():
    note("**Which data each number comes from.** Everything in this group is *development* evidence: season "
         "cross-validation on 2022–2023 (2 folds) and the 2024 development-validation season. No 2025 test number "
         "appears here — the final test is in Group 15. The feature-representation comparison is in Group 08 "
         f"({cell_link('M', 65, 'Main In [36]')}).")


def g14_frozen_panel():
    v = verification()
    if v is None:
        unavailable("results/frozen/frozen_model_manifest.json")
        return
    fr = v["frozen"]
    _label(f"🔒 Freeze record · results/frozen/frozen_model_manifest.json · written {fr['frozen_utc']} at commit "
           f"{fr['git_commit'][:7]}")
    st.dataframe(pd.DataFrame(v["rows"]), hide_index=True, width="stretch")
    art = frozen_artifact()
    info = pd.DataFrame([(k, str(art[k])[:160]) for k in art if k not in ("pipeline", "feature_names")],
                        columns=["artifact key", "saved value"])
    _label("🔒 Frozen model · keys saved with the pipeline (read only)")
    st.dataframe(info, hide_index=True, width="stretch", height=300)
    _label("🔒 Frozen model · artifact['pipeline'] (the saved preprocessing + model)")
    st.code(repr(art["pipeline"]), language="text")


def g15_verified_result():
    v = verification()
    if v is None or v["metrics"] is None:
        unavailable("results/final_metrics.json")
        return
    verification_badge()
    tm = v["metrics"]["test_metrics"]
    if v["all_unchanged"] and v["consistent"]:
        c = st.columns(4)
        c[0].metric("2025 test laps correct", f"{v['correct']} / {v['laps']}")
        c[1].metric("Test accuracy", f"{tm['accuracy']:.3f}")
        c[2].metric("Test macro F1", f"{tm['f1_macro']:.3f}")
        c[3].metric("Test ROC-AUC (OvR, macro)", f"{tm['roc_auc_ovr_macro']:.3f}")
        st.caption("Loaded from `results/final_metrics.json`, recounted from `results/test_predictions.csv` and "
                   "checked against `results/reproduction/evaluation_reproduction.json` — not typed into this page.")
    artifact("results/evaluation_stages.csv", "Main In [47]",
             caption="Every accuracy with its partition: training (laps seen), season CV and 2024 validation "
                     "(used for selection), 3-fold CV 2022–2024, final test 2025.")
    artifact("results/classification_report.csv", "Main In [62] (from the In [45] report)",
             caption="2025 test: per-class precision, recall, F1 and support, plus macro and weighted averages.")
    artifact("results/confusion_matrix.csv", "Main In [62] (from In [46])",
             caption="2025 test confusion matrix (rows = true circuit).")
    artifact("results/baselines.csv", "Main In [47]",
             caption="Majority-class baseline (most frequent) and random-guess baseline (stratified by class "
                     "proportions), fitted on 2022–2024 and evaluated on the same 2025 laps.")
    artifact("results/model_comparison.csv", "Main In [42]",
             caption="Default vs tuned for all three algorithms — development data only (season CV and 2024).")
    artifact("results/reproduction/per_session_accuracy.csv", "src/reproduce_evaluation.py (2026-12-07)",
             caption="Reproduction with the frozen model: accuracy for each of the 7 test sessions.")


def g16_reliability_tables():
    artifact("results/robustness.csv", "Main In [62] (from In [52]–[53])",
             caption="Descriptive robustness checks; the model was not changed after them.")
    repro = read_json("results/reproduction/evaluation_reproduction.json")
    if repro is None:
        unavailable("results/reproduction/evaluation_reproduction.json")
        return
    frame = pd.DataFrame([
        ("Shuffled-label sanity check (2024 accuracy)", repro["shuffled_label_check_2024"]["accuracy"],
         f"chance 1/6 = {repro['shuffled_label_check_2024']['chance (1/6)']:.3f}"),
        ("Lowest top score on the 2025 test", repro["score_margins"]["min top score"], "model score, not a probability"),
        ("Test laps with top score < 0.6", repro["score_margins"]["laps with top score < 0.6"], ""),
        ("Sessions in the 2025 test", repro["sessions_in_test"], "laps within a session are correlated"),
        ("Unseen drivers (laps / accuracy)", f"{repro['unseen_drivers']['laps']} / {repro['unseen_drivers']['accuracy']}",
         ", ".join(repro["unseen_drivers"]["drivers"])),
    ], columns=["check", "value", "note"])
    frame["value"] = frame["value"].astype(str)
    artifact("results/reproduction/evaluation_reproduction.json", "src/reproduce_evaluation.py (2026-12-07)", frame)


def g16_limits_note():
    issue = checklist_issue("Select by validation evidence")
    note(f"""**What 620/620 does and does not show.**
- No misclassification was *observed* on this test set. That is not an error rate of zero: the 620 laps come from
  7 sessions, and laps of one session are strongly correlated (Main text cell 88 gives lower bounds of ≈ 99.4 % per lap,
  ≈ 97.4 % per driver-session and ≈ 59 % per session).
- **Unsupported circuits:** the model is closed-set. A real 2024 Austrian GP qualifying lap was classified as
  "Silverstone" with score 0.46 (`docs/PROJECT_PROGRESS.md`); no threshold for "unknown circuit" was built or tested.
- **Scores are not calibrated probabilities** (Main text cells 93–95).
- **Test-set usage:** {issue or 'see docs/REQUIREMENTS_CHECKLIST.md'}
- **2026 season not evaluated.** Real 2026 data exist, but permission to use them could not be established, so the
  experiment was not run and no replacement data were generated
  ([`docs/EXTERNAL_VALIDATION_2026.md`]({REPO_BLOB}docs/EXTERNAL_VALIDATION_2026.md)). How the model behaves on the
  2026-regulation cars is unknown.""")


def g17_shap_tables():
    shap_global = read_csv("results/shap_global.csv")
    if shap_global is None:
        unavailable("results/shap_global.csv")
        return
    top = shap_global.sort_values("mean_abs_shap", ascending=False).head(15)
    artifact("results/shap_global.csv", "Main In [62] (from In [54])", top.round(4),
             caption="Top 15 of 273 features by mean |SHAP| over the 620 test laps (global explanation).")
    counts = read_csv("results/showcase/partition_class_counts.csv")
    if counts is not None:
        shares = counts.set_index("Circuit")
        shares = (shares / shares.sum() * 100).round(1).reset_index()
        artifact("results/showcase/partition_class_counts.csv", "src/build_showcase_data.py", shares,
                 caption="Bias check: class share (%) per partition. Silverstone 2022 and Spa 2024 include practice "
                         "laps (pre-registered fallback, Main text cell 26), so the learned fingerprint of these two "
                         "circuits partly comes from practice sessions.")


def demo_prediction(sample_file="lap_01.csv"):
    """Run the app's own prediction code on one saved real 2025 sample lap (frozen model, no training)."""
    from showcase.common import run_prediction
    telemetry = pd.read_csv(ROOT / "data" / "samples" / sample_file)
    result = run_prediction(telemetry)
    return {"prediction": result["prediction"], "scores": result["scores"].round(3),
            "explanation": result["explanation"].head(6)}


def g18_demo():
    index = read_csv("data/samples/samples_index.csv")
    preds = read_csv("results/test_predictions.csv")
    if index is None or preds is None:
        unavailable("data/samples/samples_index.csv")
        return
    row = index[index["file"] == "lap_01.csv"].iloc[0]
    _label("▶ Executed on page load with the frozen model (prediction only; nothing is trained)")
    st.code(inspect.getsource(demo_prediction), language="python")
    result = demo_prediction()
    saved = preds[preds["LapId"] == row["LapId"]].iloc[0]
    agree = result["prediction"] == saved["Predicted"] and abs(result["scores"].iloc[0] - saved["Top score"]) < 0.006
    c = st.columns(3)
    c[0].metric("Lap", f"{row['Circuit']} {row['Season']} · {row['Driver']}", row["LapId"], delta_color="off")
    c[1].metric("Prediction now", result["prediction"], f"model score {result['scores'].iloc[0]:.2f}", delta_color="off")
    c[2].metric("Saved notebook prediction", saved["Predicted"], f"top score {saved['Top score']:.2f}", delta_color="off")
    (st.success if agree else st.error)(
        "The live prediction equals the saved notebook prediction for this lap (`results/test_predictions.csv`)."
        if agree else "Mismatch between the live prediction and the saved notebook prediction.")
    st.dataframe(result["scores"].rename("model score").reset_index().rename(columns={"index": "circuit"}),
                 hide_index=True, width="stretch")
    st.dataframe(result["explanation"].round(3), hide_index=True, width="stretch")
    st.caption("Top 6 SHAP contributions for the predicted circuit. This lap is a real 2025 test lap that is already "
               "published in `data/samples/` for the demo.")


def g18_flow_note():
    note("""**How the Streamlit app talks to the model.** `app.py` loads `models/track_dna_model.joblib` once
(`showcase/common.load_model`, cached). On *Live Demo*, an uploaded CSV is read by `read_uploaded_csv`, then
`run_prediction` → `predict.predict_lap`: `validate_lap` (columns, types, ranges, gaps) → `check_lap_completeness`
(app-only heuristic) → `extract_features` (the same function that built the training table) → a schema check against
`artifact["feature_names"]` → `pipeline.predict_proba`. `explain_lap` then computes SHAP values with a
`TreeExplainer`. Invalid input raises `LapValidationError`, which the page shows as a readable message.""")


def g19_checklist():
    frame, summary = checklist_rows()
    if frame is None:
        unavailable("docs/REQUIREMENTS_CHECKLIST.md")
        return
    _label("📁 docs/REQUIREMENTS_CHECKLIST.md · statuses read from the file (never assumed)")
    if summary:
        st.markdown(summary)
    st.dataframe(frame, hide_index=True, width="stretch", height=420)
    links = read_json("showcase/notebook_links.json") or {}
    open_items = frame[~frame["status"].isin(["PASS", "NOT APPLICABLE"])]
    lines = [f"- **{r['status']}** — {r['requirement']}: {r['remaining issue']}" for _, r in open_items.iterrows()]
    if not links.get("colab_url"):
        lines.append("- **Pending** — Google Colab link: the teammate's Colab notebook is not linked yet "
                     "(`showcase/notebook_links.json`, see `docs/COLAB_HANDOVER.md`).")
    lines.append("- **Team decision** — data terms: ask the instructor (and, if needed, Formula 1) whether the "
                 "use and the public postings are acceptable (`docs/DATASET_PROVENANCE.md` §6).")
    note("**Remaining submission tasks** (computed from the checklist and the link settings):\n\n" + "\n".join(lines))


# ============================================================================ the page plan
def C(key, index):
    return ("cell", key, index)


def P(key, index, part, marker):
    return ("part", key, index, part, marker)


def F(fn, *args):
    return ("fn", fn, args)


GROUPS = [
    ("g01", "01", "Project introduction", [
        C("M", 0), C("M", 3), C("M", 4), F(g01_terms_note), C("M", 5)]),
    ("g02", "02", "Imports, configuration and reproducibility", [
        C("M", 1), C("M", 2), F(g02_environment), C("A", 0), C("A", 1), C("A", 2), C("A", 3), C("A", 4),
        C("A", 5)]),
    ("g03", "03", "Dataset loading and understanding", [
        C("M", 6), C("M", 7), C("M", 8), C("M", 9), C("M", 10), C("M", 11), C("M", 12), C("M", 13),
        F(g03_dimensions)]),
    ("g04", "04", "Data cleaning", [
        C("M", 14), C("M", 15), C("M", 16), C("M", 17), C("M", 18), C("M", 19), C("M", 20), C("M", 21), C("M", 22),
        F(source, "src/dataset.py", ["SLICK_COMPOUNDS", "PUSH_LAP_LIMIT", "RULES", "flag_eligibility"],
          "the lap eligibility rules called in the next cell"),
        C("M", 23), C("M", 24), C("M", 25), C("M", 26), C("M", 27), C("M", 28),
        F(source, "src/features.py", ["VALID_RANGES", "THROTTLE_ARTEFACT_MAX", "MIN_SAMPLES", "LAP_LENGTH_RANGE_M",
                                      "MAX_DISTANCE_GAP", "validate_lap"],
          "telemetry validation used in training AND by the app"),
        C("M", 29), C("M", 30), C("M", 31), F(g04_cleaning_tables)]),
    ("g05", "05", "Univariate analysis", [
        C("M", 37), C("M", 38), C("M", 39), C("M", 40), C("M", 41), C("M", 42), C("M", 43), C("M", 44), C("M", 45),
        C("M", 46)]),
    ("g06", "06", "Bivariate analysis", [
        C("M", 47), C("M", 48), C("M", 49), C("M", 50), C("M", 51), P("M", 53, "from", "### F)"), C("M", 54),
        C("M", 55), C("M", 56)]),
    ("g07", "07", "Multivariate analysis, quality checks and EDA findings", [
        C("M", 52), P("M", 53, "before", "### F)"), C("M", 57), C("M", 58), C("M", 59),
        F(g07_invalid_combinations), C("M", 60)]),
    ("g08", "08", "Feature engineering", [
        C("M", 34), F(g08_sampling_note),
        F(source, "src/features.py", ["resample_lap", "STATISTICAL_FEATURE_NAMES", "statistical_features",
                                      "segment_features", "extract_features", "feature_names"],
          "the feature extraction called by the notebook and by the app"),
        C("M", 35), C("M", 36), F(g08_schema), C("A", 8), C("A", 9), C("A", 10), C("A", 11),
        C("M", 64), C("M", 65), C("M", 66), C("M", 67), C("A", 12), C("A", 13), C("A", 14)]),
    ("g09", "09", "Preprocessing and data splitting", [
        C("M", 32), F(g09_test_reuse_note), C("M", 33), C("M", 61), C("M", 62), C("M", 63), C("A", 6), C("A", 7),
        C("A", 21), C("A", 22), C("A", 23), C("A", 24)]),
    ("g10", "10", "K-Nearest Neighbors", [
        P("M", 68, "before", "## 3.2"), F(shared_code_note, "KNN"), F(algorithm_evidence, "KNN")]),
    ("g11", "11", "Decision Tree", [
        F(shared_code_note, "Decision Tree"), F(algorithm_evidence, "Decision Tree"),
        C("A", 31), C("A", 32), C("A", 39), C("A", 40), C("A", 41)]),
    ("g12", "12", "Random Forest", [
        F(shared_code_note, "Random Forest"), F(algorithm_evidence, "Random Forest"), F(rf_model_facts),
        F(rf_selection_note)]),
    ("g13", "13", "Cross-validation and hyperparameter tuning — all three algorithms", [
        F(g13_partition_note), P("M", 68, "from", "## 3.2"), C("M", 69), C("M", 70), C("M", 71), C("M", 72),
        C("M", 73), C("M", 74), C("A", 15), C("A", 16), C("A", 17), C("A", 18), C("A", 19), C("A", 20), C("A", 25),
        C("A", 26), C("A", 27), C("A", 28), C("A", 29), C("A", 30), C("A", 33), C("A", 43), C("A", 44), C("A", 45),
        C("A", 46), C("A", 47), C("A", 48), C("A", 49), C("A", 50), C("A", 51), C("A", 52), C("A", 53), C("A", 54),
        C("A", 55), C("A", 56), C("A", 57), C("A", 58), C("A", 59),
        ("expander", "Supplementary · Appendix §9: exploratory Logistic Regression / SVM comparison "
                     "(not candidates; does not change the model)",
         [C("A", i) for i in range(60, 73)])]),
    ("g14", "14", "Final model selection, locking and saving", [
        C("M", 75), C("M", 76), C("M", 77), C("M", 78), C("M", 79), C("M", 80), C("M", 81), C("M", 109),
        C("M", 110), F(g14_frozen_panel),
        F(source, "src/predict.py", ["MODEL_PATH", "load_artifact"], "how the saved model is loaded"),
        F(source, "showcase/common.py", ["load_model"], "how the app loads it once (cached)")]),
    ("g15", "15", "Complete accuracy and evaluation", [
        C("M", 82), F(g09_test_reuse_note), C("M", 83), C("M", 84), C("M", 85), P("M", 86, "before", "### 3.6.1"),
        F(g15_verified_result)]),
    ("g16", "16", "Error analysis and reliability", [
        P("M", 86, "from", "### 3.6.1"), C("M", 87), C("M", 88), C("M", 89), C("M", 90), C("M", 91), C("M", 92),
        C("A", 34), C("A", 35), C("A", 36), C("A", 37), C("A", 38), C("A", 42),
        C("M", 93), C("M", 94), C("M", 95), C("M", 96), C("M", 97), C("M", 98), C("M", 99),
        F(g16_reliability_tables), F(g16_limits_note)]),
    ("g17", "17", "Explainable AI (SHAP)", [
        C("M", 100), C("M", 101), C("M", 102), C("M", 103), C("M", 104), C("M", 105), C("M", 106), C("M", 107),
        C("M", 108), P("M", 113, "before", "# 4 · Conclusions"), F(g17_shap_tables)]),
    ("g18", "18", "Saved model and application", [
        F(g18_flow_note),
        F(source, "src/features.py", ["check_lap_completeness"], "app-only completeness heuristic"),
        F(source, "src/predict.py", ["predict_lap", "make_explainer", "explain_lap", "segment_importance"],
          "prediction and explanation used by the app"),
        F(source, "showcase/common.py", ["read_uploaded_csv", "run_prediction"], "the app side of an upload"),
        C("M", 111), C("M", 112), C("A", 73), C("A", 74), F(g18_demo)]),
    ("g19", "19", "Conclusion and official requirements", [
        P("M", 113, "from", "# 4 · Conclusions"), C("A", 75), C("A", 76), F(g19_checklist)]),
]


def iter_cells(items=None):
    """Yield (key, index, part) for every notebook cell in the plan (used by the coverage test)."""
    for item in items if items is not None else [i for g in GROUPS for i in g[3]]:
        if item[0] == "cell":
            yield item[1], item[2], None
        elif item[0] == "part":
            yield item[1], item[2], (item[3], item[4])
        elif item[0] == "expander":
            yield from iter_cells(item[2])


def render_item(item):
    kind = item[0]
    if kind == "cell":
        render_cell(item[1], item[2])
    elif kind == "part":
        render_cell(item[1], item[2], part=item[3], marker=item[4])
    elif kind == "fn":
        item[1](*item[2])
    elif kind == "expander":
        with st.expander(item[1]):
            for sub in item[2]:
                render_item(sub)


# ============================================================================ page
def header():
    links = read_json("showcase/notebook_links.json") or {}
    st.title("ML Notebook")
    st.markdown("The complete executed machine-learning workflow of TRACK DNA on one page, in the order of the "
                "official requirements (sections 01–08 of `ML_Project_Requirements_Final.pdf`).")
    c = st.columns(3)
    for col, (key, label) in zip(c, [("main_notebook_url", "Open Main Notebook"),
                                     ("appendix_url", "Open Academic Appendix"),
                                     ("colab_url", "Open in Google Colab")]):
        url = links.get(key)
        if url:
            col.link_button(label, url, width="stretch")
        else:
            col.button(f"{label} — link pending", disabled=True, width="stretch", key=f"pending-{key}")
    if not links.get("colab_url"):
        st.caption("The Google Colab version is being prepared separately by a teammate; its link will be added to "
                   "`showcase/notebook_links.json` when it exists.")
    st.info("**Read-only view.** Every code cell shows the notebook's saved source and its saved output, exactly as "
            "executed (kernel: Python 3, scikit-learn 1.9.1). Nothing on this page runs notebook code or trains a "
            "model. Additional tables are read from saved result files, and each is labelled with its file and the "
            "cell that produced it. Boxes marked *Page note* were written for this page.")
    verification_badge()
    main, apx = notebook("M")["cells"], notebook("A")["cells"]
    st.caption(f"Main notebook: {len(main)} cells ({sum(c['type'] == 'code' for c in main)} code) · "
               f"Academic appendix: {len(apx)} cells ({sum(c['type'] == 'code' for c in apx)} code) · "
               f"every cell of both notebooks appears below exactly once.")


def table_of_contents():
    st.markdown("#### Contents")
    half = (len(GROUPS) + 1) // 2
    c1, c2 = st.columns(2)
    for col, part in ((c1, GROUPS[:half]), (c2, GROUPS[half:])):
        col.markdown("\n".join(f"{num}. [{title}](#{gid})" for gid, num, title, _ in part))


def render_page():
    st.markdown(CSS, unsafe_allow_html=True)
    header()
    table_of_contents()
    for gid, num, title, items in GROUPS:
        st.markdown('<div class="nb-group"></div>', unsafe_allow_html=True)
        st.header(f"{num} · {title}", anchor=gid)
        for item in items:
            render_item(item)
    st.divider()
    st.caption("End of the ML Notebook. Source of truth for every number: the executed notebooks and the saved "
               "result files named above.")
