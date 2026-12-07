"""
TRACK DNA - independent reproduction of the locked final evaluation (no retraining, no new selection).

What it does
  1. loads the SAVED model (models/track_dna_model.joblib) and the processed feature table;
  2. predicts the 620 laps of the 2025 test season and compares every prediction and score with
     results/test_predictions.csv, and every metric with results/final_metrics.json;
  3. recomputes accuracy, macro precision/recall/F1, per-class metrics, the confusion matrix and macro ROC-AUC;
  4. re-fits the two chance baselines and the depth-3 statistics-only tree exactly as described in the notebook
     (development seasons 2022-2024) and compares their test scores with results/baselines.csv;
  5. a shuffled-label sanity check on DEVELOPMENT data only (train 2022-23 with permuted labels, score 2024);
  6. accuracy per test session and for drivers who never appear in 2022-2024.

The selected model, its parameters and the selection rules are NOT changed. Step 2 re-reads the 2025 test laps,
which were already evaluated once; this repeats that evaluation, it is not a new independent test.
Outputs: results/reproduction/evaluation_reproduction.json and per_session_accuracy.csv

Usage (from the project root):  .venv\\Scripts\\python.exe src\\reproduce_evaluation.py
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "reproduction"
SEED = 42


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model_file = ROOT / "models" / "track_dna_model.joblib"
    artifact = joblib.load(model_file)
    names, classes = artifact["feature_names"], artifact["classes"]
    data = pd.read_csv(ROOT / "data" / "processed" / "lap_features.csv.gz")
    dev, test = data[data["Season"] <= 2024].copy(), data[data["Season"] == 2025].copy()
    X_test, y_test = test[names], test["Circuit"]
    report = {"model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
              "model": f"{artifact['model_name']} ({artifact['stage']})", "test_laps": len(test)}

    # ---- 1-3: saved model on the 2025 test laps
    pipe = artifact["pipeline"]
    pred = pipe.predict(X_test)
    scores = pipe.predict_proba(X_test)
    saved = pd.read_csv(ROOT / "results" / "test_predictions.csv").set_index("LapId").loc[test["LapId"]]
    top = scores.max(axis=1)
    p, r, f, s = precision_recall_fscore_support(y_test, pred, labels=classes, zero_division=0)
    metrics = {"accuracy": accuracy_score(y_test, pred),
               "precision_macro": float(p.mean()), "recall_macro": float(r.mean()), "f1_macro": float(f.mean()),
               "roc_auc_ovr_macro": roc_auc_score(y_test, scores, multi_class="ovr", average="macro", labels=classes),
               "correct": int((pred == y_test).sum()), "errors": int((pred != y_test).sum())}
    stored = json.loads((ROOT / "results" / "final_metrics.json").read_text())["test_metrics"]
    report["metrics"] = metrics
    report["per_class"] = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "laps": int(s[i])}
                           for i, c in enumerate(classes)}
    report["confusion_matrix"] = {"labels": classes, "matrix": confusion_matrix(y_test, pred, labels=classes).tolist()}
    report["matches_saved"] = {
        "predictions == results/test_predictions.csv": bool((saved["Predicted"].to_numpy() == pred).all()),
        "top scores == saved (rounded to 2 decimals)": bool(np.allclose(saved["Top score"], top.round(2), atol=0.006)),
        "metrics == results/final_metrics.json": all(np.isclose(metrics[k], stored[k]) for k in
                                                       ("accuracy", "precision_macro", "recall_macro", "f1_macro",
                                                        "roc_auc_ovr_macro")) and metrics["errors"] == stored["errors"],
    }
    report["score_margins"] = {"min top score": float(top.min()), "laps with top score < 0.6": int((top < 0.6).sum()),
                               "median top score": float(np.median(top))}

    # ---- 4: baselines (fitted on the development seasons, as in the notebook)
    stat_cols = names[:23]
    baselines = {
        "Most frequent class (Dummy)": (Pipeline([("model", DummyClassifier(strategy="most_frequent"))]), names),
        "Stratified random guess (Dummy)": (Pipeline([("model", DummyClassifier(strategy="stratified",
                                                                                 random_state=SEED))]), names),
        "Decision Tree depth 3, statistical features": (Pipeline([("model", DecisionTreeClassifier(
                                                            max_depth=3, random_state=SEED))]), stat_cols),
    }
    saved_bl = pd.read_csv(ROOT / "results" / "baselines.csv").set_index("model")
    report["baselines"] = {}
    for name, (bl, cols) in baselines.items():
        bl.fit(dev[cols], dev["Circuit"])
        bp = bl.predict(test[cols])
        acc, f1m = accuracy_score(y_test, bp), f1_score(y_test, bp, average="macro")
        report["baselines"][name] = {"accuracy": acc, "macro_f1": f1m,
                                     "saved_accuracy": float(saved_bl.loc[name, "test accuracy"]),
                                     "matches_saved": bool(np.isclose(acc, saved_bl.loc[name, "test accuracy"]))}

    # ---- 5: shuffled-label sanity check on development data only
    train, valid = data[data["Season"] <= 2023], data[data["Season"] == 2024]
    shuffled = train["Circuit"].sample(frac=1, random_state=SEED).to_numpy()
    rf = Pipeline([("impute", SimpleImputer(strategy="median")),
                   ("model", RandomForestClassifier(random_state=SEED, n_jobs=-1))]).fit(train[names], shuffled)
    report["shuffled_label_check_2024"] = {"accuracy": accuracy_score(valid["Circuit"], rf.predict(valid[names])),
                                           "chance (1/6)": 1 / 6}

    # ---- 6: per session and unseen drivers
    test = test.assign(Predicted=pred, Correct=pred == y_test)
    per_session = test.groupby("SessionId").agg(laps=("Correct", "size"), correct=("Correct", "sum"))
    per_session["accuracy"] = per_session["correct"] / per_session["laps"]
    per_session.to_csv(OUT / "per_session_accuracy.csv")
    new_drivers = sorted(set(test["Driver"]) - set(dev["Driver"]))
    unseen = test[test["Driver"].isin(new_drivers)]
    report["sessions_in_test"] = int(len(per_session))
    report["unseen_drivers"] = {"drivers": new_drivers, "laps": len(unseen), "accuracy": float(unseen["Correct"].mean())}
    report["all_checks_pass"] = all(report["matches_saved"].values()) and all(
        b["matches_saved"] for b in report["baselines"].values())
    (OUT / "evaluation_reproduction.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
