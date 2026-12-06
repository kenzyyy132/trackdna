"""
TRACK DNA - academic review: cross-validation and tuning evidence (DEVELOPMENT DATA ONLY).

Re-computes, with exactly the notebook's pipelines, grids and season folds, the details that the
notebook summarises but does not print (per-fold scores, mean +/- SD, train-validation gap, full
GridSearchCV tables). It also runs an EXPLORATORY comparison with Logistic Regression and SVM.

* 2025 (final test) rows are removed before anything else and never used.
* Nothing here changes or replaces the locked model (models/track_dna_model.joblib).
* The exploratory models are NOT candidates for selection - they only answer a review question.

Run from the project root:  .venv\\Scripts\\python.exe src\\academic_review_cv.py
Output: results/academic_review/*.csv
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from features import feature_names

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "academic_review"
SEED = 42
SCORING = {"accuracy": "accuracy", "precision_macro": "precision_macro",
           "recall_macro": "recall_macro", "f1_macro": "f1_macro"}


def make_pipeline(model_name, **params):
    """Identical to the notebook (Section 2.4) + two exploratory models."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if model_name == "KNN":
        steps += [("scale", StandardScaler()), ("model", KNeighborsClassifier(**params))]
    elif model_name == "Decision Tree":
        steps += [("model", DecisionTreeClassifier(random_state=SEED, **params))]
    elif model_name == "Random Forest":
        steps += [("model", RandomForestClassifier(random_state=SEED, n_jobs=-1, **params))]
    elif model_name == "Logistic Regression":
        steps += [("scale", StandardScaler()), ("model", LogisticRegression(max_iter=5000, **params))]
    elif model_name == "SVM (RBF)":
        steps += [("scale", StandardScaler()), ("model", SVC(random_state=SEED, **params))]
    return Pipeline(steps)


PARAM_GRIDS = {  # copied from the notebook, Section 3.3
    "KNN": {"model__n_neighbors": [1, 3, 5, 7, 11, 15], "model__weights": ["uniform", "distance"],
            "model__metric": ["euclidean", "manhattan"]},
    "Decision Tree": {"model__criterion": ["gini", "entropy"], "model__max_depth": [None, 5, 10, 20],
                      "model__min_samples_split": [2, 10], "model__min_samples_leaf": [1, 5]},
    "Random Forest": {"model__n_estimators": [100, 300], "model__max_depth": [None, 15],
                      "model__min_samples_split": [2, 5], "model__min_samples_leaf": [1, 3],
                      "model__max_features": ["sqrt", "log2"]},
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "data" / "processed" / "lap_features.csv.gz")
    data = data[data["Season"] != 2025]                       # final test season removed first
    assert set(data["Season"]) == {2022, 2023, 2024}
    features = feature_names({"feature_set": "combined", "n_segments": 50})
    train = data[data["Partition"] == "train"].reset_index(drop=True)
    valid = data[data["Partition"] == "validation"].reset_index(drop=True)
    X_train, y_train, X_valid, y_valid = train[features], train["Circuit"], valid[features], valid["Circuit"]
    folds = list(LeaveOneGroupOut().split(X_train, y_train, train["Season"]))
    fold_names = [f"fold {i + 1}: train {sorted(train.loc[tr, 'Season'].unique())} -> validate "
                  f"{sorted(train.loc[va, 'Season'].unique())}" for i, (tr, va) in enumerate(folds)]

    # 1) default models: per-fold scores
    fold_rows, summary_rows = [], []
    for name in ["KNN", "Decision Tree", "Random Forest", "Logistic Regression", "SVM (RBF)"]:
        cv = cross_validate(make_pipeline(name), X_train, y_train, cv=folds, scoring=SCORING,
                            return_train_score=True)
        for i in range(len(folds)):
            fold_rows.append({"model": name, "fold": fold_names[i],
                              "train accuracy": cv["train_accuracy"][i], "validation accuracy": cv["test_accuracy"][i],
                              "validation macro F1": cv["test_f1_macro"][i], "fit seconds": cv["fit_time"][i]})
        start = time.perf_counter()
        fitted = make_pipeline(name).fit(X_train, y_train)
        fit_s = time.perf_counter() - start
        start = time.perf_counter()
        pred = fitted.predict(X_valid)
        pred_ms = (time.perf_counter() - start) / len(X_valid) * 1000
        summary_rows.append({
            "model": name, "exploratory": name in ("Logistic Regression", "SVM (RBF)"),
            "train accuracy (full 2022-23 fit)": accuracy_score(y_train, fitted.predict(X_train)),
            "CV train-fold accuracy mean": cv["train_accuracy"].mean(),
            "CV accuracy mean": cv["test_accuracy"].mean(), "CV accuracy SD": cv["test_accuracy"].std(),
            "CV macro F1 mean": cv["test_f1_macro"].mean(), "CV macro F1 SD": cv["test_f1_macro"].std(),
            "train-CV gap (accuracy)": cv["train_accuracy"].mean() - cv["test_accuracy"].mean(),
            "2024 accuracy": accuracy_score(y_valid, pred), "2024 macro F1": f1_score(y_valid, pred, average="macro"),
            "2024 errors": int((pred != y_valid).sum()), "fit seconds": fit_s, "predict ms/lap": pred_ms})
    pd.DataFrame(fold_rows).to_csv(OUT / "default_cv_folds.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "default_cv_summary.csv", index=False)
    print(pd.DataFrame(fold_rows).round(4).to_string(index=False))
    print(summary.round(4).to_string(index=False))

    # 2) GridSearchCV exactly as in the notebook, full result tables
    best_rows = []
    for name, grid in PARAM_GRIDS.items():
        search = GridSearchCV(make_pipeline(name), grid, cv=folds, scoring=SCORING, refit="f1_macro",
                              n_jobs=1, return_train_score=True)
        search.fit(X_train, y_train)
        res = pd.DataFrame(search.cv_results_)
        keep = (["params"] + [c for c in res.columns if c.startswith(("split", "mean_", "std_", "rank_test_f1"))])
        res[keep].to_csv(OUT / f"grid_{name.lower().replace(' ', '_')}.csv", index=False)
        i = search.best_index_
        best_rows.append({"model": name, "candidates": len(res), "best params": str(search.best_params_),
                          "fold 1 macro F1 (2023->2022)": res.loc[i, "split0_test_f1_macro"],
                          "fold 2 macro F1 (2022->2023)": res.loc[i, "split1_test_f1_macro"],
                          "mean CV macro F1": res.loc[i, "mean_test_f1_macro"],
                          "SD CV macro F1": res.loc[i, "std_test_f1_macro"],
                          "mean train macro F1": res.loc[i, "mean_train_f1_macro"],
                          "candidates tied at best": int((res["rank_test_f1_macro"] == 1).sum()),
                          "worst candidate mean F1": res["mean_test_f1_macro"].min()})
    best = pd.DataFrame(best_rows)
    best.to_csv(OUT / "grid_best.csv", index=False)
    print(best.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
