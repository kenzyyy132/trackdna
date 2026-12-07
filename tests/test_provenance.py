"""The saved provenance and reproduction evidence must stay consistent (no raw data needed).

Created by src/verify_provenance.py, src/build_provenance_manifest.py --remote and src/reproduce_evaluation.py.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROV = ROOT / "results" / "provenance"


def test_published_telemetry_matches_original_archive():
    report = pd.read_csv(PROV / "published_telemetry_provenance.csv")
    assert len(report) == 36                                       # 24 demo laps + 6 example laps + 6 outlines
    assert report["remote_archive"].eq("match").all()
    samples = pd.read_csv(ROOT / "data" / "samples" / "samples_index.csv")
    assert set("data/samples/" + samples["file"]) <= set(report["file"])


def test_manifest_reproduces_documented_dataset():
    summary = json.loads((PROV / "manifest_summary.json").read_text(encoding="utf-8"))
    assert all(summary["checks"].values())
    assert summary["found"] == {"raw laps": 9917, "clean laps": 2519, "train": 1231, "validation": 668,
                                "test": 620, "features": 273}
    manifest = pd.read_csv(PROV / "dataset_manifest.csv.gz")
    used = manifest[manifest["in_processed_table"]]
    processed = pd.read_csv(ROOT / "data" / "processed" / "lap_features.csv.gz", usecols=["LapId", "Partition"])
    assert set(used["LapId"]) == set(processed["LapId"])
    assert used["remote_archive_check"].eq("match").all() and used["original_json_sha256"].str.len().eq(64).all()
    assert not manifest.columns.str.contains("LapTime|Speed|RPM").any()   # metadata only, no telemetry values


def test_evaluation_reproduction_matches_saved_results():
    report = json.loads((ROOT / "results" / "reproduction" / "evaluation_reproduction.json").read_text())
    assert report["all_checks_pass"]
    assert report["metrics"]["correct"] + report["metrics"]["errors"] == report["test_laps"] == 620


def test_requirements_checklist_has_a_real_status_for_every_row():
    """The app's Requirements page reads these statuses; every row must have one, and the summary must match."""
    import re
    text = (ROOT / "docs" / "REQUIREMENTS_CHECKLIST.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("| ") and not line.startswith("| Requirement")]
    statuses = [[c.strip() for c in r.strip().strip("|").split("|")][1] for r in rows]
    allowed = {"PASS", "PARTIAL", "FAIL", "NOT APPLICABLE", "UNVERIFIED"}
    assert statuses and set(statuses) <= allowed
    summary = re.search(r"(\d+) rows: (\d+) PASS, (\d+) PARTIAL, (\d+) FAIL, (\d+) NOT APPLICABLE[^,]*, (\d+) UNVERIFIED",
                        text)
    assert summary, "summary line missing"
    total, *counts = map(int, summary.groups())
    assert total == len(statuses)
    assert counts == [statuses.count(s) for s in ("PASS", "PARTIAL", "FAIL", "NOT APPLICABLE", "UNVERIFIED")]


def test_frozen_model_manifest_still_matches():
    """Freeze record of 2026-12-07: model, schema, code, rules and original 2025 results must stay unchanged."""
    import hashlib
    import joblib
    frozen = json.loads((ROOT / "results" / "frozen" / "frozen_model_manifest.json").read_text(encoding="utf-8"))
    sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()  # noqa: E731
    assert sha("models/track_dna_model.joblib") == frozen["model_file_sha256"]
    artifact = joblib.load(ROOT / "models" / "track_dna_model.joblib")
    assert hashlib.sha256("\n".join(artifact["feature_names"]).encode()).hexdigest() == frozen["feature_names_sha256"]
    crlf, lf = bytes([13, 10]), bytes([10])
    text_sha = lambda p: hashlib.sha256((ROOT / p).read_bytes().replace(crlf, lf)).hexdigest()  # noqa: E731
    for path, digest in {**frozen["code_sha256"], **frozen["original_2025_results_sha256"]}.items():
        assert text_sha(path) == digest, f"{path} changed after the freeze"
