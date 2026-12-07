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
