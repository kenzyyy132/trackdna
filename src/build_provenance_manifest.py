"""
TRACK DNA - dataset provenance manifest (one row per raw lap) and reproduction check of the processed table.

For every one of the raw laps (data/raw/*_laps.csv) the manifest records: season, Grand Prix, session,
driver, lap number, LapId, the original TracingInsights URL of its telemetry, the number of raw telemetry
rows, the eligibility result (first failed rule), the partition, and whether features were extracted.

Checks (all must pass, otherwise the script stops with an error):
  1. the cleaning chain reproduces the documented counts (9,917 raw laps -> 2,519 clean laps);
  2. re-extracting the 273 features from the raw telemetry with src/features.py reproduces
     data/processed/lap_features.csv.gz (same LapIds, same partitions, same values);
  3. --remote: every one of the 2,519 used laps is downloaded again from the ORIGINAL TracingInsights
     archive and compared with the local raw telemetry; the SHA-256 of each original JSON file is stored.

Nothing here trains, tunes or evaluates a model. Outputs (metadata only, no telemetry values):
  results/provenance/dataset_manifest.csv.gz, results/provenance/session_files.csv,
  results/provenance/manifest_summary.json

Usage (from the project root; needs the local raw download in data/raw/):
    .venv\\Scripts\\python.exe src\\build_provenance_manifest.py --remote
"""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from collect_data import TEL_FIELDS  # noqa: E402
from dataset import RAW_DIR, RULES, flag_eligibility, load_raw_laps  # noqa: E402
from features import LapValidationError, extract_features, feature_names  # noqa: E402

OUT = ROOT / "results" / "provenance"
CONFIG = {"feature_set": "combined", "n_segments": 50}
PARTITION = {2022: "train", 2023: "train", 2024: "validation", 2025: "test"}
DOCUMENTED = {"raw laps": 9917, "clean laps": 2519, "train": 1231, "validation": 668, "test": 620, "features": 273}
http = requests.Session()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def first_failed_rule(row):
    for rule in RULES:
        if not row[rule]:
            return rule
    return ""


def fetch(url, retries=4):
    for attempt in range(retries):
        try:
            r = http.get(url, timeout=30)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def remote_check(lap_id, url, local):
    """Download the original <lap>_tel.json and compare every telemetry column with the local raw copy."""
    content = fetch(url)
    if content is None:
        return lap_id, "", "source unavailable"
    tel = json.loads(content)["tel"]
    original = pd.DataFrame({new: tel[old] for old, new in TEL_FIELDS.items()})
    original = original.replace({"None": np.nan}).apply(pd.to_numeric, errors="coerce").astype(float)
    if len(original) != len(local):
        return lap_id, hashlib.sha256(content).hexdigest(), f"row count differs ({len(local)} vs {len(original)})"
    same = all(np.allclose(local[c].astype(float), original[c], rtol=1e-9, atol=1e-9, equal_nan=True)
               for c in TEL_FIELDS.values())
    return lap_id, hashlib.sha256(content).hexdigest(), "match" if same else "values differ"


def main(remote):
    OUT.mkdir(parents=True, exist_ok=True)
    laps = flag_eligibility(load_raw_laps())
    laps["first_failed_rule"] = laps.apply(first_failed_rule, axis=1)

    # ---- session files and their checksums
    sessions = []
    tel_by_lap = {}
    for sid in sorted(laps["SessionId"].unique()):
        lap_file, tel_file = RAW_DIR / f"{sid}_laps.csv", RAW_DIR / f"{sid}_telemetry.csv.gz"
        tel = pd.read_csv(tel_file)
        tel["LapId"] = sid + "_" + tel["Driver"] + "_" + tel["LapNumber"].astype(int).astype(str)
        tel_by_lap.update(dict(tuple(tel.groupby("LapId"))))
        sessions.append({"SessionId": sid, "laps_file": lap_file.name, "laps_sha256": sha256(lap_file),
                         "telemetry_file": tel_file.name, "telemetry_sha256": sha256(tel_file),
                         "laps": int((laps["SessionId"] == sid).sum()), "telemetry_rows": len(tel),
                         "source_folder": laps.loc[laps["SessionId"] == sid, "SourceURL"].iloc[0]})
        print(f"loaded {sid}: {len(tel):,} telemetry rows", flush=True)
    sessions = pd.DataFrame(sessions)

    # ---- manifest rows
    laps["telemetry_url"] = [f"{u}{quote(d)}/{int(n)}_tel.json" for u, d, n in
                             zip(laps["SourceURL"], laps["Driver"], laps["LapNumber"])]
    laps["telemetry_rows"] = laps["LapId"].map(lambda i: len(tel_by_lap[i]) if i in tel_by_lap else 0)
    laps["Partition"] = np.where(laps["eligible"], laps["Season"].map(PARTITION), "")

    # ---- re-extract features for every eligible lap and compare with the processed table
    processed = pd.read_csv(ROOT / "data" / "processed" / "lap_features.csv.gz").set_index("LapId")
    names = feature_names(CONFIG)
    status, max_diff = {}, {}
    for lap_id in laps.loc[laps["eligible"], "LapId"]:
        if lap_id not in tel_by_lap:
            status[lap_id] = "rejected: no telemetry"
            continue
        try:
            row = extract_features(tel_by_lap[lap_id], CONFIG)
        except LapValidationError as error:
            status[lap_id] = f"rejected: {error}"
            continue
        status[lap_id] = "features extracted"
        if lap_id in processed.index:
            max_diff[lap_id] = float(np.max(np.abs(row[names].to_numpy(float)[0] -
                                                   processed.loc[lap_id, names].to_numpy(float))))
    laps["feature_extraction"] = laps["LapId"].map(status).fillna("not eligible (metadata rule)")
    laps["in_processed_table"] = laps["LapId"].isin(processed.index)
    laps["max_abs_diff_vs_processed"] = laps["LapId"].map(max_diff)
    laps.loc[~laps["in_processed_table"], "Partition"] = ""

    # ---- remote archive check of every used lap
    if remote:
        used = laps[laps["in_processed_table"]]
        jobs = [(i, u, tel_by_lap[i].reset_index(drop=True)) for i, u in zip(used["LapId"], used["telemetry_url"])]
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda j: remote_check(*j), jobs))
        res = pd.DataFrame(results, columns=["LapId", "original_json_sha256", "remote_archive_check"])
        laps = laps.merge(res, on="LapId", how="left")
        print(res["remote_archive_check"].value_counts().to_string(), flush=True)

    # ---- assertions against the documented counts
    clean = laps[laps["in_processed_table"]]
    found = {"raw laps": len(laps), "clean laps": len(clean),
             "train": int((clean["Partition"] == "train").sum()),
             "validation": int((clean["Partition"] == "validation").sum()),
             "test": int((clean["Partition"] == "test").sum()), "features": len(names)}
    extracted = set(laps.loc[laps["feature_extraction"] == "features extracted", "LapId"])
    checks = {
        "documented counts reproduced": found == DOCUMENTED,
        "re-extracted lap set == processed lap set": extracted == set(processed.index),
        "partitions == processed table": bool((processed.loc[clean["LapId"], "Partition"].to_numpy()
                                               == clean["Partition"].to_numpy()).all()),
        "feature values reproduced (max abs diff < 1e-6)": bool(clean["max_abs_diff_vs_processed"].max() < 1e-6),
        "every clean lap has a telemetry URL and rows": bool((clean["telemetry_rows"] > 0).all()),
    }
    if remote:
        used = laps[laps["in_processed_table"]]
        checks["every clean lap matches the original archive"] = bool(used["remote_archive_check"].eq("match").all())
    summary = {"found": found, "documented": DOCUMENTED, "checks": checks,
               "max_abs_feature_diff": float(clean["max_abs_diff_vs_processed"].max()),
               "eligible_laps": int(laps["eligible"].sum()),
               "rejected_by_telemetry_checks": laps.loc[laps["feature_extraction"].str.startswith("rejected"),
                                                        ["LapId", "feature_extraction"]].values.tolist(),
               "first_failed_rule_counts": laps["first_failed_rule"].replace("", "none (eligible)")
                                               .value_counts().to_dict(),
               "sessions": len(sessions), "sessions_with_clean_laps": int(clean["SessionId"].nunique()),
               "created_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    cols = ["LapId", "Season", "Circuit", "EventName", "SessionName", "SessionId", "Driver", "Team", "LapNumber",
            "telemetry_url", "telemetry_rows"] + list(RULES) + [
            "eligible", "first_failed_rule", "feature_extraction", "in_processed_table", "Partition",
            "max_abs_diff_vs_processed"] + (["original_json_sha256", "remote_archive_check"] if remote else [])
    laps[cols].to_csv(OUT / "dataset_manifest.csv.gz", index=False, compression="gzip")
    sessions.to_csv(OUT / "session_files.csv", index=False)
    (OUT / "manifest_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("found", "checks", "max_abs_feature_diff")}, indent=2))
    assert all(checks.values()), "a provenance check failed - see results/provenance/manifest_summary.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TRACK DNA dataset provenance manifest")
    parser.add_argument("--remote", action="store_true", help="re-download every used lap from the original archive")
    main(parser.parse_args().remote)
