"""
TRACK DNA - provenance check of every telemetry file that is published with the app.

Checks, reading the ORIGINAL TracingInsights archive (https://github.com/TracingInsights/<season>)
and, if present, the local raw download (data/raw/, not in git):
  1. data/samples/lap_*.csv (the 24 demo laps) -> the original <lap>_tel.json of that driver/lap;
  2. results/showcase/example_laps_raw_telemetry.csv (6 example laps used for the lap-replay timing);
  3. assets/circuit_outlines.csv (6 track outlines, display only) -> x/y of the stated source lap.
A file passes only if it has the same number of readings and every value matches within rounding
(samples were saved with 3 decimals; Throttle may be clipped to 100 % by validate_lap).

Nothing here creates or changes data: it only compares and writes a report to results/provenance/.

Usage (from the project root):
    .venv\\Scripts\\python.exe src\\verify_provenance.py            # local raw + remote archive
    .venv\\Scripts\\python.exe src\\verify_provenance.py --offline  # local raw only
"""

import argparse
import sys
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from collect_data import CIRCUIT_EVENTS, TEL_FIELDS  # noqa: E402

RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "results" / "provenance"
BASE = "https://raw.githubusercontent.com/TracingInsights/{season}/main/{event}/{session}/{driver}/{lap}_tel.json"
COLUMNS = ["Time", "Distance", "Speed", "RPM", "Throttle", "Brake", "nGear"]
TOLERANCE = 0.0006          # values were rounded to 3 decimals
http = requests.Session()


def get(url, retries=4):
    """GET with a few retries; None if the file is not available (e.g. HTTP 404)."""
    for attempt in range(retries):
        try:
            response = http.get(url, timeout=30)
            if response.status_code == 200:
                return response
            if response.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def parse_lap_id(lap_id):
    """'2025_Monza_Qualifying_HAM_10' -> (2025, 'Monza', 'Qualifying', 'HAM', 10). Session names have no spaces."""
    season, rest = lap_id.split("_", 1)
    circuit = next(c for c in CIRCUIT_EVENTS if rest.startswith(c + "_"))
    session, driver, lap = rest[len(circuit) + 1:].rsplit("_", 2)
    return int(season), circuit, session, driver, int(lap)


def source_url(season, circuit, session, driver, lap):
    return BASE.format(season=season, event=quote(CIRCUIT_EVENTS[circuit]), session=quote(session),
                       driver=driver, lap=lap)


def fetch_original(lap_id):
    """Original telemetry of one lap from the TracingInsights archive (or None if it is unreachable)."""
    season, circuit, session, driver, lap = parse_lap_id(lap_id)
    spaced = {"SprintQualifying": "Sprint Qualifying", "SprintShootout": "Sprint Shootout"}.get(session, session)
    for folder in (spaced, session):            # archive folders are written with or without spaces
        url = source_url(season, circuit, folder, driver, lap)
        response = get(url)
        if response is not None:
            break
    if response is None:
        return url, None, None
    tel = response.json()["tel"]
    frame = pd.DataFrame({new: tel[old] for old, new in TEL_FIELDS.items()})
    return url, frame.replace({"None": np.nan}).apply(pd.to_numeric, errors="coerce"), tel


def local_raw(lap_id, cache={}):
    season, circuit, session, driver, lap = parse_lap_id(lap_id)
    file = RAW_DIR / f"{season}_{circuit}_{session}_telemetry.csv.gz"
    if not file.exists():
        return None
    if file not in cache:
        cache[file] = pd.read_csv(file)
    tel = cache[file]
    return tel[(tel["Driver"] == driver) & (tel["LapNumber"] == lap)].reset_index(drop=True)


def compare(published, original):
    """Same length and every column equal within rounding (Throttle compared after clipping to 100)."""
    if original is None:
        return "source unavailable", np.nan
    if len(published) != len(original):
        return f"row count differs ({len(published)} vs {len(original)})", np.nan
    worst = 0.0
    for col in COLUMNS:
        a = published[col].astype(float).to_numpy()
        b = original[col].astype(float).to_numpy()
        if col == "Throttle":
            a, b = np.clip(a, None, 100), np.clip(b, None, 100)
        worst = max(worst, float(np.nanmax(np.abs(a - b))))
    return ("match" if worst <= TOLERANCE else f"values differ (max {worst:.4f})"), worst


def check_samples(remote):
    index = pd.read_csv(ROOT / "data" / "samples" / "samples_index.csv")
    rows = []
    for _, s in index.iterrows():
        published = pd.read_csv(ROOT / "data" / "samples" / s["file"])
        season, circuit, session, driver, lap = parse_lap_id(s["LapId"])
        assert (season, circuit, session, driver) == (s["Season"], s["Circuit"], s["Session"].replace(" ", ""),
                                                     s["Driver"]), f"index metadata disagrees with LapId {s['LapId']}"
        row = {"file": f"data/samples/{s['file']}", "LapId": s["LapId"], "readings": len(published)}
        row["local_raw"], row["local_max_abs_diff"] = compare(published, local_raw(s["LapId"]))
        if remote:
            url, original, _ = fetch_original(s["LapId"])
            row["source_url"] = url
            row["remote_archive"], row["remote_max_abs_diff"] = compare(published, original)
        rows.append(row)
        print(f"{s['file']} {s['LapId']:<45} local: {row['local_raw']:<10} remote: {row.get('remote_archive', '-')}",
              flush=True)
    return pd.DataFrame(rows)


def check_example_laps(remote):
    tel = pd.read_csv(ROOT / "results" / "showcase" / "example_laps_raw_telemetry.csv")
    rows = []
    for lap_id, published in tel.groupby("LapId", sort=False):
        published = published.reset_index(drop=True)
        row = {"file": "results/showcase/example_laps_raw_telemetry.csv", "LapId": lap_id, "readings": len(published)}
        row["local_raw"], row["local_max_abs_diff"] = compare(published, local_raw(lap_id))
        if remote:
            url, original, _ = fetch_original(lap_id)
            row["source_url"] = url
            row["remote_archive"], row["remote_max_abs_diff"] = compare(published, original)
        rows.append(row)
        print(f"example {lap_id:<45} local: {row['local_raw']:<10} remote: {row.get('remote_archive', '-')}")
    return pd.DataFrame(rows)


def check_outlines():
    """Each outline must equal the x/y/rel_distance of its stated source lap (2024 qualifying)."""
    outlines = pd.read_csv(ROOT / "assets" / "circuit_outlines.csv")
    rows = []
    for circuit, o in outlines.groupby("Circuit", sort=False):
        source = o["Source"].iloc[0]                       # e.g. "2024 Monaco Grand Prix Qualifying, LEC lap 25"
        season = int(source.split()[0])
        driver, _, lap = source.split(", ")[1].split()
        url = source_url(season, circuit, "Qualifying", driver, int(lap))
        response = get(url)
        status, worst = "source unavailable", np.nan
        if response is not None:
            tel = response.json()["tel"]
            orig = pd.DataFrame({"RelativeDistance": tel["rel_distance"], "X": tel["x"], "Y": tel["y"]})
            if len(orig) != len(o):
                status = f"row count differs ({len(o)} vs {len(orig)})"
            else:
                worst = float(np.max(np.abs(o[["RelativeDistance", "X", "Y"]].to_numpy(float) - orig.to_numpy(float))))
                status = "match" if worst < 1e-6 else f"values differ (max {worst:.4f})"
        rows.append({"file": "assets/circuit_outlines.csv", "LapId": f"{circuit}: {source}", "readings": len(o),
                     "source_url": url, "remote_archive": status, "remote_max_abs_diff": worst})
        print(f"outline {circuit:<18} {status}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--offline", action="store_true", help="compare with the local raw download only")
    remote = not parser.parse_args().offline
    parts = [check_samples(remote), check_example_laps(remote)] + ([check_outlines()] if remote else [])
    report = pd.concat(parts, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUT_DIR / "published_telemetry_provenance.csv", index=False)
    status_cols = [c for c in ("local_raw", "remote_archive") if c in report]
    print(report[status_cols].apply(pd.Series.value_counts).fillna(0).astype(int))
    print("Saved", (OUT_DIR / "published_telemetry_provenance.csv").relative_to(ROOT))
