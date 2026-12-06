"""
TRACK DNA - collection of REAL Formula 1 lap telemetry.

Data source
-----------
The official F1 live-timing archive (used by the FastF1 library) has required a Formula 1
account since FastF1 3.10 (anonymous requests return HTTP 401). We therefore download the
same FastF1-processed data from the public TracingInsights archive
(https://github.com/TracingInsights/<season>), which stores, for every session and driver:
    laptimes.json      -> FastF1 lap table (lap time, compound, IsAccurate, Deleted,
                          TrackStatus, pit in/out, weather at the lap, ...)
    <lap>_tel.json     -> FastF1 car telemetry of that lap (speed, rpm, throttle, brake,
                          gear, drs, distance, ...)

What this script does
---------------------
For every (season, circuit, session) in the plan it saves
    data/raw/<session_id>_laps.csv          one row per lap (ALL laps, unfiltered)
    data/raw/<session_id>_telemetry.csv.gz  telemetry of every lap that has a lap time
and appends a line to data/raw/collection_log.csv.

No filtering happens here: raw data stays raw. Eligibility rules are applied later
(src/dataset.py) so every cleaning decision can be shown in the notebook.

Resume / duplicate prevention: a session whose output files already exist is skipped, and
the laps file is written last, so a half-finished session is simply collected again.

Usage (from the project root, Windows):
    .venv\\Scripts\\python.exe src\\collect_data.py
    .venv\\Scripts\\python.exe src\\collect_data.py --seasons 2024 --circuits Monaco
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ASSETS_DIR = ROOT / "assets"
LOG_FILE = RAW_DIR / "collection_log.csv"
BASE_URL = "https://raw.githubusercontent.com/TracingInsights/{season}/main/{event}/{session}/"

# Circuit label (our target class) -> official event name
CIRCUIT_EVENTS = {
    "Bahrain": "Bahrain Grand Prix",
    "Monaco": "Monaco Grand Prix",
    "Monza": "Italian Grand Prix",
    "Silverstone": "British Grand Prix",
    "Spa-Francorchamps": "Belgian Grand Prix",
    "Suzuka": "Japanese Grand Prix",
}
SEASONS = [2022, 2023, 2024, 2025]
# Qualifying-type sessions: every timed lap is a maximum-attack lap -> clean circuit fingerprint.
SESSIONS = ["Qualifying", "Sprint Shootout", "Sprint Qualifying"]
OUTLINE_SEASON = 2024  # season used to draw circuit outlines in the GUI (display only)

# laptimes.json key -> our column name
LAP_FIELDS = {
    "drv": "Driver", "dNum": "DriverNumber", "team": "Team", "lap": "LapNumber",
    "time": "LapTime_s", "lST": "LapStart_s", "sesT": "LapEnd_s", "compound": "Compound",
    "life": "TyreLife", "fresh": "FreshTyre", "stint": "Stint", "status": "TrackStatus",
    "iacc": "IsAccurate", "del": "Deleted", "delR": "DeletedReason", "pb": "IsPersonalBest",
    "qs": "QualifyingPart", "wR": "Rainfall", "wTT": "TrackTemp", "wAT": "AirTemp",
}
# <lap>_tel.json key -> our column name (x/y/z position is NOT kept: no GPS-like features)
TEL_FIELDS = {"time": "Time", "distance": "Distance", "speed": "Speed", "rpm": "RPM",
              "throttle": "Throttle", "brake": "Brake", "gear": "nGear", "drs": "DRS"}

http = requests.Session()
http.headers.update({"User-Agent": "track-dna-student-project"})


def get_json(url, retries=4):
    """Download a JSON file. Returns None if the file does not exist (HTTP 404)."""
    for attempt in range(retries):
        try:
            response = http.get(url, timeout=30)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def none_to_nan(values):
    return [np.nan if v in ("None", None) else v for v in values]


def session_id(season, circuit, session_name):
    return f"{season}_{circuit}_{session_name.replace(' ', '')}"


def find_session_url(season, circuit, session_name):
    """TracingInsights folders are written with or without spaces depending on the season."""
    event = quote(CIRCUIT_EVENTS[circuit])
    for folder in (session_name, session_name.replace(" ", "")):
        url = BASE_URL.format(season=season, event=event, session=quote(folder))
        drivers = get_json(url + "drivers.json")
        if drivers is not None:
            return url, [d["driver"] for d in drivers["drivers"]]
    return None, []


def collect_driver(url, driver):
    """Lap table + telemetry of all timed laps for one driver."""
    laps = get_json(f"{url}{driver}/laptimes.json")
    if laps is None:
        return pd.DataFrame(), pd.DataFrame()
    table = pd.DataFrame({new: none_to_nan(laps[old]) for old, new in LAP_FIELDS.items() if old in laps})
    table["PitOutLap"] = [v not in ("None", None) for v in laps["pout"]]
    table["PitInLap"] = [v not in ("None", None) for v in laps["pin"]]

    frames = []
    for lap_number in table.loc[table["LapTime_s"].notna(), "LapNumber"]:
        data = get_json(f"{url}{driver}/{int(lap_number)}_tel.json")
        if data is None:
            continue
        tel = pd.DataFrame({new: none_to_nan(data["tel"][old]) for old, new in TEL_FIELDS.items()})
        tel.insert(0, "LapNumber", int(lap_number))
        tel.insert(0, "Driver", driver)
        frames.append(tel)
    telemetry = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return table, telemetry


def save_circuit_outline(url, circuit, season, session_name, laps):
    """Save x/y of one fast lap to draw the circuit in the GUI (never used as a feature)."""
    out_file = ASSETS_DIR / "circuit_outlines.csv"
    existing = pd.read_csv(out_file) if out_file.exists() else pd.DataFrame(columns=["Circuit"])
    if circuit in set(existing["Circuit"]):
        return
    clean = laps[laps["IsAccurate"] == True].dropna(subset=["LapTime_s"])  # noqa: E712
    fastest = clean.loc[clean["LapTime_s"].idxmin()]
    data = get_json(f"{url}{fastest['Driver']}/{int(fastest['LapNumber'])}_tel.json")["tel"]
    outline = pd.DataFrame({"Circuit": circuit, "RelativeDistance": data["rel_distance"],
                            "X": data["x"], "Y": data["y"],
                            "Source": f"{season} {CIRCUIT_EVENTS[circuit]} {session_name}, "
                                      f"{fastest['Driver']} lap {int(fastest['LapNumber'])}"})
    ASSETS_DIR.mkdir(exist_ok=True)
    pd.concat([existing, outline], ignore_index=True).to_csv(out_file, index=False)


def log_result(row):
    pd.DataFrame([row]).to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)


def collect(seasons, circuits, sessions, workers=8):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    plan = [(s, c, n) for s in seasons for c in circuits for n in sessions]
    print(f"Checking {len(plan)} possible sessions (sprint sessions exist only on sprint weekends)")
    for number, (season, circuit, name) in enumerate(plan, start=1):
        sid = session_id(season, circuit, name)
        laps_file, tel_file = RAW_DIR / f"{sid}_laps.csv", RAW_DIR / f"{sid}_telemetry.csv.gz"
        prefix = f"[{number}/{len(plan)}] {sid}"
        if laps_file.exists() and tel_file.exists():
            print(f"{prefix}: already collected - skipped")
            continue
        started = time.perf_counter()
        try:
            url, drivers = find_session_url(season, circuit, name)
            if url is None:
                print(f"{prefix}: session does not exist - skipped")
                continue
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(lambda d: collect_driver(url, d), drivers))
            laps = pd.concat([r[0] for r in results], ignore_index=True)
            telemetry = pd.concat([r[1] for r in results], ignore_index=True)
            laps.insert(0, "SessionName", name)
            laps.insert(0, "EventName", CIRCUIT_EVENTS[circuit])
            laps.insert(0, "Circuit", circuit)
            laps.insert(0, "Season", season)
            laps["SourceURL"] = url
            telemetry.to_csv(tel_file, index=False, compression="gzip")
            laps.to_csv(laps_file, index=False)  # written last = session complete
            if season == OUTLINE_SEASON and name == "Qualifying":
                save_circuit_outline(url, circuit, season, name, laps)
            seconds = time.perf_counter() - started
            print(f"{prefix}: {len(laps)} laps, {laps['Driver'].nunique()} drivers, "
                  f"{telemetry.groupby(['Driver', 'LapNumber']).ngroups} laps with telemetry ({seconds:.0f}s)",
                  flush=True)
            status, error, n_laps, n_tel = "ok", "", len(laps), len(telemetry)
        except Exception as exc:  # keep going with the other sessions
            print(f"{prefix}: FAILED - {exc}", flush=True)
            status, error, n_laps, n_tel = "failed", str(exc)[:300], 0, 0
        log_result({"session_id": sid, "status": status, "laps": n_laps, "telemetry_rows": n_tel,
                    "seconds": round(time.perf_counter() - started, 1),
                    "collected_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "error": error})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect real F1 telemetry for TRACK DNA")
    parser.add_argument("--seasons", nargs="+", type=int, default=SEASONS)
    parser.add_argument("--circuits", nargs="+", default=list(CIRCUIT_EVENTS))
    parser.add_argument("--sessions", nargs="+", default=SESSIONS)
    args = parser.parse_args()
    collect(args.seasons, args.circuits, args.sessions)
