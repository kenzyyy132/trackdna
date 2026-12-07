"""Dataset explorer: provenance, three data views, pandas inspection outputs."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from showcase.common import (CIRCUITS, COLORS, ROOT, callout, chart, evidence, example_lap, kpis, load_dev_features,
                             load_results, load_showcase, page_title, plot_style, qa, section)

R, S = load_results(), load_showcase()
O, D = S["overview"], R["metrics"]["dataset"]
page_title("Chapter 4", "Dataset explorer",
           "Where the data comes from, what it looks like at each stage, and how one telemetry reading differs from "
           "one machine-learning sample.")
qa("An interactive view of the real data at three stages: raw telemetry, cleaned laps and the processed ML table.",
   "Data understanding is the basis of every later decision (cleaning, features, split).",
   "src/collect_data.py downloaded the data; src/build_showcase_data.py prepared small development-only summaries "
   "for this page (no 2025 telemetry or feature values are shown).",
   f"{D['raw_laps']:,} raw laps and {D['telemetry_rows_raw']:,} telemetry rows → {D['clean_laps']:,} clean laps → "
   "2,519 × 281 processed table (273 features + 8 metadata columns).",
   "One sample is one complete lap — not one telemetry reading.")

section("Provenance")
st.markdown(f"""
| Item | Value |
|---|---|
| Original data | Official Formula 1 live timing (timing + car telemetry), processed by the open-source **FastF1** library |
| Downloaded from | the public **TracingInsights** archive `github.com/TracingInsights/<season>` — FastF1-processed lap tables and per-lap telemetry |
| Why not directly from FastF1? | since FastF1 3.10 the official live-timing archive requires a Formula 1 account (anonymous requests return HTTP 401) |
| Collected with | `src/collect_data.py` (resume support, retries, duplicate prevention, collection log `data/raw/collection_log.csv`) |
| Seasons | 2022, 2023, 2024, 2025 |
| Session types | Qualifying (24 events) + 2023 Spa Sprint Shootout + 2025 Spa Sprint Qualifying + FP1–FP3 of the 2022 British GP and the 2024 Belgian GP (wet-qualifying fallback) |
| Sessions | **{O['raw_laps_all_seasons']['sessions']} downloaded**, **{D['sessions']} with eligible laps** (4 wet sessions had none) |
| Drivers / teams (clean data) | {D['drivers']} drivers · {D['teams']} team names (10 teams; some renamed between seasons) |
| Raw laps / clean laps | {D['raw_laps']:,} → {D['clean_laps']:,} |
| Raw telemetry rows | {D['telemetry_rows_raw']:,} (all seasons) |
| Licence / use | F1 data © Formula One World Championship Ltd, obtained via FastF1 / TracingInsights (unofficial). The TracingInsights archive is MIT/Apache-2.0-licensed and names academic work as an encouraged use, but it does not own the data. Formula 1's own Guidelines state that its timing data is protected by copyright and database rights, that it may not be used for text and data mining or with AI technology without an express licence, and that limited educational use excludes public postings. We have **no licence from Formula 1**. The full raw dataset is not redistributed, but this public repository and app do contain recorded telemetry (24 demo laps, 6 example laps, 2 test laps, 6 track outlines) and derived features of 2,519 laps. Details and sources: docs/DATASET_PROVENANCE.md §6 (checked 2026-12-07). |
""")
callout("Restricted data: this application shows only small development samples and summaries, plus 24 real 2025 "
        "sample laps for the demo. The full raw dataset is not published.")

with st.expander("Collection log — one row per downloaded session (data/raw/collection_log.csv)"):
    log = pd.read_csv(ROOT / "data" / "raw" / "collection_log.csv")
    st.dataframe(log, width="stretch", hide_index=True, height=300)

section("Class distribution of the clean dataset")
part = S["partition_class_counts"].set_index("Circuit").reindex(CIRCUITS)
fig = go.Figure()
for p, color in [("train", "#4A4B55"), ("validation", "#FFB800"), ("test", "#E10600")]:
    fig.add_trace(go.Bar(x=part.index, y=part[p], name=p, marker_color=color, text=part[p], textposition="inside"))
plot_style(fig, height=330, barmode="stack", title="Clean laps per circuit and partition",
           yaxis=dict(title="laps"), xaxis=dict(title="circuit"))
chart(fig)
tot, devc = part.sum(axis=1), part["train"] + part["validation"]
st.markdown(f"All seasons: largest class {tot.idxmax()} ({tot.max()} laps), smallest {tot.idxmin()} ({tot.min()}) → "
            f"ratio {tot.max() / tot.min():.2f}. Development data 2022–2024 (the data the notebook checked): "
            f"{devc.idxmax()} {devc.max()} vs {devc.idxmin()} {devc.min()} → ratio {devc.max() / devc.min():.2f}. "
            "The imbalance is moderate, so no resampling was used; macro F1 is reported so that small classes count "
            "equally. The class shares differ between partitions (e.g. Silverstone is large in training because of "
            "the 2022 practice fallback, Spa is large in 2024 validation for the same reason).")

section("Individual telemetry readings vs complete-lap samples")
a, b = st.columns(2, gap="large")
a.markdown(f"""
**A telemetry reading** is one row of the raw telemetry: the car's Speed, RPM, Throttle, Brake, nGear and DRS at one
moment and distance of the lap. The development telemetry alone has **{O['raw_telemetry_dev']['rows']:,} readings**
(median **{O['raw_telemetry_dev']['median samples per lap']:.0f}** per lap).
""")
b.markdown("""
**A machine-learning sample** is one complete lap. All readings of the lap are turned into **one row of 273 numbers**
(Feature Engineering Lab). Readings from the same lap are never split between training and testing — the whole lap
(and its whole session) stays in one partition.
""")

section("Three views of the data")
v1, v2, v3 = st.tabs(["① Raw telemetry & raw lap table", "② Cleaned lap table", "③ Processed ML table"])


def search(frame, key):
    q = st.text_input("Search rows (any column contains …)", key=key, placeholder="e.g. Monaco, VER, Qualifying")
    if q:
        mask = frame.astype(str).apply(lambda col: col.str.contains(q, case=False, regex=False)).any(axis=1)
        frame = frame[mask]
    st.caption(f"{len(frame)} rows shown")
    return frame


def inspection(profile, describe, shape, dup_text):
    t1, t2, t3 = st.tabs(["info · dtypes · nunique · isnull", "describe()", "shape & duplicated()"])
    with t1:
        st.dataframe(profile, width="stretch", hide_index=True, height=320)
    with t2:
        st.dataframe(describe, width="stretch", hide_index=True, height=320)
    with t3:
        st.markdown(f"**shape:** {shape}  \n**duplicated():** {dup_text}")


with v1:
    st.markdown("**Raw telemetry of one lap** — real development example lap per circuit (2023 qualifying, median "
                "lap time of its session).")
    circuit = st.selectbox("Circuit", CIRCUITS, key="raw_c")
    meta, raw = example_lap(circuit)
    st.caption(f"LapId {meta['LapId']} · {len(raw)} readings · head(): first rows below")
    st.dataframe(raw, width="stretch", hide_index=True, height=260)
    st.markdown("**Raw telemetry, all development sessions (2022–2024)**")
    t = O["raw_telemetry_dev"]
    inspection(S["raw_telemetry_profile"], S["raw_telemetry_describe"],
               f"{t['rows']:,} rows × {t['columns']} columns ({t['laps']:,} laps)",
               f"{t['duplicated (LapId, Time)']} duplicated (LapId, Time) readings; "
               f"{t['throttle > 100 samples']} Throttle readings above 100 % (clipped to 100 by validate_lap)")
    st.markdown("**Raw lap table, development seasons** — 300 random rows (`sample(300, random_state=42)`)")
    st.dataframe(search(S["raw_laps_sample"], "s_raw"), width="stretch", hide_index=True, height=300)
    t = O["raw_laps_dev"]
    inspection(S["raw_laps_profile"], S["raw_laps_describe"],
               f"{t['rows']:,} rows × {t['columns']} columns (all seasons: "
               f"{O['raw_laps_all_seasons']['rows']:,} × {O['raw_laps_all_seasons']['columns']})",
               f"{t['duplicated rows']} duplicated rows, {t['duplicated LapId']} duplicated LapId · "
               f"{t['sessions']} sessions, {t['drivers']} drivers, {t['teams']} team names")
with v2:
    st.markdown("**Cleaned lap table** (`data/cleaned/clean_laps.csv`) — laps that passed every eligibility rule "
                "(Data Cleaning page). 300 random development rows:")
    st.dataframe(search(S["clean_laps_sample"], "s_clean"), width="stretch", hide_index=True, height=300)
    t = O["clean_laps_dev"]
    inspection(S["clean_laps_profile"], S["clean_laps_profile"][["column", "dtype", "unique", "example"]],
               f"{t['rows']:,} development rows × {t['columns']} columns (all seasons "
               f"{O['clean_laps_all_seasons']['rows']:,} rows)", "0 duplicated LapId (checked in the notebook §1.4.2)")
    st.caption("The cleaned table has 30 columns: the 29 raw columns plus `Partition`. describe() of the numerical "
               "columns is in the notebook §1.3.")
with v3:
    st.markdown("**Processed ML table** (`data/processed/lap_features.csv.gz`) — one row per lap: 8 metadata "
                "columns + 273 features. Development rows only:")
    dev = load_dev_features()
    show = search(dev.sample(200, random_state=42), "s_proc")
    st.dataframe(show, width="stretch", hide_index=True, height=300)
    t, p = O["processed_dev"], O["processed"]
    inspection(S["processed_profile"], S["processed_stat_describe"],
               f"{t['rows']:,} development rows × {t['columns']} columns (all seasons {p['rows']:,} × {p['columns']})",
               f"{t['duplicated feature rows']} duplicated feature rows · {p['duplicated LapId']} duplicated LapId · "
               f"{t['missing values']} missing values")
    st.caption("describe() is shown for the 23 statistical features; the 250 segment features are described in the "
               "Feature Engineering Lab.")

section("Limitations of the data")
st.markdown("""
- **Six circuits only** — the model cannot recognise any other circuit.
- **Mostly qualifying laps** — race laps (traffic, fuel, tyre management) are not represented.
- **Few independent sessions** — 28 sessions with eligible laps; laps of the same driver and session are very similar.
- **Coarse telemetry** — car data at ≈ 4 Hz merged to ≈ 7–9 samples/s, Brake only on/off, distance integrated from speed.
- **Season variation** — mean lap speed per circuit changes by a few km/h between seasons (notebook §2.3 H).
""")
evidence(nb="1.2, 1.3", files=["results/showcase/overview.json", "docs/DATA_DICTIONARY.md"],
         code="src/collect_data.py · src/build_showcase_data.py")
st.caption("Note: docs/DATA_DICTIONARY.md gives a median of 788 samples per lap over all seasons; the 798 above is the "
           "development seasons only. The notebook counts 624 Throttle readings above 100 % over all seasons; 572 are "
           "in the development seasons.")
