"""Feature engineering lab: from a variable-length lap to 273 features."""
import inspect

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from showcase.common import (CIRCUITS, COLORS, N_SEG, RED, SIGNALS, callout, chart, evidence, example_lap,
                             feature_catalog, flow, kpis, load_results, load_review, load_showcase, page_title,
                             plot_style, qa, section)
import features as F  # noqa: E402  (src/ is put on sys.path by showcase.common)

R, S = load_results(), load_showcase()
cat = feature_catalog()
page_title("Chapter 8", "Feature engineering lab",
           "The core idea of TRACK DNA: turning one lap of irregular telemetry into a fixed-length fingerprint of "
           "273 numbers.")
qa("A deterministic transformation of one lap's telemetry into 23 whole-lap statistics + 250 'Circuit DNA' "
   "segment features.",
   "Classifiers need one fixed-length row per sample, but laps have different numbers of samples and circuits "
   "different lengths.",
   "src/features.py: validate → relative distance → resample to 1000 points → statistics + 50 segments × 5 signals. "
   "The same function is used for training and in this app.",
   "273 features. With segment features KNN and RF reach 1.000 macro F1 on 2024 validation; with only the 23 "
   "statistics the Decision Tree reaches 0.916.",
   "Knowing <i>where</i> in the lap the car brakes and accelerates is far more informative than <i>how much</i> "
   "it does overall (association on validation data, not a causal claim).")

section("Why raw sequences cannot be used directly")
ex = S["example_laps"]
counts = {c: len(example_lap(c)[1]) for c in CIRCUITS}
lengths = {c: example_lap(c)[1]["Distance"].max() for c in CIRCUITS}
st.dataframe(pd.DataFrame({"example lap": ex.set_index("Circuit")["LapId"], "raw readings": pd.Series(counts),
                           "last Distance value (m)": pd.Series(lengths).round(0)}).reindex(CIRCUITS),
             width="stretch")
st.markdown("""
- Every lap has a **different number of readings** (sampling is irregular, ≈ 7–9 per second, and lap times differ).
- Circuits have **different lengths** — absolute distance would reveal the circuit trivially (leakage).
- scikit-learn models expect a table with **the same columns for every row**.

**Solution:** align all laps on **relative distance** (0 = start line, 1 = finish), resample every signal onto the same
1000 points, and summarise the profile into a fixed set of features.
""")

section("Transformation pipeline")
flow([("1 · Validate", "required columns, types, ranges, ≥ 150 rows, 3–7.5 km, gaps ≤ 5 %"),
      ("2 · Relative distance", "(Distance − first) / (last − first) → 0…1"),
      ("3 · Resample", "np.interp onto 1000 points (k + 0.5)/1000"),
      ("4a · 23 statistics", "whole-lap speed, RPM, throttle, brake, gear"),
      ("4b · 250 segment features", "50 segments × 20 points × 5 signals"),
      ("5 · Feature vector", "23 + 250 = 273 numbers per lap")])
kpis([("Grid points", "1000", "per lap and signal"), ("Segments", f"{N_SEG}", "each 2 % of the lap"),
      ("Points per segment", "20", "1000 / 50"), ("Statistics", "23", "whole lap"),
      ("Segment features", "250", "50 × 5 signals"), ("Total", "273", "model inputs")])

section("Interactive: follow one real lap through the pipeline")
a, b, c = st.columns([1, 1, 1])
circuit = a.selectbox("Development example lap", CIRCUITS, index=1)
signal = b.selectbox("Signal", list(SIGNALS), format_func=lambda s: SIGNALS[s])
n_seg_view = c.select_slider("Highlight segment", options=list(range(1, N_SEG + 1)), value=30)
meta, raw = example_lap(circuit)
lap = F.validate_lap(raw)
profile = F.resample_lap(lap)
feats = F.extract_features(raw).iloc[0]
fig = make_subplots(rows=3, cols=1, vertical_spacing=0.09,
                    subplot_titles=["① raw readings along absolute distance (m)",
                                    "② resampled profile: 1000 points along relative distance",
                                    "③ Circuit DNA: mean of each of the 50 segments"])
fig.add_trace(go.Scatter(x=lap["Distance"], y=lap[signal], mode="markers", marker=dict(size=3, color="#9A9BA3"),
                         name="raw readings"), row=1, col=1)
fig.add_trace(go.Scatter(x=profile["RelativeDistance"], y=profile[signal], line=dict(color=RED, width=1.5),
                         name="resampled"), row=2, col=1)
seg_col = {"Speed": "mean_speed", "RPM": "mean_rpm", "Throttle": "mean_throttle", "Brake": "braking_pct",
           "nGear": "mean_gear"}[signal]
seg_vals = [feats[f"segment_{i:02d}_{seg_col}"] for i in range(1, N_SEG + 1)]
fig.add_trace(go.Bar(x=list(range(1, N_SEG + 1)), y=seg_vals, name="segment feature",
                     marker_color=[RED if i == n_seg_view else COLORS[circuit] for i in range(1, N_SEG + 1)]),
              row=3, col=1)
fig.add_vrect(x0=(n_seg_view - 1) / N_SEG, x1=n_seg_view / N_SEG, fillcolor="#E10600", opacity=0.18, line_width=0,
              row=2, col=1)
plot_style(fig, height=720, showlegend=False)
for ann in fig.layout.annotations:
    ann.update(x=0, xanchor="left", font=dict(size=12, color="#9A9BA3"))
fig.update_xaxes(title_text="Distance (m)", row=1, col=1)
fig.update_xaxes(title_text="relative lap distance", tickformat=".0%", row=2, col=1)
fig.update_xaxes(title_text="segment", row=3, col=1)
for r in (1, 2):
    fig.update_yaxes(title_text=SIGNALS[signal], row=r, col=1)
fig.update_yaxes(title_text=seg_col, row=3, col=1)
chart(fig)
name = f"segment_{n_seg_view:02d}_{seg_col}"
pts = profile[signal].iloc[(n_seg_view - 1) * 20:n_seg_view * 20]
st.markdown(f"**Worked example** — {meta['LapId']}: `{name}` = mean of profile points "
            f"{(n_seg_view - 1) * 20 + 1}–{n_seg_view * 20} (relative distance {(n_seg_view - 1) / N_SEG:.0%}–"
            f"{n_seg_view / N_SEG:.0%}) = **{feats[name]:.2f}**"
            + (" (× 100 for braking)" if signal == "Brake" else "")
            + f". Check: {'100 × ' if signal == 'Brake' else ''}mean of those 20 values = "
              f"{(pts.mean() * (100 if signal == 'Brake' else 1)):.2f}.")
st.caption(f"{len(raw)} raw readings → {len(profile)} profile points → {len(feats)} features. Real lap from the "
           "development data (2023 qualifying).")

section("The exact code (src/features.py — shared by the notebook and this app)")
c1, c2, c3 = st.tabs(["resample_lap", "statistical_features", "segment_features"])
c1.code(inspect.getsource(F.resample_lap), language="python")
c2.code(inspect.getsource(F.statistical_features), language="python")
c3.code(inspect.getsource(F.segment_features), language="python")

section("Explore all 273 features")
f1, f2, f3, f4 = st.columns([1.6, 1, 1, 1.2])
q = f1.text_input("Search", placeholder="e.g. braking, segment_30, gear_8")
group = f2.multiselect("Group", cat["group"].unique().tolist())
sig = f3.multiselect("Signal", sorted(cat["signal"].unique()))
seg_range = f4.slider("Segment range", 1, N_SEG, (1, N_SEG))
view = cat.copy()
view["example value (this lap)"] = [round(float(feats[f]), 3) for f in view["feature"]]
dev_median = load_showcase()["processed_stat_describe"].set_index("feature")["50%"]
view["dev median"] = view["feature"].map(dev_median)
if q:
    view = view[view.apply(lambda r: q.lower() in " ".join(map(str, r.values)).lower(), axis=1)]
if group:
    view = view[view["group"].isin(group)]
if sig:
    view = view[view["signal"].isin(sig)]
view = view[(view["segment"] == 0) | view["segment"].between(*seg_range)]
st.caption(f"{len(view)} of {len(cat)} features · example value = the selected lap ({meta['LapId']}) · dev median "
           "shown for the 23 statistics (development laps 2022–2024)")
st.dataframe(view, width="stretch", hide_index=True, height=420,
             column_config={"segment": st.column_config.NumberColumn(help="0 = whole-lap statistic")})
assert len(cat) == 273 and cat["feature"].tolist() == F.feature_names({"feature_set": "combined", "n_segments": 50})

section("Evidence: do the new features help? (default models, trained on 2022–2023)")
fc = R["features"]
fig = go.Figure()
for model_name, color in zip(["KNN", "Decision Tree", "Random Forest"], ["#3D8BFF", "#FFB800", RED]):
    sub = fc[fc["model"] == model_name]
    fig.add_trace(go.Bar(x=sub["feature set"], y=sub["2024 macro F1"], name=model_name, marker_color=color,
                         text=[f"{v:.3f}" for v in sub["2024 macro F1"]], textposition="outside"))
plot_style(fig, height=360, barmode="group", title="2024 validation macro F1 by feature representation",
           yaxis=dict(range=[0.85, 1.03], title="2024 macro F1"), xaxis=dict(title="feature representation"))
chart(fig)
st.dataframe(fc.round(4), width="stretch", hide_index=True)
rank = fc.groupby("feature set")[["2024 macro F1", "season-CV accuracy"]].mean().sort_values(
    ["2024 macro F1", "season-CV accuracy"], ascending=False).round(4)
st.markdown("**Selection rule (fixed in advance):** best mean 2024 macro F1 of the three default models → ties broken "
            "by higher mean season-CV accuracy → fewer features.")
st.dataframe(rank, width="stretch")
st.markdown(f"""
**Result.** The 23 statistics alone give the Decision Tree only **{fc.iloc[1]['2024 macro F1']:.3f}** macro F1 on 2024;
every segment representation lifts KNN and RF to **1.000** and the Decision Tree to ≈ 0.997. Segments N = 50 and the
combined set tie on mean 2024 macro F1 (0.9992); the **combined set (273)** wins the tie-break with higher season-CV
accuracy ({rank.loc['Combined: stats + N=50 (273)', 'season-CV accuracy']:.4f} vs
{rank.loc['Segments N=50 (250)', 'season-CV accuracy']:.4f}), mainly because the statistics help the single Decision
Tree. Segments N = 20 drop out at the **first** criterion: their mean 2024 macro F1 is slightly lower
({rank.loc['Segments N=20 (100)', '2024 macro F1']:.4f}, the Decision Tree reaches 0.9965 instead of 0.9977) — even though
their mean season-CV accuracy ({rank.loc['Segments N=20 (100)', 'season-CV accuracy']:.4f}) is higher than that of N = 50.
""")
callout("<b>Exploratory supporting evidence (not used for selection):</b> in the Academic Appendix §9.1 a Logistic "
        "Regression reaches 0.990 macro F1 on 2024 with the 23 statistics but 1.000 with the segment features — "
        "consistent with the segment features making the circuits close to linearly separable. These are "
        "associations measured on validation data, not proof of causation.", "teal")
st.dataframe(load_review()["appendix_lr_feature_representation"], width="stretch", hide_index=True)
evidence(nb="2.2, 2.5", appendix="2, 9.1", code="src/features.py",
         files=["results/feature_set_comparison.csv", "results/academic_review/appendix_lr_feature_representation.csv"])
