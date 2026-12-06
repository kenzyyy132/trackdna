"""Circuit encyclopedia + Circuit Lab (fingerprint comparison, DNA barcode)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from showcase.common import (ASSETS, CIRCUIT_INFO, CIRCUITS, COLORS, F1_URL, N_SEG, SIGNALS, callout, chart,
                             credit_line, describe, evidence, hex_rgba, image_html, lap_svg, load_results, outline_figure,
                             page_title, plot_style, qa, section)

R = load_results()
page_title("Chapter 3", "Circuit encyclopedia",
           "The six classes of TRACK DNA — what the official sources say about them, and what our telemetry says.")
qa("A reference card for each of the six circuits plus an interactive comparison of their telemetry fingerprints.",
   "To understand why some circuits are easy to separate (Monza vs Monaco) and others need the position-aware "
   "Circuit DNA features.",
   "Official 2025 Formula 1 event pages for facts; Wikimedia Commons maps and photos (licences below); our clean "
   "development laps (2022–2024) for the fingerprints.",
   "Six cards; every fingerprint statistic is a real average over development laps.",
   "Circuits differ most in <i>where</i> along the lap the car is fast, brakes and changes gear.")
callout("<b>Educational metadata only.</b> Circuit length, country, location, layout maps, photos and GPS-based track "
        "outlines are shown to help humans. <b>None of them is given to the classifier</b>, which sees only the 273 "
        "telemetry features of the lap.", "teal")

stats, shap = R["stats"], R["shap"]
tabs = st.tabs(CIRCUITS + ["Compare fingerprints"])
for tab, circuit in zip(tabs, CIRCUITS):
    with tab:
        info, s = CIRCUIT_INFO[circuit], stats.loc[circuit]
        st.markdown(f"### {info['official']}")
        st.markdown(f'<span class="note">{info["event"]} · {info["country"]} · {info["location"]}</span>',
                    unsafe_allow_html=True)
        a, b, c = st.columns([1.1, 1, 1], gap="medium")
        with a:
            image_html(ASSETS / "circuits" / f"{circuit}_photo.jpg", height=300)
            st.markdown(f'<span class="note">{credit_line(circuit, "photo")}</span>', unsafe_allow_html=True)
        with b:
            image_html(ASSETS / "circuits" / f"{circuit}_layout.svg", height=300)
            st.markdown(f'<span class="note">{credit_line(circuit, "layout")}</span>', unsafe_allow_html=True)
        with c:
            st.markdown(f"""
| Official fact (formula1.com, 2025) | |
|---|---|
| Circuit length | **{info['length']:.3f} km** |
| Number of laps | {info['laps']} |
| Race distance | {info['distance']:.3f} km |
| First Grand Prix | {info['first']} |
| Lap record | {info['record']} |
""")
            st.markdown(f"> *\"{info['quote']}\"* — [official {circuit} page]({F1_URL}{info['slug']})")
            st.markdown(f'<div class="lapcard">{lap_svg(circuit, 240)}<div class="s">lap replay · real 2023 qualifying '
                        f'lap timing, 10× faster</div></div>', unsafe_allow_html=True)
        st.markdown("#### Our telemetry fingerprint (clean development laps 2022–2024)")
        d1, d2, d3 = st.columns([1, 1, 1.1], gap="medium")
        with d1:
            st.markdown(f"""
| Statistic | Value |
|---|---|
| mean speed | {s['speed_mean']:.1f} km/h |
| top speed | {s['speed_max']:.1f} km/h |
| slowest point | {s['speed_min']:.1f} km/h |
| full throttle | {s['full_throttle_pct']:.1f} % of lap |
| braking | {s['braking_pct']:.1f} % of lap |
| above 250 km/h | {s['high_speed_pct']:.1f} % of lap |
| below 120 km/h | {s['low_speed_pct']:.1f} % of lap |
| gear changes | {s['gear_changes']:.1f} per lap |
""")
        with d2:
            chart(outline_figure(circuit, R["shap_segments"].loc[circuit].set_axis(range(1, N_SEG + 1)), height=330,
                                 title="Where the model looks (mean |SHAP|)"))
        with d3:
            col = f"mean_abs_shap_{circuit}"
            top = shap.nlargest(6, col)
            st.markdown("**Link to the features** — the six features the locked model relies on most for the "
                        f"'{circuit}' score (mean |SHAP| on the 2025 test laps):")
            st.markdown("\n".join(f"- `{f}` — {describe(f)[0]}" for f in top["feature"]))
        rank = stats["speed_mean"].rank(ascending=False).astype(int)[circuit]
        st.markdown(f'<span class="note">Rank by mean speed among the six: {rank} of 6. Track outline: real FastF1 '
                    f'position data of one 2024 qualifying lap (display only).</span>', unsafe_allow_html=True)

with tabs[-1]:
    st.markdown("### Circuit Lab — compare the telemetry fingerprints")
    st.markdown('<span class="note">Average profiles of all clean development laps (2022–2024). Bands show ±1 standard '
                'deviation between laps.</span>', unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1])
    chosen = c1.multiselect("Circuits", CIRCUITS, default=CIRCUITS)
    signal = c2.radio("Signal", list(SIGNALS), horizontal=True, format_func=lambda s: {"nGear": "Gear"}.get(s, s))
    fig = go.Figure()
    for circuit in chosen:
        p = R["profiles"][R["profiles"]["Circuit"] == circuit]
        fig.add_trace(go.Scatter(x=np.r_[p["RelativeDistance"], p["RelativeDistance"][::-1]],
                                 y=np.r_[p[f"{signal}_mean"] + p[f"{signal}_std"],
                                         (p[f"{signal}_mean"] - p[f"{signal}_std"])[::-1]],
                                 fill="toself", fillcolor=hex_rgba(COLORS[circuit], 0.12), line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=p["RelativeDistance"], y=p[f"{signal}_mean"], name=circuit,
                                 line=dict(color=COLORS[circuit], width=2)))
    plot_style(fig, height=420, title=f"{SIGNALS[signal]} along the lap",
               xaxis=dict(tickformat=".0%", title="relative lap distance"), yaxis=dict(title=SIGNALS[signal]))
    chart(fig)

    section("Circuit DNA barcode")
    prof = R["profiles"].copy()
    prof["segment"] = np.minimum((prof["RelativeDistance"] * N_SEG).astype(int) + 1, N_SEG)
    barcode_signal = st.radio("Barcode signal", ["Speed", "Brake", "Throttle", "nGear"], horizontal=True,
                              format_func=lambda s: {"nGear": "Gear"}.get(s, s), key="barcode")
    barcode = prof.pivot_table(index="Circuit", columns="segment", values=f"{barcode_signal}_mean").reindex(CIRCUITS)
    fig = go.Figure(go.Heatmap(z=barcode.values, x=barcode.columns, y=barcode.index,
                               colorscale="Inferno" if barcode_signal != "Brake" else "Reds",
                               colorbar=dict(title=SIGNALS[barcode_signal], thickness=10)))
    plot_style(fig, height=300, title=f"Average {SIGNALS[barcode_signal].lower()} in each of the {N_SEG} lap segments",
               xaxis=dict(title="segment (1 = start of lap)"), yaxis=dict(autorange="reversed"))
    chart(fig)
    st.markdown("**Finding:** each circuit has its straights and braking zones at fixed positions, and the ±1 SD bands "
                "are narrow — the position of events is a stable fingerprint. **Link to modelling:** this motivated the "
                "50-segment Circuit DNA features (Feature Engineering Lab).")

    section("Circuit cards")
    for row_start in (0, 3):
        cols = st.columns(3)
        for col, circuit in zip(cols, CIRCUITS[row_start:row_start + 3]):
            with col:
                chart(outline_figure(circuit, height=230))
                s = stats.loc[circuit]
                st.markdown(f"**{s['speed_mean']:.0f} km/h** avg · **{s['speed_max']:.0f}** top · "
                            f"**{s['full_throttle_pct']:.0f}%** full throttle · **{s['braking_pct']:.0f}%** braking · "
                            f"**{s['gear_changes']:.0f}** gear changes")
    st.caption("Outlines drawn from real FastF1 position data of one 2024 qualifying lap (display only — position "
               "data is never a model feature). Statistics are averages over clean development laps.")

evidence(nb="2.3 F, 3.9", files=["results/circuit_profiles.csv", "results/circuit_statistics.csv",
                                  "results/shap_global.csv", "docs/ASSET_CREDITS.md"])
