"""Formula 1 primer for non-specialists, each concept linked to the ML project."""
import plotly.graph_objects as go
import streamlit as st

from showcase.common import (CIRCUITS, COLORS, callout, chart, evidence, example_lap, flow, lap_replay_figure,
                             load_results, page_title,
                             plot_style, profile_of, qa, section, telemetry_figure)

page_title("Chapter 1", "Formula 1 in 5 minutes",
           "Just enough Formula 1 to understand the project — every concept is connected to what it means for "
           "the machine-learning task.")
qa("A short introduction to Formula 1, circuits, sessions, laps and car telemetry.",
   "Our classifier learns from F1 data; without the domain, the choices (complete laps, qualifying sessions, "
   "relative distance) look arbitrary.",
   "Summaries of the official Formula 1 explanations (links below) plus a real development lap from our dataset.",
   "Six key concepts, each mapped to a modelling decision.",
   "Domain knowledge decides what a 'sample' is and which information must never be given to the model.")

CONCEPTS = [
    ("What is Formula 1?",
     "The highest class of international single-seater motor racing. Teams design and build their own cars; "
     "drivers compete in a world championship of Grands Prix held on circuits around the world.",
     "All our data comes from F1 cars, so the signals are extreme compared with road cars — in our development "
     "telemetry up to 354 km/h, 13,374 RPM and 8 gears — and these extremes are real, not errors."),
    ("What is a circuit?",
     "A closed race track with a fixed layout: straights, braking zones and corners in a fixed order. Some are "
     "permanent tracks (Monza, Suzuka), one is a street circuit (Monaco).",
     "The circuit is our <b>target</b>. Because the layout is fixed, the sequence of straights and corners should "
     "appear at the same positions in every lap — the 'fingerprint' we want to learn."),
    ("What is a Grand Prix weekend?",
     "A race weekend runs over three days. In the standard format there are practice sessions (FP1, FP2, FP3), a "
     "qualifying session that sets the starting grid, and the race on Sunday. Sprint weekends add a short sprint "
     "race and its own qualifying.",
     "Different sessions produce different kinds of laps. We had to choose which session type gives the most "
     "comparable laps."),
    ("Practice, qualifying, race",
     "<b>Practice</b>: teams test set-ups and run long fuel-heavy stints. <b>Qualifying</b>: three knockout parts "
     "(Q1, Q2, Q3); the slowest drivers are eliminated after Q1 and Q2 and Q3 decides pole position — every timed "
     "lap is a maximum-attack lap on low fuel. <b>Race</b>: laps are affected by traffic, tyre and fuel management, "
     "safety cars and pit stops.",
     "We use <b>qualifying laps</b>: they are the cleanest, most comparable fingerprint of a circuit. Practice laps "
     "were added only for the two events whose qualifying was wet (pre-registered fallback)."),
    ("What is a lap?",
     "One complete circuit from the start/finish line back to it. A timed qualifying lap is preceded by an "
     "out-lap and followed by a cool-down lap.",
     "One <b>sample</b> of our dataset = one complete timed lap. Out-laps, in-laps, cool-down and yellow-flag laps "
     "are removed during cleaning because they do not show the circuit's real driving pattern."),
    ("What is telemetry?",
     "The data measured by sensors on the car and transmitted to the team: speed, engine RPM, throttle pedal "
     "position, brake pedal, gear, DRS and position. Engineers overlay laps along distance to compare drivers, "
     "find braking points and tune the set-up.",
     "We use exactly five telemetry signals (Speed, RPM, Throttle, Brake, nGear) along the lap distance. Like "
     "an engineer, we compare laps <b>along the distance</b>, not along time."),
]
for title, text, link in CONCEPTS:
    with st.expander(title, expanded=title == "What is telemetry?"):
        a, b = st.columns([1.3, 1])
        a.markdown(text, unsafe_allow_html=True)
        b.markdown(f'<div class="callout teal"><b>Link to TRACK DNA</b><br>{link}</div>', unsafe_allow_html=True)

section("Why do cars produce sensor data — and what does it look like?")
st.markdown("Below is one **real development lap** from our dataset (2023 qualifying, the lap with the median lap time "
            "of the session) shown the way engineers look at telemetry: every signal plotted along the lap.")
circuit = st.selectbox("Circuit", CIRCUITS, index=2)
meta, raw = example_lap(circuit)
st.caption(f"{meta['Season']} {meta['SessionName']} · driver {meta['Driver']} ({meta['Team']}) · lap time "
           f"{meta['LapTime_s']:.3f} s · {len(raw)} raw telemetry samples · LapId {meta['LapId']}")
lap_profile = profile_of(raw)
t1, t2 = st.columns([1.5, 1], gap="large")
with t1:
    chart(telemetry_figure(lap_profile, reference=None, name=f"{circuit} {meta['Season']} {meta['Driver']}",
                           height=520))
with t2:
    chart(lap_replay_figure(circuit, lap_profile, title=f"Lap replay · {circuit}"))
    st.caption("Press ▶ to drive the lap. Colour = speed of this lap at each point of the track.")
st.markdown("**How to read it:** long flat speed plateaus at full throttle are straights; sudden speed drops with the "
            "brake on are braking zones before corners; the gear trace mirrors the speed. The *order and position* "
            "of these events along the lap is what makes the circuit recognisable.")

section("Why do circuits differ?")
st.markdown("Each layout forces a different mix of straights, slow corners and fast corners. The table shows real "
            "averages over all clean development laps (2022–2024).")
stats = load_results()["stats"].reindex(CIRCUITS)
show = stats[["speed_mean", "speed_max", "speed_min", "full_throttle_pct", "braking_pct", "gear_changes"]].round(1)
show.columns = ["mean speed (km/h)", "top speed (km/h)", "slowest point (km/h)", "full throttle (% of lap)",
                "braking (% of lap)", "gear changes per lap"]
st.dataframe(show, width="stretch")
fig = go.Figure(go.Bar(x=stats.index, y=stats["speed_mean"], marker_color=[COLORS[c] for c in stats.index],
                       text=[f"{v:.0f}" for v in stats["speed_mean"]], textposition="outside"))
plot_style(fig, height=300, title="Average lap speed per circuit (clean development laps 2022–2024)",
           yaxis=dict(title="mean speed (km/h)", range=[0, 310]), xaxis=dict(title="circuit"))
chart(fig)
evidence(nb="2.3 D / H", files="results/circuit_statistics.csv")

section("Why complete qualifying laps?")
flow([("Complete lap", "starts and ends on the same line → every lap covers the whole layout"),
      ("Qualifying", "maximum attack, low fuel → comparable laps across drivers and seasons"),
      ("Dry, green flag", "no rain, slicks, no yellow/safety car → the real driving pattern"),
      ("Fingerprint", "the same circuit produces the same sequence of events")])
callout("Part-laps, race laps in traffic or wet laps look different. The model was built for complete, dry push laps; "
        "the demo validates uploaded laps and warns that completeness cannot be fully proven from telemetry.")

section("Official references")
st.markdown("""
- Formula 1 — *What is F1?* <https://www.formula1.com/en/page/what-is-f1>
- Formula 1 — *Drivers, teams, cars, circuits and more — everything you need to know about F1*
  <https://www.formula1.com/en/latest/article.drivers-teams-cars-circuits-and-more-everything-you-need-to-know-about.7iQfL3Rivf1comzdqV5jwc.html>
- Formula 1 — *The beginner's guide to the Formula 1 weekend*
  <https://www.formula1.com/en/latest/article/the-beginners-guide-to-the-formula-1-weekend.5RFZzGXNhEi9AEuMXwo987>
- Formula 1 — *F1 glossary* <https://www.formula1.com/en/page/f1-glossary>
""")
st.caption("The official guides describe the current grid; the exact number of cars eliminated in Q1/Q2 depends on "
           "the season's grid size, so it is described generically here.")
