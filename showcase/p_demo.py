"""Live demo: step-by-step Race Control (prediction) + Blind Circuit Challenge. Labels stay hidden until the end."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from showcase.common import (CIRCUITS, RED, SAMPLES, callout, chart, explanation_figure, explanation_sentences,
                             kpis, lap_replay_figure, lap_svg, start_lights, load_results, model, outline_figure, page_title, plot_style, profile_of,
                             read_uploaded_csv, run_prediction, score_bar, section, telemetry_figure)
from features import LapValidationError  # noqa: E402  (src/ is put on sys.path by showcase.common)

ARTIFACT, _ = model()
R = load_results()
TM = R["metrics"]["test_metrics"]
samples = R["samples"]


def hidden_label(i):
    """Sample description WITHOUT the circuit: the label must not be visible before the prediction."""
    row = samples.loc[i]
    return f"Sample {i + 1:02d} · {row['Season']} {row['Session']} · {row['Driver']} ({row['Team']})"


page_title("Chapter 16", "Live demo · Race Control",
           "Give TRACK DNA one complete lap of telemetry and follow every step from raw readings to an explained "
           "prediction.")
intro, k = st.columns([1.05, 1.6], gap="large")
with intro:
    st.markdown("TRACK DNA reads only the **car telemetry** of one complete lap — speed, RPM, throttle, brake and gear "
                "along the lap — and recognises the circuit from its driving fingerprint. No circuit name, GPS position, "
                "lap time or track length is given to the model.")
    st.markdown('<span class="note">Decision-support tool for checking telemetry records with missing or doubtful '
                'circuit metadata. Academic project — not an official F1 product.</span>', unsafe_allow_html=True)
with k:
    kpis([("Test accuracy", f"{TM['accuracy']:.1%}", f"{TM['test_laps'] - TM['errors']}/{TM['test_laps']} laps · "
                                                      f"{ARTIFACT['test_season']}"),
          ("Macro F1", f"{TM['f1_macro']:.3f}", "unseen 2025 season"),
          ("Circuits", f"{len(ARTIFACT['classes'])}", "supported classes"),
          ("Training laps", f"{ARTIFACT['training_laps']:,}", f"{R['metrics']['dataset']['drivers']} drivers")])
callout("<b>Scope:</b> the model knows only Bahrain, Monaco, Monza, Silverstone, Spa-Francorchamps and Suzuka — a lap "
        "from any other circuit is still assigned to one of them. <b>Incomplete laps:</b> the checks catch many "
        "part-laps but not all; telemetry alone cannot prove that a file is one complete lap.")

race, blind = st.tabs(["Race Control — step by step", "Blind Circuit Challenge"])
with race:
    section("Step 1 · Select or upload a lap")
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        source = st.radio("Telemetry source", ["Real sample lap", "Upload CSV"], horizontal=True)
        telemetry, known = None, None
        if source == "Real sample lap":
            choice = st.selectbox("Sample lap (real 2025 laps — never used for training; circuit hidden)",
                                  samples.index, format_func=hidden_label)
            telemetry, known = pd.read_csv(SAMPLES / samples.loc[choice, "file"]), samples.loc[choice, "Circuit"]
            if st.session_state.get("rc_choice") != choice:          # new lap → hide the previous result
                st.session_state.update(rc_choice=choice)
                st.session_state.pop("rc", None)
        else:
            upload = st.file_uploader("Upload one complete lap (CSV)", type=["csv"])
            with st.expander("Required CSV format"):
                st.markdown(
                    "One row per telemetry sample of **one complete lap**. Required columns:\n\n"
                    "| column | unit | valid range |\n|---|---|---|\n"
                    "| `Distance` | m from the start line | lap of 3.0–7.5 km |\n| `Speed` | km/h | 0–400 |\n"
                    "| `RPM` | 1/min | 0–16,000 |\n| `Throttle` | % | 0–100 |\n| `Brake` | 0/1 or True/False | 0–1 |\n"
                    "| `nGear` | gear | 0–8 |\n\nAt least 150 rows, no gap larger than 5 % of the lap, "
                    "`Distance` starting at the start line (0 m), and speed/gear at the end of the lap similar "
                    "to the start (a lap starts and ends on the same line). "
                    "FastF1 `lap.get_car_data().add_distance()` exports work directly.\n\n"
                    "**Limitation:** telemetry alone cannot prove that a file is one *complete* lap. These checks "
                    "catch many part-laps, but not all — a part-lap of 3–7.5 km that starts and ends on similar "
                    "straights can pass and would get an unreliable prediction. Upload complete laps only. "
                    "A lap from a circuit other than the six supported ones is always assigned to one of the six.")
                st.download_button("Download a template (real sample lap)", (SAMPLES / "lap_01.csv").read_bytes(),
                                   "track_dna_template.csv", "text/csv")
            upload_key = None if upload is None else ("upload", upload.file_id)
            if st.session_state.get("rc_choice") != upload_key:     # new/removed file → hide the previous result
                st.session_state.update(rc_choice=upload_key)
                st.session_state.pop("rc", None)
            if upload is not None:
                try:
                    telemetry = read_uploaded_csv(upload)
                except LapValidationError as error:
                    st.error(f"⚠️ {error}")
        go_button = st.button("Identify circuit", type="primary", width="stretch", disabled=telemetry is None)
        if go_button and telemetry is not None:
            try:
                st.session_state["rc"] = {**run_prediction(telemetry), "known": known}
            except LapValidationError as error:
                st.session_state.pop("rc", None)
                st.error(f"⚠️ This lap cannot be analysed: {error}")
            except ValueError as error:
                st.session_state.pop("rc", None)
                st.error(f"⚠️ {error}")
    with right:
        if telemetry is not None:
            st.markdown(f"**Raw telemetry** — {len(telemetry)} readings · columns: "
                        f"{', '.join(map(str, telemetry.columns[:12]))}")
            st.dataframe(telemetry.head(200), width="stretch", height=250)
            st.caption("This is all the model will see (only Distance, Speed, RPM, Throttle, Brake and nGear are used). "
                       "The circuit label of a sample lap is kept outside the pipeline and is shown only after the "
                       "prediction.")
        else:
            st.markdown('<div class="panel" style="text-align:center;padding:60px 20px;color:#7D7E87">Choose a sample '
                        'lap or upload a CSV.</div>', unsafe_allow_html=True)

    result = st.session_state.get("rc")
    if result is None:
        st.markdown('<div class="panel" style="text-align:center;padding:30px 20px;color:#7D7E87">Press '
                    '<b style="color:#E10600">IDENTIFY CIRCUIT</b> to run steps 2–7.</div>', unsafe_allow_html=True)
    else:
        pred, top = result["prediction"], result["scores"].iloc[0]
        section("Step 2 · Processed fingerprint (validated, relative distance, 1000 points)")
        st.caption(f"{len(result['profile'])} profile points — the dotted line is the average fingerprint of the "
                   "predicted circuit (development laps), shown for comparison after the prediction.")
        r1, r2 = st.columns([1.5, 1], gap="large")
        with r1:
            chart(telemetry_figure(result["profile"], reference=pred, height=520))
        with r2:
            chart(lap_replay_figure(pred, result["profile"], title=f"Lap replay · {pred}"))
            st.caption("Press ▶ to replay the lap. The outline is the predicted circuit (display only); the colours "
                       "are this lap's own speed at the same relative distance.")
        section("Step 3 · Feature vector (273 numbers, exactly as in training)")
        fv = result["features"].T.reset_index()
        fv.columns = ["feature", "value"]
        st.dataframe(fv, width="stretch", hide_index=True, height=220)
        section("Step 4 · Run the locked model → scores")
        c1, c2 = st.columns([1, 1.1])
        with c1:
            st.markdown(f'<div class="verdict"><div class="label">Predicted circuit</div>'
                        f'<div class="name">{pred.upper()}</div>'
                        f'<div class="score">model score {top:.2f} · runner-up {result["scores"].index[1]} '
                        f'{result["scores"].iloc[1]:.2f}</div></div>', unsafe_allow_html=True)
            chart(score_bar(result["scores"]))
            st.markdown('<span class="note">Scores are the share of the Random Forest\'s trees voting for each '
                        'circuit. They sum to 1 but are <b>not calibrated probabilities</b>.</span>',
                        unsafe_allow_html=True)
        with c2:
            chart(outline_figure(pred, result["segments"], height=360,
                                 title="Where the evidence came from (SHAP by segment)"))
        section("Step 5 · Local explanation")
        e1, e2 = st.columns([1.4, 1], gap="large")
        with e1:
            chart(explanation_figure(result["explanation"], pred))
        with e2:
            st.markdown(explanation_sentences(result["explanation"], pred))
            st.caption("SHAP shows how the model used each feature for this lap — not physical causation.")
        section("Step 6 · Reveal")
        if result["known"]:
            ok = result["known"] == pred
            st.markdown(f'<div class="panel">Recorded circuit of this sample lap: <b>{result["known"]}</b> — '
                        + ('<span class="ok">✔ matches the prediction</span>' if ok else
                           '<span class="bad">✖ does not match the prediction</span>') + "</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="panel">Uploaded lap — no recorded circuit to compare with. The model always '
                        'answers with one of its six circuits, even for a lap from another circuit: a real 2024 '
                        'Austrian GP qualifying lap is classified as Silverstone with score 0.46 (the lowest top '
                        'score on the 620 real 2025 test laps was 0.90). A low score can be a hint, but it is not a '
                        'tested detector of unsupported circuits.</div>', unsafe_allow_html=True)

with blind:
    st.markdown("A real 2025 lap with its identity hidden. Study the trace, make your guess, let TRACK DNA identify it "
                "— then reveal the truth.")
    mystery_order = samples.sample(frac=1, random_state=7).reset_index(drop=True)
    b1, b2 = st.columns([1, 2], gap="large")
    with b1:
        m = st.selectbox("Mystery lap", mystery_order.index, format_func=lambda i: f"MYSTERY LAP #{i + 1:02d}")
        if st.session_state.get("bc_lap") != m:
            st.session_state.update(bc_lap=m, bc_stage=0)
        guess = st.selectbox("Your guess", ["(no guess)"] + CIRCUITS)
        mystery = mystery_order.loc[m]
        mystery_tel = pd.read_csv(SAMPLES / mystery["file"])
        if st.button("Ask TRACK DNA", width="stretch"):
            st.session_state["bc_stage"] = 1
            st.session_state["bc_result"] = run_prediction(mystery_tel)
        if st.session_state.get("bc_stage", 0) >= 1 and st.button("Reveal the circuit", type="primary",
                                                                  width="stretch"):
            if st.session_state["bc_stage"] == 1:
                board = st.session_state.setdefault("board", {"rounds": 0, "you": 0, "model": 0})
                board["rounds"] += 1
                board["you"] += int(guess == mystery["Circuit"])
                board["model"] += int(st.session_state["bc_result"]["prediction"] == mystery["Circuit"])
            st.session_state["bc_stage"] = 2
        board = st.session_state.get("board", {"rounds": 0, "you": 0, "model": 0})
        st.markdown(f'<div class="panel">Scoreboard · rounds {board["rounds"]} · <b>you {board["you"]}</b> · '
                    f'<b style="color:#E10600">TRACK DNA {board["model"]}</b></div>', unsafe_allow_html=True)
    with b2:
        stage = st.session_state.get("bc_stage", 0)
        lap_profile = st.session_state["bc_result"]["profile"] if stage >= 1 else profile_of(mystery_tel)
        fig = go.Figure(go.Scatter(x=lap_profile["RelativeDistance"], y=lap_profile["Speed"],
                                   line=dict(color=RED, width=2), fill="tozeroy", fillcolor="rgba(225,6,0,.08)"))
        plot_style(fig, height=260, title="Mystery lap — speed trace",
                   xaxis=dict(tickformat=".0%", title="lap distance"), yaxis=dict(title="km/h"))
        chart(fig)
        if stage >= 1:
            res = st.session_state["bc_result"]
            st.markdown(f"**TRACK DNA says:** {res['prediction']} (score {res['scores'].iloc[0]:.2f}; "
                        f"runner-up {res['scores'].index[1]} {res['scores'].iloc[1]:.2f})")
        if stage == 2:
            truth = mystery["Circuit"]
            start_lights()
            you = ("—" if guess == "(no guess)" else
                   ('<span class="ok">correct</span>' if guess == truth else '<span class="bad">wrong</span>'))
            model_ok = st.session_state["bc_result"]["prediction"] == truth
            st.markdown(f'<div class="verdict"><div class="label">Revealed</div><div class="name">{truth.upper()}</div>'
                        f'<div class="score">{mystery["Season"]} {mystery["Session"]} · {mystery["Driver"]} '
                        f'({mystery["Team"]}) · you: {you} · TRACK DNA: '
                        f'{"<span class=ok>correct</span>" if model_ok else "<span class=bad>wrong</span>"}</div></div>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="lapcard" style="max-width:300px">{lap_svg(truth, 260)}<div class="s">{truth} · '
                        f'lap replay</div></div>', unsafe_allow_html=True)
st.caption("The 24 sample laps are recorded Formula 1 laps from the 2025 season (data/samples/), already part of the "
           "reported test evaluation. Each one was compared value by value with the original TracingInsights archive "
           "file and matched (src/verify_provenance.py → results/provenance/published_telemetry_provenance.csv). "
           "The demo only re-runs the locked model on them; nothing is retrained or re-evaluated.")
