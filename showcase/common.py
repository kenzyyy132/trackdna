"""
TRACK DNA application - shared styling, data loading and chart helpers.

Everything shown in the application comes from real project outputs:
  models/track_dna_model.joblib        the locked, saved pipeline (created by notebooks/TRACK_DNA.ipynb)
  results/*.csv / *.json / figures/     results saved by the main notebook
  results/academic_review/*.csv          development-only evidence (academic appendix + review script)
  results/showcase/*                     small development-only data tables (src/build_showcase_data.py)
  data/samples/*.csv                     real 2025 test laps for the demo (never used for training)
Predictions use src/predict.py -> src/features.py, the SAME code used to build the training data.
Nothing here trains, tunes or re-evaluates a model.
"""

import ast
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from features import LapValidationError, feature_names, resample_lap, validate_lap  # noqa: E402
from predict import explain_lap, load_artifact, make_explainer, predict_lap, segment_importance  # noqa: E402

RESULTS, SAMPLES, ASSETS = ROOT / "results", ROOT / "data" / "samples", ROOT / "assets"
REVIEW, SHOWCASE, FIGURES = RESULTS / "academic_review", RESULTS / "showcase", RESULTS / "figures"
CIRCUITS = ["Bahrain", "Monaco", "Monza", "Silverstone", "Spa-Francorchamps", "Suzuka"]
COLORS = dict(zip(CIRCUITS, ["#E10600", "#FFB800", "#3D8BFF", "#00D2BE", "#B36BFF", "#D0D0D8"]))
MODEL_COLORS = {"KNN": "#3D8BFF", "Decision Tree": "#FFB800", "Random Forest": "#E10600",
                "Logistic Regression": "#00D2BE", "SVM (RBF)": "#B36BFF", "SVM (linear)": "#9A9BA3"}
RED, GREY, MUTED = "#E10600", "#4A4B55", "#9A9BA3"
SIGNALS = {"Speed": "Speed (km/h)", "Throttle": "Throttle (%)", "Brake": "Brake (on share)",
           "nGear": "Gear", "RPM": "RPM (1/min)"}
NB = "notebooks/TRACK_DNA.ipynb"
APX = "notebooks/TRACK_DNA_Academic_Appendix.ipynb"

# ============================================================================ styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@300;400;600;700;900&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea {
    font-family: 'Titillium Web', 'Segoe UI', sans-serif !important; }
.stApp { background: radial-gradient(1200px 500px at 85% -10%, rgba(225,6,0,.10), transparent 60%), #0E0E12; }
.block-container { padding-top: 2.0rem; max-width: 1400px; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #101116; border-right: 1px solid #24252C; }
[data-testid="stSidebarNav"] span { letter-spacing: .02em; }
h1, h2, h3, h4 { font-weight: 700 !important; letter-spacing: .01em; }
.brand { display:flex; align-items:center; justify-content:space-between; padding: 4px 0 12px 0;
         border-bottom: 1px solid #24252C; margin-bottom: 12px; }
.wordmark { font-size: 2.1rem; font-weight: 900; font-style: italic; letter-spacing: .04em; color:#F5F5F7; line-height:1; }
.wordmark span { color: #E10600; }
.tagline { color:#9A9BA3; font-size: .9rem; letter-spacing:.18em; text-transform:uppercase; }
.stripe { height: 4px; width: 120px; margin-top: 6px;
          background: repeating-linear-gradient(90deg, #E10600 0 18px, transparent 18px 24px); }
.pill { display:inline-block; padding: 3px 10px; border: 1px solid #2E2F37; border-radius: 999px;
        color:#C9CAD1; font-size:.75rem; letter-spacing:.08em; text-transform:uppercase; margin: 2px 0 2px 6px; }
.kpi { background: linear-gradient(180deg, #17181D, #131418); border: 1px solid #24252C; border-top: 3px solid #E10600;
       border-radius: 6px; padding: 14px 16px; height: 100%; }
.kpi .label { color:#9A9BA3; font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; }
.kpi .value { color:#F5F5F7; font-size: clamp(1.15rem, 1.7vw, 1.85rem); white-space: nowrap; font-weight: 700; line-height:1.15; font-variant-numeric: tabular-nums; }
.kpi .sub { color:#7D7E87; font-size:.78rem; }
.panel { background:#15161B; border:1px solid #24252C; border-radius:6px; padding: 16px 18px; }
.section { font-size:.8rem; letter-spacing:.22em; text-transform:uppercase; color:#E10600; font-weight:700;
           margin: 20px 0 6px 0; }
.chapter { font-size:.78rem; letter-spacing:.28em; text-transform:uppercase; color:#9A9BA3; margin-bottom:-6px; }
.verdict { background: linear-gradient(110deg, #1A0606 0%, #17181D 55%); border:1px solid #3A1414;
           border-left: 6px solid #E10600; border-radius:6px; padding: 16px 20px; }
.verdict .label { color:#C98A88; font-size:.75rem; letter-spacing:.2em; text-transform:uppercase; }
.verdict .name { font-size: 2.5rem; font-weight: 900; font-style: italic; color:#FFFFFF; line-height:1.05; }
.verdict .score { color:#C9CAD1; font-size: 1rem; }
.ok { color:#00D2BE; font-weight:700; } .bad { color:#FF5A4E; font-weight:700; }
.note { color:#8C8D96; font-size:.85rem; }
.lead { font-size: 1.12rem; color:#D8D9DF; line-height:1.55; }
.qa { display:grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin: 6px 0 10px 0; }
.qa div { background:#15161B; border:1px solid #24252C; border-radius:6px; padding: 10px 12px; font-size:.88rem;
          color:#C9CAD1; line-height:1.4; }
.qa b { display:block; color:#E10600; font-size:.7rem; letter-spacing:.18em; text-transform:uppercase; margin-bottom:4px; }
@media (max-width: 1100px) { .qa { grid-template-columns: 1fr 1fr; } }
.src { color:#7D7E87; font-size:.78rem; border-left: 2px solid #2E2F37; padding-left: 8px; margin: 4px 0 8px 0; }
.src code { color:#C9CAD1; }
.callout { border-left: 4px solid #FFB800; background:#17150E; border-radius:4px; padding: 10px 14px; color:#E6DCC2;
           font-size:.9rem; margin: 6px 0 10px 0; }
.callout.red { border-left-color:#E10600; background:#1A0B0B; color:#EBCFCD; }
.callout.teal { border-left-color:#00D2BE; background:#0B1716; color:#C8E9E5; }
.flow { display:flex; align-items:stretch; gap:0; margin: 8px 0 12px 0; flex-wrap: wrap; }
.flow .box { flex:1; min-width:150px; background:#15161B; border:1px solid #2A2B33; border-top: 3px solid #E10600;
             border-radius:6px; padding:10px 12px; font-size:.85rem; color:#C9CAD1; }
.flow .box b { color:#F5F5F7; display:block; font-size:.95rem; margin-bottom:3px; }
.flow .arrow { align-self:center; color:#E10600; font-size:1.5rem; padding: 0 6px; font-weight:900; }
.timeline { display:flex; gap:6px; margin: 8px 0 12px 0; }
.timeline .season { flex:1; border-radius:6px; padding: 12px; text-align:center; font-weight:700; }
.timeline .season small { display:block; font-weight:400; font-size:.8rem; opacity:.85; }
.story { font-size:1.08rem; line-height:1.65; color:#D8D9DF; }
.hero { font-size: 2.6rem; font-weight: 900; font-style: italic; line-height:1.05; color:#FFFFFF; }
.hero span { color:#E10600; }
.question { font-size: 1.5rem; font-weight: 700; font-style: italic; color:#FFFFFF; border-left: 5px solid #E10600;
            padding: 6px 0 6px 16px; margin: 12px 0; }
.member { background:#15161B; border:1px solid #24252C; border-radius:8px; padding:12px; text-align:center; }
.placeholder { border: 2px dashed #3A3B44; border-radius: 8px; padding: 40px 10px; color:#7D7E87; text-align:center;
               font-size:.85rem; }
.step { background:#15161B; border:1px solid #24252C; border-radius:6px; padding:10px 12px; height:100%; }
.step .n { color:#E10600; font-weight:900; font-size:1.3rem; font-style:italic; }
.step .t { color:#F5F5F7; font-weight:700; }
.step .d { color:#9A9BA3; font-size:.82rem; }
.imgbox img { width:100%; border-radius:6px; border:1px solid #24252C; object-fit: cover; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid #24252C; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] { background:#15161B; border-radius: 4px 4px 0 0; padding: 8px 16px;
    letter-spacing:.1em; text-transform: uppercase; font-weight:600; font-size:.8rem; }
.stTabs [aria-selected="true"] { background:#E10600 !important; color:white !important; }
.stTabs [data-baseweb="tab-highlight"] { background: transparent; }
div.stButton > button[kind="primary"] { font-weight:700; letter-spacing:.14em; text-transform:uppercase;
    border-radius:4px; padding: .6rem 1rem; }
[data-testid="stDataFrame"] { border:1px solid #24252C; border-radius:6px; }
[data-testid="stExpander"] { border:1px solid #24252C; border-radius:6px; }
/* ---------------------------------------------------------------- animations (pure CSS, no libraries) */
@keyframes fadeUp { from { opacity:0; transform: translateY(14px); } to { opacity:1; transform:none; } }
@keyframes slideIn { from { opacity:0; transform: translateX(-24px); } to { opacity:1; transform:none; } }
@keyframes stripeRun { from { background-position: 0 0; } to { background-position: 48px 0; } }
@keyframes shimmer { 0% { background-position: -200% 0; } 100% { background-position: 200% 0; } }
@keyframes pulseRed { 0%,100% { box-shadow: 0 0 0 0 rgba(225,6,0,.0); } 50% { box-shadow: 0 0 22px 2px rgba(225,6,0,.35); } }
@keyframes arrowPulse { 0%,100% { opacity:.45; transform: translateX(0); } 50% { opacity:1; transform: translateX(4px); } }
@keyframes lightsOn { 0% { background:#2A0A08; box-shadow:none; } 100% { background:#E10600; box-shadow:0 0 14px #E10600; } }
.stripe { background-size: 48px 4px; animation: stripeRun 1.2s linear infinite; }
.hero { animation: slideIn .7s ease-out both; }
.hero span { background: linear-gradient(90deg, #E10600 0%, #FF6A5F 45%, #E10600 55%, #B00500 100%);
             background-size: 200% 100%; -webkit-background-clip: text; background-clip: text; color: transparent;
             animation: shimmer 5s linear infinite; }
.kpi, .qa div, .step, .member, .flow .box, .timeline .season { animation: fadeUp .55s ease-out both; }
.qa div:nth-child(2), .flow .box:nth-of-type(2) { animation-delay: .08s; }
.qa div:nth-child(3), .flow .box:nth-of-type(3) { animation-delay: .16s; }
.qa div:nth-child(4), .flow .box:nth-of-type(4) { animation-delay: .24s; }
.qa div:nth-child(5), .flow .box:nth-of-type(5) { animation-delay: .32s; }
.flow .box:nth-of-type(6) { animation-delay: .40s; }
.timeline .season:nth-child(2) { animation-delay: .12s; } .timeline .season:nth-child(3) { animation-delay: .24s; }
.timeline .season:nth-child(4) { animation-delay: .36s; }
.flow .arrow { animation: arrowPulse 1.4s ease-in-out infinite; }
.kpi, .step, .member, .imgbox img { transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease; }
.kpi:hover, .step:hover, .member:hover { transform: translateY(-3px); border-color:#3A3B44;
                                         box-shadow: 0 8px 22px rgba(0,0,0,.35); }
.imgbox img:hover { transform: scale(1.015); }
.verdict { animation: slideIn .5s ease-out both, pulseRed 2.4s ease-in-out .6s 2; }
.question { animation: fadeUp .7s ease-out .2s both; }
.lights { display:flex; gap:10px; margin: 6px 0 4px 0; }
.lights span { width:22px; height:22px; border-radius:50%; background:#2A0A08; border:2px solid #3A1414;
               animation: lightsOn .25s ease-in forwards; }
.lights span:nth-child(1) { animation-delay: .3s; } .lights span:nth-child(2) { animation-delay: .7s; }
.lights span:nth-child(3) { animation-delay: 1.1s; } .lights span:nth-child(4) { animation-delay: 1.5s; }
.lights span:nth-child(5) { animation-delay: 1.9s; }
.laps { display:grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.lapcard { background:#121317; border:1px solid #24252C; border-radius:8px; padding:8px 8px 4px 8px; text-align:center;
           animation: fadeUp .6s ease-out both; }
.lapcard .t { color:#C9CAD1; font-size:.78rem; letter-spacing:.12em; text-transform:uppercase; }
.lapcard .s { color:#7D7E87; font-size:.7rem; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def plot_style(fig, height=360, **layout):
    """Consistent dark telemetry style for every Plotly chart."""
    style = dict(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                 plot_bgcolor="#121317", font=dict(family="Titillium Web, Segoe UI", color="#D8D9DF"),
                 margin=dict(l=10, r=10, t=60, b=10), title_x=0, title_y=0.98, title_yanchor="top",
                 legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1))
    fig.update_layout(**{**style, **layout})  # chart-specific settings override the defaults
    fig.update_xaxes(gridcolor="#24252C", zerolinecolor="#24252C")
    fig.update_yaxes(gridcolor="#24252C", zerolinecolor="#24252C")
    return fig


def chart(fig, **kwargs):
    st.plotly_chart(fig, width="stretch", **kwargs)


def kpi(label, value, sub=""):
    long = ' style="white-space:normal;font-size:clamp(1rem,1.3vw,1.3rem)"' if len(str(value)) > 9 else ""
    st.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value"{long}>{value}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def kpis(items):
    for col, item in zip(st.columns(len(items)), items):
        with col:
            kpi(*item)


def section(title):
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)


def page_title(chapter, title, lead=None):
    st.markdown(f'<div class="chapter">{chapter}</div>', unsafe_allow_html=True)
    st.markdown(f"## {title}")
    if lead:
        st.markdown(f'<div class="lead">{lead}</div>', unsafe_allow_html=True)


def qa(what, why, how, result, learned):
    """The five questions every academic section answers."""
    st.markdown(f'<div class="qa"><div><b>What is it?</b>{what}</div><div><b>Why did we need it?</b>{why}</div>'
                f'<div><b>How did we implement it?</b>{how}</div><div><b>Actual result</b>{result}</div>'
                f'<div><b>What did we learn?</b>{learned}</div></div>', unsafe_allow_html=True)


def evidence(nb=None, appendix=None, files=None, code=None):
    """Link a displayed result to its source implementation (the GUI complements the notebooks)."""
    parts = []
    if nb:
        parts.append(f"Main notebook <code>{NB}</code> §{nb}")
    if appendix:
        parts.append(f"Academic appendix <code>{APX}</code> §{appendix}")
    if code:
        parts.append(f"code <code>{code}</code>")
    if files:
        parts.append("saved evidence " + ", ".join(f"<code>{f}</code>" for f in np.atleast_1d(files)))
    st.markdown(f'<div class="src">Source: {" · ".join(parts)}</div>', unsafe_allow_html=True)


def callout(text, kind=""):
    st.markdown(f'<div class="callout {kind}">{text}</div>', unsafe_allow_html=True)


def flow(steps):
    """Horizontal box-and-arrow diagram: steps = [(title, text), ...]."""
    html = []
    for i, (title, text) in enumerate(steps):
        if i:
            html.append('<div class="arrow">→</div>')
        html.append(f'<div class="box"><b>{title}</b>{text}</div>')
    st.markdown(f'<div class="flow">{"".join(html)}</div>', unsafe_allow_html=True)


def notebook_figure(name, caption):
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=f"{caption} — saved notebook figure results/figures/{name}",
                 width="stretch")
    else:
        st.info(f"Figure {name} not found — execute the notebook first.")


def image_html(path, height=260):
    """Show a local image with a fixed height (object-fit: cover) without modifying the file."""
    data = base64.b64encode(Path(path).read_bytes()).decode()
    mime = "image/svg+xml" if str(path).endswith(".svg") else "image/jpeg"
    fit = "contain" if mime == "image/svg+xml" else "cover"
    bg = "background:#F2F2F4;" if mime == "image/svg+xml" else ""
    st.markdown(f'<div class="imgbox"><img src="data:{mime};base64,{data}" style="height:{height}px;'
                f'object-fit:{fit};{bg}"/></div>', unsafe_allow_html=True)


def table(frame, height=None, **kwargs):
    st.dataframe(frame, width="stretch", height=height, **kwargs)


# ============================================================================ loading (cached)
@st.cache_resource(show_spinner="Loading the locked TRACK DNA model ...")
def load_model():
    artifact = load_artifact()
    return artifact, make_explainer(artifact)


@st.cache_data(show_spinner=False)
def load_results():
    read = lambda name, **kw: pd.read_csv(RESULTS / name, **kw)  # noqa: E731
    return {
        "metrics": json.loads((RESULTS / "final_metrics.json").read_text()),
        "comparison": read("model_comparison.csv"),
        "features": read("feature_set_comparison.csv"),
        "stages": read("evaluation_stages.csv", index_col=0),
        "report": read("classification_report.csv", index_col=0),
        "confusion": read("confusion_matrix.csv", index_col=0),
        "robustness": read("robustness.csv"),
        "baselines": read("baselines.csv"),
        "predictions": read("test_predictions.csv"),
        "shap": read("shap_global.csv"),
        "shap_segments": read("shap_segment_by_circuit.csv", index_col=0),
        "profiles": read("circuit_profiles.csv"),
        "stats": read("circuit_statistics.csv", index_col=0),
        "outlines": pd.read_csv(ASSETS / "circuit_outlines.csv"),
        "samples": pd.read_csv(SAMPLES / "samples_index.csv"),
    }


@st.cache_data(show_spinner=False)
def load_review():
    """Development-only evidence: academic appendix + review script (results/academic_review)."""
    out = {p.stem: pd.read_csv(p) for p in REVIEW.glob("*.csv")}
    out["threshold_case"] = json.loads((REVIEW / "appendix_threshold_case.json").read_text())
    return out


@st.cache_data(show_spinner=False)
def load_showcase():
    out = {p.stem: pd.read_csv(p) for p in SHOWCASE.glob("*.csv")}
    out["overview"] = json.loads((SHOWCASE / "overview.json").read_text())
    return out


@st.cache_data(show_spinner="Reading the development feature table ...")
def load_dev_features():
    """Processed ML table, development seasons 2022-2024 only (rows of 2025 are discarded while reading)."""
    chunks = [c[c["Season"] <= 2024] for c in pd.read_csv(ROOT / "data" / "processed" / "lap_features.csv.gz",
                                                          chunksize=500)]
    dev = pd.concat(chunks, ignore_index=True)
    assert dev["Season"].max() <= 2024
    return dev


@st.cache_data(show_spinner=False)
def example_lap(circuit):
    """Raw telemetry of the development example lap of one circuit (results/showcase/example_laps*.csv)."""
    ex = load_showcase()["example_laps"]
    lap_id = ex.loc[ex["Circuit"] == circuit, "LapId"].iloc[0]
    raw = load_showcase()["example_laps_raw_telemetry"]
    return ex[ex["Circuit"] == circuit].iloc[0], raw[raw["LapId"] == lap_id].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def team_info():
    path = ASSETS / "team" / "team.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def model():
    try:
        return load_model()
    except FileNotFoundError as error:
        st.error(f"Model not found ({error.filename}). Run the notebook `{NB}` first (see README).")
        st.stop()


def parse_params(text):
    try:
        return {k.replace("model__", ""): v for k, v in ast.literal_eval(text).items()}
    except (ValueError, SyntaxError):
        return {}


# ============================================================================ feature descriptions
STAT_TEXT = {
    "speed_mean": ("average lap speed", "km/h"), "speed_max": ("top speed", "km/h"),
    "speed_min": ("slowest corner speed", "km/h"), "speed_median": ("median speed", "km/h"),
    "speed_std": ("speed variation", "km/h"), "speed_range": ("speed range (max-min)", "km/h"),
    "rpm_mean": ("average RPM", "rpm"), "rpm_std": ("RPM variation", "rpm"),
    "throttle_mean": ("average throttle", "%"), "full_throttle_pct": ("full-throttle share", "% of lap"),
    "braking_pct": ("braking share", "% of lap"), "gear_changes": ("number of gear changes", ""),
    "gear_mean": ("average gear", ""), "high_speed_pct": ("share above 250 km/h", "% of lap"),
    "low_speed_pct": ("share below 120 km/h", "% of lap"),
}
SEG_TEXT = {"mean_speed": ("average speed", "km/h"), "mean_rpm": ("average RPM", "rpm"),
            "mean_throttle": ("average throttle", "%"), "braking_pct": ("braking share", "%"),
            "mean_gear": ("average gear", "")}
N_SEG = 50


def describe(feature):
    """Human-readable name + unit of a feature."""
    if feature.startswith("segment_"):
        seg = int(feature[8:10])
        what, unit = SEG_TEXT[feature[11:]]
        return f"{what} at {(seg - 1) / N_SEG:.0%}–{seg / N_SEG:.0%} of the lap", unit
    if feature.startswith("gear_") and feature.endswith("_pct"):
        return f"share of lap in gear {feature[5]}", "% of lap"
    return STAT_TEXT.get(feature, (feature, ""))


STAT_FORMULA = {
    "speed_mean": ("Speed", "mean of the 1000 resampled Speed values", "overall circuit speed (Monza fast, Monaco slow)"),
    "speed_median": ("Speed", "median of the 1000 resampled Speed values", "typical speed, robust to the slowest corners"),
    "speed_max": ("Speed", "maximum resampled Speed", "length of the longest straight"),
    "speed_min": ("Speed", "minimum resampled Speed", "the slowest corner (hairpin)"),
    "speed_std": ("Speed", "standard deviation of resampled Speed (pandas, ddof = 1)", "stop-and-go vs flowing lap"),
    "speed_range": ("Speed", "speed_max − speed_min", "difference between straights and slowest corner"),
    "rpm_mean": ("RPM", "mean of resampled RPM", "engine-load pattern"),
    "rpm_std": ("RPM", "standard deviation of resampled RPM", "how much the engine speed varies"),
    "throttle_mean": ("Throttle", "mean of resampled Throttle", "how much of the lap is spent accelerating"),
    "full_throttle_pct": ("Throttle", "100 × share of points with Throttle ≥ 98 %", "'power circuit' indicator"),
    "braking_pct": ("Brake", "100 × share of points with Brake ≥ 0.5", "number and length of braking zones"),
    "gear_changes": ("nGear", "number of points where the rounded gear differs from the previous point",
                     "how twisty the lap is"),
    "gear_mean": ("nGear", "mean of the rounded gear", "corner-speed mix"),
    "high_speed_pct": ("Speed", "100 × share of points with Speed ≥ 250 km/h", "share of fast sections"),
    "low_speed_pct": ("Speed", "100 × share of points with Speed < 120 km/h", "share of slow corners"),
}
SEG_FORMULA = {
    "mean_speed": ("Speed", "km/h", "mean of the 20 resampled Speed values inside the segment",
                   "where the car is fast or slow"),
    "mean_rpm": ("RPM", "1/min", "mean of the 20 resampled RPM values inside the segment", "engine load at this position"),
    "mean_throttle": ("Throttle", "%", "mean of the 20 resampled Throttle values inside the segment",
                      "where the driver accelerates"),
    "braking_pct": ("Brake", "%", "100 × mean of the 20 resampled (linearly interpolated 0/1) Brake values",
                    "where the braking zones are"),
    "mean_gear": ("nGear", "gear", "mean of the 20 resampled (interpolated, not rounded) nGear values",
                  "corner type at this position"),
}


@st.cache_data(show_spinner=False)
def feature_catalog():
    """All 273 model inputs, read from src/features.feature_names() and described from its source code."""
    rows = []
    for name in feature_names({"feature_set": "combined", "n_segments": N_SEG}):
        if name.startswith("segment_"):
            seg, kind = int(name[8:10]), name[11:]
            signal, unit, formula, why = SEG_FORMULA[kind]
            rows.append({"feature": name, "group": "Circuit DNA segment", "signal": signal, "segment": seg,
                         "meaning": describe(name)[0], "computation": formula, "unit": unit,
                         "covers": f"{(seg - 1) / N_SEG:.0%}–{seg / N_SEG:.0%} of the lap (profile points "
                                   f"{(seg - 1) * 20 + 1}–{seg * 20})",
                         "why useful": why, "implemented in": "src/features.py · segment_features()"})
        else:
            if name.startswith("gear_") and name.endswith("_pct"):
                signal, formula, why = "nGear", f"100 × share of points whose rounded gear = {name[5]}", \
                    "corner-speed mix of the lap"
            else:
                signal, formula, why = STAT_FORMULA[name]
            rows.append({"feature": name, "group": "Whole-lap statistic", "signal": signal, "segment": 0,
                         "meaning": describe(name)[0], "computation": formula, "unit": describe(name)[1] or "–",
                         "covers": "whole lap (1000 profile points)", "why useful": why,
                         "implemented in": "src/features.py · statistical_features()"})
    cat = pd.DataFrame(rows)
    cat["signal"] = cat["signal"].replace({"nGear": "Gear"})
    return cat


# ============================================================================ charts and prediction helpers
def score_bar(scores, truth=None):
    scores = scores.sort_values()
    colors = [RED if i == len(scores) - 1 else GREY for i in range(len(scores))]
    fig = go.Figure(go.Bar(x=scores.values, y=scores.index, orientation="h", marker_color=colors,
                           text=[f"{v:.2f}" for v in scores.values], textposition="outside"))
    plot_style(fig, height=270, title="Model score per circuit", xaxis=dict(range=[0, 1.12], title="model score"))
    return fig


def outline_figure(circuit, importance=None, height=330, title=None):
    """Circuit drawn from real position data; optionally coloured by segment importance."""
    o = load_results()["outlines"]
    o = o[o["Circuit"] == circuit]
    fig = go.Figure(go.Scatter(x=o["X"], y=o["Y"], mode="lines", line=dict(color="#2C2D35", width=12),
                               hoverinfo="skip", showlegend=False))
    if importance is not None:
        seg = np.clip((o["RelativeDistance"] * N_SEG).astype(int) + 1, 1, N_SEG)
        values = importance.reindex(seg).to_numpy()
        fig.add_trace(go.Scatter(x=o["X"], y=o["Y"], mode="markers", showlegend=False,
                                 marker=dict(size=7, color=values, colorscale=[[0, "#3A3B44"], [0.4, "#7A1410"], [1, "#FF2A1F"]],
                                             colorbar=dict(title="evidence", thickness=10)),
                                 text=[f"{r:.0%} of lap" for r in o["RelativeDistance"]], hoverinfo="text"))
    else:
        fig.add_trace(go.Scatter(x=o["X"], y=o["Y"], mode="lines", line=dict(color=COLORS[circuit], width=3),
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[o["X"].iloc[0]], y=[o["Y"].iloc[0]], mode="markers", showlegend=False,
                             marker=dict(symbol="square", size=11, color="white", line=dict(color="black", width=2)),
                             hovertext="start / finish", hoverinfo="text"))
    plot_style(fig, height=height, title=title or circuit, margin=dict(l=0, r=0, t=40, b=0))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return fig


def telemetry_figure(profile, reference=None, name="this lap", height=560):
    """Speed, throttle, brake and gear along the lap (optionally vs a circuit's average fingerprint)."""
    rows = ["Speed", "Throttle", "Brake", "nGear"]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.4, 0.22, 0.16, 0.22], subplot_titles=[SIGNALS[r] for r in rows])
    for i, signal in enumerate(rows, start=1):
        if reference is not None:
            ref = load_results()["profiles"]
            ref = ref[ref["Circuit"] == reference]
            fig.add_trace(go.Scatter(x=ref["RelativeDistance"], y=ref[f"{signal}_mean"], name=f"average {reference}",
                                     line=dict(color=MUTED, width=1.4, dash="dot"), showlegend=(i == 1)), row=i, col=1)
        fig.add_trace(go.Scatter(x=profile["RelativeDistance"], y=profile[signal], name=name,
                                 line=dict(color=RED, width=1.8), showlegend=(i == 1)), row=i, col=1)
    plot_style(fig, height=height)
    for annotation in fig.layout.annotations:  # subplot titles: small, top-left, above the trace
        annotation.update(x=0, xanchor="left", font=dict(size=12, color=MUTED))
    fig.update_xaxes(title_text="relative lap distance (0 = start line, 1 = finish)", row=4, col=1, tickformat=".0%")
    return fig


def explanation_figure(table, circuit, top=10):
    t = table.head(top).iloc[::-1]
    labels = [describe(f)[0] for f in t["feature"]]
    fig = go.Figure(go.Bar(x=t["shap"], y=labels, orientation="h",
                           marker_color=[RED if v > 0 else "#5B6170" for v in t["shap"]],
                           customdata=np.c_[t["value"], t["feature"]],
                           hovertemplate="%{customdata[1]}<br>%{y}<br>value: %{customdata[0]:.1f}<br>SHAP: %{x:.4f}"))
    plot_style(fig, height=400, title=f"Why {circuit}? Top {top} SHAP contributions",
               xaxis=dict(title="SHAP value (effect on this circuit's score)"))
    return fig


def explanation_sentences(table, circuit, n=4):
    lines = []
    for _, row in table.head(n).iterrows():
        text, unit = describe(row["feature"])
        direction = "supports" if row["shap"] > 0 else "argues against"
        lines.append(f"- **{text.capitalize()}** = {row['value']:.1f} {unit} → {direction} **{circuit}** "
                     f"({row['shap']:+.3f})")
    return "\n".join(lines)


def read_uploaded_csv(upload):
    try:
        frame = pd.read_csv(upload)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        raise LapValidationError(f"The file could not be read as a CSV table ({type(error).__name__}).")
    return frame


def run_prediction(telemetry):
    """Predict + explain with the locked model. Returns a dict or raises LapValidationError / ValueError."""
    artifact, explainer = model()
    result = predict_lap(telemetry, artifact)
    table = explain_lap(result["features"], artifact, explainer, result["prediction"])
    result["explanation"] = table
    result["segments"] = segment_importance(table, N_SEG)
    return result


def sample_label(row):
    return f"{row['file'].replace('.csv', '').replace('lap_', 'Sample ')} · {row['Circuit']} · " \
           f"{row['Season']} {row['Session']} · {row['Driver']} ({row['Team']})"


def hex_rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def profile_of(raw):
    """Validated + resampled profile (exactly the shared feature code)."""
    return resample_lap(validate_lap(raw))


# ============================================================================ official circuit facts
# Facts quoted from the official Formula 1 2025 event pages (retrieved 2026-12-06). Location details that
# the official pages do not state are taken from the Wikimedia Commons file descriptions of the photos.
F1_URL = "https://www.formula1.com/en/racing/2025/"
CIRCUIT_INFO = {
    "Bahrain": dict(slug="bahrain", event="Formula 1 Gulf Air Bahrain Grand Prix 2025",
                    official="Bahrain International Circuit", country="Bahrain",
                    location="Sakhir, Bahrain (Commons photo description)", length=5.412, laps=57,
                    distance=308.238, first=2004, record="1:31.447 — Pedro de la Rosa (2005)",
                    quote="the technical, 5.4km track designed by Hermann Tilke",
                    photo_date="2 November 2017"),
    "Monaco": dict(slug="monaco", event="Formula 1 TAG Heuer Grand Prix de Monaco 2025",
                   official="Circuit de Monaco", country="Monaco",
                   location="streets of Monte Carlo and La Condamine around the harbour (Commons photo description)",
                   length=3.337, laps=78, distance=260.286, first=1950, record="1:12.909 — Lewis Hamilton (2021)",
                   quote="Incredibly narrow and totally iconic.", photo_date="1 April 2018"),
    "Monza": dict(slug="italy", event="Formula 1 Pirelli Gran Premio d'Italia 2025",
                  official="Autodromo Nazionale Monza", country="Italy",
                  location="just to the north east of Milan (official page)", length=5.793, laps=53,
                  distance=306.72, first=1950, record="1:20.901 — Lando Norris (2025)",
                  quote="Cars are on full throttle for 80% of the lap, and hit their Vmax on the circuit's 1.1km "
                        "start/finish straight.", photo_date="22 April 2018"),
    "Silverstone": dict(slug="great-britain", event="Formula 1 Qatar Airways British Grand Prix 2025",
                        official="Silverstone Circuit", country="United Kingdom",
                        location="Northamptonshire, England (official page / Commons description)", length=5.891,
                        laps=52, distance=306.198, first=1950, record="1:27.097 — Max Verstappen (2020)",
                        quote="one of the fastest tracks on the F1 calendar", photo_date="2 July 2018"),
    "Spa-Francorchamps": dict(slug="belgium", event="Formula 1 Moët & Chandon Belgian Grand Prix 2025",
                              official="Circuit de Spa-Francorchamps", country="Belgium",
                              location="Stavelot, in the Ardennes region (official page / Commons description)",
                              length=7.004, laps=44, distance=308.052, first=1950,
                              record="1:44.701 — Sergio Perez (2024)",
                              quote="its mix of long straights and challenging fast corners", photo_date="22 April 2018"),
    "Suzuka": dict(slug="japan", event="Formula 1 Lenovo Japanese Grand Prix 2025", official="Suzuka Circuit",
                   country="Japan", location="Suzuka City, Mie Prefecture (Commons photo description)",
                   length=5.807, laps=53, distance=307.471, first=1987, record="1:30.965 — Kimi Antonelli (2025)",
                   quote="The high-speed track remains one of the ultimate driving challenges, with the snaking 'S' "
                         "Curves", photo_date="10 July 2018"),
}
LAYOUT_FILES = {"Bahrain": "2022_F1_CourseLayout_Bahrain.svg", "Monaco": "2022_F1_CourseLayout_Monaco.svg",
                "Monza": "2022_F1_CourseLayout_Italia.svg", "Silverstone": "2022_F1_CourseLayout_Britain.svg",
                "Spa-Francorchamps": "2022_F1_CourseLayout_Belgium.svg", "Suzuka": "2022_F1_CourseLayout_Japan.svg"}
PHOTO_FILES = {
    "Bahrain": "Bahrain_International_Circuit,_November_2,_2017_SkySat_(cropped).jpg",
    "Monaco": "Circuit_de_Monaco,_April_1,_2018_SkySat_(cropped).jpg",
    "Monza": "Autodromo_Nazionale_Monza,_April_22,_2018_SkySat_(cropped).jpg",
    "Silverstone": "Silverstone_Circuit,_July_2,_2018_SkySat_(cropped).jpg",
    "Spa-Francorchamps": "Circuit_de_Spa-Francorchamps,_April_22,_2018_SkySat_(cropped).jpg",
    "Suzuka": "Suzuka_International_Racing_Course,_July_10,_2018_SkySat_(cropped).jpg",
}
LAYOUT_LICENSE = {c: ("CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0") for c in CIRCUITS}
LAYOUT_LICENSE["Bahrain"] = ("CC BY-SA 3.0", "https://creativecommons.org/licenses/by-sa/3.0")


def credit_line(circuit, kind):
    if kind == "photo":
        return (f'Aerial photo: Planet Labs, Inc. (SkySat, {CIRCUIT_INFO[circuit]["photo_date"]}), '
                f'<a href="https://commons.wikimedia.org/wiki/File:{PHOTO_FILES[circuit]}">Wikimedia Commons</a>, '
                f'<a href="https://creativecommons.org/licenses/by-sa/4.0">CC BY-SA 4.0</a> — shown resized/cropped by CSS.')
    lic, url = LAYOUT_LICENSE[circuit]
    return (f'Layout map: ごひょううべこ, <a href="https://commons.wikimedia.org/wiki/File:{LAYOUT_FILES[circuit]}">'
            f'Wikimedia Commons</a>, <a href="{url}">{lic}</a>.')


# ============================================================================ navigation, team, story helpers
def goto(page, label, icon=None):
    """Link to another page of the showcase (page = file name in showcase/, e.g. 'p_cv.py')."""
    st.page_link(f"showcase/{page}", label=label, icon=icon)


def placeholder(text, value):
    return value if value else f'<span style="color:#7D7E87">[{text}]</span>'


@st.cache_data(show_spinner=False)
def lap_svg(circuit, size=210, speedup=10):
    """Animated lap replay as SVG (no JavaScript, no libraries).

    The track is drawn from the real position outline (assets/circuit_outlines.csv). A dot drives around it with the
    timing of the real development example lap of that circuit (results/showcase/example_laps*, 2023 qualifying):
    keyPoints/keyTimes map lap time to distance, so the dot slows down in corners. Played `speedup` times faster
    than real time. Display only - nothing here is used by the model.
    """
    o = load_results()["outlines"]
    o = o[o["Circuit"] == circuit]
    x, y = o["X"].to_numpy(float), o["Y"].to_numpy(float)
    span = max(x.max() - x.min(), y.max() - y.min())
    px = (x - x.min()) / span * (size - 20) + 10
    py = (y.max() - y) / span * (size - 20) + 10                      # SVG y axis points down
    path = "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in zip(px, py)) + " Z"
    seg = np.hypot(np.diff(np.r_[px, px[0]]), np.diff(np.r_[py, py[0]]))
    path_frac = np.r_[0, np.cumsum(seg)] / seg.sum()                    # position along the drawn path
    rel = np.r_[o["RelativeDistance"].to_numpy(float), 1.0]
    meta, raw = example_lap(circuit)
    t, d = raw["Time"].to_numpy(float), raw["Distance"].to_numpy(float)
    times = np.linspace(0, t.max(), 41)
    rel_at_t = np.clip(np.interp(times, t, d) / d.max(), 0, 1)
    points = np.maximum.accumulate(np.clip(np.interp(rel_at_t, rel, path_frac), 0, 1))
    points[0], points[-1] = 0.0, 1.0
    key_points = ";".join(f"{v:.4f}" for v in points)
    key_times = ";".join(f"{v:.4f}" for v in np.linspace(0, 1, 41))
    dur = meta["LapTime_s"] / speedup
    color = COLORS[circuit]
    h = py.max() + 10
    return (f'<svg viewBox="0 0 {size} {h:.0f}" width="100%" style="max-height:{h:.0f}px">'
            f'<path d="{path}" fill="none" stroke="#2C2D35" stroke-width="9" stroke-linejoin="round"/>'
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round" '
            f'pathLength="1000" stroke-dasharray="1000" stroke-dashoffset="1000">'
            f'<animate attributeName="stroke-dashoffset" from="1000" to="0" dur="1.6s" fill="freeze"/></path>'
            f'<rect x="{px[0] - 5:.1f}" y="{py[0] - 5:.1f}" width="10" height="10" fill="white" stroke="black"/>'
            f'<circle r="5.5" fill="#FFFFFF" stroke="{color}" stroke-width="2.5">'
            f'<animateMotion dur="{dur:.2f}s" repeatCount="indefinite" calcMode="linear" '
            f'keyPoints="{key_points}" keyTimes="{key_times}" path="{path}"/></circle></svg>')


def lap_grid(circuits=CIRCUITS, size=210):
    cards = "".join(f'<div class="lapcard" style="animation-delay:{i * 0.08:.2f}s">{lap_svg(c, size)}'
                    f'<div class="t">{c}</div><div class="s">{example_lap(c)[0]["LapTime_s"]:.1f} s lap · '
                    f'replayed 10× faster</div></div>' for i, c in enumerate(circuits))
    st.markdown(f'<div class="laps">{cards}</div>', unsafe_allow_html=True)


def start_lights():
    st.markdown('<div class="lights">' + "<span></span>" * 5 + "</div>", unsafe_allow_html=True)


def lap_replay_figure(circuit, profile, title="Lap replay on the circuit outline"):
    """Plotly animation (built-in frames, no extra library): a car marker drives along the outline of `circuit`,
    coloured by the lap's own speed at the same relative distance. Display only."""
    o = load_results()["outlines"]
    o = o[o["Circuit"] == circuit].reset_index(drop=True)
    speed = np.interp(o["RelativeDistance"], profile["RelativeDistance"], profile["Speed"])
    idx = np.linspace(0, len(o) - 1, 60).astype(int)
    base = [go.Scatter(x=o["X"], y=o["Y"], mode="markers", marker=dict(size=4, color=speed, colorscale="Inferno",
                                                                          colorbar=dict(title="km/h", thickness=10)),
                       hoverinfo="skip", showlegend=False),
            go.Scatter(x=[o["X"][0]], y=[o["Y"][0]], mode="markers+text", showlegend=False,
                       marker=dict(size=16, color=RED, line=dict(color="white", width=2)),
                       text=[f"{speed[0]:.0f} km/h"], textposition="top center", textfont=dict(color="white"))]
    frames = [go.Frame(data=[base[0], go.Scatter(x=[o["X"][i]], y=[o["Y"][i]], mode="markers+text",
                                                 marker=dict(size=16, color=RED, line=dict(color="white", width=2)),
                                                 text=[f"{speed[i]:.0f} km/h"], textposition="top center",
                                                 textfont=dict(color="white"))], name=str(k))
              for k, i in enumerate(idx)]
    fig = go.Figure(data=base, frames=frames)
    plot_style(fig, height=430, title=title, margin=dict(l=0, r=0, t=50, b=0),
               updatemenus=[dict(type="buttons", showactive=False, x=0, y=0, xanchor="left", yanchor="bottom",
                                 buttons=[dict(label="▶ Replay lap", method="animate",
                                               args=[None, dict(frame=dict(duration=90, redraw=False),
                                                                fromcurrent=False, transition=dict(duration=60))])])])
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return fig


# Appendix §2 table (Task 2 format: Added / Changed / Removed), reasons copied verbatim from the appendix code cell.
# The N = 20 row matches results/feature_set_comparison.csv (wording corrected in the appendix on 2026-12-06).
FEATURE_CHANGES = pd.DataFrame([
    ("speed_mean, speed_median", "Added", "overall circuit speed (Monza fast, Monaco slow)"),
    ("speed_max, speed_min, speed_range", "Added", "longest straight / slowest corner of the lap"),
    ("speed_std", "Added", "stop-and-go vs. flowing circuit"),
    ("rpm_mean, rpm_std", "Added", "engine-load pattern"),
    ("throttle_mean, full_throttle_pct", "Added", "share of the lap at full power ('power circuit')"),
    ("braking_pct", "Added", "number / length of braking zones"),
    ("gear_changes, gear_mean, gear_1_pct ... gear_8_pct", "Added", "twistiness and corner-speed mix"),
    ("high_speed_pct, low_speed_pct", "Added", "share of fast (>= 250 km/h) and slow (< 120 km/h) sections"),
    ("segment_01..50_mean_speed", "Added", "Circuit DNA: WHERE in the lap the car is fast or slow (50 x 2 % of the lap)"),
    ("segment_01..50_mean_rpm", "Added", "Circuit DNA: engine load at each position of the lap"),
    ("segment_01..50_mean_throttle", "Added", "Circuit DNA: where the driver accelerates"),
    ("segment_01..50_braking_pct", "Added", "Circuit DNA: where the braking zones are"),
    ("segment_01..50_mean_gear", "Added", "Circuit DNA: corner type at each position"),
    ("Distance -> RelativeDistance (0-1)", "Changed",
     "aligns laps of different drivers; hides the absolute circuit length (a trivial give-away)"),
    ("all signals -> 1000 equally spaced points", "Changed",
     "removes irregular sampling (4-9 Hz) so every lap has the same length"),
    ("Throttle 100-105 %", "Changed", "clipped to 100 % (known sensor artefact; same rule in training and app)"),
    ("Brake True/False or text", "Changed", "converted to 1/0 so it can be averaged (braking %)"),
    ("nGear", "Changed", "rounded after interpolation so gear shares count whole gears"),
    ("repeated Distance values", "Changed", "averaged into one sample (interpolation needs increasing distance)"),
    ("raw telemetry samples (variable length)", "Removed", "replaced by the fixed-length features above"),
    ("Time, Distance (absolute)", "Removed",
     "only used for alignment; absolute length / lap time would reveal the circuit"),
    ("DRS", "Removed", "DRS zones are set per event and the encoding changed between seasons"),
    ("LapTime_s", "Removed", "lap time ~ circuit length / speed -> proxy of the target (leakage)"),
    ("EventName, SourceURL, SessionId, LapId", "Removed", "direct identifiers of the circuit (target leakage)"),
    ("Driver, DriverNumber, Team", "Removed", "not telemetry; kept only for robustness/error analysis"),
    ("Season, LapStart_s, LapEnd_s", "Removed", "used only to split the data by season"),
    ("TrackTemp, AirTemp, TyreLife, Compound, Rainfall", "Removed",
     "weather/context would identify a location; Compound/Rainfall used only for cleaning"),
    ("IsAccurate, Deleted, TrackStatus, PitOutLap, PitInLap", "Removed",
     "cleaning flags (lap eligibility rules), not features"),
    ("segment features with N = 20 (100 features)", "Not selected",
     "lower mean 2024 macro F1 than N = 50 and the combined set (0.9988 vs 0.9992), the first selection "
     "criterion; its mean season-CV accuracy (0.9888) is higher than N = 50 (0.9819) but lower than the "
     "combined set (0.9926) (Section 2.5 of the main notebook)"),
], columns=["Feature", "Change", "Reason"])


# ============================================================================ intro: race-start loading screen
INTRO_CAR = """
<svg class="car" viewBox="0 0 330 100" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <g class="body">
    <rect x="8" y="16" width="40" height="9" rx="2" fill="#E10600"/>
    <rect x="8" y="27" width="40" height="5" rx="2" fill="#15161B"/>
    <rect x="30" y="25" width="6" height="30" fill="#15161B"/>
    <path d="M38 60 L60 44 L112 36 L132 28 L156 28 L168 40 L236 46 L296 56 L300 64 L60 68 Z" fill="#E10600"/>
    <path d="M112 36 L132 28 L156 28 L168 40 L146 42 L126 40 Z" fill="#B00500"/>
    <path d="M134 30 Q150 20 166 34" fill="none" stroke="#1C1D23" stroke-width="4" stroke-linecap="round"/>
    <rect x="96" y="48" width="70" height="10" rx="5" fill="#15161B"/>
    <text x="131" y="56.5" font-size="8" font-weight="900" font-style="italic" fill="#FFFFFF"
          text-anchor="middle" font-family="Titillium Web, Segoe UI, sans-serif">TRACK/DNA</text>
    <path d="M176 48 L290 58" stroke="#FFFFFF" stroke-width="2" opacity=".85"/>
    <rect x="282" y="66" width="44" height="6" rx="2" fill="#15161B"/>
    <rect x="300" y="60" width="26" height="5" rx="2" fill="#E10600"/>
  </g>
  <g class="wheel"><circle cx="72" cy="70" r="20" fill="#0B0B0E"/>
    <circle cx="72" cy="70" r="11" fill="#2C2D35"/><circle cx="72" cy="70" r="20" fill="none" stroke="#FFB800" stroke-width="2" stroke-dasharray="10 9"/></g>
  <g class="wheel"><circle cx="246" cy="72" r="17" fill="#0B0B0E"/>
    <circle cx="246" cy="72" r="9" fill="#2C2D35"/><circle cx="246" cy="72" r="17" fill="none" stroke="#FFB800" stroke-width="2" stroke-dasharray="9 8"/></g>
</svg>"""

INTRO_CSS = """
<style>
.intro { position: fixed; inset: 0; z-index: 1000000; background: radial-gradient(900px 400px at 50% 30%, #1A0606, #08080B 70%);
         display:flex; flex-direction:column; align-items:center; justify-content:center; overflow:hidden;
         animation: introOut .6s ease-in 3.7s forwards; }
.intro .brandmark { font-family:'Titillium Web','Segoe UI',sans-serif; font-size: clamp(2rem, 5vw, 3.6rem); font-weight:900;
                    font-style:italic; color:#F5F5F7; letter-spacing:.05em; animation: fadeUp .6s ease-out both; }
.intro .brandmark span { color:#E10600; }
.intro .gantry { display:flex; gap: clamp(10px, 2vw, 22px); margin: 26px 0 14px 0; padding: 14px 22px; background:#111114;
                 border:2px solid #24252C; border-radius: 10px; }
.intro .gantry i { width: clamp(26px, 4vw, 46px); height: clamp(26px, 4vw, 46px); border-radius:50%; background:#2A0A08;
                   border:3px solid #3A1414; display:block;
                   animation: introOn .12s ease-in forwards, introOff .06s linear 2.6s forwards; }
.intro .gantry i:nth-child(1) { animation-delay: .4s, 2.6s; } .intro .gantry i:nth-child(2) { animation-delay: .8s, 2.6s; }
.intro .gantry i:nth-child(3) { animation-delay: 1.2s, 2.6s; } .intro .gantry i:nth-child(4) { animation-delay: 1.6s, 2.6s; }
.intro .gantry i:nth-child(5) { animation-delay: 2.0s, 2.6s; }
.intro .loadtxt { color:#9A9BA3; font-size:.8rem; letter-spacing:.3em; text-transform:uppercase; height: 1.2em; position:relative; }
.intro .loadtxt b, .intro .loadtxt em { position:absolute; left:50%; transform:translateX(-50%); white-space:nowrap; font-style:normal; }
.intro .loadtxt b { font-weight:400; animation: introHide .01s linear 2.6s forwards; }
.intro .loadtxt em { color:#FFFFFF; font-weight:700; opacity:0; animation: introShow .2s ease-out 2.6s forwards; }
.intro .bar { width: min(420px, 70vw); height: 4px; background:#24252C; border-radius: 4px; margin-top: 12px; overflow:hidden; }
.intro .bar div { height:100%; width:0; background: linear-gradient(90deg, #B00500, #E10600, #FF6A5F);
                  animation: introLoad 2.5s cubic-bezier(.4,.1,.3,1) .1s forwards; }
.intro .grid { position:absolute; bottom: 18%; left:0; right:0; height: 120px; }
.intro .grid::after { content:""; position:absolute; left:0; right:0; bottom: 6px; height: 3px;
                      background: repeating-linear-gradient(90deg, #F5F5F7 0 22px, transparent 22px 44px); opacity:.25; }
.intro .car { position:absolute; bottom: 10px; left: calc(50% - clamp(110px, 16vw, 170px)); width: clamp(220px, 32vw, 340px);
              animation: introIdle .09s linear infinite, introLaunch 1.05s cubic-bezier(.55,0,.85,.25) 2.65s forwards; }
.intro .car .wheel { transform-box: fill-box; transform-origin: center; animation: introSpin .35s linear infinite; }
[data-testid="stElementContainer"]:has(.intro) { position:absolute; height:0; margin:0; }
.intro .speedlines { position:absolute; bottom: 30px; left:0; right:0; height: 70px; opacity:0;
                     background: repeating-linear-gradient(180deg, transparent 0 9px, rgba(225,6,0,.55) 9px 11px, transparent 11px 20px);
                     -webkit-mask-image: linear-gradient(90deg, transparent, #000 30%, #000 70%, transparent);
                     mask-image: linear-gradient(90deg, transparent, #000 30%, #000 70%, transparent);
                     animation: introLines .9s ease-out 2.7s forwards; }
@keyframes introOn { to { background:#E10600; border-color:#FF3B30; box-shadow: 0 0 18px 4px rgba(225,6,0,.75); } }
@keyframes introOff { to { background:#2A0A08; border-color:#3A1414; box-shadow:none; } }
@keyframes introLoad { to { width:100%; } }
@keyframes introHide { to { opacity:0; } }
@keyframes introShow { to { opacity:1; } }
@keyframes introIdle { 0%,100% { transform: translate(0,0); } 50% { transform: translate(0.6px,-0.8px); } }
@keyframes introLaunch { 0% { transform: translateX(0); } 100% { transform: translateX(120vw); } }
@keyframes introSpin { to { transform: rotate(360deg); } }
@keyframes introLines { 0% { opacity:0; transform: scaleX(.3); } 40% { opacity:1; } 100% { opacity:0; transform: scaleX(1.4); } }
@keyframes introOut { to { opacity:0; visibility:hidden; pointer-events:none; } }
@media (prefers-reduced-motion: reduce) { .intro { display:none !important; } }
</style>
"""


def intro_overlay():
    """Race-start loading screen: five lights, lights out, the car launches, the app appears (pure CSS/SVG, ~4 s).
    Shown once per browser session (st.session_state)."""
    if st.session_state.get("intro_shown"):
        return
    st.session_state["intro_shown"] = True
    st.markdown(INTRO_CSS + '<div class="intro">'
                '<div class="brandmark">TRACK<span>/</span>DNA</div>'
                '<div class="gantry">' + "<i></i>" * 5 + '</div>'
                '<div class="loadtxt"><b>Loading telemetry …</b><em>Lights out and away we go</em></div>'
                '<div class="bar"><div></div></div>'
                '<div class="grid"><div class="speedlines"></div>' + INTRO_CAR + '</div></div>',
                unsafe_allow_html=True)


# ============================================================================ 3D car showroom (Sketchfab embed)
CAR_3D = dict(
    uid="e5ca6cecdc42449283f4bed27360f2a7", title="2026 Ferrari SF-26", author="Dave Love SketchFab (Tyler_Dave)",
    page="https://sketchfab.com/3d-models/2026-ferrari-sf-26-e5ca6cecdc42449283f4bed27360f2a7",
    author_url="https://sketchfab.com/Tyler_Dave", license="CC BY 4.0",
    license_url="https://creativecommons.org/licenses/by/4.0/")


def car_showroom(height=480):
    """Interactive 3D model via Sketchfab's own embed player (streamed from Sketchfab, not copied into the repo).
    Licence CC BY 4.0 -> the creator is credited under the viewer. Display only."""
    import streamlit.components.v1 as components
    url = (f"https://sketchfab.com/models/{CAR_3D['uid']}/embed?autostart=1&autospin=0.25&ui_theme=dark"
           "&ui_hint=2&dnt=1")
    components.iframe(url, height=height)
    st.markdown(f'<span class="note">3D model: <a href="{CAR_3D["page"]}">"{CAR_3D["title"]}"</a> by '
                f'<a href="{CAR_3D["author_url"]}">{CAR_3D["author"]}</a>, licensed '
                f'<a href="{CAR_3D["license_url"]}">{CAR_3D["license"]}</a>, embedded unmodified with the Sketchfab '
                'viewer. Fan-made model; team names and liveries belong to their owners — TRACK DNA is not '
                'affiliated with Formula 1 or any team.</span>', unsafe_allow_html=True)
