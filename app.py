import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import gc
import re
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from report import build_report
from twin import simulate
st.set_page_config(page_title="SmartFactory Assistant", page_icon="🏭", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Exo+2:wght@400;500;600;700&display=swap');
:root {
  --bg: #04060c; --panel: rgba(12,18,32,.72); --line: rgba(56,189,248,.22);
  --text: #e2e8f0; --muted: #8aa0bd;
  --cyan: #22d3ee; --blue: #3b82f6; --indigo: #6366f1; --teal: #14b8a6;
  --grad: linear-gradient(90deg, #22d3ee, #3b82f6, #6366f1);
}
html, body, [class*="css"] { font-family: 'Exo 2', sans-serif; color: var(--text); }

.stApp {
  background:
    radial-gradient(900px 500px at 12% -5%, rgba(34,211,238,.16), transparent 60%),
    radial-gradient(800px 500px at 95% 8%, rgba(99,102,241,.18), transparent 60%),
    radial-gradient(700px 500px at 50% 110%, rgba(20,184,166,.12), transparent 60%),
    linear-gradient(rgba(56,189,248,.05) 1px, transparent 1px),
    linear-gradient(90deg, rgba(56,189,248,.05) 1px, transparent 1px),
    var(--bg);
  background-size: auto, auto, auto, 44px 44px, 44px 44px, auto;
}
header[data-testid="stHeader"] { background: transparent; }
.stApp p, .stApp label, .stApp span, .stApp li { color: var(--text); }
div[data-testid="stWidgetLabel"] p { color: var(--muted) !important; font-weight: 600; }
hr { border-color: var(--line) !important; }

@keyframes fadeUp { from {opacity: 0; transform: translateY(16px);} to {opacity: 1; transform: translateY(0);} }
@keyframes scan { 0% {left: -40%;} 100% {left: 130%;} }
@keyframes pulseGlow { 0%,100% {opacity: .55;} 50% {opacity: 1;} }
@keyframes fillBar { from {width: 0;} }
@keyframes popIn { 0% {transform: scale(.7); opacity: 0;} 70% {transform: scale(1.05);} 100% {transform: scale(1); opacity: 1;} }
@keyframes pulseStop { 0% {box-shadow: 0 0 0 0 rgba(239,68,68,.55);} 70% {box-shadow: 0 0 0 24px rgba(239,68,68,0);} 100% {box-shadow: 0 0 0 0 rgba(239,68,68,0);} }

.hero {
  position: relative; overflow: hidden; border-radius: 22px; padding: 34px 38px; margin-bottom: 24px;
  background: linear-gradient(135deg, #07101f 0%, #0b1a33 55%, #101437 100%);
  border: 1px solid var(--line);
  box-shadow: 0 0 0 1px rgba(34,211,238,.06), 0 20px 60px rgba(34,211,238,.12), inset 0 0 60px rgba(59,130,246,.08);
  animation: fadeUp .8s ease-out;
}
.hero::before {
  content: ""; position: absolute; inset: 0;
  background-image: linear-gradient(rgba(34,211,238,.08) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(34,211,238,.08) 1px, transparent 1px);
  background-size: 28px 28px;
  mask-image: linear-gradient(90deg, transparent 0%, #000 70%);
  -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 70%);
}
.hero::after {
  content: ""; position: absolute; top: 0; left: -40%; width: 30%; height: 100%;
  background: linear-gradient(90deg, transparent, rgba(34,211,238,.18), transparent);
  animation: scan 5s linear infinite;
}
.hero h1 {
  position: relative; z-index: 1; margin: 0; font-family: 'Orbitron', sans-serif; font-weight: 800;
  font-size: 2.2rem; letter-spacing: .06em;
  background: var(--grad); -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { position: relative; z-index: 1; margin: 10px 0 0 0; color: var(--muted); font-size: 1.02rem; }
.hero .live {
  position: absolute; z-index: 1; right: 30px; top: 26px; display: flex; align-items: center; gap: 8px;
  font-size: .8rem; color: var(--cyan); border: 1px solid var(--line); border-radius: 999px; padding: 5px 14px;
  background: rgba(34,211,238,.06);
}
.hero .live i { width: 8px; height: 8px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 10px var(--cyan); animation: pulseGlow 1.6s infinite; }

.section-title {
  display: inline-block; font-family: 'Orbitron', sans-serif; font-size: .95rem; font-weight: 600; color: var(--cyan);
  background: rgba(34,211,238,.07); border: 1px solid var(--line); padding: 7px 18px; border-radius: 10px;
  margin: 10px 0 12px 0; letter-spacing: .04em;
}

.glass {
  position: relative; overflow: hidden; background: var(--panel); backdrop-filter: blur(12px);
  border: 1px solid var(--line); border-radius: 18px; padding: 22px 24px;
  box-shadow: 0 10px 34px rgba(0,0,0,.45), inset 0 0 30px rgba(59,130,246,.05);
  animation: fadeUp .6s ease-out; transition: border-color .25s ease, box-shadow .25s ease;
}
.glass:hover { border-color: rgba(34,211,238,.55); box-shadow: 0 10px 40px rgba(34,211,238,.18), inset 0 0 30px rgba(59,130,246,.08); }
.glass::before { content: ""; position: absolute; left: 0; top: 0; height: 3px; width: 100%; background: var(--accent, var(--grad)); }
.glass .icon { font-size: 1.5rem; }
.glass .label { font-size: .78rem; color: var(--muted); text-transform: uppercase; letter-spacing: .12em; margin-top: 6px; }
.glass .value {
  font-family: 'Orbitron', sans-serif; font-size: 1.9rem; font-weight: 800; margin-top: 6px;
  background: var(--grad); -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.glass .sub { font-size: .9rem; color: var(--muted); margin-top: 4px; }

.risk-track { width: 100%; height: 12px; background: rgba(148,163,184,.15); border-radius: 999px; overflow: hidden; margin-top: 14px; }
.risk-fill { height: 100%; border-radius: 999px; animation: fillBar 1.2s ease-out; box-shadow: 0 0 14px rgba(34,211,238,.5); }
.risk-legend { display: flex; justify-content: space-between; font-size: .72rem; color: var(--muted); margin-top: 6px; }

.verdict-wrap { display: flex; align-items: center; gap: 20px; flex-wrap: wrap; margin: 6px 0 16px 0; }
.badge {
  display: inline-flex; align-items: center; gap: 10px; padding: 14px 36px; border-radius: 14px;
  font-family: 'Orbitron', sans-serif; font-size: 1.6rem; font-weight: 800; color: #fff; letter-spacing: .12em;
  animation: popIn .6s ease-out;
}
.badge.STOP { background: linear-gradient(135deg,#dc2626,#7f1d1d); border: 1px solid #f87171; animation: popIn .6s ease-out, pulseStop 1.6s infinite; }
.badge.INSPECT { background: linear-gradient(135deg,#4f46e5,#1e3a8a); border: 1px solid #818cf8; box-shadow: 0 0 24px rgba(99,102,241,.4); }
.badge.CONTINUE { background: linear-gradient(135deg,#0d9488,#064e3b); border: 1px solid #2dd4bf; box-shadow: 0 0 24px rgba(45,212,191,.35); }
.verdict-note { color: var(--text); font-size: 1.02rem; font-weight: 600; }

.chip {
  display: inline-block; background: rgba(34,211,238,.08); color: var(--cyan); padding: 7px 16px; border-radius: 10px;
  margin: 4px 8px 4px 0; font-size: .9rem; font-weight: 600; border: 1px solid var(--line); animation: popIn .5s ease-out both;
}

.blocked {
  background: rgba(127, 29, 29, .35); border: 1px solid #f87171; border-radius: 14px;
  padding: 18px 22px; margin-top: 16px; color: #fecaca; font-weight: 600; font-size: 1.02rem;
  box-shadow: 0 0 24px rgba(239, 68, 68, .25); animation: fadeUp .5s ease-out;
}

.stButton > button {
  background: linear-gradient(90deg, #0891b2, #2563eb, #4f46e5); color: #fff; border: 1px solid rgba(34,211,238,.45);
  border-radius: 12px; padding: .65rem 1.8rem; font-weight: 700; font-size: 1.02rem;
  box-shadow: 0 0 22px rgba(34,211,238,.28); transition: transform .2s, box-shadow .2s;
}
.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 0 34px rgba(34,211,238,.5); color: #fff; border-color: var(--cyan); }
.stButton > button:active { transform: scale(.97); }

div[data-testid="stNumberInput"] input, div[data-testid="stTextArea"] textarea, div[data-testid="stTextInput"] input {
  background: rgba(8,14,28,.9) !important; color: var(--text) !important;
  border: 1px solid var(--line) !important; border-radius: 10px !important;
}
div[data-testid="stNumberInput"] input:focus, div[data-testid="stTextArea"] textarea:focus, div[data-testid="stTextInput"] input:focus {
  border-color: var(--cyan) !important; box-shadow: 0 0 0 1px var(--cyan), 0 0 16px rgba(34,211,238,.25) !important;
}
div[data-testid="stNumberInput"] button { background: rgba(8,14,28,.9) !important; color: var(--cyan) !important; border-color: var(--line) !important; }
section[data-testid="stFileUploaderDropzone"] { background: rgba(8,14,28,.8); border: 1px dashed rgba(34,211,238,.4); border-radius: 14px; }
section[data-testid="stFileUploaderDropzone"] button { background: rgba(34,211,238,.1); color: var(--cyan); border: 1px solid var(--line); }
div[data-testid="stRadio"] label p { color: var(--text) !important; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid var(--line); box-shadow: 0 10px 34px rgba(0,0,0,.45); }
div[data-testid="stAlert"] { background: rgba(34,211,238,.07); border: 1px solid var(--line); border-radius: 12px; }
@property --ang { syntax: '<angle>'; initial-value: 0deg; inherits: false; }
@keyframes spin { to { --ang: 360deg; } }
@keyframes textFlow { to { background-position: 250% 0; } }
@keyframes beltMove { to { background-position: 36px 0; } }
@keyframes rot { to { transform: rotate(360deg); } }
@keyframes rise { 0% {transform: translateY(0); opacity: 0;} 15% {opacity: 1;} 100% {transform: translateY(-190px); opacity: 0;} }
@keyframes stripe { to { background-position: 22px 0; } }
@keyframes ride {
  0% { left: -60px; border-color: #3b82f6; }
  60% { border-color: #3b82f6; background: rgba(59,130,246,.15); box-shadow: none; }
  64% { border-color: #2dd4bf; background: rgba(45,212,191,.38); box-shadow: 0 0 16px #2dd4bf; }
  100% { left: calc(100% + 60px); border-color: #2dd4bf; background: rgba(45,212,191,.38); box-shadow: 0 0 16px #2dd4bf; }
}

.hero { padding-bottom: 92px; }
.hero h1 {
  background: linear-gradient(90deg,#22d3ee,#60a5fa,#a5b4fc,#22d3ee); background-size: 250% 100%;
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; animation: textFlow 6s linear infinite;
}
.gear { position: absolute; z-index: 1; right: 46px; top: 74px; font-size: 2.8rem; opacity: .85; animation: rot 8s linear infinite; filter: drop-shadow(0 0 10px #22d3ee); }
.gear.g2 { right: 110px; top: 112px; font-size: 1.7rem; animation-direction: reverse; animation-duration: 5s; }
.spark { position: absolute; bottom: 50px; width: 3px; height: 3px; border-radius: 50%; background: #67e8f9; box-shadow: 0 0 8px #22d3ee; opacity: 0; animation: rise 6s linear infinite; z-index: 1; }
.belt {
  position: absolute; z-index: 1; left: 0; right: 0; bottom: 0; height: 40px;
  border-top: 1px solid var(--line); background: repeating-linear-gradient(90deg, rgba(34,211,238,.12) 0 18px, transparent 18px 36px);
  background-size: 36px 100%; animation: beltMove 1.2s linear infinite;
}
.belt::after { content: ""; position: absolute; left: 62%; bottom: 0; width: 2px; height: 78px; background: linear-gradient(transparent, #22d3ee); box-shadow: 0 0 16px #22d3ee; animation: pulseGlow 1.4s infinite; }
.belt .box { position: absolute; bottom: 100%; width: 32px; height: 24px; left: -60px; border: 1px solid #3b82f6; border-radius: 5px; background: rgba(59,130,246,.15); animation: ride 10s linear infinite; }
.belt .box:nth-child(2) { animation-delay: 2s; } .belt .box:nth-child(3) { animation-delay: 4s; }
.belt .box:nth-child(4) { animation-delay: 6s; } .belt .box:nth-child(5) { animation-delay: 8s; }

.glass::after {
  content: ""; position: absolute; inset: 0; border-radius: 18px; padding: 1.5px; pointer-events: none;
  background: conic-gradient(from var(--ang), transparent 0 68%, #22d3ee, #6366f1, transparent);
  -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0); -webkit-mask-composite: xor;
  mask-composite: exclude; animation: spin 5s linear infinite;
}
div[data-testid="column"]:nth-child(2) .glass { animation-delay: .15s; }
div[data-testid="column"]:nth-child(3) .glass { animation-delay: .3s; }

.section-title::before { content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 10px var(--cyan); margin-right: 10px; animation: pulseGlow 1.6s infinite; }
.risk-fill { position: relative; overflow: hidden; }
.risk-fill::after { content: ""; position: absolute; inset: 0; background: repeating-linear-gradient(45deg, rgba(255,255,255,.2) 0 8px, transparent 8px 16px); background-size: 22px 22px; animation: stripe 1s linear infinite; }
.chip { transition: transform .2s, box-shadow .2s; }
.chip:hover { transform: translateY(-3px); box-shadow: 0 0 18px rgba(34,211,238,.35); }
.stButton > button { position: relative; overflow: hidden; }
.stButton > button::after { content: ""; position: absolute; top: 0; left: -70%; width: 40%; height: 100%; background: linear-gradient(90deg, transparent, rgba(255,255,255,.35), transparent); transform: skewX(-20deg); transition: left .6s; }
.stButton > button:hover::after { left: 130%; }

@keyframes gridDrift { to { background-position: 44px 44px, 44px 44px; } }
@keyframes auroraDrift {
  0%   { background-position: 0% 0%, 100% 0%, 0 -15%; }
  50%  { background-position: 100% 60%, 0% 100%, 0 55%; }
  100% { background-position: 0% 0%, 100% 0%, 0 115%; }
}
@keyframes btnPulse { 0%,100% { box-shadow: 0 0 18px rgba(34,211,238,.25); } 50% { box-shadow: 0 0 36px rgba(34,211,238,.6); } }
@keyframes focusRing { from { box-shadow: 0 0 0 0 rgba(34,211,238,.6); } to { box-shadow: 0 0 0 10px rgba(34,211,238,0); } }

.stApp { background: var(--bg) !important; }
[data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: transparent !important; position: relative; z-index: 1; }
.stApp::before {
  content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background-image: linear-gradient(rgba(56,189,248,.07) 1px, transparent 1px), linear-gradient(90deg, rgba(56,189,248,.07) 1px, transparent 1px);
  background-size: 44px 44px, 44px 44px; animation: gridDrift 6s linear infinite;
  mask-image: radial-gradient(ellipse at center, #000 30%, transparent 85%);
  -webkit-mask-image: radial-gradient(ellipse at center, #000 30%, transparent 85%);
}
.stApp::after {
  content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background-image:
    radial-gradient(circle at center, rgba(34,211,238,.20), transparent 38%),
    radial-gradient(circle at center, rgba(99,102,241,.22), transparent 38%),
    linear-gradient(180deg, transparent, rgba(34,211,238,.07), transparent);
  background-size: 170% 170%, 170% 170%, 100% 240px; background-repeat: no-repeat;
  animation: auroraDrift 22s ease-in-out infinite alternate;
}

.stButton > button, .stDownloadButton > button {
  position: relative; overflow: hidden; border-radius: 12px; font-weight: 700; color: #fff;
  background: linear-gradient(90deg, #0891b2, #2563eb, #4f46e5); background-size: 200% 100%;
  border: 1px solid rgba(34,211,238,.45);
  transition: transform .3s cubic-bezier(.2,.8,.2,1), box-shadow .3s ease, background-position .5s ease, border-color .3s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  transform: translateY(-3px) scale(1.03); background-position: 100% 0; border-color: var(--cyan); color: #fff;
  box-shadow: 0 0 34px rgba(34,211,238,.55);
}
.stButton > button:active, .stDownloadButton > button:active { transform: translateY(0) scale(.95); box-shadow: 0 0 10px rgba(34,211,238,.4); transition-duration: .08s; }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { animation: focusRing .8s ease-out; outline: none; color: #fff; }
.stButton > button::before, .stDownloadButton > button::before {
  content: ""; position: absolute; inset: 0; background: radial-gradient(circle, rgba(255,255,255,.4), transparent 60%);
  transform: scale(0); opacity: 0; transition: transform .5s ease, opacity .5s ease; pointer-events: none;
}
.stButton > button:active::before, .stDownloadButton > button:active::before { transform: scale(2.6); opacity: 1; transition-duration: .01s; }
.stDownloadButton > button::after { content: ""; position: absolute; top: 0; left: -70%; width: 40%; height: 100%; background: linear-gradient(90deg, transparent, rgba(255,255,255,.35), transparent); transform: skewX(-20deg); transition: left .6s; }
.stDownloadButton > button:hover::after { left: 130%; }
.stButton > button[kind="primary"] { animation: btnPulse 2.4s ease-in-out infinite; }

div[data-testid="stRadio"] label {
  border: 1px solid var(--line); border-radius: 10px; padding: 8px 18px; margin-right: 8px; background: rgba(8,14,28,.8);
  transition: transform .25s ease, border-color .25s ease, background .25s ease, box-shadow .25s ease; cursor: pointer;
}
div[data-testid="stRadio"] label:hover { transform: translateY(-2px); border-color: var(--cyan); box-shadow: 0 0 18px rgba(34,211,238,.3); }
div[data-testid="stRadio"] label:has(input:checked) { background: linear-gradient(90deg, rgba(8,145,178,.45), rgba(79,70,229,.45)); border-color: var(--cyan); box-shadow: 0 0 22px rgba(34,211,238,.4); }
div[data-testid="stRadio"] label > div:first-child { display: none; }
div[data-testid="stNumberInput"] button, section[data-testid="stFileUploaderDropzone"] button, section[data-testid="stFileUploaderDropzone"] {
  transition: transform .2s ease, background .25s ease, border-color .25s ease, box-shadow .25s ease;
}
div[data-testid="stNumberInput"] button:hover { background: rgba(34,211,238,.2) !important; transform: scale(1.12); }
div[data-testid="stNumberInput"] button:active { transform: scale(.9); }
section[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--cyan); box-shadow: 0 0 26px rgba(34,211,238,.28); }
section[data-testid="stFileUploaderDropzone"] button:hover { background: rgba(34,211,238,.25); transform: translateY(-2px); }
div[data-testid="stNumberInput"] input, div[data-testid="stTextArea"] textarea, div[data-testid="stTextInput"] input { transition: border-color .25s ease, box-shadow .25s ease; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

@st.cache_resource
def load_all():
    rf = joblib.load("models/best_model.joblib", mmap_mode="r")
    scaler = joblib.load("models/scaler.pkl")
    feat_cols = joblib.load("models/feature_columns.pkl")
    template = pd.read_csv("data/processed/test.csv", nrows=1).drop(columns=["Machine failure"])

    notes_df = pd.read_csv("data/raw/maintenance_notes.csv")
    vec = TfidfVectorizer(ngram_range=(1, 2))
    nlp = LogisticRegression(max_iter=1000, class_weight="balanced")
    nlp.fit(vec.fit_transform(notes_df["note"]), notes_df["urgency"])

    return rf, vec, nlp, scaler, feat_cols, template


@st.cache_resource
def load_cnn():
    import tensorflow as tf  # sirf tab load hoga jab photo analyze ho
    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    return tf.keras.models.load_model("models/defect_model.keras", compile=False)


rf, vec, nlp, scaler, feat_cols, template = load_all()
ISSUES = ["overheating", "vibration", "oil leak", "grinding", "tool", "coolant", "garam", "awaaz"]

def build_row(air, proc, speed, torque, wear):
    row = template.copy().astype(float)
    raw = {"Air temperature": air, "Process temperature": proc,
           "Rotational speed": speed, "Torque": torque, "Tool wear": wear,
           "temp_diff": proc - air, "power": torque * speed}
    cols = list(scaler.feature_names_in_)
    scaled = scaler.transform(pd.DataFrame([[raw[c] for c in cols]], columns=cols))
    for c, v in zip(cols, scaled[0]):
        row[c] = v
    band = "Early" if wear <= 80 else ("Mid" if wear <= 160 else "Late")
    for c in feat_cols:
        if c.startswith("wear_band_"):
            row[c] = float(c == f"wear_band_{band}")
    return row[feat_cols]

def image_looks_like_casting(img):
    gray = np.array(img.convert("L").resize((224, 224)), dtype="float32")
    rgb = np.array(img.convert("RGB").resize((224, 224)), dtype="float32")
    mean_brightness = gray.mean()
    color_spread = rgb.std(axis=2).mean()
    ok_brightness = 120 <= mean_brightness <= 200
    ok_color = color_spread < 25
    return ok_brightness and ok_color

def predict_image(img):
    img.thumbnail((1024, 1024))  # bari image se memory na bhare
    if not image_looks_like_casting(img):
        return "Rejected", 0.0
    arr = np.array(img.convert("RGB").resize((224, 224)), dtype="float32")[None]
    cnn = load_cnn()
    p_ok = float(cnn(arr, training=False).numpy()[0][0])  # predict() nahi, XLA compile se bachne ke liye
    del arr
    gc.collect()
    conf = max(p_ok, 1 - p_ok)
    if conf < 0.85:
        return "Uncertain", conf
    label = "OK" if p_ok >= 0.5 else "Defective"
    return label, conf

def analyze_note(text):
    t = text.lower()
    m = re.search(r"machine\s*(m\d+)", t)
    issues = [w for w in ISSUES if w in t]
    urgency = nlp.predict(vec.transform([text]))[0]
    return urgency, (m.group(1).upper() if m else "-"), (issues[0] if issues else "-")

def decide(p_fail, label, urgency):
    reasons = []
    if p_fail >= 0.7:
        reasons.append("machine failure risk high")
    elif p_fail >= 0.3:
        reasons.append("machine failure risk medium")
    if label == "Uncertain":
        reasons.append("product photo unreliable, manual check")
    if label == "Defective":
        reasons.append("product defective")
    if urgency == "High":
        reasons.append("maintenance note urgent")
    if p_fail >= 0.7 or (label == "Defective" and urgency == "High"):
        return "STOP", reasons
    if reasons:
        return "INSPECT", reasons
    return "CONTINUE", reasons

def glass(icon, label, value, sub="", accent="linear-gradient(90deg,#22d3ee,#3b82f6,#6366f1)"):
    return (f'<div class="glass" style="--accent:{accent}"><div class="icon">{icon}</div>'
            f'<div class="label">{label}</div><div class="value">{value}</div>'
            f'<div class="sub">{sub}</div></div>')

def risk_bar(p):
    pct = max(0.0, min(100.0, p * 100))
    if pct < 40:
        color = "linear-gradient(90deg,#14b8a6,#22d3ee)"
    elif pct < 70:
        color = "linear-gradient(90deg,#3b82f6,#6366f1)"
    else:
        color = "linear-gradient(90deg,#8b5cf6,#ef4444)"
    return (f'<div class="glass" style="--accent:{color}"><div class="icon">📉</div>'
            f'<div class="label">Machine failure risk</div><div class="value">{pct:.0f}%</div>'
            f'<div class="risk-track"><div class="risk-fill" style="width:{pct:.0f}%;background:{color}"></div></div>'
            f'<div class="risk-legend"><span>Safe</span><span>Medium</span><span>High</span></div></div>')

st.markdown(
    '<div class="hero"><div class="live"><i></i>AI SYSTEM ONLINE</div>'
    '<div class="gear">⚙️</div><div class="gear g2">⚙️</div><span class="spark" style="left:12%;animation-delay:0s"></span><span class="spark" style="left:30%;animation-delay:1.5s"></span><span class="spark" style="left:48%;animation-delay:3s"></span><span class="spark" style="left:66%;animation-delay:0.8s"></span><span class="spark" style="left:80%;animation-delay:2.3s"></span><span class="spark" style="left:92%;animation-delay:4s"></span>'
    '<h1>🏭 SMARTFACTORY ASSISTANT</h1>'
    '<p>Machine risk, product photo and maintenance note in one place. The final decision rests with the supervisor.</p>'
    '<div class="belt"><span class="box"></span><span class="box"></span><span class="box"></span><span class="box"></span><span class="box"></span></div></div>',
    unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    st.markdown('<div class="section-title">⚙️ 1. Machine sensor</div>', unsafe_allow_html=True)
    air = st.number_input("Air temperature (K)", value=300.0)
    proc = st.number_input("Process temperature (K)", value=310.0)
    speed = st.number_input("Rotational speed (rpm)", value=1500.0)
    torque = st.number_input("Torque (Nm)", value=40.0)
    wear = st.number_input("Tool wear (min)", value=100.0)
with c2:
    st.markdown('<div class="section-title">📸 2. Product photo</div>', unsafe_allow_html=True)
    img_file = st.file_uploader("Product image", type=["jpg", "jpeg", "png"])
    st.markdown('<div class="section-title">📝 3. Maintenance note</div>', unsafe_allow_html=True)
    note = st.text_area("Note", "Machine M1 tool wear is increasing", height=140)

if st.button("🚀 Analyze", type="primary"):
    with st.spinner("Running AI models..."):
        p_fail = float(rf.predict_proba(build_row(air, proc, speed, torque, wear))[0, 1])
        urgency, machine_id, issue = analyze_note(note)
        if img_file is not None:
            label, conf = predict_image(Image.open(img_file))
        else:
            label, conf = "No photo", 0.0
        if label == "Rejected":
            action, reasons = "BLOCKED", ["non-factory photo rejected"]
        else:
            action, reasons = decide(p_fail, label, urgency)
    st.session_state["result"] = {
        "p_fail": p_fail, "label": label, "conf": conf,
        "urgency": urgency, "machine_id": machine_id, "issue": issue,
        "action": action, "reasons": reasons,
    }
    st.session_state.pop("last_saved", None)

if "result" in st.session_state:
    r = st.session_state["result"]

    if r["action"] == "BLOCKED":
        st.markdown(
            '<div class="blocked">⛔ Photo rejected: this does not look like a factory product '
            '(person or random image). The vision agent will not run detection. '
            'Please upload a clear casting product photo.</div>',
            unsafe_allow_html=True)
        st.stop()

    st.divider()

    icons = {"STOP": "🛑", "INSPECT": "🔍", "CONTINUE": "✅"}
    notes_map = {"STOP": "Stop the machine and inspect it immediately",
                 "INSPECT": "Supervisor should check it; do not shut down yet",
                 "CONTINUE": "Safe to continue operations"}
    st.markdown(
        f'<div class="verdict-wrap"><div class="badge {r["action"]}">{icons[r["action"]]} {r["action"]}</div>'
        f'<div class="verdict-note">{notes_map[r["action"]]}</div></div>',
        unsafe_allow_html=True)

    a, b, c = st.columns(3)
    a.markdown(risk_bar(r["p_fail"]), unsafe_allow_html=True)
    prod_sub = "photo not casting-like, check manually" if r["label"] == "Uncertain" \
        else f"{r['conf']:.0%} confidence"
    b.markdown(glass("📸", "Product", r["label"], prod_sub,
                     "linear-gradient(90deg,#06b6d4,#3b82f6)"), unsafe_allow_html=True)
    c.markdown(glass("📝", "Note urgency", r["urgency"], f"{r['machine_id']} | {r['issue']}",
                     "linear-gradient(90deg,#3b82f6,#6366f1)"), unsafe_allow_html=True)

    chips = "".join(f'<span class="chip" style="animation-delay:{i * 0.1:.1f}s">{x}</span>'
                    for i, x in enumerate(r["reasons"])) \
            or '<span class="chip">✔️ No risk detected</span>'
    st.markdown(f'<div class="section-title">🧠 Reasons</div><div>{chips}</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">👷 Supervisor decision</div>', unsafe_allow_html=True)
    decision = st.radio("Decision", ["APPROVE", "REJECT", "MODIFY"], horizontal=True,
                        label_visibility="collapsed", key="decision_radio")
    reason = st.text_input("Reason / feedback (optional)", key="decision_reason")

    if st.button("💾 Save decision", key="save_decision"):
        os.makedirs("outputs", exist_ok=True)
        path = "outputs/decisions.csv"
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "p_fail": round(r["p_fail"], 4),
            "product": r["label"],
            "urgency": r["urgency"],
            "ai_action": r["action"],
            "human_decision": decision,
            "reason": reason,
        }
        pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        st.session_state["last_saved"] = row

    if st.session_state.get("last_saved"):
        s = st.session_state["last_saved"]
        st.success(f"✅ Saved: AI recommended {s['ai_action']}, supervisor chose {s['human_decision']}.")

        pdf_path = "outputs/decision_report.pdf"
        twin_rows, twin_best = simulate(r["p_fail"])
        build_report(r, s["human_decision"], s["reason"], twin_rows, twin_best, pdf_path)
        with open(pdf_path, "rb") as f:
            st.download_button("📄 Download PDF report", f.read(),
                               file_name="decision_report.pdf", mime="application/pdf")

    st.markdown('<div class="section-title">🔮 Digital twin: what-if simulation</div>', unsafe_allow_html=True)
    rows, best_scenario = simulate(r["p_fail"])
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.info(f"According to the digital twin, the option with the lowest expected cost is: **{best_scenario}**")
