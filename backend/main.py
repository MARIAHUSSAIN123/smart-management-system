import io
import os
import re

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = FastAPI(title="SmartFactory Assistant API")

origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

rf = joblib.load("models/best_model.joblib")
cnn = tf.keras.models.load_model("models/defect_model.keras")
scaler = joblib.load("models/scaler.pkl")
feat_cols = joblib.load("models/feature_columns.pkl")
template = pd.read_csv("data/processed/test.csv").drop(columns=["Machine failure"]).iloc[[0]]

notes_df = pd.read_csv("data/raw/maintenance_notes.csv")
vec = TfidfVectorizer(ngram_range=(1, 2))
nlp = LogisticRegression(max_iter=1000, class_weight="balanced")
nlp.fit(vec.fit_transform(notes_df["note"]), notes_df["urgency"])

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


def predict_image(img):
    arr = np.array(img.convert("RGB").resize((224, 224)), dtype="float32")[None]
    p_ok = float(cnn.predict(arr, verbose=0)[0][0])
    label = "OK" if p_ok >= 0.5 else "Defective"
    return label, (p_ok if label == "OK" else 1 - p_ok)


def analyze_note(text):
    t = text.lower()
    m = re.search(r"machine\s*(m\d+)", t)
    issues = [w for w in ISSUES if w in t]
    urgency = str(nlp.predict(vec.transform([text]))[0])
    return urgency, (m.group(1).upper() if m else "-"), (issues[0] if issues else "-")


def decide(p_fail, label, urgency):
    reasons = []
    if p_fail >= 0.7:
        reasons.append("machine failure risk high")
    elif p_fail >= 0.3:
        reasons.append("machine failure risk medium")
    if label == "Defective":
        reasons.append("product defective")
    if urgency == "High":
        reasons.append("maintenance note urgent")
    if p_fail >= 0.7 or (label == "Defective" and urgency == "High"):
        return "STOP", reasons
    if reasons:
        return "INSPECT", reasons
    return "CONTINUE", reasons


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(
    air: float = Form(...),
    proc: float = Form(...),
    speed: float = Form(...),
    torque: float = Form(...),
    wear: float = Form(...),
    note: str = Form(...),
    image: UploadFile | None = File(None),
):
    p_fail = float(rf.predict_proba(build_row(air, proc, speed, torque, wear))[0, 1])

    if image is not None and image.filename:
        content = await image.read()
        label, conf = predict_image(Image.open(io.BytesIO(content)))
    else:
        label, conf = "No photo", 0.0

    urgency, machine_id, issue = analyze_note(note)
    action, reasons = decide(p_fail, label, urgency)

    return {
        "p_fail": round(p_fail, 4),
        "label": label,
        "conf": round(float(conf), 4),
        "urgency": urgency,
        "machine_id": machine_id,
        "issue": issue,
        "action": action,
        "reasons": reasons,
    }