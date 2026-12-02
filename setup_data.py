# setup_data.py - Hackathon ka saara data ek hi script se banata hai
import os
import glob
import random
import textwrap
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from ucimlrepo import fetch_ucirepo

random.seed(42)
np.random.seed(42)

RAW = "data/raw"
IMG = "data/images"
for d in [RAW, IMG, "data/processed", "models", "outputs/plots"]:
    os.makedirs(d, exist_ok=True)

# ---------- 1. SENSOR DATA (UCI AI4I 2020) ----------
ai4i = fetch_ucirepo(id=601)
sensor = pd.concat([ai4i.data.features, ai4i.data.targets], axis=1)
sensor.to_csv(f"{RAW}/ai4i2020.csv", index=False)
print("1. ai4i2020.csv saved:", sensor.shape)

# ---------- 2. MACHINE INFO (join table) ----------
info = pd.DataFrame({
    "Type": ["L", "M", "H"],
    "line_id": ["LINE-A", "LINE-B", "LINE-C"],
    "location": ["Bay 1", "Bay 2", "Bay 3"],
    "installed_year": [2015, 2018, 2021],
})
info.to_csv(f"{RAW}/machine_info.csv", index=False)
print("2. machine_info.csv saved:", info.shape)

# ---------- 3. MAINTENANCE NOTES ----------
machines = [f"M{i}" for i in range(1, 7)]
templates = {
    "High": [
        "Machine {m} mein bahut zyada overheating, motor band karna pada",
        "Oil leak severe hai, Machine {m} ke neeche oil jama ho raha hai",
        "Machine {m} se loud grinding noise aa rahi hai, emergency check chahiye",
        "Vibration bahut tez hai, Machine {m} shake ho rahi hai",
        "Tool bilkul toot gaya, Machine {m} ruk gayi",
    ],
    "Medium": [
        "Machine {m} mein thodi vibration hai, next shift mein check karna",
        "Tool wear badh raha hai, Machine {m} ka tool replace karna hoga",
        "Machine {m} thoda garam chal rahi hai, temperature monitor karein",
        "Coolant level kam hai Machine {m} par",
        "Machine {m} mein halki awaaz aa rahi hai",
    ],
    "Low": [
        "Machine {m} routine cleaning ho gayi",
        "Machine {m} ka daily log update kiya",
        "Machine {m} ki greasing schedule ke mutabiq hai",
        "Machine {m} sab theek chal rahi hai, sirf record ke liye",
        "Machine {m} ka filter check kiya, normal hai",
    ],
}
rows = []
for urgency, temps in templates.items():
    for _ in range(40):
        rows.append({"note": random.choice(temps).format(m=random.choice(machines)),
                     "urgency": urgency})
notes = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
notes.to_csv(f"{RAW}/maintenance_notes.csv", index=False)
print("3. maintenance_notes.csv saved:", notes.shape)
print(notes["urgency"].value_counts().to_string())

# ---------- 4. SOP PDF ----------
SOP = [
    ("1. Purpose", [
        "This manual describes how supervisors and technicians must respond to machine warning signs.",
        "Follow these steps before restarting any machine that has shown a fault.",
    ]),
    ("2. Warning Signs", [
        "Overheating: if the process temperature rises more than 10 K above normal, inspect the cooling system.",
        "Vibration: if vibration is strong or irregular, stop the machine and check the bearings and mounts.",
        "Tool wear: if tool wear crosses 200 minutes, schedule a tool replacement before the next shift.",
        "Torque: if torque stays above 60 Nm for more than 5 minutes, check the load and the spindle.",
    ]),
    ("3. Shutdown Steps", [
        "Step 1: press the emergency stop and confirm the spindle has fully stopped.",
        "Step 2: lock out the power supply and attach a maintenance tag.",
        "Step 3: record the time, machine ID and the warning sign in the maintenance log.",
        "Step 4: inform the shift supervisor before any restart attempt.",
    ]),
    ("4. Safety Rules", [
        "Always wear safety gloves and goggles when working near moving parts.",
        "Never bypass a guard or a sensor to keep the machine running.",
        "Only trained technicians may open the control panel.",
        "Keep the work area clear of oil spills; clean them immediately.",
    ]),
    ("5. Defect Handling", [
        "If a product is marked defective, move it to the red quarantine bin.",
        "Do not ship any product that failed the visual check until a supervisor approves it.",
        "Record the defect type (scratch, crack, porosity, or other) and the batch number.",
        "If more than 5 defective products appear in one hour, stop the line and call quality control.",
    ]),
    ("6. Escalation", [
        "If the machine cannot be fixed within 30 minutes, escalate to the maintenance manager.",
        "For any suspected risk to people, stop the line first and then report.",
        "Monthly reviews must include all unresolved warnings from the maintenance log.",
    ]),
]
c = canvas.Canvas(f"{RAW}/Machine_SOP.pdf", pagesize=A4)
W, H = A4
c.setTitle("Machine SOP")
for title, lines in SOP:
    y = H - 60
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, title)
    y -= 30
    c.setFont("Helvetica", 11)
    for line in lines:
        for wrapped in textwrap.wrap(line, 95):
            c.drawString(55, y, wrapped)
            y -= 16
        y -= 6
    c.showPage()
c.save()
print("4. Machine_SOP.pdf saved:", len(SOP), "pages")

# ---------- 5. CASTING IMAGES (synthetic, practice ke liye) ----------
def make_image(defective):
    img = Image.new("L", (256, 256), 170)
    d = ImageDraw.Draw(img)
    d.ellipse((30, 30, 226, 226), fill=190, outline=120, width=4)
    if defective:
        for _ in range(random.randint(2, 4)):
            x, y = random.randint(60, 190), random.randint(60, 190)
            d.line((x, y, x + random.randint(-60, 60), y + random.randint(-60, 60)),
                   fill=60, width=random.randint(3, 6))
        for _ in range(random.randint(1, 2)):
            x, y = random.randint(70, 180), random.randint(70, 180)
            d.ellipse((x, y, x + 20, y + 14), fill=80)
    arr = np.array(img).astype(float) + np.random.normal(0, 6, (256, 256))
    img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8")).convert("RGB")
    return img

split_sizes = {"train": 210, "val": 45, "test": 45}   # 300 per class
for split in split_sizes:
    for cls in ["ok", "defective"]:
        os.makedirs(f"{IMG}/{split}/{cls}", exist_ok=True)

for cls, is_def in [("ok", False), ("defective", True)]:
    k = 0
    for split, n in split_sizes.items():
        for i in range(n):
            make_image(is_def).save(f"{IMG}/{split}/{cls}/{cls}_{k:03d}.jpg", quality=92)
            k += 1
for split in split_sizes:
    ok_n = len(glob.glob(f"{IMG}/{split}/ok/*.jpg"))
    de_n = len(glob.glob(f"{IMG}/{split}/defective/*.jpg"))
    print(f"5. images {split}: ok={ok_n}, defective={de_n}")

print("\nSetup complete. Ab stage1_data.py mein JOIN_KEY = \"Type\" set karke run karein.")