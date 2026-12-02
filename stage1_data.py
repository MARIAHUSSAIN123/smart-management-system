# stage1_data.py - Stage 1: Data Engineering, EDA and Statistics
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# ---------- SETTINGS ----------
SENSOR_PATH = "data/raw/ai4i2020.csv"
MACHINE_PATH = "data/raw/machine_info.csv"
OUT_DIR = "data/processed"
PLOT_DIR = "outputs/plots"
MODEL_DIR = "models"
JOIN_KEY = "Type"
RANDOM_STATE = 42

TARGET = "Machine failure"
ID_COLS = ["UDI", "Product ID"]
FAILURE_MODE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
NUM_COLS = ["Air temperature", "Process temperature",
            "Rotational speed", "Torque", "Tool wear"]

for d in [OUT_DIR, PLOT_DIR, MODEL_DIR, "outputs"]:
    os.makedirs(d, exist_ok=True)

notes = []

def log(msg):
    print(msg)
    notes.append(msg)

# ---------- 1. LOAD ----------
df = pd.read_csv(SENSOR_PATH)
log(f"Loaded sensor data: {df.shape[0]} rows, {df.shape[1]} columns. Target = '{TARGET}'")

# ---------- 2. CLEANING ----------
log(f"Missing values: {int(df.isnull().sum().sum())}")
df = df.dropna()
dups = int(df.duplicated().sum())
df = df.drop_duplicates()
log(f"Duplicate rows removed: {dups}")

log("Non-positive values per numeric column:\n" + (df[NUM_COLS] <= 0).sum().to_string())
df = df[(df["Rotational speed"] > 0) & (df["Torque"] > 0) & (df["Tool wear"] >= 0)]
log(f"Rows after invalid-value filter: {len(df)}")

# ---------- 3. MERGE ----------
if os.path.exists(MACHINE_PATH):
    info = pd.read_csv(MACHINE_PATH)
    df = df.merge(info, on=JOIN_KEY, how="left")
    log(f"Merged with machine_info.csv on '{JOIN_KEY}'. Shape: {df.shape}")
else:
    log("machine_info.csv nahi mila, merge skip")

# ---------- 4. EDA PLOTS ----------
sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(x=TARGET, data=df, ax=ax)
ax.set_title("Target balance (0 = normal, 1 = failure)")
fig.savefig(f"{PLOT_DIR}/01_target_balance.png", bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flat, NUM_COLS):
    sns.histplot(df[col], kde=True, ax=ax)
    ax.set_title(col)
axes.flat[-1].axis("off")
fig.savefig(f"{PLOT_DIR}/02_distributions.png", bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(df[NUM_COLS + [TARGET]].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
ax.set_title("Correlation heat-map")
fig.savefig(f"{PLOT_DIR}/03_correlation.png", bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(x=TARGET, y="Torque", data=df, ax=axes[0])
sns.boxplot(x=TARGET, y="Tool wear", data=df, ax=axes[1])
axes[0].set_title("Torque: normal vs failure")
axes[1].set_title("Tool wear: normal vs failure")
fig.savefig(f"{PLOT_DIR}/04_failure_vs_torque_wear.png", bbox_inches="tight")
plt.close(fig)
log("EDA plots saved: 4 files in outputs/plots/")

# ---------- 5. OUTLIERS (IQR) ----------
for col in NUM_COLS:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
    log(f"Outliers in {col}: {n_out}")
log("Decision: outliers KEEP kiye, kyunki failures khud extreme values hote hain. Remove karne se signal khatam ho jaata.")

# ---------- 6. STATISTICS ----------
log("\nDescriptive statistics:\n" + df[NUM_COLS].describe().round(2).to_string())
log("\nCorrelation with target:\n" + df[NUM_COLS + [TARGET]].corr()[TARGET].round(3).to_string())

failed = df[df[TARGET] == 1]["Torque"]
normal = df[df[TARGET] == 0]["Torque"]
t, p = stats.ttest_ind(failed, normal, equal_var=False)
log(f"Welch t-test (Torque: failed vs normal): t={t:.3f}, p={p:.4g}")
log("Result: " + ("p < 0.05, difference significant hai" if p < 0.05 else "p >= 0.05, difference significant nahi"))

# ---------- 7. FEATURES ----------
df["temp_diff"] = df["Process temperature"] - df["Air temperature"]
df["power"] = df["Torque"] * df["Rotational speed"]
df["wear_band"] = pd.cut(df["Tool wear"], bins=[-1, 80, 160, 300],
                         labels=["Early", "Mid", "Late"]).astype(str)

df = df.drop(columns=[c for c in ID_COLS + FAILURE_MODE_COLS if c in df.columns])
df = pd.get_dummies(df, columns=list(df.select_dtypes("object").columns),
                    drop_first=True, dtype=int)

# ---------- 8. SPLIT 70/15/15 (stratified) ----------
X = df.drop(columns=[TARGET])
y = df[TARGET]
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, stratify=y_temp, random_state=RANDOM_STATE)

# ---------- 9. SCALE (fit on train only) ----------
scale_cols = [c for c in NUM_COLS + ["temp_diff", "power"] if c in X_train.columns]
scaler = StandardScaler()
X_train = X_train.copy()
X_val = X_val.copy()
X_test = X_test.copy()
X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
X_val[scale_cols] = scaler.transform(X_val[scale_cols])
X_test[scale_cols] = scaler.transform(X_test[scale_cols])

# ---------- 10. SAVE ----------
for name, Xp, yp in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
    out = Xp.copy()
    out[TARGET] = yp.values
    out.to_csv(f"{OUT_DIR}/{name}.csv", index=False)
    log(f"{name}: shape {out.shape}, failures = {int(yp.sum())}")

joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
joblib.dump(list(X.columns), f"{MODEL_DIR}/feature_columns.pkl")

# ---------- 11. DATA NOTE ----------
note = ("# Data Note - SmartFactory Assistant (Stage 1)\n\n"
        "Source: AI4I 2020 Predictive Maintenance (UCI), synthetic data.\n"
        f"Target: {TARGET}\n"
        "Split: stratified 70/15/15, scaler sirf train par fit.\n\n"
        "## Log\n" + "\n".join(notes) + "\n\n"
        "## Assumptions\n"
        "- Failure-mode columns (TWF, HDF, PWF, OSF, RNF) remove kiye: ye answer leak karte hain.\n"
        "- Outliers keep kiye.\n\n"
        "## Limitations\n"
        "- AI4I synthetic hai, failures rare hain (~3.4%), class imbalance zyada hai.\n"
        "- Sensor data aur product images alag factories se hain.\n")
with open("outputs/data_note.md", "w", encoding="utf-8") as f:
    f.write(note)

print("\nStage 1 complete. Check: outputs/plots, data/processed, outputs/data_note.md")