"""Melatih Random Forest dan menyimpannya ke model_rf.joblib.
Jalankan sekali: python latih_model.py  (hasilnya sudah disertakan, jalankan ulang hanya bila data berubah)."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

TARGET = "User Behavior Class"
FITUR_PAKAI = ["App Usage Time (min/day)", "Screen On Time (hours/day)",
               "Battery Drain (mAh/day)", "Number of Apps Installed", "Data Usage (MB/day)"]

df = pd.read_csv("user_behavior_dataset.csv").drop(columns=["User ID", "Operating System"])  # fitur final laprak: 8 fitur

# label encoding alfabetis (sama dengan LabelEncoder di laporan)
peta = {k: {v: i for i, v in enumerate(sorted(df[k].unique()))} for k in ["Device Model", "Gender"]}
for k, m in peta.items():
    df[k] = df[k].map(m)

X, y = df.drop(columns=TARGET), df[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
pred = model.predict(X_te)
akurasi = accuracy_score(y_te, pred)
print("Akurasi data uji:", round(akurasi, 4), "| F1 weighted:", round(f1_score(y_te, pred, average="weighted"), 4))

joblib.dump({
    "model": model,
    "peta": peta,
    "urutan_kolom": list(X.columns),
    "rata_kelas": df.groupby(TARGET)[FITUR_PAKAI].mean().round(1),
    "batas": X.agg(["min", "max"]),
    "akurasi": float(akurasi),
}, "model_rf.joblib", compress=3)
print("Tersimpan: model_rf.joblib")
