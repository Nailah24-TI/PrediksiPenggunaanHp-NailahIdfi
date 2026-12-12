import joblib
import pandas as pd
import streamlit as st

NAMA_KELAS = {1: "Ringan", 2: "Cukup Ringan", 3: "Sedang", 4: "Berat", 5: "Sangat Berat"}

st.set_page_config(page_title="Prediksi Perilaku Pengguna Smartphone", page_icon="📱")


@st.cache_resource
def muat():
    return joblib.load("model_rf.joblib")


try:
    paket = muat()
except FileNotFoundError:
    st.error("File model_rf.joblib tidak ditemukan. Jalankan `python latih_model.py` terlebih dahulu.")
    st.stop()

model, peta, urutan = paket["model"], paket["peta"], paket["urutan_kolom"]
rata_kelas, batas = paket["rata_kelas"], paket["batas"]


def angka(kolom, label, tipe, langkah):
    kecil, besar = tipe(batas.loc["min", kolom]), tipe(batas.loc["max", kolom])
    return st.number_input(f"{label} ({kecil} - {besar})", min_value=kecil, max_value=besar,
                           value=tipe((kecil + besar) / 2), step=langkah)


st.title("📱 Prediksi Perilaku Pengguna Smartphone")
st.caption("Klasifikasi 5 kelas dengan Random Forest. Dataset: Mobile Device Usage and User Behavior (Kaggle).")

with st.form("form"):
    kiri, kanan = st.columns(2)
    with kiri:
        device = st.selectbox("Model perangkat", list(peta["Device Model"]))
        gender = st.selectbox("Gender", list(peta["Gender"]))
        usia = angka("Age", "Usia", int, 1)
        jumlah = angka("Number of Apps Installed", "Jumlah aplikasi terpasang", int, 1)
    with kanan:
        app = angka("App Usage Time (min/day)", "Pakai aplikasi, menit/hari", int, 1)
        layar = angka("Screen On Time (hours/day)", "Layar aktif, jam/hari", float, 0.1)
        baterai = angka("Battery Drain (mAh/day)", "Konsumsi baterai, mAh/hari", int, 1)
        data = angka("Data Usage (MB/day)", "Pemakaian data, MB/hari", int, 1)
    kirim = st.form_submit_button("Prediksi", type="primary")

if kirim:
    x = pd.DataFrame([{
        "Device Model": peta["Device Model"][device], "Gender": peta["Gender"][gender], "Age": usia,
        "App Usage Time (min/day)": app, "Screen On Time (hours/day)": layar,
        "Battery Drain (mAh/day)": baterai, "Number of Apps Installed": jumlah,
        "Data Usage (MB/day)": data,
    }])[urutan]

    kelas = int(model.predict(x)[0])
    peluang = model.predict_proba(x)[0]
    st.success(f"Pengguna ini masuk **KELAS {kelas}: {NAMA_KELAS[kelas]}** (keyakinan {peluang.max():.0%})")
    st.bar_chart(pd.Series(peluang, index=[f"Kelas {int(k)}" for k in model.classes_]))

    r = rata_kelas.loc[kelas]
    st.write(
        f"Rata-rata pengguna kelas {kelas}: aplikasi {r['App Usage Time (min/day)']:.0f} menit/hari, "
        f"layar aktif {r['Screen On Time (hours/day)']:.1f} jam/hari, baterai {r['Battery Drain (mAh/day)']:.0f} mAh/hari, "
        f"{r['Number of Apps Installed']:.0f} aplikasi terpasang, data {r['Data Usage (MB/day)']:.0f} MB/hari.")
    st.caption("Nama kelas (Ringan sampai Sangat Berat) adalah tafsiran dari rata-rata pemakaian, bukan label asli dataset.")

with st.expander("Tentang model"):
    st.write(f"Akurasi pada data uji (140 data): {paket['akurasi']:.0%}. Angka setinggi ini terjadi karena kelas pada dataset "
             "sangat mudah dipisahkan oleh fitur pemakaian, sehingga belum tentu berlaku pada data pengguna nyata.")
