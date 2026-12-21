# app.py
# Aplikasi Streamlit: deteksi kehadiran penghuni ruangan dari lima sensor lingkungan.
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Deteksi Kehadiran Penghuni Ruangan")
st.title("Aplikasi Deteksi Kehadiran Penghuni Ruangan")
st.write("Tujuan: memperkirakan apakah sebuah ruang kantor terisi atau kosong dari lima pembacaan sensor lingkungan.")
st.write("Petunjuk: isi kelima nilai sensor sesuai satuannya, lalu tekan tombol Prediksi.")

# 1. Memastikan model tersedia, lalu membukanya.
if not Path("model_final.joblib").is_file():
    st.error("Model belum tersedia. Jalankan train_model.py lebih dahulu, lalu letakkan "
             "model_final.joblib di folder yang sama dengan app.py.")
    st.stop()

paket = joblib.load("model_final.joblib")
model = paket["model"]
rentang = paket["rentang"]

# 2. Formulir lima sensor.
with st.form("form_sensor"):
    temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=50.0,
                                  value=21.0, step=0.1)
    humidity = st.number_input("Humidity (kelembapan relatif, %)", min_value=0.0,
                               max_value=100.0, value=27.0, step=0.1)
    light = st.number_input("Light (Lux)", min_value=0.0, max_value=100000.0,
                            value=0.0, step=1.0)
    co2 = st.number_input("CO2 (ppm)", min_value=0.0, max_value=10000.0,
                          value=450.0, step=1.0)
    humidity_ratio = st.number_input("HumidityRatio (kg uap air per kg udara)",
                                     min_value=0.0, max_value=0.05, value=0.0040,
                                     step=0.0001, format="%.6f")
    tombol = st.form_submit_button("Prediksi status ruangan")

# 3. Memeriksa input dan memakai model ketika tombol ditekan.
if tombol:
    isian = {
        "Temperature": temperature,
        "Humidity": humidity,
        "Light": light,
        "CO2": co2,
        "HumidityRatio": humidity_ratio,
    }

    masalah = [f"{nama} belum diisi." for nama, nilai in isian.items() if nilai is None]
    if not masalah:
        if isian["Humidity"] <= 0:
            masalah.append("Humidity harus lebih dari 0%.")
        if isian["CO2"] <= 0:
            masalah.append("CO2 harus lebih dari 0 ppm.")
        if isian["HumidityRatio"] <= 0:
            masalah.append("HumidityRatio harus lebih dari 0.")
    if masalah:
        for pesan in masalah:
            st.error(pesan)
        st.stop()

    data_baru = pd.DataFrame([isian])[paket["kolom"]]
    kelas = int(model.predict(data_baru)[0])
    peluang = float(model.predict_proba(data_baru)[0, 1])

    if kelas == 1:
        st.success(f"Perkiraan: ruangan {paket['nama_kelas'][kelas].upper()}")
    else:
        st.info(f"Perkiraan: ruangan {paket['nama_kelas'][kelas].upper()}")
    st.write(f"Peluang terisi: {peluang:.2%}")

    luar = [k for k in paket["kolom"]
            if not (rentang[k][0] <= data_baru[k].iloc[0] <= rentang[k][1])]
    if luar:
        st.warning("Nilai berikut di luar rentang data latih, sehingga hasilnya kurang dapat "
                   "dipercaya: " + ", ".join(luar))

st.caption("Batas aplikasi: model dilatih dari data satu ruang kantor (Februari 2015). "
           "Hasil berupa perkiraan, bukan kepastian, dan belum diuji pada ruangan lain.")