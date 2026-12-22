# app.py
# Aplikasi Streamlit: deteksi kehadiran penghuni ruangan dari lima sensor lingkungan.
from pathlib import Path

import joblib
import pandas as pd
import sklearn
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

try:
    paket = joblib.load("model_final.joblib")
except Exception as galat:
    st.error("Model gagal dimuat, kemungkinan karena versi pustaka berbeda dari saat model "
             "dibuat. Buat ulang model dengan 'python train_model.py' pada lingkungan yang sama, "
             "lalu unggah ulang. Rincian: " + str(galat))
    st.stop()

model = paket["model"]
rentang = paket["rentang"]

# 2. Memeriksa kecocokan versi scikit-learn.
versi_model = paket.get("versi", {}).get("scikit-learn")
if versi_model and versi_model != sklearn.__version__:
    st.warning(f"Versi scikit-learn saat ini ({sklearn.__version__}) berbeda dari saat model "
               f"dibuat ({versi_model}). Hasil dapat berbeda atau tidak dapat dipercaya. "
               "Buat ulang model dengan train_model.py.")


def teks_rentang(nama):
    bawah, atas = rentang[nama]
    return f"Rentang pada data latih: {bawah:.4g} sampai {atas:.4g}."


# 3. Contoh nilai yang dapat langsung dicoba.
contoh = pd.DataFrame([
    {"Temperature": 20.5, "Humidity": 25.0, "Light": 0.0, "CO2": 440.0, "HumidityRatio": 0.0037},
    {"Temperature": 23.0, "Humidity": 27.0, "Light": 450.0, "CO2": 900.0, "HumidityRatio": 0.0047},
])[paket["kolom"]]
tabel_contoh = contoh.copy()
tabel_contoh["Perkiraan model"] = [paket["nama_kelas"][int(k)] for k in model.predict(contoh)]
with st.expander("Contoh nilai yang dapat dicoba"):
    st.write("Ketik nilai pada tabel ini ke formulir di bawah, lalu bandingkan hasilnya.")
    st.table(tabel_contoh)

# 4. Formulir lima sensor.
with st.form("form_sensor"):
    temperature = st.number_input(
        "Temperature (°C)", min_value=-10.0, max_value=50.0, value=21.0, step=0.1,
        help="Suhu ruangan dalam derajat Celsius. " + teks_rentang("Temperature"))
    humidity = st.number_input(
        "Humidity (kelembapan relatif, %)", min_value=0.0, max_value=100.0, value=27.0, step=0.1,
        help="Kelembapan relatif udara dalam persen. " + teks_rentang("Humidity"))
    light = st.number_input(
        "Light (Lux)", min_value=0.0, max_value=100000.0, value=0.0, step=1.0,
        help="Intensitas cahaya dalam Lux. " + teks_rentang("Light"))
    co2 = st.number_input(
        "CO2 (ppm)", min_value=0.0, max_value=10000.0, value=450.0, step=1.0,
        help="Konsentrasi karbon dioksida dalam ppm. " + teks_rentang("CO2"))
    humidity_ratio = st.number_input(
        "HumidityRatio (kg uap air per kg udara)", min_value=0.0, max_value=0.05,
        value=0.0040, step=0.0001, format="%.6f",
        help="Rasio kelembapan, besaran turunan dari suhu dan kelembapan relatif "
             "(bukan kelembapan relatif). " + teks_rentang("HumidityRatio"))
    tombol = st.form_submit_button("Prediksi status ruangan")

# 5. Memeriksa input dan memakai model ketika tombol ditekan.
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
    st.progress(peluang)
    st.caption("Peluang terisi 50% atau lebih dibaca sebagai TERISI (ambang 0,5). "
               "Semakin dekat ke 50%, semakin kurang pasti perkiraannya.")

    luar = [k for k in paket["kolom"]
            if not (rentang[k][0] <= data_baru[k].iloc[0] <= rentang[k][1])]
    if luar:
        st.warning("Nilai berikut di luar rentang data latih, sehingga hasilnya kurang dapat "
                   "dipercaya: " + ", ".join(luar))

# 6. Keterangan model dan batas aplikasi.
with st.expander("Tentang model"):
    info = paket.get("info_model", {})
    skor = paket.get("skor_uji", {})
    st.write(f"Algoritma: {info.get('algoritma', 'Random Forest')}, parameter: "
             f"{info.get('parameter', 'tidak tercatat')}.")
    st.write(f"Data latih: {info.get('jumlah_data_latih', 'tidak tercatat')} baris "
             "(Occupancy Detection, UCI, satu ruang kantor).")
    if skor:
        baris = pd.DataFrame(skor).T.rename(columns={"precision": "Precision",
                                                     "recall": "Recall", "f1": "F1"}).round(4)
        st.write("Skor pada dua berkas uji (kelas terisi), dihitung saat model dibuat:")
        st.table(baris)
    st.write("Ambang keputusan 0,5. Skor uji berlaku untuk data dan periode yang diuji, bukan jaminan.")

st.caption("Batas aplikasi: model dilatih dari data satu ruang kantor (Februari 2015). "
           "Hasil berupa perkiraan, bukan kepastian, dan belum diuji pada ruangan lain.")