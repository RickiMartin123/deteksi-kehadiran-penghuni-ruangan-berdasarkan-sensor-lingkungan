# app.py
# Aplikasi Streamlit: deteksi kehadiran penghuni ruangan dari lima sensor lingkungan.
# Final Project UAS Machine Learning - Kelompok 7 (Nagoya), Universitas Putera Batam.
from __future__ import annotations

import csv
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import base64
import altair as alt
import pandas as pd
import sklearn
import streamlit as st

# ---------------------------------------------------------------- identitas tugas
NAMA_KELOMPOK = "Kelompok 7 (Nagoya)"
NAMA_MK = "Machine Learning"
KAMPUS = "Universitas Putera Batam"
DOSEN_PENGAMPU = "Rifky Akbar Vetian, S.Kom., M.T.I"
URL_REPOSITORY = "https://github.com/RickiMartin123/deteksi-kehadiran-penghuni-ruangan-berdasarkan-sensor-lingkungan"
ANGGOTA = [
    ("Ricki Martin", "250210001", "Ketua"),
    ("Andi", "250210009", "Anggota"),
    ("Ihsan Riyanda Julio", "250210056", "Anggota"),
    ("Arya Satya Lie", "250210072", "Tidak berkontribusi"),
    ("Onesimus Zebua", "250210099", "Anggota"),
]

# ---------------------------------------------------------------- keterangan fitur
FITUR = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
INFO = {
    "Temperature": {"unit": "°C", "arti": "Suhu ruangan", "contoh": "21,50", "desimal": 2},
    "Humidity": {"unit": "%", "arti": "Kelembapan relatif udara", "contoh": "27,50", "desimal": 2},
    "Light": {"unit": "Lux", "arti": "Intensitas cahaya", "contoh": "430", "desimal": 2},
    "CO2": {"unit": "ppm", "arti": "Konsentrasi karbon dioksida", "contoh": "750", "desimal": 2},
    "HumidityRatio": {"unit": "kg/kg",
                      "arti": "Rasio kelembapan (turunan suhu dan kelembapan relatif)",
                      "contoh": "0,004250", "desimal": 6},
}
# Batas wajar untuk menolak isian yang tidak masuk akal (pilihan kelompok, bukan angka dari dataset).
BATAS = {"Temperature": (-10.0, 50.0), "Humidity": (0.0, 100.0), "Light": (0.0, 100000.0),
         "CO2": (0.0, 10000.0), "HumidityRatio": (0.0, 0.05)}
HARUS_POSITIF = ("Humidity", "CO2", "HumidityRatio")
PILIHAN_MANUAL = "(Isi manual)"
IKON = {"Temperature": "🌡️", "Humidity": "💧", "Light": "💡", "CO2": "🫁", "HumidityRatio": "⚗️"}

CSS = """
<style>
html, body, [class*="css"] {
    background-color: #0b1220;
    color: #e2e8f0;
}
[data-testid="stSidebar"] {
    background-color: #0b1220;
    border-right: 1px solid rgba(148,163,184,.16);
}
.block-container {padding-top: 1.3rem; padding-bottom: 2rem; max-width: 1180px;}
.hero {
    background: #0f172a;
    padding: 1.7rem 1.8rem; border-radius: 18px; color: #ffffff;
    box-shadow: 0 14px 34px rgba(2,132,199,.30); margin-bottom: 1.1rem;
}
.hero h1 {font-size: 1.75rem; margin: 0 0 .35rem 0; color: #ffffff; font-weight: 700;}
.hero p {margin: 0; font-size: .95rem; opacity: .95; color: #e0f2fe;}
.hero span.pill {
    display: inline-block; margin-top: .8rem; padding: .22rem .85rem;
    border-radius: 999px; background: rgba(255,255,255,.18); font-size: .75rem;
    letter-spacing: .02em; color: #e0f2fe;
}
.badge {display: inline-block; padding: .34rem .9rem; border-radius: 999px;
        font-size: .85rem; font-weight: 700; margin-right: .4rem;
        letter-spacing: .02em; white-space: nowrap;}
.badge-ok {background: rgba(16,185,129,.20); color: #6ee7b7;
           border: 1px solid rgba(16,185,129,.50);}
.badge-warn {background: rgba(245,158,11,.16); color: #fcd34d;
             border: 1px solid rgba(245,158,11,.50);}
.badge-info {background: rgba(59,130,246,.18); color: #93c5fd;
             border: 1px solid rgba(59,130,246,.45);}
.badge-sim {background: rgba(168,85,247,.18); color: #d8b4fe;
            border: 1px solid rgba(168,85,247,.50);}
.badge-empty {background: rgba(148,163,184,.08); color: #cbd5e1;
              border: 1px dashed rgba(148,163,184,.45);
              border-radius: 14px; padding: 1.1rem 1.4rem;
              font-size: .92rem; line-height: 1.7;}
.footer {border-top: 1px solid rgba(148,163,184,.28); margin-top: 1.6rem;
         padding-top: .9rem; font-size: .8rem; opacity: .85;
         line-height: 1.6; color: #94a3b8;}
div[data-testid="stMetric"] {background: rgba(148,163,184,.10); border-radius: 14px;
         border: 1px solid rgba(148,163,184,.26); padding: .7rem .9rem;}
div[data-baseweb="input"] input, div[data-baseweb="input"] textarea {
    color: #e2e8f0 !important; background: rgba(15,23,42,.55) !important;}
div[data-testid="stSlider"] div[role="slider"] {background: #0f766e;}
.stButton > button[kind="primary"] {background: #059669 !important;
    border: none !important; color: #ffffff !important; font-weight: 700 !important;
    font-size: 1.05rem !important; padding: .65rem 1.2rem !important;
    border-radius: 14px !important; box-shadow: 0 4px 14px rgba(16,185,129,.28) !important;}
.stButton > button[kind="secondary"] {background: rgba(59,130,246,.12) !important;
    border: 1px solid rgba(59,130,246,.45) !important; color: #bfdbfe !important;
    font-weight: 600 !important; font-size: 1.0rem !important; padding: .6rem 1.15rem !important;
    border-radius: 14px !important;}
.stButton > button:hover {filter: brightness(1.08);}

/* Tombol navigasi sidebar */
div[class*="st-key-nav_"] .stButton > button {
    justify-content: flex-start !important; min-height: 3.4rem; width: 100%;
    background: #111c33 !important; border: 1px solid rgba(148,163,184,.25) !important;
    color: #cbd5e1 !important; border-radius: 12px !important; box-shadow: none !important;}
div[class*="st-key-nav_"] .stButton > button p {font-size: 1.15rem !important; font-weight: 600;}
div[class*="st-key-nav_"] .stButton > button[kind="primary"] {
    background: #1d4ed8 !important; border: 2px solid #60a5fa !important; color: #ffffff !important;}

/* Tiga tombol bagian Mulai: biru hitam dengan outline biru */
div[class*="st-key-cta_"] .stButton > button {
    background: #0a1733 !important; border: 2px solid #3b82f6 !important; color: #ffffff !important;
    min-height: 3.4rem; border-radius: 14px !important; font-weight: 700 !important;
    box-shadow: none !important;}

/* Tombol contoh terisi (hijau) dan tidak terisi (merah) */
div[class*="st-key-contoh_terisi"] .stButton > button {
    background: #15803d !important; border: 1px solid #22c55e !important; color: #ffffff !important;}
div[class*="st-key-contoh_kosong"] .stButton > button {
    background: #b91c1c !important; border: 1px solid #ef4444 !important; color: #ffffff !important;}

/* Tema solid gelap */
html, body, .stApp {background: #141b2d !important;}
[data-testid="stHeader"] {background: #141b2d !important;}
[data-testid="stSidebar"] {background: #0f1524 !important;}
div[data-testid="stMetric"], div[data-testid="stForm"], div[data-testid="stExpander"] details {
    background: #1f2940 !important; border: 1px solid #34415e !important; border-radius: 16px !important;}
.hero {background: #27325a !important;}
.footer {color: #cbd5e1;}
div[class*="st-key-nav_"] .stButton > button {background: #1f2940 !important;}
div[class*="st-key-nav_"] .stButton > button[kind="primary"] {
    background: #0f766e !important; border-color: #2dd4bf !important;}

/* Tombol contoh ketiga dan Reset */
div[class*="st-key-contoh_co2"] .stButton > button {background: #b45309 !important; color: #fff !important;}
/* Tombol hapus riwayat: merah */
div[class*="st-key-hapus_permanen"] .stButton > button:enabled {
    background: #b91c1c !important; border: 1px solid #ef4444 !important; color: #ffffff !important;}

/* Tabel: teks panjang turun baris, tidak terpotong */
.tabel-wrap {overflow-x: auto; margin-bottom: .8rem;}
.tabel-wrap table {width: 100%; border-collapse: collapse; font-size: .84rem;}
.tabel-wrap th, .tabel-wrap td {border: 1px solid #34415e !important; padding: .4rem .55rem;
    text-align: left !important; vertical-align: top;}
.tabel-wrap th {background: #1f2940; font-weight: 600;}
.tabel-lebar td:last-child {min-width: 15rem;}
.tabel-wrap.tabel-lebar th:last-child {text-align: center !important;}

/* Animasi */
.stButton > button {transition: transform .15s ease, box-shadow .15s ease, filter .15s ease !important;}
.stButton > button:hover {transform: translateY(-3px); box-shadow: 0 8px 18px rgba(0,0,0,.45) !important;}
.stButton > button:active {transform: scale(.95);}
@keyframes muncul {from {opacity: 0; transform: translateY(18px) scale(.96);} to {opacity: 1; transform: none;}}
.kartu-hasil, img[alt^="Ruangan"] {animation: muncul .6s ease both;}
@media (prefers-reduced-motion: reduce) {* {animation: none !important; transition: none !important;}}
</style>
"""


def fmt(angka, desimal=2):
    """Format angka gaya Indonesia: titik ribuan, koma desimal."""
    try:
        teks = f"{float(angka):,.{desimal}f}"
    except (TypeError, ValueError):
        return str(angka)
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def format_input(fitur, nilai):
    return fmt(nilai, INFO[fitur]["desimal"])


def baca_angka(fitur, teks):
    """Baca isian gaya Indonesia: koma = desimal, titik = ribuan (1.047,50).

    Tanpa koma: pada Light dan CO2, titik yang diikuti tepat tiga angka dianggap ribuan
    (1.047 = 1047). Titik lain dianggap desimal (21.5 = 21,5).
    """
    t = str(teks).replace(" ", "")
    if "," in t:
        # wajib ada angka, sehingga isian seperti "-," atau "," langsung ditolak
        if not re.fullmatch(r"-?((\d{1,3}(\.\d{3})+|\d+)(,\d*)?|,\d+)", t):
            raise ValueError(t)
        t = t.replace(".", "").replace(",", ".")
    elif fitur in ("Light", "CO2") and re.fullmatch(r"-?[1-9]\d{0,2}(\.\d{3})+", t):
        t = t.replace(".", "")  # titik sebagai pemisah ribuan
    return float(t)


def kenali_pemisah(header):
    """Pilih pemisah yang menghasilkan nama kolom fitur paling banyak pada baris judul."""
    def cocok(pemisah):
        kolom = next(csv.reader([header], delimiter=pemisah), [])
        return (sum(k.strip() in FITUR for k in kolom), len(kolom))
    return max((",", ";", "\t"), key=cocok)


def label_id(nilai, desimal=2):
    """Ekspresi Vega agar angka pada grafik memakai titik ribuan dan koma desimal."""
    return (f"replace(replace(replace(format({nilai}, ',.{desimal}f'), /,/g, 'X'), "
            f"/[.]/g, ','), /X/g, '.')")


def tabel(df, kelas="tabel-biasa"):
    """Tabel statis yang membungkus teks panjang sehingga semua kolom terbaca."""
    st.markdown(f'<div class="tabel-wrap {kelas}">{df.to_html(index=False, border=0)}</div>',
                unsafe_allow_html=True)


NAMA_PARAMETER = {"n_estimators": "Jumlah pohon", "max_depth": "Kedalaman maksimum",
                  "min_samples_leaf": "Sampel minimum per daun"}


def teks_parameter(parameter):
    """Parameter model dalam kalimat biasa, bukan format kode."""
    if not isinstance(parameter, dict) or not parameter:
        return "-"
    return "; ".join(f"{NAMA_PARAMETER.get(k, k)}: "
                     f"{'tanpa batas' if v is None else fmt(v, 0)}" for k, v in parameter.items())


def ambil_pertama(kamus, *kunci, bawaan="-"):
    """Ambil nilai pertama yang ada, agar aplikasi tahan beda nama kunci versi model."""
    if isinstance(kamus, dict):
        for k in kunci:
            if k in kamus and kamus[k] is not None:
                return kamus[k]
    return bawaan


def rasio_kelembapan(suhu, kelembapan_pct, p_atm=1013.25):
    """Menghitung HumidityRatio (kg/kg) dari suhu dan kelembapan relatif (tekanan uap setara)."""
    if kelembapan_pct <= 0:
        return 0.0
    e_s = 6.112 * math.exp(17.67 * suhu / (suhu + 243.5))
    e = kelembapan_pct / 100.0 * e_s
    return 0.622 * e / (p_atm - e)


# ---------------------------------------------------------------- halaman
COL_HEAD = ["Waktu (UTC)", "Sumber input", "Status", "Kelas", "Prob. Terisi (%)",
            "Prob. Tidak terisi (%)", "Temperature (°C)", "Humidity (%)",
            "Light (Lux)", "CO2 (ppm)", "HumidityRatio (kg/kg)"]

if "halaman" not in st.session_state:
    st.session_state["halaman"] = "Beranda"


def pilih_halaman(halaman):
    """Callback tombol: Streamlit otomatis memuat ulang halaman sesudahnya."""
    st.session_state["halaman"] = halaman


st.set_page_config(page_title="Deteksi Kehadiran Penghuni Ruangan", page_icon="🏢",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    '<div class="hero">'
    '<h1>🏢 Deteksi Kehadiran Penghuni Ruangan</h1>'
    '<p>Memperkirakan apakah sebuah ruang kantor sedang <b>terisi</b> atau <b>kosong</b> '
    'dari lima pembacaan sensor lingkungan.</p>'
    '<span class="pill">Final Project UAS · Machine Learning · Kelompok 7 (Nagoya)</span>'
    '</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- memuat model
BERKAS_MODEL = Path(__file__).resolve().parent / "model_final.joblib"

if not BERKAS_MODEL.is_file():
    st.error("Model belum tersedia. Jalankan `python train_model.py` lebih dahulu, lalu letakkan "
             "`model_final.joblib` di folder yang sama dengan `app.py`.")
    st.stop()


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    return joblib.load(BERKAS_MODEL)


try:
    paket = muat_model()
except Exception as galat:
    st.error("Model gagal dimuat, kemungkinan karena versi pustaka berbeda dari saat model "
             "dibuat. Buat ulang model dengan `python train_model.py` pada lingkungan yang sama. "
             "Rincian: " + str(galat))
    st.stop()

model = paket["model"]
rentang = paket["rentang"]
nama_kelas = paket.get("nama_kelas", {0: "Tidak terisi", 1: "Terisi"})
versi_model = paket.get("versi", {}).get("scikit-learn")
id_model = paket.get("id_model")
info_model = paket.get("info_model", {})
teks_id_model = (f"ID model {id_model} (dibuat {paket.get('tanggal_dibuat', '-')} UTC)"
                 if id_model else "ID model tidak tercatat")

if versi_model and versi_model != sklearn.__version__:
    st.warning(f"Versi scikit-learn saat ini ({sklearn.__version__}) berbeda dari saat model "
               f"dibuat ({versi_model}). Hasil dapat berbeda. Buat ulang model dengan "
               "`train_model.py` pada lingkungan yang sama.")

# ---------------------------------------------------------------- keadaan sesi
contoh_nyata = {c["nama"]: c for c in paket.get("contoh_nyata", [])}
st.session_state["contoh_nyata"] = contoh_nyata
daftar_pilihan = [PILIHAN_MANUAL] + list(contoh_nyata)

if not contoh_nyata:
    st.warning("Model ini belum memuat contoh nyata, evaluasi, dan keterangan lain. Jalankan "
               "`train_model.py` versi terbaru, lalu unggah ulang `model_final.joblib`.")

if "history" not in st.session_state:
    st.session_state["history"] = []
if "pilihan_contoh" not in st.session_state:
    st.session_state["pilihan_contoh"] = (daftar_pilihan[1] if len(daftar_pilihan) > 1
                                          else PILIHAN_MANUAL)
if any(f"input_{f}" not in st.session_state for f in FITUR):
    awal = contoh_nyata.get(st.session_state["pilihan_contoh"])
    for f in FITUR:
        st.session_state[f"input_{f}"] = format_input(f, awal["nilai"][f]) if awal else ""


def isi_dari_contoh():
    """Callback: mengisi formulir dari contoh nyata yang dipilih."""
    contoh = st.session_state.get("contoh_nyata", {}).get(st.session_state.get("pilihan_contoh"))
    if contoh:
        for f in FITUR:
            st.session_state[f"input_{f}"] = format_input(f, contoh["nilai"][f])


def kosongkan_input():
    """Callback: mengosongkan seluruh isian formulir."""
    for f in FITUR:
        st.session_state[f"input_{f}"] = ""
    st.session_state["pilihan_contoh"] = PILIHAN_MANUAL
    st.session_state.pop("hasil", None)
    st.toast("Formulir dikosongkan", icon="🔄")


def hapus_riwayat():
    """Callback: menghapus seluruh riwayat sesi."""
    st.session_state["history"] = []
    st.session_state["yakin_hapus"] = False


def isi_contoh(nama):
    """Callback tombol contoh: isi formulir dan hapus hasil lama."""
    st.session_state["pilihan_contoh"] = nama
    st.session_state.pop("hasil", None)
    isi_dari_contoh()
    st.toast("Contoh dimasukkan ke formulir", icon="✅")


# ---------------------------------------------------------------- fungsi bantu
def periksa_masukan(teks):
    """Ubah isian teks menjadi angka dan kumpulkan semua kesalahan sekaligus."""
    nilai, galat = {}, []
    for f in FITUR:
        satuan = INFO[f]["unit"]
        contoh = INFO[f]["contoh"]
        mentah = str(teks.get(f, "")).strip()
        if mentah == "":
            galat.append(f"{f} belum diisi. Contoh isian: {contoh} {satuan}.")
            continue
        try:
            angka = baca_angka(f, mentah)
        except ValueError:
            galat.append(f"{f} harus berupa angka (contoh: {contoh} {satuan}). "
                         "Pakai koma untuk desimal dan titik untuk ribuan.")
            continue
        if not math.isfinite(angka):
            galat.append(f"{f} harus berupa angka biasa, bukan inf atau nan "
                         f"(contoh: {contoh} {satuan}).")
            continue
        bawah, atas = BATAS[f]
        if angka < bawah or angka > atas:
            galat.append(f"{f} bernilai {fmt(angka, INFO[f]['desimal'])} {satuan}, di luar batas. "
                         f"Nilai harus antara {fmt(bawah, INFO[f]['desimal'])} dan "
                         f"{fmt(atas, INFO[f]['desimal'])} {satuan} (contoh: {contoh}).")
            continue
        if f in HARUS_POSITIF and angka <= 0:
            galat.append(f"{f} harus lebih dari 0 {satuan}, bukan {fmt(angka, INFO[f]['desimal'])} (contoh: {contoh}).")
            continue
        nilai[f] = angka
    return nilai, galat


def cari_contoh_cocok(nilai):
    """Contoh nyata yang nilainya sama persis dengan isian, atau None."""
    for contoh in contoh_nyata.values():
        if all(abs(nilai[f] - round(contoh["nilai"][f], INFO[f]["desimal"])) < 1e-9 for f in FITUR):
            return contoh
    return None


def buat_interpretasi(nilai, kelas):
    """Bandingkan tiap nilai dengan median kelas pada data latih (gambaran sederhana)."""
    try:
        median = paket.get("median_kelas") or {}
        if 0 not in median or 1 not in median:
            return []
        nama = {0: "tidak terisi", 1: "terisi"}
        poin, dekat_terisi = [], 0
        for f in FITUR:
            d = INFO[f]["desimal"]
            m0, m1 = median[0][f], median[1][f]
            dekat = 1 if abs(nilai[f] - m1) < abs(nilai[f] - m0) else 0
            dekat_terisi += dekat
            lain = 1 - dekat
            poin.append(f"{f} {fmt(nilai[f], d)} {INFO[f]['unit']}: lebih dekat ke median ruangan "
                        f"{nama[dekat]} ({fmt(median[dekat][f], d)}) daripada ruangan {nama[lain]} "
                        f"({fmt(median[lain][f], d)}).")
        mayoritas = 1 if dekat_terisi >= 3 else 0
        if mayoritas != kelas:
            poin.append(f"Mayoritas fitur lebih dekat ke ruangan {nama[mayoritas]}, tetapi model "
                        f"memperkirakan ruangan {nama[kelas]} karena menggabungkan kelima fitur.")
        poin.append("Ini hanya perbandingan sederhana dengan median data latih, bukan penjelasan "
                    "sebab-akibat; keputusan akhir dibuat model dari kelima fitur sekaligus.")
        return poin
    except Exception:
        return []


# ---------------------------------------------------------------- sidebar (navigasi utama)
st.sidebar.markdown("### Halaman")
DAFTAR_HALAMAN = [("Beranda", "🏠"), ("Prediksi", "🔮"), ("Prediksi Berkas", "📂"), ("Riwayat", "🕘"),
                  ("Evaluasi Model", "📊"), ("Tentang", "ℹ️")]
for i, (nama_halaman, emoji) in enumerate(DAFTAR_HALAMAN):
    st.sidebar.button(
        f"{emoji}  {nama_halaman}", key=f"nav_{i}", width="stretch",
        type="primary" if st.session_state["halaman"] == nama_halaman else "secondary",
        on_click=pilih_halaman, args=(nama_halaman,))
st.sidebar.divider()
st.sidebar.markdown("### Ringkasan model")
st.sidebar.write(f"**Algoritma:** {info_model.get('algoritma', 'Random Forest')}")
st.sidebar.write(f"**Data latih:** {fmt(info_model.get('jumlah_data_latih', 0), 0)} baris")
st.sidebar.write(f"**Periode latih:** {info_model.get('periode_latih', '-')}")
jumlah_kelas = {int(k): v for k, v in paket.get("jumlah_kelas", {}).items()}
if jumlah_kelas:
    st.sidebar.write(f"**Terisi (kelas 1):** {fmt(jumlah_kelas.get(1, 0), 0)} baris  \n"
                     f"**Tidak terisi (kelas 0):** {fmt(jumlah_kelas.get(0, 0), 0)} baris")
st.sidebar.caption(teks_id_model)
st.sidebar.divider()
st.sidebar.markdown("### Identitas")
st.sidebar.write(f"{NAMA_KELOMPOK}  \n{NAMA_MK} · {KAMPUS}")
if DOSEN_PENGAMPU:
    st.sidebar.caption(f"Dosen: {DOSEN_PENGAMPU}")
if URL_REPOSITORY:
    st.sidebar.caption(f"Repo: {URL_REPOSITORY}")
st.sidebar.divider()
st.sidebar.caption("Aplikasi simulasi berbasis data historis UCI (2015), bukan pembacaan sensor "
                   "real-time.")

# ---------------------------------------------------------------- konten halaman
optimasi = paket.get("optimasi") or {}
df_contoh = pd.DataFrame([
    {"Waktu": "2015-02-04 17:51:00",
     "Suhu (°C)": fmt(23.18, 2), "Kelembapan (%)": fmt(27.272, 2),
     "Light (Lux)": fmt(426, 2), "CO2 (ppm)": fmt(721.25, 2),
     "HumidityRatio (kg/kg)": fmt(0.004792988, 6),
     "Status dataset": "Terisi (1)"},
    {"Waktu": "2015-02-04 18:07:00",
     "Suhu (°C)": fmt(23.00, 2), "Kelembapan (%)": fmt(27.20, 2),
     "Light (Lux)": fmt(0.0, 2), "CO2 (ppm)": fmt(681.5, 2),
     "HumidityRatio (kg/kg)": fmt(0.004727951, 6),
     "Status dataset": "Tidak terisi (0)"},
    {"Waktu": "2015-02-04 20:10:00",
     "Suhu (°C)": fmt(21.79, 2), "Kelembapan (%)": fmt(27.05, 2),
     "Light (Lux)": fmt(0.0, 2), "CO2 (ppm)": fmt(531.0, 2),
     "HumidityRatio (kg/kg)": fmt(0.004365912, 6),
     "Status dataset": "Tidak terisi (0)"},
    {"Waktu": "2015-02-04 20:19:59",
     "Suhu (°C)": fmt(21.70, 2), "Kelembapan (%)": fmt(26.89, 2),
     "Light (Lux)": fmt(0.0, 2), "CO2 (ppm)": fmt(530.0, 2),
     "HumidityRatio (kg/kg)": fmt(0.004315936, 6),
     "Status dataset": "Tidak terisi (0)"},
    {"Waktu": "2015-02-02 14:19:00",
     "Suhu (°C)": fmt(23.70, 2), "Kelembapan (%)": fmt(26.272, 2),
     "Light (Lux)": fmt(585.2, 2), "CO2 (ppm)": fmt(749.2, 2),
     "HumidityRatio (kg/kg)": fmt(0.004764163, 6),
     "Status dataset": "Terisi (1)"},
    {"Waktu": "2015-02-11 15:23:59",
     "Suhu (°C)": fmt(21.89, 2), "Kelembapan (%)": fmt(31.55, 2),
     "Light (Lux)": fmt(436.5, 2), "CO2 (ppm)": fmt(1047, 2),
     "HumidityRatio (kg/kg)": fmt(0.005129660, 6),
     "Status dataset": "Tidak terisi (0)"},
])

def render_beranda():
    st.markdown("#### Aplikasi ini memperkirakan kehadiran penghuni ruang kantor")
    st.write("Modelnya **Random Forest** yang dilatih dari lima sensor lingkungan sekitar satu "
             "ruang kantor di Februari 2015: suhu, kelembapan relatif, intensitas cahaya, "
             "konsentrasi karbon dioksida, dan rasio kelembapan. Data sumbernya berasal dari "
             "UCI Occupancy Detection; jumlah baris dan distribusi kelasnya dijelaskan di halaman "
             "**Tentang**.")
    st.write("Hasilnya bukan kepastian, melainkan peluang berapa besar ruangan sedang terisi.")
    st.markdown("#### Cara kerja singkat")
    with st.expander("Cara memakai aplikasi"):
        st.write("- Tekan salah satu **tombol contoh** atau isi kelima nilai sensor secara manual.")
        st.write("- Tekan **Prediksi status ruangan**. Aplikasi juga memeriksa konsistensi "
                 "HumidityRatio.")
        st.write("- Lihat **peluang terisi**, bandingkan dengan label dataset, dan simulasikan ambang keputusan.")
        st.write("- Catatan riwayat dan metrik lengkap di tab **Riwayat** dan **Evaluasi Model**.")

    st.markdown("#### Contoh baris dataset")
    st.caption("Contoh baris dari ketiga berkas: `datatraining.txt` (data latih), "
               "`datatest.txt` (uji sebelum data latih), dan `datatest2.txt` (uji sesudah). "
               "Nilai Light = 0 berarti tidak ada cahaya yang terukur.")
    tabel(df_contoh)

    st.markdown("#### Mulai")
    st.caption("Pilih halaman yang ingin dibuka.")
    kol_a, kol_b, kol_c = st.columns(3)
    with kol_a:
        st.button("▶ Masuk ke Prediksi", key="cta_prediksi", width="stretch",
                  on_click=pilih_halaman, args=("Prediksi",))
    with kol_b:
        st.button("📊 Lihat Evaluasi Model", key="cta_evaluasi", width="stretch",
                  on_click=pilih_halaman, args=("Evaluasi Model",))
    with kol_c:
        st.button("ℹ️ Buka Tab Tentang", key="cta_tentang", width="stretch",
                  on_click=pilih_halaman, args=("Tentang",))


def grafik_posisi_input(nilai):
    """Nilai input dibandingkan median tiap kelas pada data latih."""
    median = paket.get("median_kelas") or {}
    if 0 not in median or 1 not in median:
        return
    st.markdown("###### Posisi input terhadap median data latih")
    urutan = ["Input", "Median terisi", "Median kosong"]
    for kolom, f in zip(st.columns(len(FITUR)), FITUR):
        d = INFO[f]["desimal"]
        data = pd.DataFrame({"Jenis": urutan, "Nilai": [nilai[f], median[1][f], median[0][f]]})
        data["Teks"] = [fmt(v, d) for v in data["Nilai"]]
        # Sumbu diperbesar di sekitar ketiga nilai agar selisih tipis terlihat
        bawah, atas = float(data["Nilai"].min()), float(data["Nilai"].max())
        ruang = (atas - bawah) * 0.35 or abs(atas) * 0.05 or 1.0
        dasar = alt.Chart(data).encode(
            x=alt.X("Jenis:N", sort=urutan, title=None, axis=None),
            y=alt.Y("Nilai:Q", title=None,
                    scale=alt.Scale(domain=[bawah - ruang, atas + ruang], zero=False, nice=False),
                    axis=alt.Axis(labelExpr=label_id("datum.value", 4 if f == "HumidityRatio" else 2))),
        )
        # Titik, bukan batang: panjang batang akan menyesatkan bila sumbu tidak dari nol
        titik = dasar.mark_circle(size=170, opacity=1).encode(
            color=alt.Color("Jenis:N", legend=None, scale=alt.Scale(
                domain=urutan, range=["#3b82f6", "#22c55e", "#ef4444"])),
            tooltip=[alt.Tooltip("Jenis:N"), alt.Tooltip("Teks:N", title="Nilai")])
        # Label median terisi ditaruh di bawah titik agar tidak menimpa label input
        label = dict(color="#e2e8f0", fontSize=11)
        angka_titik = (
            dasar.transform_filter(alt.datum.Jenis != "Median terisi")
            .mark_text(dy=-14, **label).encode(text="Teks:N")
            + dasar.transform_filter(alt.datum.Jenis == "Median terisi")
            .mark_text(dy=16, **label).encode(text="Teks:N"))
        grafik = (titik + angka_titik).properties(
            height=220, title=alt.TitleParams([f, f"({INFO[f]['unit']})"]))
        kolom.altair_chart(grafik, width="stretch")
    st.caption("Biru: input · Hijau: median ruangan terisi · Merah: median ruangan kosong. "
               "Sumbu tidak dimulai dari nol.")


def render_massal():
    st.markdown("##### Prediksi banyak baris dari berkas")
    st.write("Unggah berkas CSV atau TXT dengan kolom: " + ", ".join(FITUR) +
             ". Kolom Occupancy (0/1) boleh disertakan untuk menghitung skor.")
    st.caption("Berkas berpemisah titik koma dibaca dengan format Indonesia (1.047 = seribu "
               "empat puluh tujuh, 21,5 = desimal). Berkas berpemisah koma atau tab memakai "
               "titik sebagai desimal (format asli UCI).")
    berkas = st.file_uploader("Pilih berkas", type=["csv", "txt"])
    if berkas is None:
        return
    try:
        baris_pertama = berkas.readline().decode("utf-8-sig", errors="ignore").strip()
        berkas.seek(0)
        pemisah = kenali_pemisah(baris_pertama)
        # dtype=str: angka tidak diubah pandas, sehingga "1.047" tidak terbaca 1,047
        df = pd.read_csv(berkas, sep=pemisah, dtype=str, engine="python",
                         encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
    except Exception:
        st.error("Berkas tidak dapat dibaca. Pastikan formatnya CSV atau TXT.")
        return
    kurang = [f for f in FITUR if f not in df.columns]
    if kurang:
        st.error("Kolom belum ada: " + ", ".join(kurang))
        return

    def ke_angka(kolom):
        def satu(v):
            t = str(v).strip()
            try:
                if pemisah == ";" or ("," in t and pemisah == "\t"):
                    return baca_angka(kolom.name, t)
                return float(t)
            except ValueError:
                return float("nan")
        return kolom.map(satu).astype(float)

    angka = df[FITUR].apply(ke_angka)
    sah = angka.notna().all(axis=1)
    for f in FITUR:
        sah &= angka[f].between(*BATAS[f])
        if f in HARUS_POSITIF:
            sah &= angka[f] > 0
    if not sah.any():
        st.error("Tidak ada baris yang sah. Periksa angka dan satuannya.")
        return
    if (~sah).any():
        st.warning(f"{fmt(int((~sah).sum()), 0)} baris dilewati karena kosong atau tidak sah.")
    hasil = df[sah].copy()
    hasil[FITUR] = angka[sah]
    hasil["Prediksi"] = model.predict(angka[sah])
    hasil["Peluang terisi (%)"] = (model.predict_proba(angka[sah])[:, 1] * 100).round(2)

    a, b, c = st.columns(3)
    a.metric("Baris diproses", fmt(len(hasil), 0))
    b.metric("Diprediksi terisi", fmt(int((hasil["Prediksi"] == 1).sum()), 0))
    c.metric("Diprediksi kosong", fmt(int((hasil["Prediksi"] == 0).sum()), 0))

    if "Occupancy" in hasil.columns:
        label = pd.to_numeric(hasil["Occupancy"], errors="coerce")
        ada = label.isin([0, 1])
        if ada.any():
            y, p = label[ada] == 1, hasil.loc[ada, "Prediksi"] == 1
            tp = int((y & p).sum())
            presisi = tp / max(int(p.sum()), 1)
            recall = tp / max(int(y.sum()), 1)
            f1 = 2 * tp / max(int(p.sum()) + int(y.sum()), 1)
            for kolom, (nama, skor) in zip(st.columns(4), [
                    ("Accuracy", float((y == p).mean())), ("Precision", presisi),
                    ("Recall", recall), ("F1", f1)]):
                kolom.metric(nama, fmt(skor, 3))

    tampil = hasil.head(1000).copy()
    for f in FITUR:
        tampil[f] = tampil[f].map(lambda v, d=INFO[f]["desimal"]: fmt(v, d))
    tampil["Peluang terisi (%)"] = tampil["Peluang terisi (%)"].map(fmt)
    st.dataframe(tampil, hide_index=True)
    st.caption("Tabel menampilkan paling banyak 1.000 baris; unduhan berisi semua baris.")
    st.download_button("⬇️ Unduh hasil (CSV)",
                       hasil.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       "hasil_prediksi.csv", "text/csv")


def ilustrasi_ruangan(terisi):
    """Gambar ruangan: lampu menyala dan ada orang bila terisi."""
    dinding = "#fde68a" if terisi else "#1e293b"
    lampu = "#facc15" if terisi else "#475569"
    isi = ('<polygon points="200,42 120,190 280,190" fill="#fef9c3" opacity=".75"/>'
           '<circle cx="200" cy="112" r="17" fill="#7c3aed"/>'
           '<path d="M170 172q0-38 30-38t30 38z" fill="#7c3aed"/>') if terisi else ""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 220">'
           f'<rect width="400" height="220" rx="18" fill="{dinding}"/>'
           f'<rect y="190" width="400" height="30" fill="#78350f"/>'
           f'<rect x="28" y="40" width="70" height="60" rx="6" fill="#0ea5e9" opacity=".7"/>'
           f'<rect x="199" width="2" height="28" fill="#64748b"/>'
           f'<path d="M178 44q22-32 44 0z" fill="{lampu}"/><g>{isi}'
           f'<animate attributeName="opacity" values="1;.78;1" dur="2s" repeatCount="indefinite"/></g>'
           f'<rect x="135" y="160" width="130" height="10" fill="#92400e"/>'
           f'<rect x="145" y="170" width="8" height="22" fill="#92400e"/>'
           f'<rect x="247" y="170" width="8" height="22" fill="#92400e"/></svg>')
    data = base64.b64encode(svg.encode()).decode()
    keterangan = "Ruangan terisi" if terisi else "Ruangan kosong"
    return (f'<img src="data:image/svg+xml;base64,{data}" alt="{keterangan}" '
            f'style="display:block;width:100%;max-width:460px;margin:0 auto 8px">')


def render_prediksi():
    st.markdown("##### Langkah 1 — Pilih contoh (opsional)")
    tombol_contoh = [("🟢 Contoh terisi", "contoh_terisi", "Contoh terisi (Test 2)"),
                     ("🔴 Contoh tidak terisi", "contoh_kosong", "Contoh kosong (Test 2)"),
                     ("🟠 Kosong, CO2 tinggi", "contoh_co2", "Contoh kosong dengan CO2 tinggi (Test 2)")]
    kolom = st.columns(4)
    for kol, (label, kunci, nama) in zip(kolom, tombol_contoh):
        if nama in contoh_nyata:
            kol.button(label, key=kunci, on_click=isi_contoh, args=(nama,), width="stretch")
    kolom[3].button("↺ Reset", key="reset", on_click=kosongkan_input, width="stretch")

    contoh_terpilih = contoh_nyata.get(st.session_state["pilihan_contoh"])
    if contoh_terpilih:
        st.caption(f"{contoh_terpilih['keterangan']} Waktu pencatatan: "
                   f"{contoh_terpilih['waktu']}. Status sebenarnya pada dataset: "
                   f"{nama_kelas[contoh_terpilih['label_sebenarnya']]}.")

    st.markdown("##### Langkah 2 — Formulir lima sensor")
    with st.form("form_sensor"):
        def _input(f):
          with st.container(border=True):
            bawah, atas = rentang[f]
            batas_bawah, batas_atas = BATAS[f]
            st.text_input(
                f"{IKON[f]} {f} ({INFO[f]['unit']})", key=f"input_{f}",
                placeholder=f"contoh: {INFO[f]['contoh']}",
                help=f"{INFO[f]['arti']}. Rentang data latih: {fmt(bawah, INFO[f]['desimal'])} sampai "
                     f"{fmt(atas, INFO[f]['desimal'])} {INFO[f]['unit']}. Batas isian: "
                     f"{fmt(batas_bawah, INFO[f]['desimal'])} sampai "
                     f"{fmt(batas_atas, INFO[f]['desimal'])}."
                     + (" Titik diikuti tiga angka dibaca ribuan (1.047 = 1047); "
                        "desimal memakai koma." if f in ("Light", "CO2") else ""))

        kol_kiri, kol_kanan = st.columns(2)
        with kol_kiri:
            _input("Temperature")
            _input("Humidity")
        with kol_kanan:
            _input("Light")
            _input("CO2")
        _input("HumidityRatio")
        tombol = st.form_submit_button("Prediksi status ruangan", width="stretch")

    st.markdown("##### Langkah 3 — Hasil prediksi")

    if tombol:
        teks = {f: st.session_state.get(f"input_{f}", "") for f in FITUR}
        nilai, galat = periksa_masukan(teks)
        if galat:
            st.session_state["hasil"] = {"galat": galat}
        else:
            data_baru = pd.DataFrame([nilai])[paket["kolom"]]
            kelas = int(model.predict(data_baru)[0])
            proba = model.predict_proba(data_baru)[0]
            p1 = float(min(max(proba[1], 0.0), 1.0))
            p0 = float(min(max(proba[0], 0.0), 1.0))
            cocok = cari_contoh_cocok(nilai)
            waktu = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            hr_selisih = abs(rasio_kelembapan(nilai["Temperature"], nilai["Humidity"])
                             - nilai["HumidityRatio"])
            st.session_state["hasil"] = {
                "kelas": kelas, "p1": p1, "p0": p0, "nilai": nilai, "waktu": waktu,
                "cocok_nama": cocok["nama"] if cocok else None,
                "cocok_waktu": cocok["waktu"] if cocok else None,
                "cocok_label": cocok["label_sebenarnya"] if cocok else None,
                "hr_selisih": hr_selisih,
            }
            st.session_state["history"].insert(0, {
                "Waktu (UTC)": waktu,
                "Sumber input": f"Contoh nyata: {cocok['nama']}" if cocok else "Manual",
                "Status": nama_kelas[kelas],
                "Kelas": kelas,
                "Prob. Terisi (%)": round(p1 * 100, 2),
                "Prob. Tidak terisi (%)": round(p0 * 100, 2),
                "Temperature (°C)": round(nilai["Temperature"], 2),
                "Humidity (%)": round(nilai["Humidity"], 2),
                "Light (Lux)": round(nilai["Light"], 2),
                "CO2 (ppm)": round(nilai["CO2"], 2),
                "HumidityRatio (kg/kg)": round(nilai["HumidityRatio"], 6),
            })

    hasil = st.session_state.get("hasil")
    if not hasil:
        st.info("Belum ada prediksi. Isi formulir di atas lalu tekan tombol **Prediksi status "
                "ruangan**.")
    elif hasil.get("galat"):
        st.error("Isian belum dapat diproses. Perbaiki hal berikut:")
        for pesan in hasil["galat"]:
            st.write("- " + pesan)
    else:
        kelas, p1, p0 = hasil["kelas"], hasil["p1"], hasil["p0"]
        nilai = hasil["nilai"]
        warna = "#166534" if kelas == 1 else "#991b1b"
        peluang = p1 if kelas == 1 else p0
        st.markdown(
            f'<div class="kartu-hasil" style="background:{warna};border-radius:20px;'
            f'padding:28px 20px;text-align:center;color:#fff;margin-bottom:12px">'
            f'<div style="font-size:2.1rem;font-weight:800">Ruangan {nama_kelas[kelas].upper()}</div>'
            f'<div style="font-size:3.2rem;font-weight:800;line-height:1.2">{fmt(peluang * 100, 2)}%</div>'
            f'<div>peluang {nama_kelas[kelas].lower()}</div></div>', unsafe_allow_html=True)
        st.markdown(ilustrasi_ruangan(kelas == 1), unsafe_allow_html=True)
        st.caption(f"Ambang model 0,50 · Waktu prediksi (UTC): {hasil['waktu']}")

        with st.expander("Simulasi ambang keputusan"):
            ambang = st.select_slider(
                "Simulasi ambang keputusan (hanya simulasi; model tetap 0,50)",
                options=[round(i * 0.05, 2) for i in range(1, 20)], value=0.5,
                format_func=fmt, key="slider_threshold")
            label_simulasi = nama_kelas[1 if p1 >= ambang else 0]
            kol_sim, _ = st.columns([1, 4])
            with kol_sim:
                if p1 >= ambang:
                    st.success(f"Perkiraan dengan ambang ini: ruangan {label_simulasi.upper()}")
                else:
                    st.info(f"Perkiraan dengan ambang ini: ruangan {label_simulasi.upper()}")
            st.caption(f"Peluang terisi {fmt(p1 * 100, 2)}%; ambang = {fmt(ambang * 100)}%.")

        st.markdown("###### Perbandingan dengan label dataset")
        if hasil["cocok_nama"]:
            sebenarnya = hasil["cocok_label"]
            nama_sebenarnya = nama_kelas[sebenarnya].lower()
            rincian = (f"Nilai input sama dengan contoh nyata **{hasil['cocok_nama']}** "
                       f"(waktu {hasil['cocok_waktu']}). Status sebenarnya pada dataset: "
                       f"**{nama_sebenarnya}**.")
            if kelas == sebenarnya:
                st.markdown('<span class="badge badge-ok">sesuai dataset</span>', unsafe_allow_html=True)
                st.write("Prediksi model sama dengan label asli. " + rincian)
            else:
                st.markdown('<span class="badge badge-warn">berbeda dari dataset</span>',
                            unsafe_allow_html=True)
                st.write("Prediksi model tidak sama dengan label asli, jadi ini salah satu kesalahan "
                         "model (lihat tab Evaluasi Model). " + rincian)
        else:
            st.markdown('<span class="badge badge-info">tidak dapat dibandingkan</span>',
                        unsafe_allow_html=True)
            st.write("Nilai isian tidak sama persis dengan contoh dari dataset, sehingga hasil "
                     "tidak dapat dibandingkan dengan label asli.")

        hr_selisih = hasil.get("hr_selisih")
        if hr_selisih is not None:
            if abs(hr_selisih) <= 0.0004:
                st.caption(f"✅ Konsistensi HumidityRatio: selisih {fmt(hr_selisih, 6)} kg/kg — "
                           "sesuai pembacaan sensor.")
            else:
                st.warning(f"⚠️ Konsistensi HumidityRatio: selisih {fmt(hr_selisih, 6)} kg/kg "
                           "(rumus tekanan uap setara). Pembacaan sensor kemungkinan tidak "
                           "konsisten.")

        luar = [f for f in FITUR if not (rentang[f][0] <= nilai[f] <= rentang[f][1])]
        if luar:
            st.warning("Nilai berikut di luar rentang data latih, sehingga hasil kurang dapat "
                       "dipercaya: " + ", ".join(luar))

        st.markdown("###### Ringkasan input")
        tabel(pd.DataFrame([{"Fitur": f, "Arti": INFO[f]["arti"],
                             "Nilai": fmt(nilai[f], INFO[f]["desimal"]),
                             "Satuan": INFO[f]["unit"]} for f in FITUR]))

        interpretasi = buat_interpretasi(nilai, kelas)
        if interpretasi:
            with st.expander("Interpretasi singkat (perbandingan dengan median tiap kelas)"):
                for poin in interpretasi:
                    st.write("- " + poin)

        grafik_posisi_input(nilai)


def render_riwayat():
    st.markdown("##### Riwayat prediksi sesi ini")
    st.info("Riwayat hanya tersimpan sementara pada sesi browser ini dan hilang jika halaman "
            "di-refresh atau tab ditutup. Gunakan tombol unduh untuk menyimpannya. Semua stempel "
            "waktu memakai zona waktu UTC.")
    riwayat = st.session_state.get("history", [])
    df_riwayat = pd.DataFrame(riwayat, columns=COL_HEAD)
    m1, m2, m3 = st.columns(3)
    m1.metric("Total catatan", fmt(len(df_riwayat), 0))
    m2.metric("Terisi (1)", fmt(int((df_riwayat["Kelas"] == 1).sum()), 0))
    m3.metric("Tidak terisi (0)", fmt(int((df_riwayat["Kelas"] == 0).sum()), 0))

    f1, f2, f3 = st.columns([1.4, 1, 1])
    with f1:
        kata_kunci = st.text_input("Cari (waktu, nilai sensor, atau status)",
                                  key="cari_riwayat").strip()
    with f2:
        filter_status = st.selectbox("Filter status", ["Semua", "Terisi", "Tidak terisi"],
                                     key="filter_status")
    with f3:
        prob_min = st.slider("Probabilitas terisi minimum (%)", 0, 100, 0, key="prob_min")

    tersaring = df_riwayat.copy()
    if filter_status != "Semua":
        tersaring = tersaring[tersaring["Status"] == filter_status]
    if prob_min > 0:
        tersaring = tersaring[tersaring["Prob. Terisi (%)"] >= prob_min]

    # Salinan untuk ditampilkan (format angka Indonesia)
    tampil = tersaring.astype(object).copy()
    desimal_kolom = {"Prob. Terisi (%)": 2, "Prob. Tidak terisi (%)": 2, "Temperature (°C)": 2,
                     "Humidity (%)": 2, "Light (Lux)": 2, "CO2 (ppm)": 2, "HumidityRatio (kg/kg)": 6}
    for kolom, d in desimal_kolom.items():
        tampil[kolom] = tampil[kolom].map(lambda v, d=d: fmt(v, d))
    if kata_kunci:
        kena = tampil.astype(str).apply(
            lambda kol: kol.str.contains(kata_kunci, case=False, na=False, regex=False)).any(axis=1)
        tampil, tersaring = tampil[kena], tersaring[kena]

    st.caption(f"Menampilkan {fmt(len(tersaring), 0)} dari {fmt(len(df_riwayat), 0)} catatan.")
    st.dataframe(tampil, hide_index=True)

    if not riwayat:
        st.markdown(
            '<div class="badge-empty" style="width:100%;box-sizing:border-box;"><b>Belum ada '
            'prediksi.</b> Isi formulir di tab Prediksi, hasilnya akan tercatat di sini. '
            'Prediksi ini hanya tersimpan sesaat di sesi browser ini — jika halaman di-refresh atau '
            'tab ditutup, riwayat akan hilang.</div>', unsafe_allow_html=True)
    else:
        st.markdown("**Ringkasan prediksi sesi ini**")
        jumlah = df_riwayat["Status"].value_counts().rename_axis("Status").reset_index(name="Jumlah")
        batang = alt.Chart(jumlah).mark_bar(color="#3b82f6", cornerRadiusEnd=4).encode(
            x=alt.X("Status:N", sort=["Terisi", "Tidak terisi"], title="Status",
                    axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Jumlah:Q", title="Jumlah", scale=alt.Scale(domain=[0, int(jumlah["Jumlah"].max())]),
                    axis=alt.Axis(tickMinStep=1, labelExpr=label_id("datum.value", 0))),
        ).properties(height=260)
        st.altair_chart(batang, width="stretch")
        st.caption("Jumlah prediksi per kelas pada sesi ini.")

        urut = pd.DataFrame({"Prediksi ke": range(1, len(riwayat) + 1),
                             "Peluang": [r["Prob. Terisi (%)"] for r in reversed(riwayat)]})
        urut["Teks"] = urut["Peluang"].map(fmt)
        garis = alt.Chart(urut).mark_line(point=True, color="#3b82f6").encode(
            x=alt.X("Prediksi ke:O", title="Prediksi ke", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Peluang:Q", title="Peluang terisi (%)", scale=alt.Scale(domain=[0, 100]),
                    axis=alt.Axis(labelExpr=label_id("datum.value", 0))),
            tooltip=[alt.Tooltip("Prediksi ke:O"), alt.Tooltip("Teks:N", title="Peluang (%)")],
        ).properties(height=260)
        st.altair_chart(garis, width="stretch")
        st.caption("Peluang terisi per prediksi, urut dari yang pertama sampai terbaru.")

        st.download_button("⬇ Unduh riwayat (CSV)",
                           data=tersaring.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                           file_name="riwayat_prediksi.csv", mime="text/csv")
        st.divider()
        # Hapus dipisah dari Unduh dan perlu dicentang dulu agar tidak salah klik
        with st.expander("⚠️ Hapus riwayat"):
            yakin = st.checkbox("Saya yakin ingin menghapus seluruh riwayat sesi ini",
                                key="yakin_hapus")
            st.button("🗑 Hapus permanen", key="hapus_permanen", on_click=hapus_riwayat,
                      disabled=not yakin)


def grafik_kurva(data, seri, warna, judul, sumbu_x, sumbu_y):
    """Kurva dengan garis baseline putus-putus dan label sumbu."""
    skala = alt.Scale(domain=[0, 1])
    sumbu = alt.Axis(labelExpr=label_id("datum.value", 2))
    return alt.Chart(data, title=judul).mark_line(clip=True).encode(
        x=alt.X("x:Q", title=sumbu_x, scale=skala, axis=sumbu),
        y=alt.Y("y:Q", title=sumbu_y, scale=skala, axis=sumbu),
        color=alt.Color("Seri:N", scale=alt.Scale(domain=seri, range=warna),
                        legend=alt.Legend(orient="bottom", title=None, columns=2, labelLimit=0)),
        strokeDash=alt.StrokeDash("Baseline:N", legend=None,
                                  scale=alt.Scale(domain=["tidak", "ya"], range=[[1, 0], [6, 4]])),
        order="urutan:Q",
    ).properties(height=340)


def render_evaluasi():
    st.markdown("##### Evaluasi model final")
    st.write("Model final memakai **Random Forest** dengan kelas positif **1 (terisi)**. Kedua "
             "berkas uji dilaporkan terpisah dan tidak dipakai untuk memilih fitur atau parameter.")
    if versi_model:
        st.caption(f"Skor dihitung saat model dibuat dengan scikit-learn {versi_model}; angka di "
                   "notebook (Colab) dapat berbeda sangat tipis karena perbedaan versi pustaka.")

    evaluasi = paket.get("evaluasi") or {}
    if not evaluasi:
        st.warning("Keterangan evaluasi tidak ditemukan pada model. Jalankan `train_model.py` "
                   "versi terbaru.")
    else:
        baris_eval = []
        for nama, e in evaluasi.items():
            e = e if isinstance(e, dict) else {}
            baris_eval.append({
                "Berkas": nama,
                "Periode": ambil_pertama(e, "periode"),
                "Baris": fmt(ambil_pertama(e, "baris", bawaan=0), 0),
                "Accuracy": fmt(ambil_pertama(e, "accuracy", bawaan=0.0), 3),
                "Precision": fmt(ambil_pertama(e, "precision", bawaan=0.0), 3),
                "Recall": fmt(ambil_pertama(e, "recall", bawaan=0.0), 3),
                "F1": fmt(ambil_pertama(e, "f1", bawaan=0.0), 3),
                "ROC-AUC": fmt(ambil_pertama(e, "roc_auc", bawaan=0.0), 3),
                "PR-AP": fmt(ambil_pertama(e, "pr_ap", bawaan=0.0), 3),
            })
        tabel(pd.DataFrame(baris_eval))
        st.caption("Test 1 berasal dari periode sebelum data latih dan Test 2 dari periode "
                   "sesudahnya, sehingga Test 2 paling mirip dengan pemakaian sebenarnya.")

        st.markdown("###### Confusion matrix")
        kol_cm = st.columns(len(evaluasi))
        for kolom, (nama, e) in zip(kol_cm, evaluasi.items()):
            with kolom:
                e = e if isinstance(e, dict) else {}
                cm = e.get("cm")
                if not cm or len(cm) != 2 or len(cm[0]) != 2:
                    st.write(f"{nama}: data confusion matrix tidak tersedia.")
                    continue
                st.write(f"**{nama}** — {fmt(cm[0][1], 0)} false positive dan "
                         f"{fmt(cm[1][0], 0)} false negative dari "
                         f"{fmt(ambil_pertama(e, 'baris', bawaan=0), 0)} baris.")
                nama_sumbu = ["Tidak terisi", "Terisi"]
                data = pd.DataFrame([{"Aktual": nama_sumbu[i], "Prediksi": nama_sumbu[j],
                                      "Jumlah": cm[i][j], "Teks": fmt(cm[i][j], 0),
                                      "Persen": cm[i][j] / max(sum(cm[i]), 1)}
                                     for i in range(2) for j in range(2)])
                dasar = alt.Chart(data).encode(
                    x=alt.X("Prediksi:N", sort=nama_sumbu, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Aktual:N", sort=nama_sumbu))
                kotak = dasar.mark_rect().encode(tooltip=[alt.Tooltip("Aktual:N"), alt.Tooltip("Prediksi:N"),
                                                     alt.Tooltip("Teks:N", title="Jumlah")], color=alt.Color(
                    "Persen:Q", legend=None, scale=alt.Scale(range=["#111c33", "#2563eb"], domain=[0, 1])))
                angka_sel = dasar.mark_text(fontSize=20, fontWeight="bold", color="white").encode(
                    text=alt.Text("Teks:N"))
                st.altair_chart((kotak + angka_sel).properties(height=240), width="stretch")

        kepentingan = paket.get("kepentingan_fitur") or {}
        if kepentingan:
            st.markdown("###### Kepentingan fitur pada Random Forest")
            df_kep = pd.DataFrame(
                sorted(kepentingan.items(), key=lambda x: x[1], reverse=True),
                columns=["Fitur", "Kepentingan"])
            df_kep["Kepentingan"] = (df_kep["Kepentingan"] * 100).round(2)
            df_kep["Teks"] = df_kep["Kepentingan"].map(fmt)
            urutan_fitur = list(df_kep["Fitur"])
            dasar = alt.Chart(df_kep).encode(
                y=alt.Y("Fitur:N", sort=urutan_fitur, title=None),
                x=alt.X("Kepentingan:Q", title="Kepentingan (%)",
                        scale=alt.Scale(domain=[0, float(df_kep["Kepentingan"].max()) * 1.12]),
                        axis=alt.Axis(labelExpr=label_id("datum.value", 0))))
            st.altair_chart(
                (dasar.mark_bar(color="#3b82f6", cornerRadiusEnd=5).encode(
                    tooltip=[alt.Tooltip("Fitur:N"), alt.Tooltip("Teks:N", title="Kepentingan (%)")])
                 + dasar.mark_text(align="left", dx=5, color="#e2e8f0").encode(text="Teks:N")
                 ).properties(height=240), width="stretch")
            st.caption("Ukuran seberapa banyak tiap fitur dipakai model untuk memisahkan kedua "
                       "kelas. Ini bukan hubungan sebab-akibat, dan fitur yang saling berkorelasi "
                       "dapat berbagi kepentingan.")

        kurva = paket.get("kurva") or {}
        grid = kurva.get("grid")
        ada_kurva = [n for n in ("Test 1", "Test 2")
                     if isinstance(kurva.get(n), dict) and "tpr" in kurva[n]]
        if grid and ada_kurva:
            roc, pr, dasar_pr = [], [], []
            for n in ada_kurva:
                for i, x in enumerate(grid):
                    roc.append({"x": x, "y": kurva[n]["tpr"][i], "Seri": n, "Baseline": "tidak", "urutan": i})
                    pr.append({"x": x, "y": kurva[n]["precision"][i], "Seri": n, "Baseline": "tidak",
                               "urutan": i})
                # Baseline PR = proporsi ruangan terisi pada berkas uji itu
                cm = evaluasi[n]["cm"]
                proporsi = sum(cm[1]) / (sum(cm[0]) + sum(cm[1]))
                nama_dasar = f"Baseline {n} ({fmt(proporsi, 3)})"
                dasar_pr.append(nama_dasar)
                pr += [{"x": x, "y": proporsi, "Seri": nama_dasar, "Baseline": "ya", "urutan": x}
                       for x in (0, 1)]
            acak = "Baseline acak (0,500)"
            roc += [{"x": x, "y": x, "Seri": acak, "Baseline": "ya", "urutan": x} for x in (0, 1)]
            warna = ["#60a5fa", "#fb923c"][:len(ada_kurva)]
            kol_kurva = st.columns(2)
            with kol_kurva[0]:
                st.altair_chart(grafik_kurva(pd.DataFrame(roc), ada_kurva + [acak], warna + ["#94a3b8"],
                                             "Kurva ROC", "False Positive Rate", "True Positive Rate"),
                                width="stretch")
            with kol_kurva[1]:
                st.altair_chart(grafik_kurva(pd.DataFrame(pr), ada_kurva + dasar_pr, warna + warna,
                                             "Kurva Precision-Recall", "Recall", "Precision"),
                                width="stretch")
            st.caption("Garis putus-putus adalah baseline. Titik kurva disederhanakan menjadi 101 "
                       "titik agar ringan ditampilkan.")

    optimasi = paket.get("optimasi") or {}
    st.markdown("###### Optimasi parameter")
    if not optimasi:
        st.info("Keterangan optimasi belum tersimpan pada model ini. Jalankan `train_model.py` "
                "versi terbaru untuk menampilkan hasil GridSearchCV.")
    else:
        jumlah_kandidat = ambil_pertama(optimasi, "jumlah_kandidat", "kandidat", "n_kandidat")
        jumlah_lipatan = ambil_pertama(optimasi, "jumlah_lipatan", "jumlah_split", "lipatan")
        parameter_terpilih = ambil_pertama(optimasi, "parameter_terpilih", "parameter",
                                           "best_params", bawaan={})
        f1_terbaik = ambil_pertama(optimasi, "F1_CV_terbaik", "f1_cv", "best_score")
        f1_sd = ambil_pertama(optimasi, "F1_CV_SD", "sd_cv", "std")

        baris_opt = [{"Langkah": "Metode", "Nilai": "GridSearchCV pada data latih"},
                     {"Langkah": "Metrik pencarian", "Nilai": "F1 kelas terisi (positif = 1)"}]
        if jumlah_kandidat != "-":
            baris_opt.append({"Langkah": "Jumlah kandidat",
                              "Nilai": fmt(jumlah_kandidat, 0)})
        if jumlah_lipatan != "-":
            baris_opt.append({"Langkah": "Jumlah lipatan (TimeSeriesSplit)",
                              "Nilai": fmt(jumlah_lipatan, 0)})
        if parameter_terpilih:
            baris_opt.append({"Langkah": "Parameter terpilih",
                              "Nilai": teks_parameter(parameter_terpilih)})
        if f1_terbaik != "-":
            nilai_f1 = fmt(f1_terbaik, 3)
            if f1_sd != "-":
                nilai_f1 += f" (SD {fmt(f1_sd, 3)})"
            baris_opt.append({"Langkah": "F1 CV terbaik", "Nilai": nilai_f1})
        tabel(pd.DataFrame(baris_opt))
        st.caption("Grid divalidasi dengan validasi silang berurutan pada data latih; fold tanpa "
                   "kelas terisi dilewati agar metrik tetap terdefinisi.")

    cv = paket.get("perbandingan_cv") or []
    if cv:
        st.markdown("###### Perbandingan algoritma (validasi silang berurutan pada data latih)")
        baris_cv = []
        for b in cv:
            b = b if isinstance(b, dict) else {}
            baris_cv.append({
                "Algoritma": ambil_pertama(b, "Algoritma", "algoritma"),
                "F1 rata-rata": fmt(ambil_pertama(b, "F1 rata-rata", "F1_rata_rata",
                                                  bawaan=0.0), 3),
                "F1 SD": fmt(ambil_pertama(b, "F1 SD", "F1_SD", bawaan=0.0), 3),
                "Recall rata-rata": fmt(ambil_pertama(b, "Recall rata-rata", bawaan=0.0), 3),
                "Precision rata-rata": fmt(ambil_pertama(b, "Precision rata-rata", bawaan=0.0), 3),
                "Jumlah fold": fmt(ambil_pertama(b, "Jumlah fold", bawaan=0), 0),
            })
        tabel(pd.DataFrame(baris_cv))
        fold = paket.get("fold_dipakai") or []
        if fold:
            st.caption("Fold yang dipakai: " + ", ".join(str(i) for i in fold) +
                       ". Fold yang jatuh pada akhir pekan tanpa kelas terisi tidak dihitung. "
                       "Skor antarfold bervariasi besar, jadi selisih kecil antaralgoritma belum "
                       "dapat dianggap pasti.")

    contoh_salah = paket.get("contoh_kesalahan") or []
    if contoh_salah:
        st.markdown("###### Contoh kesalahan nyata (False Positive dan False Negative)")
        df_salah = pd.DataFrame([c for c in contoh_salah if isinstance(c, dict)])
        # Nama kolom lama pada model sebelumnya disesuaikan
        df_salah = df_salah.rename(columns={"Temperature (C)": "Temperature (°C)"})
        for kol in ("Peluang terisi (%)", "Light (Lux)", "CO2 (ppm)", "Temperature (°C)"):
            if kol in df_salah.columns:
                df_salah[kol] = df_salah[kol].map(fmt)
        tabel(df_salah, "tabel-lebar")

    with st.expander("Cara membaca metrik"):
        st.write("- **Precision**: seberapa tepat alarm Terisi. Precision rendah berarti banyak "
                 "salah alarm (ruangan kosong tetapi lampu atau pendingin tetap menyala).")
        st.write("- **Recall**: seberapa banyak ruangan terisi yang berhasil terdeteksi. Recall "
                 "rendah berarti ada penghuni terlewat (lampu atau pendingin berisiko dimatikan).")
        st.write("- **F1**: rata-rata harmonik precision dan recall, menjadi metrik utama.")
        st.write("- **ROC-AUC** dan **PR-AP**: kemampuan memisahkan kedua kelas pada berbagai "
                 "ambang; PR-AP lebih peka terhadap kelas terisi yang jumlahnya lebih sedikit.")


def render_tentang():
    st.markdown("##### Tentang aplikasi dan tugas")
    st.write("Aplikasi ini dibuat sebagai bagian dari tugas Final Project (UAS) mata kuliah "
             f"{NAMA_MK}, Program Studi Teknik Informatika, Fakultas Teknik dan Komputer, "
             f"{KAMPUS}. Aplikasi bukan produk komersial dan hanya untuk tujuan pembelajaran.")

    kol_id1, kol_id2 = st.columns(2)
    with kol_id1:
        st.markdown("###### Identitas kelompok")
        st.write(f"**{NAMA_KELOMPOK}**")
        if DOSEN_PENGAMPU:
            st.write(f"Dosen pengampu: {DOSEN_PENGAMPU}")
        if URL_REPOSITORY:
            st.write(f"Repository: {URL_REPOSITORY}")
        tabel(pd.DataFrame(
            [{"No.": i, "Nama": nama, "NPM": npm, "Peran": peran}
             for i, (nama, npm, peran) in enumerate(ANGGOTA, start=1)]))
    with kol_id2:
        st.markdown("###### Model tersimpan")
        st.write(f"- {teks_id_model}")
        st.write(f"- Algoritma: {info_model.get('algoritma', 'Random Forest')}")
        st.write(f"- {teks_parameter(info_model.get('parameter'))}")
        st.write(f"- Data latih: {fmt(info_model.get('jumlah_data_latih', 0), 0)} baris "
                 f"({info_model.get('periode_latih', '-')})")
        versi = paket.get("versi", {})
        if versi:
            st.write("- Lingkungan pembuat model: " +
                     ", ".join(f"{k} {v}" for k, v in versi.items()))

    st.markdown("##### Dataset")
    st.write("Sumber: **Occupancy Detection**, UCI Machine Learning Repository (ID 357), oleh "
             "Luis Candanedo, lisensi CC BY 4.0. "
             "https://archive.ics.uci.edu/dataset/357/occupancy+detection")
    st.write("Total 20.560 observasi dari tiga berkas bawaan sumber, tanpa pembagian acak: "
             f"`datatraining.txt` ({fmt(info_model.get('jumlah_data_latih', 8143), 0)} baris, "
             "untuk pelatihan dan validasi silang), `datatest.txt` (2.665 baris, periode sebelum "
             "data latih), dan `datatest2.txt` (9.752 baris, periode sesudah data latih). Satu "
             "baris adalah pembacaan gabungan sensor pada sekitar satu menit di satu ruang kantor, "
             "beserta status ada atau tidaknya penghuni.")
    st.write("Catatan: banyak baris data latih bernilai Light = 0, yaitu tidak ada cahaya yang "
             "terukur. CO2 tidak pernah bernilai 0 (terendah 412,75 ppm).")

    kamus = [{"Kolom": "date", "Arti": "Waktu pengukuran",
              "Satuan / nilai": "tahun-bulan-tanggal jam:menit:detik",
              "Rentang data latih": info_model.get("periode_latih", "-"),
              "Peran": "Waktu (bukan fitur)"}]
    for f in FITUR:
        bawah, atas = rentang[f]
        kamus.append({"Kolom": f, "Arti": INFO[f]["arti"], "Satuan / nilai": INFO[f]["unit"],
                      "Rentang data latih": f"{fmt(bawah, INFO[f]['desimal'])} sampai "
                                            f"{fmt(atas, INFO[f]['desimal'])}",
                      "Peran": "Fitur (X)"})
    kamus.append({"Kolom": "Occupancy", "Arti": "Status hunian ruangan",
                  "Satuan / nilai": "0 = tidak terisi, 1 = terisi", "Rentang data latih": "0 dan 1",
                  "Peran": "Target (y)"})
    tabel(pd.DataFrame(kamus))

    st.markdown("#### Contoh baris dataset")
    st.caption("Nilai ditampilkan sesuai satuan: Suhu 2 desimal, Kelembapan 2 desimal, Light/CO2 "
               "2 desimal, HumidityRatio 6 desimal. Nilai Light = 0 berarti tidak ada cahaya "
               "yang terukur.")
    tabel(df_contoh)

    st.markdown("##### Metodologi")
    st.write("- **Pembagian data**: tiga berkas bawaan dipertahankan sesuai fungsinya (latih, "
             "uji sebelum, uji sesudah), tanpa digabung lalu diacak.")
    st.write("- **Validasi**: TimeSeriesSplit (validasi silang berurutan) pada data latih; fold "
             "tanpa kelas terisi dilewati. Metrik utama F1 kelas terisi.")
    st.write("- **Perbandingan algoritma**: Logistic Regression, Decision Tree, dan Random Forest "
             "dengan pipeline dan lipatan yang sama.")
    if optimasi:
        st.write("- **Optimasi**: GridSearchCV pada data latih dengan metrik F1 kelas terisi.")
    st.write(f"- **Distribusi kelas latih**: {fmt(jumlah_kelas.get(1, 0), 0)} baris Terisi dan "
             f"{fmt(jumlah_kelas.get(0, 0), 0)} baris Kosong.")
    st.write("- **Model final**: Random Forest dengan 300 pohon, kedalaman maksimum 5, dan minimal "
             "5 sampel per daun (Tahap 13 notebook). Ambang keputusan 0,50.")
    st.write("- **Pencegahan kebocoran**: kolom `date` tidak dipakai sebagai fitur, dan data uji "
             "tidak dipakai untuk memilih fitur atau parameter.")

    st.markdown("##### Batas penggunaan")
    st.write("- Model dilatih dari satu ruang kantor pada Februari 2015, sehingga belum teruji "
             "pada ruangan, sensor, atau musim lain.")
    st.write("- Hasil berupa perkiraan, bukan kepastian, dan tidak dipakai untuk keputusan "
             "keselamatan.")
    st.write("- Pola pada data menunjukkan hubungan statistik, bukan sebab-akibat.")

    st.markdown("##### Penggunaan AI")
    st.write("Pembuatan kode aplikasi ini dibantu AI (Claude, Anthropic). Rincian pembagian kerja "
             "tercantum pada Pernyataan Penggunaan AI Generatif di notebook dan laporan.")


if st.session_state["halaman"] == "Beranda":
    render_beranda()
elif st.session_state["halaman"] == "Prediksi":
    render_prediksi()
elif st.session_state["halaman"] == "Prediksi Berkas":
    render_massal()
elif st.session_state["halaman"] == "Riwayat":
    render_riwayat()
elif st.session_state["halaman"] == "Evaluasi Model":
    render_evaluasi()
elif st.session_state["halaman"] == "Tentang":
    render_tentang()

st.markdown(
    '<div class="footer">'
    f'<b>{teks_id_model}</b> &nbsp;|&nbsp; '
    f'{info_model.get("algoritma", "Random Forest")} &nbsp;|&nbsp; '
    f'Data latih {fmt(info_model.get("jumlah_data_latih", 0), 0)} baris '
    f'({info_model.get("periode_latih", "-")})<br>'
    f'{NAMA_KELOMPOK} · {NAMA_MK} · {KAMPUS}<br>'
    'Aplikasi simulasi berbasis data historis UCI (2015), bukan pembacaan sensor real-time. '
    'Hasil berupa perkiraan, bukan kepastian.'
    '</div>',
    unsafe_allow_html=True,
)