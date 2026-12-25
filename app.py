# app.py
# Aplikasi Streamlit: deteksi kehadiran penghuni ruangan dari lima sensor lingkungan.
# Final Project UAS Machine Learning - Kelompok 7 (Nagoya), Universitas Putera Batam.
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

# ---------------------------------------------------------------- identitas tugas
NAMA_KELOMPOK = "Kelompok 7 (Nagoya)"
NAMA_MK = "Machine Learning"
KAMPUS = "Universitas Putera Batam"
DOSEN_PENGAMPU = "Rifky Akbar Vetian, S.Kom., M.T.I"
URL_REPOSITORY = ""          # isi tautan GitHub bila sudah ada
ANGGOTA = [
    ("Ricki Martin", "250210001", "Ketua"),
    ("Andi", "250210009", "Anggota"),
    ("Ihsan Riyanda Julio", "250210056", "Anggota"),
    ("Arya Satya Lie", "250210072", "Anggota"),
    ("Onesimus Zebua", "250210099", "Anggota"),
]

# ---------------------------------------------------------------- keterangan fitur
FITUR = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
INFO = {
    "Temperature": {"unit": "°C", "arti": "Suhu ruangan", "contoh": "21.50", "desimal": 2},
    "Humidity": {"unit": "%", "arti": "Kelembapan relatif udara", "contoh": "27.50", "desimal": 2},
    "Light": {"unit": "Lux", "arti": "Intensitas cahaya", "contoh": "430", "desimal": 1},
    "CO2": {"unit": "ppm", "arti": "Konsentrasi karbon dioksida", "contoh": "750", "desimal": 1},
    "HumidityRatio": {"unit": "kg/kg",
                      "arti": "Rasio kelembapan (turunan suhu dan kelembapan relatif)",
                      "contoh": "0.004250", "desimal": 6},
}
# Batas wajar untuk menolak isian tidak masuk akal (pilihan kelompok, bukan dari dataset).
BATAS = {"Temperature": (-10.0, 50.0), "Humidity": (0.0, 100.0), "Light": (0.0, 100000.0),
         "CO2": (0.0, 10000.0), "HumidityRatio": (0.0, 0.05)}
HARUS_POSITIF = ("Humidity", "CO2", "HumidityRatio")
PILIHAN_MANUAL = "(Isi manual)"

CSS = """
<style>
.block-container {padding-top: 1.3rem; padding-bottom: 2rem; max-width: 1180px;}
.hero {background: linear-gradient(120deg, #0f766e 0%, #0284c7 100%); padding: 1.5rem 1.7rem;
       border-radius: 18px; color: #ffffff; box-shadow: 0 12px 28px rgba(2,102,150,.25);
       margin-bottom: 1.1rem;}
.hero h1 {font-size: 1.6rem; margin: 0 0 .4rem 0; color: #ffffff; font-weight: 700;}
.hero p {margin: 0; font-size: .95rem; opacity: .95;}
.hero span.pill {display: inline-block; margin-top: .8rem; padding: .2rem .7rem;
       border-radius: 999px; background: rgba(255,255,255,.20); font-size: .75rem;
       letter-spacing: .02em;}
.badge {display: inline-block; padding: .3rem .8rem; border-radius: 999px; font-size: .85rem;
        font-weight: 600;}
.badge-ok {background: #dcfce7; color: #166534;}
.badge-warn {background: #fef3c7; color: #92400e;}
.badge-info {background: #e0f2fe; color: #075985;}
.footer {border-top: 1px solid rgba(148,163,184,.45); margin-top: 1.6rem; padding-top: .9rem;
         font-size: .8rem; opacity: .85; line-height: 1.6;}
div[data-testid="stMetric"] {background: rgba(148,163,184,.12); border-radius: 14px;
         border: 1px solid rgba(148,163,184,.28); padding: .7rem .9rem;}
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
    return f"{nilai:.{INFO[fitur]['desimal']}f}"


def ambil_pertama(kamus, *kunci, bawaan="-"):
    """Ambil nilai pertama yang ada, agar aplikasi tahan beda nama kunci versi model."""
    if isinstance(kamus, dict):
        for k in kunci:
            if k in kamus and kamus[k] is not None:
                return kamus[k]
    return bawaan


# ---------------------------------------------------------------- halaman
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
if not Path("model_final.joblib").is_file():
    st.error("Model belum tersedia. Jalankan `python train_model.py` lebih dahulu, lalu letakkan "
             "`model_final.joblib` di folder yang sama dengan `app.py`.")
    st.stop()


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    return joblib.load("model_final.joblib")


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
    st.warning("Model ini belum memuat contoh nyata dan keterangan evaluasi. Jalankan "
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
    contoh = st.session_state.get("contoh_nyata", {}).get(st.session_state.get("pilihan_contoh"))
    if contoh:
        for f in FITUR:
            st.session_state[f"input_{f}"] = format_input(f, contoh["nilai"][f])


def kosongkan_input():
    for f in FITUR:
        st.session_state[f"input_{f}"] = ""
    st.session_state["pilihan_contoh"] = PILIHAN_MANUAL


def hapus_riwayat():
    st.session_state["history"] = []


# ---------------------------------------------------------------- fungsi bantu
def periksa_masukan(teks):
    """Ubah isian teks menjadi angka dan kumpulkan semua kesalahan sekaligus."""
    nilai, galat = {}, []
    for f in FITUR:
        satuan = INFO[f]["unit"]
        contoh = INFO[f]["contoh"]
        mentah = str(teks.get(f, "")).strip().replace(",", ".")
        if mentah == "":
            galat.append(f"{f} belum diisi. Contoh isian: {contoh} {satuan}.")
            continue
        try:
            angka = float(mentah)
        except ValueError:
            galat.append(f"{f} harus berupa angka tanpa pemisah ribuan "
                         f"(contoh: {contoh} {satuan}). Pakai titik atau koma untuk desimal.")
            continue
        if not math.isfinite(angka):
            galat.append(f"{f} harus berupa angka biasa, bukan inf atau nan "
                         f"(contoh: {contoh} {satuan}).")
            continue
        bawah, atas = BATAS[f]
        if angka < bawah or angka > atas:
            galat.append(f"{f} bernilai {angka:g} {satuan}, di luar batas. Nilai harus antara "
                         f"{bawah:g} dan {atas:g} {satuan} (contoh: {contoh}).")
            continue
        if f in HARUS_POSITIF and angka <= 0:
            galat.append(f"{f} harus lebih dari 0 {satuan}, bukan {angka:g} (contoh: {contoh}).")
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


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Ringkasan model")
    st.write(f"**Algoritma:** {info_model.get('algoritma', 'Random Forest')}")
    st.write(f"**Data latih:** {fmt(info_model.get('jumlah_data_latih', 0), 0)} baris")
    st.write(f"**Periode latih:** {info_model.get('periode_latih', '-')}")
    st.caption(teks_id_model)
    st.divider()
    st.markdown("### Cara pakai")
    st.write("1. Pilih contoh nyata atau isi manual lima sensor.")
    st.write("2. Tekan **Prediksi status ruangan**.")
    st.write("3. Baca peluang terisi dan bandingkan dengan label dataset.")
    st.divider()
    st.markdown("### Identitas")
    st.write(f"{NAMA_KELOMPOK}  \n{NAMA_MK} · {KAMPUS}")
    if DOSEN_PENGAMPU:
        st.caption(f"Dosen: {DOSEN_PENGAMPU}")
    if URL_REPOSITORY:
        st.caption(f"Repo: {URL_REPOSITORY}")
    st.divider()
    st.caption("Aplikasi simulasi berbasis data historis UCI (2015), bukan pembacaan sensor "
               "real-time.")

# ---------------------------------------------------------------- tab
tab_prediksi, tab_riwayat, tab_evaluasi, tab_tentang = st.tabs(
    ["🔎 Prediksi", "🕘 Riwayat", "📊 Evaluasi Model", "ℹ️ Tentang"])

# ================= TAB 1: PREDIKSI
with tab_prediksi:
    st.markdown("##### Langkah 1 — Pilih contoh nyata (opsional)")
    kol_pilih, kol_kosong = st.columns([3, 1])
    with kol_pilih:
        st.selectbox("Contoh pembacaan sensor nyata dari berkas Test 2", options=daftar_pilihan,
                     key="pilihan_contoh", on_change=isi_dari_contoh)
    with kol_kosong:
        st.write("")
        st.button("Kosongkan input", on_click=kosongkan_input, use_container_width=True)

    contoh_terpilih = contoh_nyata.get(st.session_state["pilihan_contoh"])
    if contoh_terpilih:
        st.caption(f"{contoh_terpilih['keterangan']} Waktu pencatatan: "
                   f"{contoh_terpilih['waktu']}. Status sebenarnya pada dataset: "
                   f"{nama_kelas[contoh_terpilih['label_sebenarnya']]}.")

    st.markdown("##### Langkah 2 — Formulir lima sensor")
    with st.form("form_sensor"):
        def _input(f):
            bawah, atas = rentang[f]
            batas_bawah, batas_atas = BATAS[f]
            st.text_input(
                f"{f} ({INFO[f]['unit']})", key=f"input_{f}",
                placeholder=f"contoh: {INFO[f]['contoh']}",
                help=f"{INFO[f]['arti']}. Rentang data latih: {bawah:.4g} sampai {atas:.4g} "
                     f"{INFO[f]['unit']}. Batas isian: {batas_bawah:g} sampai {batas_atas:g}.")

        kol_kiri, kol_kanan = st.columns(2)
        with kol_kiri:
            _input("Temperature")
            _input("Humidity")
        with kol_kanan:
            _input("Light")
            _input("CO2")
        _input("HumidityRatio")
        tombol = st.form_submit_button("Prediksi status ruangan", use_container_width=True)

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
            st.session_state["hasil"] = {
                "kelas": kelas, "p1": p1, "p0": p0, "nilai": nilai, "waktu": waktu,
                "cocok_nama": cocok["nama"] if cocok else None,
                "cocok_waktu": cocok["waktu"] if cocok else None,
                "cocok_label": cocok["label_sebenarnya"] if cocok else None,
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
        st.info("Belum ada prediksi. Isi formulir di atas lalu tekan tombol **Prediksi status ruangan**.")
    elif hasil.get("galat"):
        st.error("Isian belum dapat diproses. Perbaiki hal berikut:")
        for pesan in hasil["galat"]:
            st.write("- " + pesan)
    else:
        kelas, p1, p0 = hasil["kelas"], hasil["p1"], hasil["p0"]
        nilai = hasil["nilai"]
        warna = "normal" if kelas == 1 else "off"

        kol_hasil, kol_angka = st.columns([1.5, 1])
        with kol_hasil:
            if kelas == 1:
                st.success(f"### Ruangan {nama_kelas[kelas].upper()}")
            else:
                st.info(f"### Ruangan {nama_kelas[kelas].upper()}")
            st.caption(f"Ambang keputusan 0,5: peluang terisi 50% atau lebih dibaca TERISI. "
                       f"Waktu prediksi (UTC): {hasil['waktu']}.")
        with kol_angka:
            st.metric("Peluang terisi (1)", f"{fmt(p1 * 100, 2)} %")
            st.metric("Peluang tidak terisi (0)", f"{fmt(p0 * 100, 2)} %")

        st.progress(p1, text=f"Terisi (1): {fmt(p1 * 100, 2)}%")
        st.progress(p0, text=f"Tidak terisi (0): {fmt(p0 * 100, 2)}%")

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

        luar = [f for f in FITUR if not (rentang[f][0] <= nilai[f] <= rentang[f][1])]
        if luar:
            st.warning("Nilai berikut di luar rentang data latih, sehingga hasil kurang dapat "
                       "dipercaya: " + ", ".join(luar))

        st.markdown("###### Ringkasan input")
        st.dataframe(pd.DataFrame([{"Fitur": f, "Arti": INFO[f]["arti"],
                                    "Nilai": fmt(nilai[f], INFO[f]["desimal"]),
                                    "Satuan": INFO[f]["unit"]} for f in FITUR]).set_index("Fitur"))

        interpretasi = buat_interpretasi(nilai, kelas)
        if interpretasi:
            with st.expander("Interpretasi singkat (perbandingan dengan median tiap kelas)"):
                for poin in interpretasi:
                    st.write("- " + poin)

        st.caption(teks_id_model)

# ================= TAB 2: RIWAYAT
with tab_riwayat:
    st.markdown("##### Riwayat prediksi sesi ini")
    st.info("Riwayat hanya tersimpan sementara pada sesi browser ini dan hilang jika halaman "
            "di-refresh atau tab ditutup. Gunakan tombol unduh untuk menyimpannya. "
            "Semua stempel waktu memakai zona waktu UTC.")
    riwayat = st.session_state["history"]
    if not riwayat:
        st.write("Belum ada catatan. Jalankan prediksi pada tab Prediksi, hasilnya akan tercatat di sini.")
    else:
        df_riwayat = pd.DataFrame(riwayat)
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
        if kata_kunci:
            kena = tersaring.astype(str).apply(
                lambda kol: kol.str.contains(kata_kunci, case=False, na=False)).any(axis=1)
            tersaring = tersaring[kena]

        st.caption(f"Menampilkan {fmt(len(tersaring), 0)} dari {fmt(len(df_riwayat), 0)} catatan.")
        st.dataframe(tersaring, hide_index=True)

        kol_unduh, kol_hapus = st.columns(2)
        with kol_unduh:
            st.download_button("⬇ Unduh riwayat (CSV)",
                               data=tersaring.to_csv(index=False).encode("utf-8"),
                               file_name="riwayat_prediksi.csv", mime="text/csv",
                               use_container_width=True)
        with kol_hapus:
            st.button("🗑 Hapus riwayat", on_click=hapus_riwayat, use_container_width=True,
                      help="Menghapus seluruh catatan riwayat pada sesi ini secara permanen.")

# ================= TAB 3: EVALUASI MODEL
with tab_evaluasi:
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
                "Accuracy": fmt(ambil_pertama(e, "accuracy", bawaan=0.0), 4),
                "Precision": fmt(ambil_pertama(e, "precision", bawaan=0.0), 4),
                "Recall": fmt(ambil_pertama(e, "recall", bawaan=0.0), 4),
                "F1": fmt(ambil_pertama(e, "f1", bawaan=0.0), 4),
                "ROC-AUC": fmt(ambil_pertama(e, "roc_auc", bawaan=0.0), 4),
                "PR-AP": fmt(ambil_pertama(e, "pr_ap", bawaan=0.0), 4),
            })
        st.dataframe(pd.DataFrame(baris_eval), hide_index=True)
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
                st.dataframe(pd.DataFrame(
                    cm,
                    index=["Aktual: tidak terisi (0)", "Aktual: terisi (1)"],
                    columns=["Prediksi: tidak terisi (0)", "Prediksi: terisi (1)"]))

        kepentingan = paket.get("kepentingan_fitur") or {}
        if kepentingan:
            st.markdown("###### Kepentingan fitur pada Random Forest")
            df_kep = pd.DataFrame(
                sorted(kepentingan.items(), key=lambda x: x[1], reverse=True),
                columns=["Fitur", "Kepentingan"])
            df_kep["Kepentingan"] = (df_kep["Kepentingan"] * 100).round(2)
            st.dataframe(df_kep, hide_index=True, column_config={
                "Kepentingan": st.column_config.ProgressColumn(
                    "Kepentingan (%)", min_value=0, max_value=100, format="%.2f")})
            st.caption("Ukuran seberapa banyak tiap fitur dipakai model untuk memisahkan kedua "
                       "kelas. Ini bukan hubungan sebab-akibat, dan fitur yang saling berkorelasi "
                       "dapat berbagi kepentingan.")

        kurva = paket.get("kurva") or {}
        grid = kurva.get("grid")
        ada_kurva = [n for n in ("Test 1", "Test 2")
                     if isinstance(kurva.get(n), dict) and "tpr" in kurva[n]]
        if grid and ada_kurva:
            st.markdown("###### Kurva ROC dan Precision-Recall")
            kol_kurva = st.columns(2)
            with kol_kurva[0]:
                st.write("Kurva ROC — sumbu x false positive rate, sumbu y true positive rate")
                st.line_chart(pd.DataFrame({n: kurva[n]["tpr"] for n in ada_kurva}, index=grid))
            with kol_kurva[1]:
                st.write("Kurva Precision-Recall — sumbu x recall, sumbu y precision")
                st.line_chart(pd.DataFrame(
                    {n: kurva[n].get("precision", []) for n in ada_kurva}, index=grid))
            st.caption("Titik kurva disederhanakan menjadi 101 titik agar ringan ditampilkan.")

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
                              "Nilai": ", ".join(f"{k}: {v}" for k, v in parameter_terpilih.items())})
        if f1_terbaik != "-":
            nilai_f1 = fmt(f1_terbaik, 4)
            if f1_sd != "-":
                nilai_f1 += f" (SD {fmt(f1_sd, 4)})"
            baris_opt.append({"Langkah": "F1 CV terbaik", "Nilai": nilai_f1})
        st.dataframe(pd.DataFrame(baris_opt), hide_index=True)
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
                                                  bawaan=0.0), 4),
                "F1 SD": fmt(ambil_pertama(b, "F1 SD", "F1_SD", bawaan=0.0), 4),
                "Recall rata-rata": fmt(ambil_pertama(b, "Recall rata-rata", bawaan=0.0), 4),
                "Precision rata-rata": fmt(ambil_pertama(b, "Precision rata-rata", bawaan=0.0), 4),
                "Jumlah fold": fmt(ambil_pertama(b, "Jumlah fold", bawaan=0), 0),
            })
        st.dataframe(pd.DataFrame(baris_cv), hide_index=True)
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
        for kol in ("Peluang terisi (%)", "Light (Lux)", "CO2 (ppm)", "Temperature (C)"):
            if kol in df_salah.columns:
                df_salah[kol] = df_salah[kol].map(
                    lambda v: fmt(v, 2) if isinstance(v, (int, float)) else v)
        st.dataframe(df_salah, hide_index=True)

    with st.expander("Cara membaca metrik"):
        st.write("- **Precision**: seberapa tepat alarm Terisi. Precision rendah berarti banyak "
                 "salah alarm (ruangan kosong tetapi lampu atau pendingin tetap menyala).")
        st.write("- **Recall**: seberapa banyak ruangan terisi yang berhasil terdeteksi. Recall "
                 "rendah berarti ada penghuni terlewat (lampu atau pendingin berisiko dimatikan).")
        st.write("- **F1**: rata-rata harmonik precision dan recall, menjadi metrik utama.")
        st.write("- **ROC-AUC** dan **PR-AP**: kemampuan memisahkan kedua kelas pada berbagai "
                 "ambang; PR-AP lebih peka terhadap kelas terisi yang jumlahnya lebih sedikit.")

# ================= TAB 4: TENTANG
with tab_tentang:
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
        st.dataframe(pd.DataFrame(
            [{"No.": i, "Nama": nama, "NPM": npm, "Peran": peran}
             for i, (nama, npm, peran) in enumerate(ANGGOTA, start=1)]), hide_index=True)
    with kol_id2:
        st.markdown("###### Model tersimpan")
        st.write(f"- {teks_id_model}")
        st.write(f"- Algoritma: {info_model.get('algoritma', 'Random Forest')}")
        st.write(f"- Parameter: {info_model.get('parameter', '-')}")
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
                  "Satuan / nilai": "0 = tidak terisi, 1 = terisi",
                  "Rentang data latih": "0 dan 1", "Peran": "Target (y)"})
    st.dataframe(pd.DataFrame(kamus), hide_index=True)

    st.markdown("##### Metodologi")
    st.write("- **Pembagian data**: tiga berkas bawaan dipertahankan sesuai fungsinya "
             "(latih, uji sebelum, uji sesudah), tanpa digabung lalu diacak.")
    st.write("- **Validasi**: TimeSeriesSplit (validasi silang berurutan) pada data latih; fold "
             "tanpa kelas terisi dilewati. Metrik utama F1 kelas terisi.")
    st.write("- **Perbandingan algoritma**: Logistic Regression, Decision Tree, dan Random Forest "
             "dengan pipeline dan lipatan yang sama.")
    if optimasi:
        st.write("- **Optimasi**: GridSearchCV pada data latih dengan metrik F1 kelas terisi.")
    st.write("- **Model final**: Random Forest, konfigurasi terkunci n_estimators=300, "
             "max_depth=5, min_samples_leaf=5 (Tahap 13 notebook). Ambang keputusan 0,5.")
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

# ---------------------------------------------------------------- footer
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