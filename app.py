# app.py
# Aplikasi Streamlit: deteksi kehadiran penghuni ruangan dari lima sensor lingkungan.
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
ANGGOTA = [
    ("Ricki Martin", "250210001"),
    ("Andi", "250210009"),
    ("Ihsan Riyanda Julio", "250210056"),
    ("Arya Satya Lie", "250210072"),
    ("Onesimus Zebua", "250210099"),
]
DOSEN_PENGAMPU = ""      # isi nama dosen bila ingin ditampilkan
URL_REPOSITORY = ""      # isi tautan GitHub bila ingin ditampilkan

# ---------------------------------------------------------------- keterangan fitur
FITUR = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
INFO = {
    "Temperature": {"unit": "°C", "arti": "Suhu ruangan", "contoh": "21.50", "desimal": 2},
    "Humidity": {"unit": "%", "arti": "Kelembapan relatif udara", "contoh": "27.50", "desimal": 2},
    "Light": {"unit": "Lux", "arti": "Intensitas cahaya", "contoh": "430", "desimal": 1},
    "CO2": {"unit": "ppm", "arti": "Konsentrasi karbon dioksida", "contoh": "750", "desimal": 1},
    "HumidityRatio": {"unit": "kg/kg",
                      "arti": "Rasio kelembapan (turunan dari suhu dan kelembapan relatif)",
                      "contoh": "0.004250", "desimal": 6},
}
# Batas wajar untuk menolak isian yang tidak masuk akal (pilihan kelompok, bukan angka dari dataset).
BATAS = {"Temperature": (-10.0, 50.0), "Humidity": (0.0, 100.0), "Light": (0.0, 100000.0),
         "CO2": (0.0, 10000.0), "HumidityRatio": (0.0, 0.05)}
HARUS_POSITIF = ("Humidity", "CO2", "HumidityRatio")
PILIHAN_MANUAL = "(Isi manual)"


def fmt(angka, desimal=2):
    """Format angka gaya Indonesia: titik ribuan dan koma desimal."""
    teks = f"{angka:,.{desimal}f}"
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def format_input(fitur, nilai):
    return f"{nilai:.{INFO[fitur]['desimal']}f}"


# ---------------------------------------------------------------- halaman dan model
st.set_page_config(page_title="Deteksi Kehadiran Penghuni Ruangan")
st.title("Aplikasi Deteksi Kehadiran Penghuni Ruangan")
st.write("Tujuan: memperkirakan apakah sebuah ruang kantor terisi atau kosong dari lima pembacaan sensor lingkungan.")
st.write("Petunjuk: pilih contoh nyata atau isi kelima nilai sensor sesuai satuannya, lalu tekan tombol Prediksi.")
st.caption("Catatan: aplikasi ini simulasi berbasis data historis UCI (2015), bukan pembacaan sensor real-time.")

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
versi_model = paket.get("versi", {}).get("scikit-learn")
id_model = paket.get("id_model")
teks_id_model = (f"ID model {id_model} (dibuat {paket.get('tanggal_dibuat', '-')} UTC)"
                 if id_model else "ID model tidak tercatat")
if versi_model and versi_model != sklearn.__version__:
    st.warning(f"Versi scikit-learn saat ini ({sklearn.__version__}) berbeda dari saat model "
               f"dibuat ({versi_model}). Hasil dapat berbeda atau tidak dapat dipercaya. "
               "Buat ulang model dengan train_model.py.")

# ---------------------------------------------------------------- keadaan sesi
contoh_nyata = {c["nama"]: c for c in paket.get("contoh_nyata", [])}
st.session_state["contoh_nyata"] = contoh_nyata
daftar_pilihan = [PILIHAN_MANUAL] + list(contoh_nyata)
if not contoh_nyata:
    st.warning("Model ini belum memuat contoh nyata, evaluasi, dan keterangan lain. Jalankan "
               "train_model.py versi terbaru, lalu unggah ulang model_final.joblib ke GitHub.")

if "history" not in st.session_state:
    st.session_state["history"] = []
if "pilihan_contoh" not in st.session_state:
    st.session_state["pilihan_contoh"] = daftar_pilihan[1] if len(daftar_pilihan) > 1 else PILIHAN_MANUAL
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


def hapus_riwayat():
    """Callback: menghapus seluruh riwayat sesi."""
    st.session_state["history"] = []


# ---------------------------------------------------------------- fungsi bantu
def periksa_masukan(teks):
    """Mengubah isian teks menjadi angka dan mengumpulkan semua kesalahan."""
    nilai, galat = {}, []
    for f in FITUR:
        satuan = INFO[f]["unit"]
        mentah = str(teks.get(f, "")).strip().replace(",", ".")
        if mentah == "":
            galat.append(f"{f} belum diisi.")
            continue
        try:
            angka = float(mentah)
        except ValueError:
            galat.append(f"{f} harus berupa angka (contoh: {INFO[f]['contoh']}). "
                         "Pakai titik atau koma untuk desimal, tanpa pemisah ribuan.")
            continue
        if not math.isfinite(angka):
            galat.append(f"{f} harus berupa angka biasa.")
            continue
        bawah, atas = BATAS[f]
        if angka < bawah or angka > atas:
            galat.append(f"{f} harus berada di antara {bawah:g} dan {atas:g} {satuan}.")
            continue
        if f in HARUS_POSITIF and angka <= 0:
            galat.append(f"{f} harus lebih dari 0.")
            continue
        nilai[f] = angka
    return nilai, galat


def cari_contoh_cocok(nilai):
    """Mengembalikan contoh nyata yang nilainya sama persis dengan isian, atau None."""
    for contoh in contoh_nyata.values():
        if all(abs(nilai[f] - round(contoh["nilai"][f], INFO[f]["desimal"])) < 1e-9 for f in FITUR):
            return contoh
    return None


def buat_interpretasi(nilai, kelas):
    """Membandingkan tiap nilai dengan median kelas pada data latih (gambaran sederhana)."""
    median = paket.get("median_kelas")
    if not median:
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
                    f"memperkirakan ruangan {nama[kelas]} karena menggabungkan kelima fitur sekaligus.")
    poin.append("Ini hanya perbandingan sederhana dengan median data latih, bukan penjelasan "
                "sebab-akibat; keputusan akhir dibuat model dari kelima fitur sekaligus.")
    return poin


# ---------------------------------------------------------------- tab
tab_prediksi, tab_riwayat, tab_evaluasi, tab_tentang = st.tabs(
    ["Prediksi", "Riwayat", "Evaluasi Model", "Tentang"])

# ================= TAB 1: PREDIKSI
with tab_prediksi:
    st.markdown("#### 1. Pilih contoh nyata (opsional)")
    kol_pilih, kol_kosong = st.columns([3, 1])
    with kol_pilih:
        st.selectbox("Contoh pembacaan sensor nyata dari berkas Test 2", options=daftar_pilihan,
                     key="pilihan_contoh", on_change=isi_dari_contoh)
    with kol_kosong:
        st.button("Kosongkan input", on_click=kosongkan_input)
    contoh_terpilih = contoh_nyata.get(st.session_state["pilihan_contoh"])
    if contoh_terpilih:
        st.caption(f"{contoh_terpilih['keterangan']} Waktu pencatatan: {contoh_terpilih['waktu']}. "
                   f"Status sebenarnya pada dataset: "
                   f"{paket['nama_kelas'][contoh_terpilih['label_sebenarnya']]}.")

    st.markdown("#### 2. Formulir lima sensor")
    with st.form("form_sensor"):
        kol_a, kol_b = st.columns(2)
        letak = {"Temperature": kol_a, "Humidity": kol_a, "Light": kol_a,
                 "CO2": kol_b, "HumidityRatio": kol_b}
        for f in FITUR:
            bawah, atas = rentang[f]
            batas_bawah, batas_atas = BATAS[f]
            with letak[f]:
                st.text_input(
                    f"{f} ({INFO[f]['unit']})", key=f"input_{f}",
                    placeholder=f"contoh: {INFO[f]['contoh']}",
                    help=f"{INFO[f]['arti']}. Rentang pada data latih: {bawah:.4g} sampai {atas:.4g} "
                         f"{INFO[f]['unit']}. Batas isian: {batas_bawah:g} sampai {batas_atas:g}.")
        tombol = st.form_submit_button("Prediksi status ruangan")

    st.markdown("#### 3. Hasil prediksi")
    if not tombol:
        st.info("Belum ada prediksi. Isi formulir lalu tekan tombol Prediksi.")
    else:
        teks = {f: st.session_state.get(f"input_{f}", "") for f in FITUR}
        nilai, galat = periksa_masukan(teks)
        if galat:
            for pesan in galat:
                st.error(pesan)
        else:
            data_baru = pd.DataFrame([nilai])[paket["kolom"]]
            kelas = int(model.predict(data_baru)[0])
            proba = model.predict_proba(data_baru)[0]
            p1 = float(min(max(proba[1], 0.0), 1.0))
            p0 = float(min(max(proba[0], 0.0), 1.0))
            label = paket["nama_kelas"][kelas]
            cocok_contoh = cari_contoh_cocok(nilai)
            waktu = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

            if kelas == 1:
                st.success(f"Perkiraan: ruangan {label.upper()}")
            else:
                st.info(f"Perkiraan: ruangan {label.upper()}")
            st.progress(p1, text=f"Terisi (1): {fmt(p1 * 100, 2)}%")
            st.progress(p0, text=f"Tidak terisi (0): {fmt(p0 * 100, 2)}%")
            st.caption(f"Waktu prediksi (UTC): {waktu}. Peluang terisi 50% atau lebih dibaca TERISI "
                       "(ambang 0,5).")
            if cocok_contoh:
                sebenarnya = cocok_contoh["label_sebenarnya"]
                nama_sebenarnya = paket["nama_kelas"][sebenarnya].lower()
                if kelas == sebenarnya:
                    st.write(f"Perbandingan dengan dataset: SESUAI. Status sebenarnya pada "
                             f"{cocok_contoh['waktu']} adalah {nama_sebenarnya}.")
                else:
                    st.write(f"Perbandingan dengan dataset: BERBEDA. Status sebenarnya pada "
                             f"{cocok_contoh['waktu']} adalah {nama_sebenarnya}, sehingga ini salah satu "
                             "kesalahan model (lihat tab Evaluasi Model).")
            st.caption(teks_id_model)

            luar = [f for f in FITUR if not (rentang[f][0] <= nilai[f] <= rentang[f][1])]
            if luar:
                st.warning("Nilai berikut di luar rentang data latih, sehingga hasilnya kurang dapat "
                           "dipercaya: " + ", ".join(luar))

            st.markdown("**Ringkasan input**")
            st.table(pd.DataFrame([{"Fitur": f, "Arti": INFO[f]["arti"],
                                    "Nilai": fmt(nilai[f], INFO[f]["desimal"]),
                                    "Satuan": INFO[f]["unit"]} for f in FITUR]).set_index("Fitur"))

            interpretasi = buat_interpretasi(nilai, kelas)
            if interpretasi:
                st.markdown("**Interpretasi singkat**")
                for poin in interpretasi:
                    st.write("- " + poin)

            st.session_state["history"].insert(0, {
                "Waktu (UTC)": waktu,
                "Sumber input": f"Contoh nyata: {cocok_contoh['nama']}" if cocok_contoh else "Manual",
                "Status": label,
                "Kelas": kelas,
                "Prob. Terisi (%)": round(p1 * 100, 2),
                "Prob. Tidak terisi (%)": round(p0 * 100, 2),
                "Temperature (°C)": round(nilai["Temperature"], 2),
                "Humidity (%)": round(nilai["Humidity"], 2),
                "Light (Lux)": round(nilai["Light"], 2),
                "CO2 (ppm)": round(nilai["CO2"], 2),
                "HumidityRatio (kg/kg)": round(nilai["HumidityRatio"], 6),
            })

# ================= TAB 2: RIWAYAT
with tab_riwayat:
    st.markdown("#### Riwayat prediksi sesi ini")
    st.info("Riwayat hanya tersimpan sementara pada sesi browser ini dan hilang jika halaman "
            "di-refresh atau tab ditutup. Gunakan tombol unduh bila ingin menyimpannya. "
            "Semua stempel waktu memakai zona waktu UTC.")
    riwayat = st.session_state["history"]
    if not riwayat:
        st.write("Belum ada catatan. Jalankan prediksi pada tab Prediksi, dan hasilnya akan tercatat di sini.")
    else:
        df_riwayat = pd.DataFrame(riwayat)
        m1, m2, m3 = st.columns(3)
        m1.metric("Total catatan", fmt(len(df_riwayat), 0))
        m2.metric("Terisi (1)", fmt(int((df_riwayat["Kelas"] == 1).sum()), 0))
        m3.metric("Tidak terisi (0)", fmt(int((df_riwayat["Kelas"] == 0).sum()), 0))

        f1, f2, f3 = st.columns([1.3, 1, 1])
        with f1:
            kata_kunci = st.text_input("Cari (waktu, nilai sensor, atau status)", key="cari_riwayat").strip()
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
            cocok = tersaring.astype(str).apply(
                lambda kolom: kolom.str.contains(kata_kunci, case=False, na=False)).any(axis=1)
            tersaring = tersaring[cocok]

        st.caption(f"Menampilkan {fmt(len(tersaring), 0)} dari {fmt(len(df_riwayat), 0)} catatan.")
        st.dataframe(tersaring, hide_index=True)

        kol_unduh, kol_hapus = st.columns(2)
        with kol_unduh:
            st.download_button("Unduh riwayat (CSV)", data=tersaring.to_csv(index=False).encode("utf-8"),
                               file_name="riwayat_prediksi.csv", mime="text/csv")
        with kol_hapus:
            st.button("Hapus riwayat", on_click=hapus_riwayat,
                      help="Menghapus seluruh catatan riwayat pada sesi ini secara permanen.")

# ================= TAB 3: EVALUASI MODEL
with tab_evaluasi:
    st.markdown("#### Evaluasi model final")
    evaluasi = paket.get("evaluasi")
    if not evaluasi:
        st.warning("Keterangan evaluasi tidak ditemukan pada model. Jalankan train_model.py versi terbaru.")
    else:
        st.write("Model final: Random Forest. Kelas positif adalah 1 (terisi). Kedua berkas uji dilaporkan "
                 "terpisah dan tidak dipakai untuk memilih fitur atau parameter.")
        st.caption(f"Skor dihitung saat model dibuat dengan scikit-learn {versi_model or 'tidak tercatat'}; "
                   "angka di notebook (Colab) dapat berbeda sangat tipis karena versi pustaka.")
        st.dataframe(pd.DataFrame([{
            "Berkas": nama, "Periode": e["periode"], "Baris": fmt(e["baris"], 0),
            "Accuracy": fmt(e["accuracy"], 4), "Precision": fmt(e["precision"], 4),
            "Recall": fmt(e["recall"], 4), "F1": fmt(e["f1"], 4),
            "ROC-AUC": fmt(e["roc_auc"], 4), "PR-AP": fmt(e["pr_ap"], 4)}
            for nama, e in evaluasi.items()]), hide_index=True)
        st.caption("Test 1 berasal dari periode sebelum data latih dan Test 2 dari periode sesudahnya, "
                   "sehingga Test 2 paling mirip dengan pemakaian sebenarnya.")

        st.markdown("**Confusion matrix**")
        kol_cm = st.columns(2)
        for kolom, (nama, e) in zip(kol_cm, evaluasi.items()):
            with kolom:
                st.write(f"{nama}: {fmt(e['cm'][0][1], 0)} false positive dan {fmt(e['cm'][1][0], 0)} "
                         f"false negative dari {fmt(e['baris'], 0)} baris.")
                st.dataframe(pd.DataFrame(
                    e["cm"], index=["Aktual Tidak terisi (0)", "Aktual Terisi (1)"],
                    columns=["Prediksi Tidak terisi (0)", "Prediksi Terisi (1)"]))

        kepentingan = paket.get("kepentingan_fitur")
        if kepentingan:
            st.markdown("**Kepentingan fitur pada Random Forest**")
            df_kep = pd.DataFrame(sorted(kepentingan.items(), key=lambda x: x[1], reverse=True),
                                  columns=["Fitur", "Kepentingan (%)"])
            df_kep["Kepentingan (%)"] = df_kep["Kepentingan (%)"] * 100
            st.dataframe(df_kep, hide_index=True, column_config={
                "Kepentingan (%)": st.column_config.ProgressColumn(
                    "Kepentingan (%)", min_value=0, max_value=100, format="%.1f")})
            st.caption("Ukuran seberapa banyak tiap fitur dipakai model untuk memisahkan kedua kelas. "
                       "Ini bukan hubungan sebab-akibat, dan fitur yang saling berkorelasi dapat "
                       "berbagi kepentingan.")

        kurva = paket.get("kurva")
        if kurva:
            st.markdown("**Kurva ROC dan Precision-Recall (kelas positif = terisi)**")
            kol_kurva = st.columns(2)
            with kol_kurva[0]:
                st.write("Kurva ROC (sumbu x: false positive rate, sumbu y: true positive rate)")
                st.line_chart(pd.DataFrame({n: kurva[n]["tpr"] for n in ("Test 1", "Test 2") if n in kurva},
                                           index=kurva["grid"]))
            with kol_kurva[1]:
                st.write("Kurva Precision-Recall (sumbu x: recall, sumbu y: precision)")
                st.line_chart(pd.DataFrame({n: kurva[n]["precision"] for n in ("Test 1", "Test 2") if n in kurva},
                                           index=kurva["grid"]))
            st.caption("Titik kurva disederhanakan menjadi 101 titik agar ringan ditampilkan.")

        with st.expander("Cara membaca metrik"):
            st.write("- Precision: seberapa tepat alarm Terisi. Precision rendah berarti banyak salah alarm "
                     "(ruangan kosong tetapi lampu atau pendingin menyala).")
            st.write("- Recall: seberapa banyak ruangan terisi yang berhasil terdeteksi. Recall rendah berarti "
                     "ada penghuni yang terlewat (lampu atau pendingin berisiko dimatikan).")
            st.write("- F1: rata-rata harmonik precision dan recall, dan menjadi metrik utama.")
            st.write("- ROC-AUC dan PR-AP: kemampuan memisahkan kedua kelas pada berbagai ambang; PR-AP "
                     "lebih peka terhadap kelas terisi yang jumlahnya lebih sedikit.")

    contoh_salah = paket.get("contoh_kesalahan")
    if contoh_salah:
        st.markdown("**Contoh kesalahan paling yakin salah (tiga false positive dan tiga false negative per berkas)**")
        df_salah = pd.DataFrame(contoh_salah)
        for kolom, desimal in [("Peluang terisi (%)", 2), ("Light (Lux)", 1),
                               ("CO2 (ppm)", 1), ("Temperature (C)", 2)]:
            if kolom in df_salah:
                df_salah[kolom] = df_salah[kolom].map(lambda v, d=desimal: fmt(v, d))
        st.dataframe(df_salah, hide_index=True)

    cv = paket.get("perbandingan_cv")
    if cv:
        st.markdown("**Perbandingan algoritma (validasi silang berurutan pada data latih)**")
        st.dataframe(pd.DataFrame([{
            "Algoritma": b["Algoritma"], "F1 rata-rata": fmt(b["F1 rata-rata"], 4),
            "F1 SD": fmt(b["F1 SD"], 4), "Recall rata-rata": fmt(b["Recall rata-rata"], 4),
            "Precision rata-rata": fmt(b["Precision rata-rata"], 4), "Jumlah fold": b["Jumlah fold"]}
            for b in cv]), hide_index=True)
        fold = ", ".join(str(i) for i in paket.get("fold_dipakai", []))
        st.caption(f"Fold yang dipakai: {fold}. Fold 3 jatuh pada akhir pekan tanpa kelas terisi sehingga "
                   "tidak dihitung. Skor antarfold bervariasi besar, jadi selisih kecil antaralgoritma "
                   "tidak dapat dianggap pasti.")

    st.info("Catatan keterbukaan: pada tahap UTS, Logistic Regression sudah dilaporkan mencapai F1 "
            "0,9694 pada Test 1 dan 0,9643 pada Test 2. Model final (Random Forest) dipilih dari validasi "
            "silang, bukan dari skor uji, dan tidak lebih baik pada Test 1. Keunggulannya pada validasi "
            "silang terutama berasal dari fold 1, ketika data latih baru sekitar 23 jam.")

# ================= TAB 4: TENTANG
with tab_tentang:
    st.markdown("#### Tentang aplikasi dan tugas")
    st.write("Aplikasi ini dibuat sebagai bagian dari tugas Final Project (UAS) mata kuliah Machine Learning, "
             "Program Studi Teknik Informatika, Fakultas Teknik dan Komputer, Universitas Putera Batam. "
             "Aplikasi bukan produk komersial dan hanya untuk tujuan pembelajaran.")
    st.write(f"Kelompok: {NAMA_KELOMPOK}")
    if DOSEN_PENGAMPU:
        st.write(f"Dosen pengampu: {DOSEN_PENGAMPU}")
    st.dataframe(pd.DataFrame([{"No.": i, "Nama": nama, "NPM": npm}
                               for i, (nama, npm) in enumerate(ANGGOTA, start=1)]), hide_index=True)
    if URL_REPOSITORY:
        st.write(f"Repository: {URL_REPOSITORY}")

    st.markdown("#### Dataset")
    st.write("Sumber: Occupancy Detection, UCI Machine Learning Repository (ID 357), dibuat oleh Luis "
             "Candanedo, lisensi CC BY 4.0. Tautan: https://archive.ics.uci.edu/dataset/357/occupancy+detection")
    info = paket.get("info_model", {})
    st.write("Total 20.560 observasi dari tiga berkas bawaan sumber, tanpa pembagian acak: "
             f"datatraining.txt ({fmt(info.get('jumlah_data_latih', 8143), 0)} baris, "
             f"{info.get('periode_latih', '4 sampai 10 Februari 2015')}, untuk pelatihan dan validasi silang), "
             "datatest.txt (2.665 baris, sebelum periode latih), dan datatest2.txt (9.752 baris, sesudah "
             "periode latih). Satu baris adalah pembacaan gabungan sensor pada sekitar satu menit di satu "
             "ruang kantor, beserta status ada atau tidaknya penghuni.")
    kamus = [{"Kolom": "date", "Arti": "Waktu pengukuran", "Satuan / nilai": "tahun-bulan-tanggal jam:menit:detik",
              "Rentang data latih": info.get("periode_latih", "-"), "Peran": "Waktu (bukan fitur)"}]
    for f in FITUR:
        bawah, atas = rentang[f]
        kamus.append({"Kolom": f, "Arti": INFO[f]["arti"], "Satuan / nilai": INFO[f]["unit"],
                      "Rentang data latih": f"{fmt(bawah, INFO[f]['desimal'])} sampai {fmt(atas, INFO[f]['desimal'])}",
                      "Peran": "Fitur (X)"})
    kamus.append({"Kolom": "Occupancy", "Arti": "Status hunian ruangan",
                  "Satuan / nilai": "0 = tidak terisi, 1 = terisi", "Rentang data latih": "0 dan 1",
                  "Peran": "Target (y)"})
    st.dataframe(pd.DataFrame(kamus), hide_index=True)

    st.markdown("#### Metodologi")
    parameter = info.get("parameter", {})
    st.write("- Pembagian dan validasi: validasi silang berurutan (TimeSeriesSplit, 5 lipatan) pada data latih; "
             "fold tanpa kelas terisi dilewati. Dua berkas uji dilaporkan terpisah.")
    st.write("- Algoritma yang dibandingkan: Logistic Regression, Decision Tree, dan Random Forest dengan "
             "metrik utama F1 kelas terisi.")
    st.write(f"- Model final: Random Forest dengan parameter {parameter if parameter else 'tidak tercatat'}, "
             "dipilih lewat GridSearchCV pada data latih. Ambang keputusan 0,5.")
    st.write("- Pencegahan kebocoran: kolom date tidak dipakai sebagai fitur, dan data uji tidak dipakai "
             "untuk memilih fitur atau parameter.")
    st.write(f"- Model yang dipakai: {teks_id_model}.")
    versi = paket.get("versi", {})
    if versi:
        st.write("- Lingkungan pembuat model: " + ", ".join(f"{k} {v}" for k, v in versi.items()) + ".")

    st.markdown("#### Batas penggunaan")
    st.write("- Model dilatih dari satu ruang kantor pada Februari 2015, sehingga belum teruji pada ruangan, "
             "sensor, atau musim lain.")
    st.write("- Hasil berupa perkiraan, bukan kepastian, dan tidak untuk keputusan keselamatan.")
    st.write("- Pola pada data menunjukkan hubungan statistik, bukan sebab-akibat.")

    st.markdown("#### Penggunaan AI")
    st.write("Pembuatan kode aplikasi ini dibantu AI (Claude, Anthropic). Rincian pembagian kerja ada pada "
             "Pernyataan Penggunaan AI Generatif di notebook dan laporan.")

st.caption("Batas aplikasi: model dilatih dari data satu ruang kantor (Februari 2015). Hasil berupa "
           "perkiraan, bukan kepastian, dan belum diuji pada ruangan lain.")