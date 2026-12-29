# train_model.py
# Membuat model_final.joblib (model + keterangan untuk aplikasi) di lingkungan yang sama dengan aplikasi.
# Jalankan di Command Prompt (lingkungan .venv aktif): python train_model.py
import hashlib
import io
import json
import sys
import zipfile
import urllib.request
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, make_scorer, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00357/occupancy_data.zip"
FITUR = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
TARGET = "Occupancy"

# Angka acuan dari notebook (Colab) hanya untuk pemeriksaan kecocokan di terminal.
ACUAN_NOTEBOOK = {
    "Test 1": {"precision": 0.9459, "recall": 0.9527, "f1": 0.9493},
    "Test 2": {"precision": 0.9720, "recall": 0.9644, "f1": 0.9682},
}
ACUAN_CV_F1 = {"Logistic Regression": 0.7873, "Decision Tree": 0.8240,
               "Random Forest (bawaan)": 0.9112, "Random Forest (setelah optimasi)": 0.9293}

# 1. Membaca tiga berkas dari sumber asli (sama seperti Tahap 2 notebook).
permintaan = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(permintaan, timeout=60) as respons:
    arsip = zipfile.ZipFile(io.BytesIO(respons.read()))

def baca_berkas(nama):
    anggota = [n for n in arsip.namelist()
               if n.split("/")[-1] == nama and not n.startswith("__MACOSX")]
    with arsip.open(anggota[0]) as f:
        df = pd.read_csv(f)
    df["date"] = pd.to_datetime(df["date"])
    return df

df_train = baca_berkas("datatraining.txt")
df_test1 = baca_berkas("datatest.txt")
df_test2 = baca_berkas("datatest2.txt")
print("Jumlah baris (harus 8143, 2665, 9752):", len(df_train), len(df_test1), len(df_test2))

# 2. Model final: konfigurasi yang dikunci pada Tahap 13 notebook.
model = Pipeline([
    ("model", RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=5,
                                     random_state=SEED, n_jobs=-1))
])
model.fit(df_train[FITUR], df_train[TARGET])

# 3. Evaluasi pada dua berkas uji (kelas positif = 1, terisi).
DAMPAK = {
    "False Positive": "Lampu atau pendingin berisiko tetap menyala saat ruangan kosong (energi terbuang).",
    "False Negative": "Lampu atau pendingin berisiko dimatikan saat ruangan masih dipakai.",
}
evaluasi, contoh_kesalahan, kurva = {}, [], {}
GRID = np.linspace(0, 1, 101)   # titik kurva disederhanakan menjadi 101 titik
print("\nSkor model final (kelas positif = 1, terisi):")
for nama, d in [("Test 1", df_test1), ("Test 2", df_test2)]:
    y = d[TARGET]
    y_hat = model.predict(d[FITUR])
    proba = model.predict_proba(d[FITUR])[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, y_hat).ravel()
    fpr, tpr, _ = roc_curve(y, proba)
    pre, rec, _ = precision_recall_curve(y, proba)
    kurva[nama] = {"tpr": np.interp(GRID, fpr, tpr).tolist(),
                   "precision": np.interp(GRID, rec[::-1], pre[::-1]).tolist()}
    evaluasi[nama] = {
        "periode": f"{d['date'].min():%Y-%m-%d} sampai {d['date'].max():%Y-%m-%d}",
        "baris": int(len(d)),
        "accuracy": float(accuracy_score(y, y_hat)),
        "precision": float(precision_score(y, y_hat)),
        "recall": float(recall_score(y, y_hat)),
        "f1": float(f1_score(y, y_hat)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_ap": float(average_precision_score(y, proba)),
        "cm": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
    e = evaluasi[nama]
    acuan = ACUAN_NOTEBOOK[nama]
    selisih = max(abs(e[k] - acuan[k]) for k in acuan)
    print(f"{nama}: precision={e['precision']:.4f} recall={e['recall']:.4f} f1={e['f1']:.4f} "
          f"| selisih terbesar dari notebook: {selisih:.4f}"
          + ("  <-- PERIKSA, selisih cukup besar" if selisih > 0.01 else ""))

    hasil = d.copy()
    hasil["Prediksi"] = y_hat
    hasil["Peluang"] = proba
    fp_baris = hasil[(hasil[TARGET] == 0) & (hasil["Prediksi"] == 1)].sort_values("Peluang", ascending=False).head(3)
    fn_baris = hasil[(hasil[TARGET] == 1) & (hasil["Prediksi"] == 0)].sort_values("Peluang").head(3)
    for jenis, kumpulan in [("False Positive", fp_baris), ("False Negative", fn_baris)]:
        for _, b in kumpulan.iterrows():
            contoh_kesalahan.append({
                "Berkas": nama,
                "Waktu": f"{b['date']:%Y-%m-%d %H:%M:%S}",
                "Aktual": "Terisi (1)" if b[TARGET] == 1 else "Tidak terisi (0)",
                "Prediksi": "Terisi (1)" if b["Prediksi"] == 1 else "Tidak terisi (0)",
                "Peluang terisi (%)": round(float(b["Peluang"]) * 100, 2),
                "Light (Lux)": round(float(b["Light"]), 2),
                "CO2 (ppm)": round(float(b["CO2"]), 2),
                "Temperature (°C)": round(float(b["Temperature"]), 2),
                "Jenis kesalahan": jenis,
                "Dampak": DAMPAK[jenis],
            })

# 4. Optimasi parameter dengan GridSearchCV pada data latih (bukti optimasi untuk laporan).
#    Rentang sama dengan Tahap 13 notebook (24 konfigurasi). Lipatan tanpa kelas terisi dilewati.
fold_cv = [(i, tr, va) for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits=5).split(df_train), start=1)
           if df_train[TARGET].iloc[va].sum() > 0]
print("\nLipatan CV untuk GridSearchCV:", [i for i, _, _ in fold_cv])

pipeline_grid = Pipeline([("model", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))])
pencarian = GridSearchCV(
    estimator=pipeline_grid,
    param_grid={"model__n_estimators": [100, 300],
                "model__max_depth": [3, 5, 10, None],
                "model__min_samples_leaf": [1, 5, 20]},
    cv=[(tr, va) for _, tr, va in fold_cv],
    scoring=make_scorer(f1_score, pos_label=1, zero_division=0),
    n_jobs=-1, refit=False,
)
pencarian.fit(df_train[FITUR], df_train[TARGET])
parameter_terpilih = {k.replace("model__", ""): v for k, v in pencarian.best_params_.items()}
optimasi = {
    "grid": {k.replace("model__", ""): v for k, v in pencarian.param_grid.items()},
    "parameter_terpilih": parameter_terpilih,
    "F1_CV_terbaik": float(pencarian.best_score_),
    # SD sampel antarlipatan (ddof=1), sama seperti tabel perbandingan dan notebook
    "F1_CV_SD": float(np.std([pencarian.cv_results_[f"split{i}_test_score"][pencarian.best_index_]
                              for i in range(len(fold_cv))], ddof=1)),
    "jumlah_kandidat": int(len(pencarian.cv_results_["params"])),
    "jumlah_lipatan": int(len(fold_cv)),
    "konfigurasi_final": {"n_estimators": 300, "max_depth": 5, "min_samples_leaf": 5},
}
print("Parameter terpilih GridSearchCV:", parameter_terpilih)
print(f"F1 CV terbaik: {optimasi['F1_CV_terbaik']:.4f} (SD {optimasi['F1_CV_SD']:.4f}) "
      f"dari {optimasi['jumlah_kandidat']} kandidat x {optimasi['jumlah_lipatan']} lipatan")
acuan_opt = ACUAN_CV_F1["Random Forest (setelah optimasi)"]
print(f"Acuan notebook setelah optimasi: {acuan_opt:.4f}, "
      f"selisih {abs(optimasi['F1_CV_terbaik'] - acuan_opt):.4f}")

# 5. Perbandingan tiga algoritma dengan validasi silang berurutan (fold tanpa kelas terisi dilewati).
kandidat = {
    "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                     ("model", LogisticRegression(max_iter=1000, random_state=SEED))]),
    "Decision Tree": Pipeline([("model", DecisionTreeClassifier(random_state=SEED))]),
    "Random Forest (bawaan)": Pipeline([("model", RandomForestClassifier(
        n_estimators=200, random_state=SEED, n_jobs=-1))]),
    "Random Forest (setelah optimasi)": clone(model),
}
fold_valid = [(i, tr, va) for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits=5).split(df_train), start=1)
              if df_train[TARGET].iloc[va].sum() > 0]
print("\nFold yang dipakai pada validasi silang:", [i for i, _, _ in fold_valid])
perbandingan_cv = []
for nama, mdl in kandidat.items():
    skor = []
    for _, tr, va in fold_valid:
        m = clone(mdl).fit(df_train[FITUR].iloc[tr], df_train[TARGET].iloc[tr])
        yv = df_train[TARGET].iloc[va]
        yh = m.predict(df_train[FITUR].iloc[va])
        skor.append((precision_score(yv, yh, zero_division=0), recall_score(yv, yh, zero_division=0),
                     f1_score(yv, yh, zero_division=0)))
    s = pd.DataFrame(skor, columns=["precision", "recall", "f1"])
    perbandingan_cv.append({
        "Algoritma": nama,
        "F1 rata-rata": float(s["f1"].mean()),
        "F1 SD": float(s["f1"].std()),
        "Recall rata-rata": float(s["recall"].mean()),
        "Precision rata-rata": float(s["precision"].mean()),
        "Jumlah fold": int(len(s)),
    })
    acuan = ACUAN_CV_F1.get(nama)
    catatan = f" | notebook {acuan:.4f}, selisih {abs(s['f1'].mean() - acuan):.4f}" if acuan else ""
    print(f"{nama}: F1 rata-rata={s['f1'].mean():.4f} SD={s['f1'].std():.4f}{catatan}")

# 6. Contoh nyata dari Test 2 untuk diisikan otomatis ke formulir.
def ambil_tengah(baris, nama, keterangan):
    b = baris.iloc[len(baris) // 2]
    return {"nama": nama, "keterangan": keterangan, "waktu": f"{b['date']:%Y-%m-%d %H:%M}",
            "label_sebenarnya": int(b[TARGET]), "nilai": {k: float(b[k]) for k in FITUR}}

terisi = df_test2[df_test2[TARGET] == 1]
kosong = df_test2[(df_test2[TARGET] == 0) & (df_test2["Light"] == 0)]
sisa = df_test2[(df_test2[TARGET] == 0) & (df_test2["Light"] < 200) & (df_test2["CO2"] > 650)]
if len(sisa) == 0:
    sisa = df_test2[df_test2[TARGET] == 0]
contoh_nyata = [
    ambil_tengah(terisi, "Contoh terisi (Test 2)", "Baris tengah dari ruangan yang berlabel terisi."),
    ambil_tengah(kosong, "Contoh kosong (Test 2)", "Baris tengah dari ruangan kosong tanpa cahaya."),
    ambil_tengah(sisa, "Contoh kosong dengan CO2 tinggi (Test 2)",
                 "Ruangan berlabel kosong, tetapi CO2 masih tinggi dan cahaya redup."),
]

# 7. Dua contoh input untuk membandingkan hasil notebook, lokal, dan online.
contoh_uji = pd.DataFrame([
    {"Temperature": 20.5, "Humidity": 25.0, "Light": 0.0, "CO2": 440.0, "HumidityRatio": 0.0037},
    {"Temperature": 23.0, "Humidity": 27.0, "Light": 450.0, "CO2": 900.0, "HumidityRatio": 0.0047},
])[FITUR]
print("\nContoh input:")
print("Prediksi (0 = tidak terisi, 1 = terisi):", model.predict(contoh_uji).tolist())
print("Peluang terisi:", np.round(model.predict_proba(contoh_uji)[:, 1], 4).tolist())

# 8. Ringkasan distribusi per kelas (untuk tabel contoh dataset di bagian Tentang).
def desk_stat(series):
    s = series.describe(percentiles=[0.25, 0.5, 0.75])
    return {stat: round(float(v), 8) for stat, v in s.items()}


def ringkas_kelas(df):
    hasil_kelas = {}
    for kelas in (0, 1):
        sub = df[df[TARGET] == kelas]
        if sub.empty:
            continue
        hasil_kelas[str(kelas)] = {
            "jumlah": int(len(sub)),
            "fitur": {f: desk_stat(sub[f]) for f in FITUR},
        }
    return hasil_kelas


def buat_distribusi(df, label):
    return {
        "jumlah": {str(k): int((df[TARGET] == k).sum()) for k in (0, 1)},
        "ringkasan_kelas": ringkas_kelas(df),
        "berkas": label,
    }

distribusi = {
    "data_latih": buat_distribusi(df_train, "datatraining.txt"),
    "berkas": {
        "datatraining.txt": buat_distribusi(df_train, "datatraining.txt"),
        "datatest.txt": buat_distribusi(df_test1, "datatest.txt"),
        "datatest2.txt": buat_distribusi(df_test2, "datatest2.txt"),
    },
    "catatan": "Banyak baris pada data latih bernilai Light = 0 (tidak ada cahaya yang "
               "terukur). CO2 tidak pernah bernilai 0.",
}

# 9. Menyimpan paket model beserta keterangan untuk aplikasi.
rf = model.named_steps["model"]
parameter_final = {"n_estimators": rf.n_estimators, "max_depth": rf.max_depth,
                   "min_samples_leaf": rf.min_samples_leaf}
tanggal_dibuat = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
id_model = hashlib.sha1(json.dumps({"parameter": parameter_final, "evaluasi": evaluasi,
                                    "tanggal": tanggal_dibuat}, sort_keys=True).encode()).hexdigest()[:8]
print("ID model:", id_model, "| dibuat (UTC):", tanggal_dibuat)
paket_model = {
    "model": model,
    "kolom": FITUR,
    "nama_kelas": {0: "Tidak terisi", 1: "Terisi"},
    "rentang": {k: (float(df_train[k].min()), float(df_train[k].max())) for k in FITUR},
    "median_kelas": {int(kelas): {k: float(df_train.loc[df_train[TARGET] == kelas, k].median()) for k in FITUR}
                     for kelas in (0, 1)},
    "jumlah_kelas": {str(k): int((df_train[TARGET] == k).sum()) for k in (0, 1)},
    "distribusi": distribusi,
    "versi": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
              "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
    "info_model": {
        "algoritma": "Random Forest",
        "parameter": parameter_final,
        "jumlah_data_latih": int(len(df_train)),
        "periode_latih": f"{df_train['date'].min():%Y-%m-%d} sampai {df_train['date'].max():%Y-%m-%d}",
    },
    "evaluasi": evaluasi,
    "contoh_kesalahan": contoh_kesalahan,
    "perbandingan_cv": perbandingan_cv,
    "fold_dipakai": [i for i, _, _ in fold_valid],
    "contoh_nyata": contoh_nyata,
    "kepentingan_fitur": {k: float(v) for k, v in zip(FITUR, rf.feature_importances_)},
    "kurva": {"grid": GRID.tolist(), **kurva},
    "optimasi": optimasi,
    "id_model": id_model,
    "tanggal_dibuat": tanggal_dibuat,
}
joblib.dump(paket_model, "model_final.joblib")

# 10. Menguji muat ulang.
paket_uji = joblib.load("model_final.joblib")
contoh = df_test1[FITUR].head(20)
sama = bool((model.predict(contoh) == paket_uji["model"].predict(contoh)).all()
            and np.allclose(model.predict_proba(contoh), paket_uji["model"].predict_proba(contoh)))
print("\nPrediksi sama sebelum dan sesudah disimpan:", sama)
print("Python:", sys.version.split()[0], "| scikit-learn:", sklearn.__version__,
      "| pandas:", pd.__version__, "| numpy:", np.__version__, "| joblib:", joblib.__version__)
print("Selesai. File model_final.joblib sudah dibuat.")