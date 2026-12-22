# train_model.py
# Membuat model_final.joblib dengan lingkungan yang sama dengan aplikasi.
# Jalankan di Command Prompt (lingkungan .venv aktif): python train_model.py
import io
import sys
import zipfile
import urllib.request

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

SEED = 42
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00357/occupancy_data.zip"
FITUR = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
TARGET = "Occupancy"

# 1. Membaca tiga berkas dari sumber asli (sama seperti Tahap 2 notebook).
permintaan = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(permintaan, timeout=60) as respons:
    arsip = zipfile.ZipFile(io.BytesIO(respons.read()))


def baca_berkas(nama):
    anggota = [n for n in arsip.namelist()
               if n.split("/")[-1] == nama and not n.startswith("__MACOSX")]
    with arsip.open(anggota[0]) as f:
        return pd.read_csv(f)


df_train = baca_berkas("datatraining.txt")
df_test1 = baca_berkas("datatest.txt")
df_test2 = baca_berkas("datatest2.txt")
print("Jumlah baris (harus 8143, 2665, 9752):", len(df_train), len(df_test1), len(df_test2))

# 2. Model final: konfigurasi yang dikunci pada Tahap 13 notebook.
model = Pipeline([
    ("model", RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=5,
                                     random_state=SEED, n_jobs=-1))
])

# 3. Melatih hanya dengan data latih.
model.fit(df_train[FITUR], df_train[TARGET])

# 4. Menguji pada dua berkas uji. Bandingkan dengan Tahap 14 notebook.
print("\nSkor model final (kelas positif = 1, terisi):")
skor_uji = {}
for nama, d in [("Test 1", df_test1), ("Test 2", df_test2)]:
    y_hat = model.predict(d[FITUR])
    skor_uji[nama] = {
        "precision": float(precision_score(d[TARGET], y_hat)),
        "recall": float(recall_score(d[TARGET], y_hat)),
        "f1": float(f1_score(d[TARGET], y_hat)),
    }
    print(f"{nama}: precision={skor_uji[nama]['precision']:.4f} "
          f"recall={skor_uji[nama]['recall']:.4f} f1={skor_uji[nama]['f1']:.4f}")

# 5. Dua contoh input untuk membandingkan hasil notebook, lokal, dan online.
contoh_uji = pd.DataFrame([
    {"Temperature": 20.5, "Humidity": 25.0, "Light": 0.0, "CO2": 440.0, "HumidityRatio": 0.0037},
    {"Temperature": 23.0, "Humidity": 27.0, "Light": 450.0, "CO2": 900.0, "HumidityRatio": 0.0047},
])[FITUR]
print("\nContoh input:")
print("Prediksi (0 = tidak terisi, 1 = terisi):", model.predict(contoh_uji).tolist())
print("Peluang terisi:", np.round(model.predict_proba(contoh_uji)[:, 1], 4).tolist())

# 6. Menyimpan paket model beserta keterangan untuk aplikasi.
rf = model.named_steps["model"]
paket_model = {
    "model": model,
    "kolom": FITUR,
    "nama_kelas": {0: "Tidak terisi", 1: "Terisi"},
    "rentang": {k: (float(df_train[k].min()), float(df_train[k].max())) for k in FITUR},
    "versi": {
        "python": sys.version.split()[0],
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    },
    "info_model": {
        "algoritma": "Random Forest",
        "parameter": {"n_estimators": rf.n_estimators, "max_depth": rf.max_depth,
                      "min_samples_leaf": rf.min_samples_leaf},
        "jumlah_data_latih": int(len(df_train)),
    },
    "skor_uji": skor_uji,
}
joblib.dump(paket_model, "model_final.joblib")

# 7. Menguji muat ulang.
paket_uji = joblib.load("model_final.joblib")
contoh = df_test1[FITUR].head(20)
sama = bool((model.predict(contoh) == paket_uji["model"].predict(contoh)).all()
            and np.allclose(model.predict_proba(contoh), paket_uji["model"].predict_proba(contoh)))
print("\nPrediksi sama sebelum dan sesudah disimpan:", sama)
print("Python:", sys.version.split()[0], "| scikit-learn:", sklearn.__version__,
      "| pandas:", pd.__version__, "| numpy:", np.__version__, "| joblib:", joblib.__version__)
print("Selesai. File model_final.joblib sudah dibuat.")