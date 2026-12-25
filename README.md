# Deteksi Kehadiran Penghuni Ruangan Berdasarkan Sensor Lingkungan

Final Project UAS Machine Learning, Kelompok 7 (Nagoya), Universitas Putera Batam.
Dosen pengampu: Rifky Akbar Vetian, S.Kom., M.T.I

- **URL aplikasi:** [isi setelah deploy]
- **Repository:** [isi]

## Anggota

| Nama | NPM | Peran |
|---|---|---|
| Ricki Martin | 250210001 | Ketua |
| Andi | 250210009 | Anggota |
| Ihsan Riyanda Julio | 250210056 | Anggota |
| Arya Satya Lie | 250210072 | Anggota |
| Onesimus Zebua | 250210099 | Anggota |

## Deskripsi

Aplikasi Streamlit yang memperkirakan apakah sebuah ruang kantor terisi atau kosong dari lima sensor: Temperature (°C), Humidity (%), Light (Lux), CO2 (ppm), dan HumidityRatio (kg/kg). Jenis tugas: klasifikasi biner (1 = terisi, 0 = tidak terisi).

## Dataset

[Occupancy Detection, UCI ID 357](https://archive.ics.uci.edu/dataset/357/occupancy+detection), oleh Luis Candanedo, lisensi CC BY 4.0.

| Berkas | Baris | Fungsi |
|---|---|---|
| datatraining.txt | 8.143 | Latih dan validasi silang |
| datatest.txt | 2.665 | Uji, periode sebelum data latih |
| datatest2.txt | 9.752 | Uji, periode sesudah data latih |

`train_model.py` mengunduh ketiga berkas langsung dari UCI.

## Model

Tiga algoritma dibandingkan dengan TimeSeriesSplit (fold 1, 2, 4, 5; fold 3 tidak memiliki kelas terisi).

| Algoritma | F1 CV rata-rata |
|---|---|
| Logistic Regression | 0,7873 |
| Decision Tree | 0,8240 |
| Random Forest (bawaan) | 0,9112 |
| Random Forest (setelah optimasi) | 0,9293 |

Model final: Random Forest (`n_estimators=300`, `max_depth=5`, `min_samples_leaf=5`, ambang 0,5).

| Data uji | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Test 1 | 0,9629 | 0,9459 | 0,9527 | 0,9493 |
| Test 2 | 0,9867 | 0,9720 | 0,9644 | 0,9682 |

## Versi

Python 3.13. Versi pustaka ada di `requirements.txt` (scikit-learn 1.8.0, Streamlit 1.68.0).

## Cara menjalankan (Command Prompt, Windows)

```
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address=127.0.0.1
```

Buka http://127.0.0.1:8501. File `model_final.joblib` sudah disertakan; untuk membuat ulang, jalankan `python train_model.py`.

## Tangkapan layar

[tambahkan gambar halaman Beranda dan Prediksi]

## Batas penggunaan

- Model dilatih dari satu ruang kantor pada Februari 2015; belum teruji pada ruangan, sensor, atau musim lain.
- Hasil berupa perkiraan, bukan kepastian, dan tidak untuk keputusan keselamatan.
- Aplikasi memakai input simulasi, bukan sensor real-time.

## Penggunaan AI

Kode aplikasi dibantu Claude (Anthropic). Rincian ada di notebook dan laporan.
