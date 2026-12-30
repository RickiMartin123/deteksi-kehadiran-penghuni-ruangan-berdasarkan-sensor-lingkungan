# Deteksi Kehadiran Penghuni Ruangan Berdasarkan Sensor Lingkungan

Final Project UAS Machine Learning, Kelompok 7 (Nagoya), Universitas Putera Batam.
Dosen pengampu: Rifky Akbar Vetian, S.Kom., M.T.I

- **URL aplikasi:** https://deteksi-kehadiran-penghuni-ruangan.streamlit.app/
- **Repository:** https://github.com/RickiMartin123/deteksi-kehadiran-penghuni-ruangan-berdasarkan-sensor-lingkungan

## Anggota

| Nama | NPM | Peran |
|---|---|---|
| Ricki Martin | 250210001 | Ketua: kodingan notebook, aplikasi, deployment, dan laporan |
| Andi | 250210009 | Pengujian input aplikasi, pengecekan, dan laporan |
| Ihsan Riyanda Julio | 250210056 | Kodingan notebook (Tahap 12–15), membantu aplikasi dan deployment |
| Arya Satya Lie | 250210072 | Tidak berkontribusi |
| Onesimus Zebua | 250210099 | Pengujian input aplikasi, pengecekan, dan laporan |

## Deskripsi

Aplikasi Streamlit yang memperkirakan apakah sebuah ruang kantor terisi atau kosong dari lima sensor: Temperature (°C), Humidity (%), Light (Lux), CO2 (ppm), dan HumidityRatio (kg/kg). Jenis tugas: klasifikasi biner (1 = terisi, 0 = tidak terisi).

## Fitur aplikasi

| Halaman | Isi |
|---|---|
| Beranda | Pengenalan aplikasi, cara pakai, dan contoh data |
| Prediksi | Input lima sensor, contoh nyata, kartu hasil, ilustrasi ruangan, simulasi ambang, grafik perbandingan dengan median |
| Prediksi Berkas | Unggah CSV/TXT, skor bila ada kolom Occupancy, unduh hasil |
| Riwayat | Catatan dan filter prediksi selama sesi |
| Evaluasi Model | Metrik, confusion matrix, kepentingan fitur, kurva ROC dan Precision-Recall |
| Tentang | Informasi model, dataset, metode, dan batasan |

## Struktur repository

```
app.py                          aplikasi Streamlit
train_model.py                  pembuat model_final.joblib
model_final.joblib              model dan keterangannya
requirements.txt                daftar pustaka
.streamlit/config.toml          tema warna
screenshot/                     tangkapan layar dan bukti uji
Nagoya_Kelompok07_UAS.ipynb     notebook utama
```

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
| Logistic Regression | 0,787 |
| Decision Tree | 0,824 |
| Random Forest (bawaan) | 0,911 |
| Random Forest (setelah optimasi) | 0,929 |

Model final: Random Forest dengan 300 pohon, kedalaman maksimum 5, minimal 5 sampel per daun, dan ambang keputusan 0,50.

| Data uji | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Test 1 | 0,963 | 0,946 | 0,953 | 0,949 |
| Test 2 | 0,987 | 0,972 | 0,964 | 0,968 |

## Versi

Python 3.13. Versi pustaka (sama dengan `requirements.txt`):

| Pustaka | Versi |
|---|---|
| streamlit | 1.68.0 |
| scikit-learn | 1.8.0 |
| pandas | 2.2.3 |
| numpy | 2.3.5 |
| scipy | 1.17.0 |
| joblib | 1.5.3 |
| altair | 6.4.0 |

## Cara menjalankan (Command Prompt, Windows)

```
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address=127.0.0.1
```

Buka http://127.0.0.1:8501. Hentikan server dengan `Ctrl+C`, lalu ketik `deactivate`. File `model_final.joblib` sudah disertakan; untuk membuat ulang, jalankan `python train_model.py`.

## Tangkapan layar

| Beranda | Hasil terisi |
|---|---|
| ![Beranda](screenshot/beranda.png) | ![Hasil terisi](screenshot/terisi.png) |

| Hasil tidak terisi | Prediksi Berkas |
|---|---|
| ![Hasil tidak terisi](screenshot/kosong.png) | ![Prediksi Berkas](screenshot/berkas.png) |

**Evaluasi Model**

![Evaluasi Model](screenshot/evaluasi.png)

**Tampilan di HP**

<img src="screenshot/hp.jpg" alt="Tampilan di HP" width="280">

## Contoh uji

| Temperature | Humidity | Light | CO2 | HumidityRatio | Hasil |
|---|---|---|---|---|---|
| 20,50 | 25,00 | 0,00 | 440,00 | 0,003700 | Tidak terisi (peluang terisi 0,04%) |
| 23,00 | 27,00 | 450,00 | 900,00 | 0,004700 | Terisi (86,16%) |

| Contoh 1: tidak terisi | Contoh 2: terisi |
|---|---|
| ![Contoh 1](screenshot/contoh1.png) | ![Contoh 2](screenshot/contoh2.png) |

## Bukti pengujian aplikasi online

| Input tidak sah (huruf pada CO2) | Akses lewat mode incognito |
|---|---|
| ![Input huruf](screenshot/huruf.png) | ![Incognito](screenshot/incognito.png) |

**Server lokal sudah dihentikan, aplikasi online tetap terbuka**

![Server lokal mati](screenshot/online.png)

| Uji lokal (127.0.0.1) | Input kosong |
|---|---|
| ![Uji lokal](screenshot/lokal.png) | ![Input kosong](screenshot/input_kosong.png) |

## Pengujian oleh anggota

| Penguji | Kasus | Bukti |
|---|---|---|
| Andi | Input terisi | ![Andi 1](screenshot/uji_andi_1.png) |
| Andi | Input huruf | ![Andi 2](screenshot/uji_andi_2.png) |
| Onesimus | Input tidak terisi | ![Ones 1](screenshot/uji_ones_1.png) |
| Onesimus | Nilai di luar batas | ![Ones 2](screenshot/uji_ones_2.png) |

## Batas penggunaan

- Model dilatih dari satu ruang kantor pada Februari 2015; belum teruji pada ruangan, sensor, atau musim lain.
- Hasil berupa perkiraan, bukan kepastian, dan tidak untuk keputusan keselamatan.
- Aplikasi memakai input simulasi, bukan sensor real-time.

## Penggunaan AI

Kode aplikasi dibantu Claude (Anthropic). Rincian ada di notebook dan laporan.
