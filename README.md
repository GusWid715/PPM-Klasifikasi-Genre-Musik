# Klasifikasi Genre Musik Menggunakan Support Vector Machine dan Random Forest

Repositori ini memuat implementasi sistem klasifikasi 10 genre musik otomatis berbasis pemrosesan sinyal audio dan *Machine Learning* pada dataset GTZAN. Seluruh algoritma klasifikasi (*Linear Support Vector Machine* dan *Random Forest*), prosedur *Stratified Split*, *Stratified 5-Fold Cross Validation*, standarisasi *Z-Score*, serta perhitungan metrik evaluasi dibangun secara mandiri (*from scratch*) menggunakan `NumPy` tanpa pustaka pembelajaran mesin eksternal.

- **Aplikasi Web Aktif (Streamlit Community Cloud):** [https://ppm-klasifikasi-genre-musik-kelompok3.streamlit.app/](https://ppm-klasifikasi-genre-musik-kelompok3.streamlit.app/)
- **Spesifikasi Teknis Lengkap:** [context.md](context.md)

Proyek ini disusun untuk memenuhi tugas *Project Team Based* mata kuliah Pembelajaran Mesin, Program Studi Informatika, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Udayana (2026).

---

## Tim Penyusun (Kelompok 3)
**Mata Kuliah:** Pengantar Pembelajasan Mesin

**Mata kuliah:** Pembelajaran Mesin

**Dosen Pengampu:** Luh Arida Ayu Rahning Putri, S.Kom., M.Cs.

| Nama Mahasiswa | NIM |
| :--- | :---: |
| Gede Nicholas Tejasukmana Putra | 2308561074 |
| Ida Bagus Gede Widiastana Bawaskara | 2308561097 |
| Maria Dorteah Rumpumbo | 2308561143 |

---

## Spesifikasi Utama & Kepatuhan Batasan

1. **Dataset GTZAN & Pembagian Data:**
   - Dari 1.000 berkas audio `.wav` pada 10 genre (*blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock*), sebanyak **999 berkas valid** berhasil diekstraksi ke [Data/extracted_features.csv](Data/extracted_features.csv).
   - Sebanyak **1 berkas rusak** (`Data\genres_original\jazz\jazz.00054.wav`) dilewati secara otomatis dan dicatat di [results/skipped_files.txt](results/skipped_files.txt).
   - Data valid dibagi secara terstratifikasi 80:20 (`random_seed = 42`) menjadi **799 data latih** (80 per genre, kecuali *jazz* 79) dan **200 data uji** (tepat 20 sampel per genre).

2. **Ekstraksi 42 Fitur Akustik (`22.050 Hz`, Mono):**
   - **MFCC (40 fitur):** *Pre-emphasis* `0,97`, panjang *frame* 25 ms (`551` sampel), pergeseran 10 ms (`220` sampel), *Hamming window*, FFT `1.024` titik (`center=False`), 40 *Mel-filterbank* (`0–11.025 Hz`), logaritma natural, dan DCT Tipe-II ortonormal 20 koefisien yang dirangkum menjadi 20 *mean* dan 20 *std*.
   - **Fourier Tempogram (2 fitur):** *Onset strength* dan *Fourier Tempogram* (`win_length=512`, `center=False`) dari sinyal asli tanpa *pre-emphasis*, disaring pada rentang `30–300 BPM`, lalu diambil tempo dominan per *frame* dan dirangkum menjadi *mean* dan *std*.

3. **Algoritma Klasifikasi Mandiri Tanpa `scikit-learn` (KN-04):**
   - **`LinearSVM` ([src/model_svm.py](src/model_svm.py)):** Multikelas *One-vs-Rest* (10 kelas), optimasi *Stochastic Gradient Descent* (SGD) selama 300 *epoch*, konversi skor keyakinan *Softmax*, serta standarisasi *Z-Score* 3 tahap (lipatan CV, latih ulang, dan uji/inferensi) untuk mencegah *data leakage*.
   - **`RandomForest` ([src/model_rf.py](src/model_rf.py)):** *Bootstrap sampling*, pembangunan pohon secara iteratif berbasis `collections.deque` (tanpa rekursi), kriteria *Entropy* dan *Information Gain*, `max_features = 6`, 10 kandidat ambang berbasis persentil (`method='linear'`), dan fitur skala asli tanpa standarisasi.

4. **Penyimpanan Statis & Pemrosesan Memori (KN-05):**
   - Tidak menggunakan basis data; parameter model terpilih diekspor ke berkas statis [model.json](model.json).
   - Pada aplikasi inferensi ([app.py](app.py)), berkas audio yang diunggah pengguna dibaca langsung dari memori (`bytes` / `io.BytesIO`) tanpa disimpan permanen ke disk.

5. **Validasi Berkas Unggahan Berjenjang (4 Tahap):**
   - Validasi ekstensi `.wav` beserta pengecekan *magic bytes* header `RIFF`/`WAVE` (KF-07).
   - Validasi ukuran `> 0 byte` dan keterbacaan dekoder audio tanpa menghentikan aplikasi (KF-08 / KN-03).
   - Validasi durasi aktual pada rentang `25,0–35,0` detik (KF-09).
   - Deteksi audio senyap dengan proporsi sampel `|y| < 0,001` maksimal `95%` (KF-10).
   - Pada pengujian lokal terhadap 5 berkas valid GTZAN ([results/tahap7_app_check.txt](results/tahap7_app_check.txt)), waktu respons inferensi tercatat rata-rata `0,337 detik` dan maksimum `1,472 detik` (memenuhi batas `< 10 detik` pada KN-01).

---

## Ringkasan Hasil Eksperimen (S1–S4)

Evaluasi dilakukan menggunakan *Grid Search* dengan *Stratified 5-Fold Cross Validation* pada 799 data latih, dilanjutkan pelatihan ulang kombinasi terbaik dan pengujian pada 200 data uji ([results/test_evaluation_summary.csv](results/test_evaluation_summary.csv)).

| Skenario | Model | Fitur | Parameter Terbaik (5-Fold CV) | CV Macro F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 | Status |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1** | SVM | 40 (MFCC) | `C=10.0, eta=0.001` | 0,5677 | 57,00% | 54,04% | 57,00% | 51,96% | — |
| **S2** | Random Forest | 40 (MFCC) | `n_estimators=30, max_depth=10` | 0,6011 | 62,50% | 62,33% | 62,50% | 61,45% | — |
| **S3** | SVM | 42 (MFCC + Tempogram) | `C=10.0, eta=0.001` | 0,5799 | 57,50% | 54,60% | 57,50% | 53,96% | — |
| **S4** | **Random Forest** | **42 (MFCC + Tempogram)** | **`n_estimators=30, max_depth=10`** | **0,5806** | **65,50%** | **66,49%** | **65,50%** | **65,39%** | **Model Terpilih** |

Model terpilih adalah **S4 (Random Forest, 42 fitur)** dengan `n_estimators=30`, `max_depth=10`, Accuracy uji `65,50%`, dan Macro F1 uji `65,39%`, yang diekspor ke [model.json](model.json) berukuran `953,49 KB`. Seluruh 7 pemeriksaan otomatis *Definition of Done* tercatat berstatus `PASSED` pada [results/tahap6_train_check.txt](results/tahap6_train_check.txt).

### Catatan Analisis Objektif
- **Perbandingan Algoritma:** Pada 200 data uji, Random Forest memperoleh hasil lebih tinggi dibandingkan SVM Linear baik pada konfigurasi 40 fitur (S2: `61,45%` vs S1: `51,96%`) maupun 42 fitur (S4: `65,39%` vs S3: `53,96%`).
- **Pengaruh Fitur Fourier Tempogram pada Data Uji:** Penambahan 2 fitur Fourier Tempogram meningkatkan *Macro F1-Score* pada data uji sebesar **+2,00 poin persentase** pada SVM Linear (S1 ke S3) dan **+3,94 poin persentase** pada Random Forest (S2 ke S4).
- **Perbedaan Pola pada Validasi Silang (CV):** Meskipun S4 mencatat skor tertinggi pada 200 data uji, rata-rata *Macro F1* 5-Fold CV pada Random Forest justru mengalami penurunan dari `0,6011` (S2) menjadi `0,5806` (S4), sedangkan pada SVM meningkat dari `0,5677` (S1) menjadi `0,5799` (S3).

Artefak evaluasi lengkap tersedia di folder `results/`, termasuk [results/cv_tuning_results.csv](results/cv_tuning_results.csv), [results/per_class_metrics.csv](results/per_class_metrics.csv), [results/confusion_matrices.json](results/confusion_matrices.json), serta visualisasi *Confusion Matrix* 300 DPI ([results/cm_S1.png](results/cm_S1.png), [results/cm_S2.png](results/cm_S2.png), [results/cm_S3.png](results/cm_S3.png), dan [results/cm_S4.png](results/cm_S4.png)).

---

## Struktur Direktori Proyek

```text
program/
├── context.md                          # Spesifikasi teknis dan acuan sistem
├── README.md                           # Dokumentasi repositori
├── .gitignore                          # Pengecualian env lokal dan audio mentah
├── requirements.txt                    # Daftar dependensi pustaka Python
├── Data/
│   ├── .gitkeep
│   ├── extracted_features.csv          # Cache 42 fitur akustik dari 999 berkas valid
│   └── genres_original/                # Dataset audio mentah GTZAN (lokal, diabaikan Git)
├── src/
│   ├── __init__.py
│   ├── features.py                     # Validasi berkas WAV (KF-07..10) & ekstraksi 42 fitur
│   ├── metrics.py                      # Stratified Split, 5-Fold CV, Z-Score, & metrik evaluasi
│   ├── model_svm.py                    # Implementasi mandiri LinearSVM
│   └── model_rf.py                     # Implementasi mandiri RandomForest
├── results/
│   ├── .gitkeep
│   ├── skipped_files.txt               # Log berkas dataset rusak yang dilewati
│   ├── cv_tuning_results.csv           # Hasil Grid Search 5-Fold CV (24 kombinasi)
│   ├── test_evaluation_summary.csv     # Ringkasan evaluasi S1-S4 pada 200 data uji
│   ├── per_class_metrics.csv           # Precision, Recall, dan F1 per genre (40 baris)
│   ├── confusion_matrices.json         # Matriks 10x10 untuk skenario S1-S4
│   ├── cm_S1.png ... cm_S4.png         # Grafik Confusion Matrix 300 DPI
│   └── tahap1_env_check.txt ... tahap7_app_check.txt  # Log verifikasi tiap tahap
├── train.py                            # Skrip pelatihan S1-S4, evaluasi, & ekspor model.json
├── app.py                              # Aplikasi web Streamlit untuk inferensi online
├── model.json                          # Parameter model terpilih (S4, Random Forest, 953,49 KB)
└── eda_gtzan.ipynb                     # Notebook Exploratory Data Analysis (EDA)
```

---

## Panduan Menjalankan Secara Lokal

### 1. Membuat Virtual Environment & Memasang Dependensi
Pastikan Python 3.9+ telah terpasang, lalu buat virtual environment dan instal pustaka dari [requirements.txt](requirements.txt):

```bash
python -m venv mesin
```

Aktifkan virtual environment:
- **Windows (PowerShell):** `.\mesin\Scripts\Activate.ps1`
- **Windows (CMD):** `mesin\Scripts\activate.bat`
- **Linux / macOS:** `source mesin/bin/activate`

Pasang seluruh dependensi:

```bash
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi Inferensi Secara Langsung
Berkas [model.json](model.json) sudah tersedia di repositori, sehingga aplikasi web dapat langsung dijalankan tanpa pelatihan ulang:

```bash
streamlit run app.py
```

### 3. Menjalankan Pelatihan Ulang Model (*Offline*)
- **Menggunakan cache fitur yang sudah tersedia ([Data/extracted_features.csv](Data/extracted_features.csv)):**
  ```bash
  python train.py
  ```
- **Mengekstrak ulang fitur dari berkas audio mentah GTZAN:**
  ```bash
  python train.py --extract
  ```
  > **Catatan Dataset:** Berkas audio mentah GTZAN di dalam `Data/genres_original/` tidak diunggah ke GitHub karena ukurannya besar dan dikecualikan melalui [.gitignore](.gitignore). Jika ingin menjalankan `python train.py --extract`, unduh dataset GTZAN terlebih dahulu dan letakkan 10 sub-folder genre (`blues` hingga `rock`) di dalam direktori `Data/genres_original/`.

---

## Ringkasan Deployment

Aplikasi web dideploy menggunakan **Streamlit Community Cloud** yang terhubung langsung ke repositori GitHub proyek ini:
- **Entry Point:** [app.py](app.py)
- **Dependensi:** [requirements.txt](requirements.txt)
- **Model Inferensi Statis:** [model.json](model.json) (dimuat satu kali menggunakan `@st.cache_resource` berbasis path relatif `os.path.dirname(os.path.abspath(__file__))`).
- **Tautan Akses Daring:** [https://ppm-klasifikasi-genre-musik-kelompok3.streamlit.app/](https://ppm-klasifikasi-genre-musik-kelompok3.streamlit.app/)
