# Klasifikasi Genre Musik Menggunakan Support Vector Machine dan Random Forest

Repositori ini memuat implementasi sistem klasifikasi genre musik otomatis berbasis pemrosesan sinyal audio dan *Machine Learning*[cite: 18, 20]. Seluruh algoritma klasifikasi (*Linear Support Vector Machine* dan *Random Forest*), prosedur *Stratified Split*, *Stratified 5-Fold Cross Validation*, standarisasi *Z-Score*, serta perhitungan metrik evaluasi dibangun secara mandiri (*from scratch*) menggunakan `NumPy` tanpa pustaka pembelajaran mesin eksternal[cite: 39, 58, 64].

Proyek ini disusun untuk memenuhi tugas *Project Team Based* mata kuliah Pembelajaran Mesin, Program Studi Informatika, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Udayana (2026)[cite: 18, 70].

---

## Tim Penyusun (Kelompok 3)

**Dosen Pengampu:** Luh Arida Ayu Rahning Putri, S.Kom., M.Cs.[cite: 18]

| Nama Mahasiswa | NIM |
| :--- | :---: |
| Gede Nicholas Tejasukmana Putra | 2308561074 |
| Ida Bagus Gede Widiastana Bawaskara | 2308561097 |
| Maria Dorteah Rumpumbo | 2308561143 |

---

## Fitur Utama Sistem

1. **Ekstraksi Fitur Akustik (42 Dimensi):**
   - **MFCC (40 Fitur):** Pra-penekanan (*pre-emphasis* $0,97$), *frame blocking* ($25\text{ ms}$, pergeseran $10\text{ ms}$), *Hamming window*, FFT $1.024$ titik, $40$ *Mel-filterbank* ($0–11.025\text{ Hz}$), logaritma, dan DCT $20$ koefisien yang dirangkum menjadi $20$ nilai *mean* dan $20$ nilai *std*[cite: 43, 44].
   - **Fourier Tempogram (2 Fitur):** Deteksi *onset strength* dan transformasi Fourier Tempogram untuk mengekstrak *mean* dan *std* dari estimasi tempo dominan per *frame* pada rentang $30–300\text{ BPM}$[cite: 28, 29, 43, 44].
2. **Implementasi Mandiri Algoritma Klasifikasi:**
   - **Linear SVM:** Strategi multikelas *One-vs-Rest* ($10$ kelas) dengan optimasi *Stochastic Gradient Descent* (SGD) selama $300$ *epoch* dan konversi skor keyakinan menggunakan fungsi *Softmax*[cite: 31, 32, 47, 53].
   - **Random Forest:** *Bootstrap sampling*, pembentukan pohon secara iteratif berbasis struktur data Antrean (*Queue*), pemilihan $6$ fitur acak per simpul (`max_features = 6`), serta evaluasi $10$ kandidat ambang batas berbasis persentil menggunakan kriteria *Entropy* dan *Information Gain*[cite: 33, 34, 49, 50, 51].
3. **Antarmuka Web Interaktif (Streamlit):**
   - Dilengkapi modul validasi berkas berjenjang (validasi ekstensi `.wav`, keterbacaan berkas, durasi $25–35$ detik, serta deteksi audio senyap $\vert{}x\vert{} < 0,001$ maksimal $95\%$)[cite: 37, 38, 40, 52, 53].
   - Menampilkan pemutar audio, label genre prediksi, persentase skor keyakinan, grafik distribusi skor untuk $10$ genre, serta rincian waktu proses inferensi[cite: 38, 54, 55].

---

## Skenario Eksperimen

Evaluasi dilakukan pada dataset **GTZAN** ($1.000$ klip audio berformat `.wav` berdurasi $30$ detik yang terbagi rata ke dalam $10$ genre: *blues, classical, country, disco, hiphop, jazz, metal, pop, reggae,* dan *rock*) dengan pembagian *Stratified Split* $80:20$[cite: 36, 45, 54, 62]:

| Skenario | Konfigurasi Fitur | Algoritma | Ruang Pencarian *Hyperparameter* (*Grid Search* + *Stratified 5-Fold CV*) |
| :---: | :--- | :--- | :--- |
| **S1** | 40 Fitur (MFCC) | SVM Linear | $C \in \{0,1; 1,0; 10,0\}$, $\eta \in \{0,001; 0,01\}$ |
| **S2** | 40 Fitur (MFCC) | Random Forest | *n_estimators* $\in \{10, 20, 30\}$, *max_depth* $\in \{5, 10\}$ |
| **S3** | 42 Fitur (MFCC + Tempogram) | SVM Linear | $C \in \{0,1; 1,0; 10,0\}$, $\eta \in \{0,001; 0,01\}$ |
| **S4** | 42 Fitur (MFCC + Tempogram) | Random Forest | *n_estimators* $\in \{10, 20, 30\}$, *max_depth* $\in \{5, 10\}$ |

Model dengan nilai *Macro F1-Score* tertinggi pada $200$ data uji diekspor ke dalam berkas statis *model.json* untuk digunakan pada tahap inferensi aplikasi[cite: 37, 46, 47].

---

## Struktur Direktori

```text
program/
├── CONTEXT.md                  # Spesifikasi teknis dan arsitektur sistem
├── README.md                   # Dokumentasi repositori
├── Data/
│   ├── genres_original/        # Dataset audio GTZAN (.wav)
│   └── extracted_features.csv  # Hasil ekstraksi 42 fitur akustik
├── src/
│   ├── __init__.py
│   ├── features.py             # Modul validasi berkas WAV & ekstraksi fitur akustik
│   ├── model_svm.py            # Implementasi mandiri LinearSVM
│   ├── model_rf.py             # Implementasi mandiri RandomForest
│   └── metrics.py              # Modul Stratified Split, 5-Fold CV, Z-Score, dan metrik evaluasi
├── results/                    # Hasil tuning CV, tabel evaluasi data uji, dan Confusion Matrix
├── train.py                    # Skrip utama pelatihan, tuning, pengujian S1-S4, dan ekspor model.json
├── app.py                      # Aplikasi web Streamlit untuk inferensi online
├── model.json                  # Parameter model terpilih hasil pelatihan
├── eda_gtzan.ipynb             # Notebook Exploratory Data Analysis (EDA)
└── requirements.txt            # Daftar dependensi pustaka Python
```

---

## Instalasi dan Penggunaan

### 1. Persiapan Lingkungan (*Environment*)
Pastikan Python 3.9+ telah terpasang, lalu instal seluruh dependensi yang diperlukan:

```bash
pip install -r requirements.txt
```

### 2. Menjalankan Pelatihan dan Evaluasi Model (*Offline*)
Pastikan dataset GTZAN berada pada direktori `Data/genres_original/`[cite: 71]. Jalankan skrip pelatihan untuk mengekstrak fitur, menjalankan *Grid Search Stratified 5-Fold CV* pada skenario S1–S4, mengevaluasi performa pada data uji, dan menghasilkan berkas *model.json*[cite: 36, 37, 45]:

```bash
python train.py
```
*(Gunakan argumen `python train.py --extract` jika ingin menjalankan ulang ekstraksi fitur dari berkas audio mentah).*

### 3. Menjalankan Aplikasi Web Inferensi (*Online*)
Setelah berkas *model.json* terbentuk, jalankan antarmuka pengguna berbasis Streamlit[cite: 39, 40]:

```bash
streamlit run app.py
```