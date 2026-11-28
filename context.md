# CONTEXT & SYSTEM SPECIFICATION: KLASIFIKASI GENRE MUSIK (SVM & RANDOM FOREST)

Dokumen ini adalah sumber kebenaran tunggal (Single Source of Truth) yang diselaraskan 100% dengan laporan akademis yang telah dikunci. AI Assistant wajib membaca dan mematuhi seluruh spesifikasi, rumus matematika, parameter, struktur direktori, dan gaya koding di dalam dokumen ini sebelum menulis atau memodifikasi file apa pun.

## 1. ATURAN MUTLAK & GAYA KODING (STRICT GUARDRAILS)

1. **Larangan Pustaka Machine Learning (KN-04):**
   - **DILARANG KERAS** mengimpor atau menggunakan `scikit-learn` (`sklearn`), `tensorflow`, `pytorch`, `xgboost`, atau pustaka pembelajaran mesin lainnya untuk bagian apa pun (termasuk SVM, Random Forest, Z-Score Scaler, Stratified Split, Stratified 5-Fold CV, maupun metrik evaluasi).
   - Seluruh algoritma klasifikasi, pembagian data, standarisasi, validasi silang, dan metrik evaluasi **WAJIB** diimplementasikan secara mandiri hanya menggunakan `numpy` dan pustaka standar Python.
   - Pustaka `librosa` dan `scipy` **HANYA** diizinkan untuk pembacaan berkas audio, pra-pemrosesan sinyal, serta ekstraksi fitur akustik MFCC dan Fourier Tempogram sesuai parameter di dokumen ini.
   - Pustaka `pandas` **HANYA** diizinkan untuk operasi I/O baca/tulis berkas tabel CSV (`extracted_features.csv` dan tabel hasil di `results/`).

2. **Batasan Penyimpanan (KN-05):**
   - Sistem tidak menggunakan basis data (database server).
   - Hasil akhir pemilihan model terbaik wajib disimpan ke dalam satu berkas statis bernama *model.json* di root direktori.
   - Hasil ekstraksi fitur dari dataset GTZAN disimpan sebagai cache di `Data/extracted_features.csv`.
   - Pada aplikasi inferensi (`app.py`), berkas audio yang diunggah pengguna **DILARANG** disimpan permanen ke disk; proses pembacaan wajib menggunakan buffer memori (`io.BytesIO`) atau berkas sementara (`tempfile`) yang langsung dihapus setelah ekstraksi selesai.

3. **Gaya Koding (Coding Style):**
   - **Komentar Singkat Satu Baris:** Jangan pernah menulis komentar multi-baris atau docstring panjang. Gunakan hanya komentar singkat satu baris (`# komentar singkat`) tepat di atas blok logika penting.
   - Gunakan penamaan variabel yang konsisten dengan laporan: `C`, `eta`, `w_k`, `b_k`, `n_estimators`, `max_depth`, `max_features`, `mu`, `sigma`.
   - Kode harus modular di dalam folder `src/` agar fungsi yang sama dipanggil oleh `train.py` dan `app.py`.
   - Jangan merombak tata letak visual/UI utama yang sudah ada pada `app.py`; cukup hubungkan logika pemrosesan dari `src/` dan pembacaan *model.json*.

4. **Versi Pustaka (`requirements.txt`):**
   - Gunakan `numpy>=1.22.0` (mendukung parameter `method='linear'` pada `np.percentile`), `scipy>=1.8.0`, `librosa>=0.10.0`, `pandas>=1.4.0`, `streamlit>=1.20.0`, `matplotlib>=3.5.0`.

---

## 2. STRUKTUR DIREKTORI PROYEK

```text
program/
├── CONTEXT.md                  # Dokumen spesifikasi sistem (file ini)
├── Data/
│   ├── genres_original/        # Sumber 1.000 berkas .wav dataset GTZAN (10 sub-folder genre)
│   └── extracted_features.csv  # Hasil ekstraksi 42 fitur akustik dari berkas valid (KF-01)
├── src/
│   ├── __init__.py
│   ├── features.py             # Validasi berkas WAV (KF-07..10) & ekstraksi 42 fitur (MFCC + Fourier Tempogram)
│   ├── model_svm.py            # Implementasi mandiri class LinearSVM
│   ├── model_rf.py             # Implementasi mandiri class RandomForest
│   └── metrics.py              # Implementasi mandiri Stratified Split, Stratified 5-Fold CV, Z-Score, dan Metrik Evaluasi
├── results/                    # Output artefak pengujian: skipped_files.txt, cv_tuning_results.csv, test_evaluation_summary.csv, confusion_matrices.json
├── train.py                    # Skrip utama Fase Pelatihan & Pengujian (KF-01 s.d. KF-05 & KN-02)
├── app.py                      # Aplikasi Streamlit Fase Penggunaan Online (KF-06 s.d. KF-13 & KN-01, KN-03)
├── model.json                  # Berkas statis parameter model terpilih
├── eda_gtzan.ipynb             # Notebook khusus eksplorasi data (tidak diubah untuk pipeline utama)
└── requirements.txt            # Daftar dependensi proyek
```

---

## 3. SPESIFIKASI VALIDASI BERKAS & EKSTRAKSI FITUR (`src/features.py`)

### 3.1. Urutan Validasi Berkas Audio (KF-07 s.d. KF-10)
Diterapkan secara berurutan pada berkas unggahan di `app.py`:
1. **Validasi Format (KF-07 / BB-02):** Wajib berekstensi `.wav` (case-insensitive). Selain `.wav`, tolak dengan pesan kesalahan format tidak didukung.
2. **Validasi Keterbacaan & Ukuran (KF-08 / BB-03):** Tolak berkas berukuran `0 byte` atau berkas `.wav` rusak yang memicu exception saat dibuka dekoder audio, tampilkan pesan bahwa berkas kosong atau tidak dapat dibaca tanpa menghentikan aplikasi (KN-03).
3. **Validasi Durasi (KF-09 / BB-04):** Durasi aktual $t = \text{len}(y) / \text{sr}$ wajib memenuhi $25.0 \le t \le 35.0$ detik. Jika di luar rentang, tolak dengan pesan yang memuat durasi aktual (2 desimal) dan rentang yang diizinkan (25–35 detik).
4. **Validasi Audio Senyap (KF-10 / BB-05):** Pada sinyal audio rentang amplitudo $[-1.0, 1.0]$, hitung rasio sampel hening `np.mean(np.abs(y) < 0.001)`. Jika rasio $> 0.95$ (lebih dari 95%), tolak dengan pesan bahwa audio tergolong senyap.

### 3.2. Pra-pemrosesan Sinyal & Ekstraksi 42 Fitur Akustik (KF-01)
Setiap berkas audio yang valid diproses utuh tanpa pemotongan atau penambahan:
1. **Pra-pemrosesan Audio:**
   - Muat audio dengan `librosa.load(path, sr=22050, mono=True)` sehingga frekuensi sampel seragam pada `22050` Hz dan bersaluran tunggal (mono).
2. **Jalur 1: Ekstraksi MFCC (40 Fitur):**
   - **Pre-emphasis:** Terapkan $y_{\text{emph}}[n] = y[n] - 0.97 \cdot y[n-1]$ menggunakan `librosa.effects.preemphasis(y, coef=0.97)`.
   - **STFT / Mel Spectrogram Parameter:**
     - Panjang frame 25 ms: `win_length = 551` sampel (pada 22.050 Hz).
     - Pergeseran frame 10 ms: `hop_length = 220` sampel.
     - Fungsi jendela: `window = 'hamming'`.
     - Ukuran FFT: `n_fft = 1024` titik, dengan `center = False` (murni memproses frame sinyal tanpa padding refleksi tepi).
     - Mel-filterbank: `n_mels = 40` filter segitiga pada rentang `fmin = 0.0` hingga `fmax = 11025.0` Hz, `htk = False`.
   - **Logaritma & DCT:** Hitung spektrum daya/magnitudo Mel dengan `librosa.feature.melspectrogram(y=y_emph, sr=22050, n_fft=1024, hop_length=220, win_length=551, window='hamming', center=False, n_mels=40, fmin=0.0, fmax=11025.0, power=2.0)`. Terapkan logaritma `S_db = np.log(np.maximum(S, 1e-10))` (tanpa clipping `top_db`), lalu transformasikan dengan DCT Tipe-II (`scipy.fftpack.dct(S_db, axis=0, type=2, norm='ortho')[:20, :]`) untuk mengambil 20 koefisien pertama.
   - **Agregasi MFCC:** Hitung rata-rata `mfcc_mean = np.mean(mfcc, axis=1)` (20 fitur) dan simpangan baku populasi `mfcc_std = np.std(mfcc, axis=1, ddof=0)` (20 fitur).
3. **Jalur 2: Ekstraksi Fourier Tempogram (2 Fitur — Sesuai Persamaan 3 s.d. 6 Bab II.4):**
   - **Novelty Function (Onset Detection):** Hitung fungsi kebaruan dari sinyal hasil pra-pemrosesan `y` menggunakan STFT: `oenv = librosa.onset.onset_strength(y=y, sr=22050, n_fft=1024, hop_length=220, center=False)`.
   - **Framing, Windowing Hann, & Periodicity Analysis (Fourier Tempogram):**
     - Sesuai Bab II.4 (jendela Hann berukuran 4 hingga 12 detik), gunakan `win_length = 512` frame novelty ($\approx 5.12$ detik audio pada `hop_length = 220`).
     - Hitung koefisien Fourier kompleks dengan `tempogram_complex = librosa.feature.fourier_tempogram(onset_envelope=oenv, sr=22050, hop_length=220, win_length=512, center=False)`.
     - Ambil nilai mutlak koefisien: `tempogram_mag = np.abs(tempogram_complex)`.
     - Hitung daftar frekuensi tempo dalam BPM: `bpms = librosa.fourier_tempo_frequencies(sr=22050, hop_length=220, win_length=512)`.
   - **Agregasi Fitur Tempo (Rentang 30–300 BPM):**
     - Ambil indeks baris yang memenuhi `(bpms >= 30.0) & (bpms <= 300.0)`.
     - Untuk setiap frame waktu $n$, cari tempo dominan $\hat{\tau}_n = \text{bpms\_valid}[\arg\max_{\tau} T^F(n, \tau)]$.
     - Hitung rata-rata $\mu_\tau = \text{np.mean}(\hat{\tau})$ (1 fitur) dan simpangan baku $\sigma_\tau = \text{np.std}(\hat{\tau}, \text{ddof}=0)$ (1 fitur).
4. **Konkatenasi & Penanganan Berkas Dataset Rusak:**
   - Gabungkan menjadi vektor 1D berdimensi 42 (`float64`): `[mfcc_mean_0..19, mfcc_std_0..19, tempo_mean, tempo_std]`.
   - Saat mengekstrak 1.000 berkas di `Data/genres_original/`, berkas yang rusak/gagal dibaca (seperti `jazz.00054.wav`) dilewati tanpa menghentikan skrip, dan nama berkas yang gagal dicatat ke `results/skipped_files.txt`.
   - Simpan matriks hasil ekstraksi berkas valid ke `Data/extracted_features.csv` dengan kolom: `filename`, `label`, `label_idx`, dan 42 kolom fitur.

---

## 4. SPESIFIKASI ALGORITMA KLASIFIKASI (`src/model_svm.py` & `src/model_rf.py`)

Urutan baku 10 label genre (indeks `0` s.d. `9`):
`['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']`

### 4.1. Support Vector Machine Linear (`LinearSVM`)
- **Strategi Multikelas:** One-vs-Rest (OvR), melatih 10 model biner ($k = 0 \dots 9$). Untuk kelas ke-$k$, label asli $== k$ diberi nilai $+1.0$, sedangkan lainnya $-1.0$.
- **Parameter & Inisialisasi:** Menerima `C`, `eta`, `epochs = 300`, `random_seed = 42`. Inisialisasi matriks bobot $W = \mathbf{0} \in \mathbb{R}^{10 \times d}$ dan vektor bias $b = \mathbf{0} \in \mathbb{R}^{10}$.
- **Iterasi Pelatihan SGD (Sesuai Flowchart):**
  - Buat generator acak `rng = np.random.default_rng(random_seed)`.
  - Untuk `epoch` dari 1 hingga `300`:
    - Acak urutan indeks data latih: `indices = rng.permutation(n)`.
    - Untuk setiap indeks `i` di `indices`:
      - Untuk setiap kelas $k = 0 \dots 9$ (boleh divektorisasi sepanjang sumbu 10 kelas karena pembaruan antar-kelas independen pada urutan `indices` yang sama):
        - Hitung margin: $m_k = y_{\text{biner}, k}[i] \cdot (w_k \cdot X[i] + b_k)$
        - Jika $m_k \ge 1.0$:
          $$w_k \leftarrow w_k - (\eta \cdot w_k)$$
        - Jika $m_k < 1.0$:
          $$w_k \leftarrow w_k - \eta \cdot (w_k - C \cdot y_{\text{biner}, k}[i] \cdot X[i])$$
          $$b_k \leftarrow b_k + \eta \cdot (C \cdot y_{\text{biner}, k}[i])$$
- **Inferensi & Skor Keyakinan (Softmax):**
  - Hitung 10 skor keputusan: $f_k(x) = w_k \cdot x + b_k$.
  - Hitung persentase Softmax (gunakan pergeseran $f_k - \max(f)$ untuk mencegah overflow `np.exp`):
    $$P_k = \frac{e^{f_k}}{\sum_{j=0}^{9} e^{f_j}} \times 100\%$$
  - Prediksi kelas adalah $\arg\max_k f_k(x)$ (jika terjadi seri/tie, `np.argmax` otomatis memilih indeks kelas terkecil).

### 4.2. Random Forest (`RandomForest`)
- **Parameter:** `n_estimators`, `max_depth`, `max_features = 6`, kriteria `Entropy`, `random_seed = 42`.
- **Skema Seed Deterministik per Pohon:** Untuk pohon ke-$t$ ($t = 0 \dots \text{n\_estimators}-1$), buat generator acak lokal `tree_rng = np.random.default_rng(random_seed + t * 10007)`.
- **Pembangunan Pohon Iteratif berbasis Antrean (`collections.deque`):**
  - Ambil sampel bootstrap sebanyak $n$ data dengan pengembalian: `boot_idx = tree_rng.choice(n, size=n, replace=True)`.
  - Masukkan simpul akar ke dalam antrean dengan kedalaman `d = 1`.
  - Aturan **Majority Voting & Tie-Break pada Simpul Daun:** Hitung frekuensi kelas di simpul menggunakan `np.bincount(y_node, minlength=10)`. Pilih kelas dengan `int(np.argmax(counts))` (jika jumlah suara seri, otomatis memilih indeks kelas terkecil).
  - Saat simpul dikeluarkan dari antrean:
    - Hitung Entropy:
      $$\text{Entropy}(S) = -\sum_{c=0}^{9} p_c \log_2(p_c) \quad (\text{hanya untuk } p_c > 0)$$
    - Jika $\text{Entropy}(S) \le 1\text{e-}12$ ATAU `d >= max_depth`, bentuk **Simpul Daun**.
    - Pilih `max_features = 6` indeks fitur secara acak tanpa pengembalian: `feat_indices = tree_rng.choice(num_features, size=6, replace=False)`.
    - Untuk setiap fitur terpilih:
      - Hitung 10 titik persentil ke-$\frac{100k}{11}$ untuk $k = 1 \dots 10$ menggunakan `np.percentile(col_values, [100 * k / 11 for k in range(1, 11)], method='linear')`, lalu ambil nilai unik `np.unique(...)`.
      - Untuk setiap kandidat ambang $\theta$, pecah menjadi anak kiri ($\le \theta$) dan anak kanan ($> \theta$). Jika salah satu anak berukuran 0, lewati.
      - Hitung Information Gain:
        $$\text{IG}(S, \theta) = \text{Entropy}(S) - \left( \frac{\vert{}S_{\text{kiri}}\vert{}}{\vert{}S\vert{}} \text{Entropy}(S_{\text{kiri}}) + \frac{\vert{}S_{\text{kanan}}\vert{}}{\vert{}S\vert{}} \text{Entropy}(S_{\text{kanan}}) \right)$$
    - Pilih pasangan `(best_feat, best_thresh)` yang menghasilkan `IG` tertinggi (jika seri, pertahankan kandidat pertama yang ditemukan).
    - Jika `best_ig <= 0.0`, bentuk **Simpul Daun**.
    - Jika `best_ig > 0.0`, buat simpul anak kiri dan anak kanan, lalu masukkan keduanya ke antrean dengan kedalaman `d + 1`.
- **Inferensi & Skor Keyakinan (Proporsi Suara):**
  - Setiap pohon memberikan 1 suara kelas prediksinya.
  - Skor keyakinan kelas ke-$k$: $P_k = \frac{\text{suara}_k}{\text{n\_estimators}} \times 100\%$.
  - Genre prediksi adalah `int(np.argmax(P))` (tie-break otomatis ke indeks kelas terkecil).

---

## 5. PEMBAGIAN DATA, STANDARISASI 3 TAHAP, TUNING, & METRIK (`src/metrics.py` & `train.py`)

1. **Aturan Stratified Split 80:20 (KF-02):**
   - Gunakan `rng = np.random.default_rng(42)`.
   - Untuk setiap kelas genre ($k = 0 \dots 9$), acak indeks sampel kelas tersebut, lalu ambil tepat **`n_test = int(round(0.20 * n_kelas))`** (yakni tepat 20 data uji per kelas sehingga total Data Uji = **200 data**, dan sisa ~799 data menjadi Data Latih).

2. **Aturan Stratified 5-Fold CV pada Data Latih (KF-03):**
   - Pembagian 5 lipatan (folds) pada Data Latih dibuat **satu kali saja** menggunakan `seed = 42` dan dipakai ulang secara konsisten untuk mengevaluasi seluruh kombinasi hyperparameter pada semua skenario.
   - Untuk setiap kelas $k$, acak indeks data latih kelas tersebut lalu distribusikan secara merata ke 5 lipatan menggunakan `np.array_split(class_indices, 5)`.

3. **Skenario & Ruang Pencarian Grid Search (KF-03):**
   - **S1:** 40 fitur MFCC (`X[:, :40]`) + SVM Linear
   - **S2:** 40 fitur MFCC (`X[:, :40]`) + Random Forest
   - **S3:** 42 fitur gabungan (`X[:, :42]`) + SVM Linear
   - **S4:** 42 fitur gabungan (`X[:, :42]`) + Random Forest
   - **Grid SVM (S1 & S3):** `C` $\in [0.1, 1.0, 10.0]$, `eta` $\in [0.001, 0.01]$ (6 kombinasi).
   - **Grid RF (S2 & S4):** `n_estimators` $\in [10, 20, 30]$, `max_depth` $\in [5, 10]$ (6 kombinasi, `max_features = 6`).
   - Jika terdapat nilai rata-rata Macro F1-Score CV yang seri antar kombinasi parameter, pilih kombinasi yang muncul lebih dulu dalam urutan iterasi grid.

4. **Standarisasi Z-Score 3 Tahap Khusus SVM (S1 & S3):**
   - Rumus: $z = (x - \mu) / \sigma$, dengan $\mu = \text{np.mean}(X_{\text{fit}}, \text{axis}=0)$ dan $\sigma = \text{np.std}(X_{\text{fit}}, \text{axis}=0, \text{ddof}=0)$ (jika $\sigma == 0$, ganti dengan $1.0$).
   - **Tahap 1 (Tuning CV):** Pada tiap lipatan CV, hitung $\mu$ dan $\sigma$ hanya dari 4 fold latih, gunakan untuk menstandarisasi 4 fold latih dan 1 fold validasi.
   - **Tahap 2 (Latih Ulang):** Hitung ulang $\mu$ dan $\sigma$ dari seluruh Data Latih (~799 data), standarisasi seluruh Data Latih, dan latih ulang model SVM terbaik.
   - **Tahap 3 (Pengujian & Inferensi):** Standarisasi 200 Data Uji dengan $\mu$ dan $\sigma$ dari Tahap 2, serta simpan $\mu$ dan $\sigma$ tersebut ke *model.json* bila SVM terpilih.
   - Random Forest (S2 & S4) menggunakan fitur asli tanpa standarisasi.

5. **Rumus Metrik Evaluasi & Penanganan Pembagian Nol (KF-04):**
   - Bentuk `Confusion Matrix` $CM \in \mathbb{Z}^{10 \times 10}$ dengan baris = label aktual dan kolom = label prediksi.
   - `Accuracy = np.trace(CM) / np.sum(CM)`.
   - Untuk setiap kelas $k = 0 \dots 9$:
     - $TP_k = CM[k, k]$
     - $FP_k = \sum_{i \neq k} CM[i, k]$
     - $FN_k = \sum_{j \neq k} CM[k, j]$
     - $\text{Precision}_k = TP_k / (TP_k + FP_k)$ jika $(TP_k + FP_k) > 0$, selain itu `0.0`.
     - $\text{Recall}_k = TP_k / (TP_k + FN_k)$ jika $(TP_k + FN_k) > 0$, selain itu `0.0`.
     - $\text{F1}_k = \frac{2 \cdot \text{Precision}_k \cdot \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}$ jika $(\text{Precision}_k + \text{Recall}_k) > 0$, selain itu `0.0`.
   - `Macro Precision`, `Macro Recall`, dan `Macro F1-Score` adalah rata-rata aritmetika (`np.mean`) dari kesepuluh nilai kelas tersebut.

6. **Pemilihan Model Terpilih (KF-05):**
   - Pilih skenario di antara S1, S2, S3, dan S4 dengan **Macro F1-Score tertinggi pada 200 Data Uji** dan simpan ke *model.json*.

---

## 6. KONTRAK SKEMA `model.json` (KF-05 & KF-11..13)

Berkas *model.json* wajib memuat struktur kunci berikut baik saat SVM maupun Random Forest yang terpilih:

```json
{
  "selected_scenario": "S1 | S2 | S3 | S4",
  "model_type": "SVM | Random Forest",
  "num_features": 40,
  "genre_labels": ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"],
  "hyperparameters": {
    "C": 1.0,
    "eta": 0.01,
    "epochs": 300,
    "n_estimators": null,
    "max_depth": null,
    "max_features": null,
    "criterion": null
  },
  "test_metrics": {
    "accuracy": 0.0,
    "macro_precision": 0.0,
    "macro_recall": 0.0,
    "macro_f1": 0.0
  },
  "scaler": {
    "mu": [],
    "sigma": []
  },
  "svm_params": {
    "weights": [],
    "biases": []
  },
  "rf_trees": null
}
```
- Jika `model_type == "SVM"`: isi `C`, `eta`, `epochs`, `scaler` (`mu` dan `sigma` sepanjang `num_features`), serta `svm_params` (`weights` berukuran $10 \times \text{num\_features}$ dan `biases` berukuran $10$); set `rf_trees` ke `null`.
- Jika `model_type == "Random Forest"`: isi `n_estimators`, `max_depth`, `max_features` (`6`), `criterion` (`"Entropy"`), serta `rf_trees` (list pohon hasil serialisasi node: `{"is_leaf": bool, "leaf_label": int, "feature_idx": int, "threshold": float, "left": {...}, "right": {...}}`); set `scaler` dan `svm_params` ke `null`.

---

## 7. DEFINITION OF DONE (PEMERIKSAAN OTOMATIS WAJIB)

Sebelum tugas dinyatakan selesai, `train.py` wajib menjalankan fungsi assertion/verifikasi otomatis berikut dan mencetak status `PASSED`:
1. **Cek KF-01:** `Data/extracted_features.csv` terbentuk, memiliki tepat 42 kolom fitur numerik tanpa nilai `NaN` atau `Inf`.
2. **Cek KF-02:** Jumlah baris Data Uji adalah tepat `200` (masing-masing 20 per kelas genre), dan irisan indeks antara Data Latih dan Data Uji adalah kosong (`len(set(train_idx) & set(test_idx)) == 0`).
3. **Cek KF-03 & KF-04:** Berkas `results/cv_tuning_results.csv` (24 baris kombinasi), `results/test_evaluation_summary.csv` (4 baris skenario S1–S4), dan `results/confusion_matrices.json` (4 matriks $10 \times 10$ yang masing-masing berjumlah total 200) terbentuk lengkap.
4. **Cek KF-05:** Berkas *model.json* terbentuk di root direktori, valid saat dimuat dengan `json.load`, dan panjang vektor fitur/scaler sesuai dengan `num_features` (40 atau 42).
5. **Cek KF-13:** Pada uji inferensi 1 sampel, jumlah distribusi skor ke-10 genre dari model terpilih memenuhi `abs(sum(scores_percent) - 100.0) < 1e-4` dan indeks `argmax` sama dengan label prediksi.
6. **Cek KN-02 (Reprodusibilitas):** Dua kali pemanggilan pelatihan ulang pada skenario terpilih dengan `seed = 42` menghasilkan nilai `Macro F1-Score` yang 100% identik (`abs(f1_run1 - f1_run2) == 0.0`).
7. **Cek KN-04:** Tidak ada statement `import sklearn` atau `from sklearn` di seluruh file `.py` di dalam proyek.