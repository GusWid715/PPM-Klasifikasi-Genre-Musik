import io
import os
import librosa
import numpy as np
import pandas as pd
from scipy.fftpack import dct

# Konstanta parameter audio, validasi, dan ekstraksi fitur sesuai CONTEXT.md
TARGET_SR = 22050
MIN_DURATION = 25.0
MAX_DURATION = 35.0
SILENCE_AMP_THRESHOLD = 0.001
MAX_SILENCE_RATIO = 0.95

PREEMPH_COEF = 0.97
N_FFT = 1024
HOP_LENGTH = 220
MFCC_WIN_LENGTH = 551
N_MELS = 40
FMIN = 0.0
FMAX = 11025.0
N_MFCC = 20

TEMPOGRAM_WIN_LENGTH = 512
BPM_MIN = 30.0
BPM_MAX = 300.0

# Urutan baku 10 label genre dataset GTZAN (indeks 0 s.d. 9)
GENRE_LABELS = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
]

# Daftar baku 42 nama kolom fitur akustik
FEATURE_NAMES = (
    [f"mfcc_mean_{i}" for i in range(N_MFCC)]
    + [f"mfcc_std_{i}" for i in range(N_MFCC)]
    + ["tempo_mean", "tempo_std"]
)


# Validasi berjenjang berkas audio unggahan (KF-07 s.d. KF-10)
def validate_audio_file(file_source, filename, check_duration=True):
    # Validasi ekstensi wajib .wav (KF-07)
    if not filename or not str(filename).lower().endswith(".wav"):
        return False, "Format berkas tidak didukung. Harap unggah berkas audio berformat .wav.", None, None, 0.0

    # Validasi ukuran berkas > 0 byte dan baca 12 byte header tanpa merusak posisi stream (KF-08 & KN-05)
    if isinstance(file_source, (str, os.PathLike)):
        if not os.path.exists(file_source) or os.path.getsize(file_source) == 0:
            return False, "Berkas audio kosong (0 byte) atau tidak ditemukan.", None, None, 0.0
        try:
            with open(file_source, "rb") as f:
                header = f.read(12)
        except Exception:
            return False, "Berkas audio tidak dapat dibaca dari disk.", None, None, 0.0
        load_target = file_source
    elif isinstance(file_source, (bytes, bytearray)):
        if len(file_source) == 0:
            return False, "Berkas audio kosong (0 byte) dan tidak dapat diproses.", None, None, 0.0
        header = bytes(file_source[:12])
        load_target = io.BytesIO(file_source)
    elif hasattr(file_source, "read"):
        orig_pos = file_source.tell() if hasattr(file_source, "tell") else 0
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        raw_bytes = file_source.read()
        if hasattr(file_source, "seek"):
            file_source.seek(orig_pos)
        if not raw_bytes or len(raw_bytes) == 0:
            return False, "Berkas audio kosong (0 byte) dan tidak dapat diproses.", None, None, 0.0
        header = raw_bytes[:12]
        load_target = io.BytesIO(raw_bytes)
    else:
        return False, "Sumber berkas audio tidak valid.", None, None, 0.0

    # Validasi magic bytes header RIFF/WAVE sebelum memanggil dekoder audio
    if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        return False, "Isi berkas bukan format WAV yang valid (header RIFF/WAVE tidak ditemukan).", None, None, 0.0

    # Validasi keterbacaan berkas oleh dekoder audio (KF-08)
    try:
        y, sr = librosa.load(load_target, sr=TARGET_SR, mono=True)
    except Exception:
        return False, "Berkas audio rusak atau tidak dapat dibaca oleh dekoder audio.", None, None, 0.0

    if y is None or len(y) == 0 or not np.all(np.isfinite(y)):
        return False, "Berkas audio kosong atau tidak dapat dibaca oleh dekoder audio.", None, None, 0.0

    # Validasi durasi aktual pada rentang 25.0 hingga 35.0 detik (KF-09)
    duration = float(len(y) / sr)
    if check_duration and not (MIN_DURATION <= duration <= MAX_DURATION):
        msg = f"Durasi audio ({duration:.2f} detik) di luar rentang yang diizinkan (25–35 detik)."
        return False, msg, None, None, duration

    # Validasi audio senyap dengan ambang amplitudo 0.001 maksimal 95% (KF-10)
    silent_ratio = float(np.mean(np.abs(y) < SILENCE_AMP_THRESHOLD))
    if silent_ratio > MAX_SILENCE_RATIO:
        msg = f"Audio tergolong senyap ({silent_ratio * 100:.1f}% sampel memiliki amplitudo < 0.001, batas maksimal 95%)."
        return False, msg, None, None, duration

    return True, "Berkas audio valid.", y, int(sr), duration


# Ekstraksi 40 fitur MFCC atau 42 fitur gabungan MFCC + Fourier Tempogram dari sinyal audio
def extract_features_from_signal(y, sr=TARGET_SR, num_features=42):
    if num_features not in (40, 42):
        raise ValueError("num_features harus bernilai 40 atau 42.")

    # Penjagaan defensif: sinyal wajib tidak kosong, finite, dan minimal sepanjang N_FFT
    if y is None or len(y) == 0:
        raise ValueError("Sinyal audio kosong dan tidak dapat diekstraksi.")
    y = np.asarray(y)
    if not np.all(np.isfinite(y)):
        raise ValueError("Sinyal audio mengandung nilai tidak valid (NaN atau Inf).")
    if len(y) < N_FFT:
        raise ValueError(f"Panjang sinyal ({len(y)} sampel) kurang dari panjang minimum FFT ({N_FFT} sampel).")

    # Jalur 1: Pre-emphasis, Mel-spectrogram, logaritma, dan DCT Tipe-II (40 fitur MFCC)
    y_emph = librosa.effects.preemphasis(y, coef=PREEMPH_COEF)
    S = librosa.feature.melspectrogram(
        y=y_emph,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=MFCC_WIN_LENGTH,
        window="hamming",
        center=False,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        htk=False,
        power=2.0,
    )
    S_db = np.log(np.maximum(S, 1e-10))
    mfcc = dct(S_db, axis=0, type=2, norm="ortho")[:N_MFCC, :]
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1, ddof=0)
    mfcc_features = np.concatenate([mfcc_mean, mfcc_std]).astype(np.float64)

    if num_features == 40:
        if not np.all(np.isfinite(mfcc_features)):
            raise ValueError("Vektor fitur MFCC mengandung nilai NaN atau Inf.")
        return mfcc_features

    # Jalur 2: Onset strength dan Fourier Tempogram dari sinyal asli tanpa pre-emphasis (2 fitur)
    oenv = librosa.onset.onset_strength(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        center=False,
    )
    if len(oenv) < TEMPOGRAM_WIN_LENGTH:
        raise ValueError(
            f"Sinyal terlalu pendek untuk Fourier Tempogram ({len(oenv)} frame novelty < minimum {TEMPOGRAM_WIN_LENGTH} frame)."
        )
    tempogram_complex = librosa.feature.fourier_tempogram(
        onset_envelope=oenv,
        sr=sr,
        hop_length=HOP_LENGTH,
        win_length=TEMPOGRAM_WIN_LENGTH,
        center=False,
    )
    tempogram_mag = np.abs(tempogram_complex)
    if tempogram_mag.ndim < 2 or tempogram_mag.shape[1] == 0:
        raise ValueError("Matriks Fourier Tempogram kosong karena durasi sinyal tidak mencukupi.")
    bpms = librosa.fourier_tempo_frequencies(
        sr=sr,
        hop_length=HOP_LENGTH,
        win_length=TEMPOGRAM_WIN_LENGTH,
    )

    # Ambil tempo dominan per frame pada rentang 30 hingga 300 BPM lalu agregasi mean dan std
    valid_mask = (bpms >= BPM_MIN) & (bpms <= BPM_MAX)
    bpms_valid = bpms[valid_mask]
    dominant_idx = np.argmax(tempogram_mag[valid_mask, :], axis=0)
    dominant_tempos = bpms_valid[dominant_idx]
    tempo_mean = float(np.mean(dominant_tempos))
    tempo_std = float(np.std(dominant_tempos, ddof=0))

    result = np.concatenate(
        [mfcc_features, np.array([tempo_mean, tempo_std], dtype=np.float64)]
    ).astype(np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError("Vektor fitur gabungan mengandung nilai NaN atau Inf.")
    return result


# Memuat berkas audio dari path disk dan mengekstraksi vektor fitur akustik
def extract_features_from_path(filepath, num_features=42):
    y, sr = librosa.load(filepath, sr=TARGET_SR, mono=True)
    return extract_features_from_signal(y, sr=sr, num_features=num_features)


# Ekstraksi penuh 42 fitur dataset GTZAN ke CSV dan pencatatan berkas gagal (KF-01)
def extract_dataset_to_csv(
    dataset_dir=os.path.join("Data", "genres_original"),
    output_csv=os.path.join("Data", "extracted_features.csv"),
    skipped_log=os.path.join("results", "skipped_files.txt"),
):
    rows = []
    skipped = []
    columns = ["filename", "label", "label_idx"] + FEATURE_NAMES

    # Iterasi deterministik mengikuti urutan GENRE_LABELS dan urutan alfabetis berkas .wav
    for label_idx, genre in enumerate(GENRE_LABELS):
        genre_dir = os.path.join(dataset_dir, genre)
        if not os.path.isdir(genre_dir):
            continue
        wav_files = sorted(
            fname for fname in os.listdir(genre_dir) if fname.lower().endswith(".wav")
        )
        for fname in wav_files:
            filepath = os.path.join(genre_dir, fname)
            rel_path = os.path.join(dataset_dir, genre, fname)
            try:
                features = extract_features_from_path(filepath, num_features=42)
                row = {"filename": fname, "label": genre, "label_idx": label_idx}
                for col_name, val in zip(FEATURE_NAMES, features):
                    row[col_name] = float(val)
                rows.append(row)
            except Exception as e:
                skipped.append(f"{rel_path} | {type(e).__name__}: {e}")

    # Pastikan direktori tujuan tersedia lalu simpan CSV hasil ekstraksi dan log berkas gagal
    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(output_csv, index=False)

    log_dir = os.path.dirname(skipped_log)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    with open(skipped_log, "w", encoding="utf-8") as f:
        if skipped:
            f.write("\n".join(skipped) + "\n")
        else:
            f.write("0 berkas dilewati\n")

    return len(rows), skipped

