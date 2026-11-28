import json
import os
import time
import matplotlib
import numpy as np
import streamlit as st

# Gunakan backend non-interaktif sebelum mengimpor pyplot agar aman di server headless
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.features import (
    MAX_DURATION,
    MIN_DURATION,
    extract_features_from_signal,
    validate_audio_file,
)
from src.metrics import ZScoreScaler
from src.model_rf import RandomForest
from src.model_svm import LinearSVM

# Path relatif berbasis lokasi file agar portabel di Windows dan Streamlit Cloud
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.json")

# CSS adaptif tema terang/gelap sesuai tampilan awal aplikasi
APP_CSS = (
    "<style>\n"
    "div.stButton > button:first-child {\n"
    "    background-color: #3B82F6;\n"
    "    color: white;\n"
    "    border: none;\n"
    "    border-radius: 8px;\n"
    "    font-weight: bold;\n"
    "    transition: all 0.3s ease;\n"
    "    padding: 0.5rem 1rem;\n"
    "}\n"
    "div.stButton > button:first-child:hover {\n"
    "    background-color: #2563EB;\n"
    "    color: white;\n"
    "    box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);\n"
    "    transform: translateY(-2px);\n"
    "}\n"
    "div.stButton > button:first-child:disabled {\n"
    "    background-color: rgba(160, 174, 192, 0.3);\n"
    "    color: rgba(160, 174, 192, 0.8);\n"
    "    transform: none;\n"
    "    box-shadow: none;\n"
    "}\n"
    "[data-testid=\"stMetric\"] {\n"
    "    background-color: rgba(59, 130, 246, 0.1);\n"
    "    padding: 15px;\n"
    "    border-radius: 10px;\n"
    "    border: 1px solid rgba(59, 130, 246, 0.2);\n"
    "    text-align: center;\n"
    "    box-shadow: 0 2px 5px rgba(0, 0, 0, 0.05);\n"
    "}\n"
    "[data-testid=\"stMetricValue\"] {\n"
    "    color: #3B82F6;\n"
    "    font-size: 2.3rem;\n"
    "    font-weight: 800;\n"
    "}\n"
    "</style>\n"
)


# Muat model.json satu kali dengan cache Streamlit untuk SVM maupun Random Forest (KF-05)
@st.cache_resource
def load_trained_model(model_path=MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Berkas model tidak ditemukan: {model_path}")
    with open(model_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    required = {
        "selected_scenario",
        "model_type",
        "num_features",
        "genre_labels",
        "hyperparameters",
        "test_metrics",
        "scaler",
        "svm_params",
        "rf_trees",
    }
    if not required.issubset(payload.keys()):
        raise ValueError("Struktur kunci di dalam model.json tidak lengkap.")

    model_type = payload["model_type"]
    num_features = int(payload["num_features"])
    genre_labels = list(payload["genre_labels"])
    hp = payload["hyperparameters"]

    # Bangun kembali objek model sesuai tipe yang tersimpan di model.json
    if model_type == "SVM":
        scaler = ZScoreScaler.from_dict(payload["scaler"])
        model = LinearSVM.from_dict(
            payload["svm_params"],
            C=hp["C"],
            eta=hp["eta"],
            epochs=hp["epochs"],
        )
    elif model_type == "Random Forest":
        scaler = None
        model = RandomForest.from_list(
            payload["rf_trees"],
            max_depth=hp["max_depth"],
            max_features=hp["max_features"],
            criterion=hp["criterion"],
            num_classes=len(genre_labels),
            num_features=num_features,
        )
    else:
        raise ValueError(f"Tipe model tidak dikenali di model.json: {model_type}")

    return {
        "model": model,
        "scaler": scaler,
        "genre_labels": genre_labels,
        "num_features": num_features,
        "selected_scenario": payload["selected_scenario"],
        "model_type": model_type,
        "hyperparameters": hp,
        "test_metrics": payload["test_metrics"],
    }


# Pipeline inferensi murni di memori tanpa widget Streamlit (KF-07 s.d. KF-13, KN-01, KN-05)
def run_inference_pipeline(raw_bytes, filename, model_bundle):
    t0 = time.perf_counter()

    # Validasi berjenjang berkas audio unggahan (KF-07 s.d. KF-10)
    is_valid, message, y, sr, duration = validate_audio_file(
        raw_bytes, filename, check_duration=True
    )
    if not is_valid:
        return {
            "ok": False,
            "message": message,
            "elapsed_sec": float(time.perf_counter() - t0),
        }

    try:
        # Ekstraksi fitur sesuai dimensi model aktif (KF-11)
        num_features = int(model_bundle["num_features"])
        features = extract_features_from_signal(y, sr=sr, num_features=num_features)

        # Terapkan standarisasi Z-Score khusus SVM atau fitur asli untuk Random Forest
        scaler = model_bundle["scaler"]
        feat_ready = scaler.transform(features) if scaler is not None else features

        # Prediksi distribusi skor keyakinan 10 genre dan kelas pemenang tanpa penelusuran ganda (KF-12 & KF-13)
        model = model_bundle["model"]
        scores_percent = model.predict_scores_percent(feat_ready)
        pred_idx = int(np.argmax(scores_percent))
        genre_labels = model_bundle["genre_labels"]
        predicted_genre = genre_labels[pred_idx]
        confidence_percent = float(scores_percent[pred_idx])
        scores_by_genre = {
            genre_labels[i]: float(scores_percent[i]) for i in range(len(genre_labels))
        }
        elapsed_sec = float(time.perf_counter() - t0)

        return {
            "ok": True,
            "message": "Klasifikasi berhasil.",
            "predicted_genre": predicted_genre,
            "predicted_idx": pred_idx,
            "confidence_percent": confidence_percent,
            "scores_by_genre": scores_by_genre,
            "duration_sec": float(duration),
            "elapsed_sec": elapsed_sec,
            "model_info": {
                "selected_scenario": model_bundle["selected_scenario"],
                "model_type": model_bundle["model_type"],
                "num_features": num_features,
                "hyperparameters": model_bundle["hyperparameters"],
                "test_metrics": model_bundle["test_metrics"],
            },
        }
    except Exception as exc:
        return {
            "ok": False,
            "message": f"Terjadi kesalahan saat memproses fitur atau inferensi audio: {exc}",
            "elapsed_sec": float(time.perf_counter() - t0),
        }


# Cek cepat header RIFF/WAVE agar pratinjau audio hanya tampil untuk berkas WAV valid
def is_previewable_wav(filename, raw_bytes):
    if not filename or not str(filename).lower().endswith(".wav"):
        return False
    if not raw_bytes or len(raw_bytes) < 12:
        return False
    return raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE"


# Bangun grafik batang horizontal distribusi skor keyakinan 10 genre menggunakan matplotlib
def create_score_chart(scores_by_genre, predicted_genre, genre_order=None):
    order_list = list(genre_order) if genre_order is not None else list(scores_by_genre.keys())
    idx_map = {g: i for i, g in enumerate(order_list)}

    # Urutkan menaik dengan tie-break agar genre pemenang selalu berada di batang paling atas
    ordered = sorted(
        scores_by_genre.items(),
        key=lambda item: (float(item[1]), item[0] == predicted_genre, -idx_map.get(item[0], len(order_list))),
    )
    genres = [item[0] for item in ordered]
    labels = [g.capitalize() for g in genres]
    values = [float(item[1]) for item in ordered]
    colors = ["#2563EB" if g == predicted_genre else "#60A5FA" for g in genres]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    bars = ax.barh(labels, values, color=colors, height=0.65)
    max_val = max(values) if values else 100.0
    x_limit = max(35.0, max_val + 18.0)
    ax.set_xlim(0.0, x_limit)
    ax.set_xticks([t for t in ax.get_xticks() if 0.0 <= t <= 100.0])
    ax.set_xlim(0.0, x_limit)
    ax.set_xlabel("Skor Keyakinan (%)", color="#64748B", fontsize=10)
    ax.tick_params(axis="both", colors="#64748B", labelsize=9.5)
    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#94A3B8")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#94A3B8")
        ax.spines[spine].set_alpha(0.4)

    for bar, genre, val in zip(bars, genres, values):
        is_winner = genre == predicted_genre
        ax.text(
            val + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold" if is_winner else "normal",
            color="#3B82F6" if is_winner else "#64748B",
        )

    fig.tight_layout()
    return fig


# Halaman 1: Unggah berkas audio, validasi, dan pemicu klasifikasi (KF-06 s.d. KF-10)
def halaman_upload(model_bundle):
    st.markdown(
        "<h1 style='text-align: center;'>🎵 Klasifikasi Genre Musik</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align: center; font-size: 1.1rem; opacity: 0.8;'>"
        "Unggah klip audio berformat WAV untuk memprediksi genre musiknya secara otomatis menggunakan Machine Learning."
        "</p>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr style='margin-top: 0.5rem; margin-bottom: 1.5rem;'>", unsafe_allow_html=True)

    # Ringkasan singkat model aktif dari model.json
    tm = model_bundle["test_metrics"]
    st.caption(
        f"**Model aktif:** {model_bundle['selected_scenario']} ({model_bundle['model_type']}, "
        f"{model_bundle['num_features']} fitur) | "
        f"Akurasi Uji: {tm['accuracy'] * 100:.2f}% | Macro F1 Uji: {tm['macro_f1'] * 100:.2f}%"
    )

    # Uploader menerima semua ekstensi agar validasi KF-07 (BB-02) menolak non-WAV secara eksplisit
    uploaded_file = st.file_uploader(
        "Unggah File",
        type=None,
        label_visibility="collapsed",
    )

    st.caption(
        f"**Info:** Format WAV | Durasi klip {int(MIN_DURATION)}-{int(MAX_DURATION)} detik | "
        f"10 Genre yang dikenali: {', '.join(model_bundle['genre_labels'])}"
    )

    raw_bytes = None
    is_valid = False
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        file_size_kb = len(raw_bytes) / 1024.0
        st.write(f"**Nama file:** `{uploaded_file.name}` ({file_size_kb:.1f} KB)")
        # Validasi berjenjang langsung saat berkas diunggah sesuai Gambar 3.10
        is_valid, val_msg, _, _, _ = validate_audio_file(
            raw_bytes, uploaded_file.name, check_duration=True
        )
        if is_valid:
            st.audio(raw_bytes, format="audio/wav")
            st.success("File valid dan siap diklasifikasi.")
        else:
            st.session_state.pop("hasil", None)
            st.error(val_msg)

    # Tombol klasifikasi nonaktif bila berkas tidak valid, namun tetap aktif saat kosong untuk peringatan KN-03
    if st.button("Klasifikasi", disabled=(uploaded_file is not None and not is_valid)):
        if uploaded_file is None:
            st.session_state.pop("hasil", None)
            st.warning("Harap unggah berkas audio .wav terlebih dahulu sebelum menekan tombol Klasifikasi.")
            return

        try:
            with st.spinner("Memvalidasi dan mengklasifikasi audio..."):
                result = run_inference_pipeline(raw_bytes, uploaded_file.name, model_bundle)
            if not result["ok"]:
                st.session_state.pop("hasil", None)
                st.error(result["message"])
            else:
                result["file_name"] = uploaded_file.name
                result["file_bytes"] = raw_bytes
                st.session_state.hasil = result
                st.session_state.halaman = "Hasil"
                st.rerun()
        except Exception as exc:
            st.session_state.pop("hasil", None)
            st.error(f"Gagal memproses berkas audio: {exc}")


# Halaman 2: Tampilan hasil prediksi, distribusi skor 10 genre, dan detail inferensi (KF-12, KF-13, KN-01)
def halaman_hasil():
    if "hasil" not in st.session_state:
        st.session_state.halaman = "Upload"
        st.rerun()

    hasil = st.session_state.hasil
    genre_prediksi = hasil["predicted_genre"]
    skor_tertinggi = hasil["confidence_percent"]
    scores_by_genre = hasil["scores_by_genre"]
    model_info = hasil["model_info"]
    tm = model_info["test_metrics"]

    st.markdown(
        "<h1 style='text-align: center;'>✨ Hasil Klasifikasi</h1>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr style='margin-top: 0.5rem; margin-bottom: 1rem;'>", unsafe_allow_html=True)

    st.write(f"**Menganalisis berkas:** `{hasil['file_name']}`")
    st.audio(hasil["file_bytes"], format="audio/wav")

    # Kartu metrik genre utama dan persentase keyakinan (2 desimal)
    with st.container(border=True):
        col1, col2 = st.columns(2)
        col1.metric("Genre Prediksi", genre_prediksi.capitalize())
        col2.metric("Skor Keyakinan", f"{skor_tertinggi:.2f}%")

    st.write("### Distribusi Skor Keyakinan 10 Genre")
    fig = create_score_chart(scores_by_genre, genre_prediksi)
    st.pyplot(fig)
    plt.close(fig)

    # Detail proses inferensi dan informasi model terpilih dari model.json
    with st.expander("Detail proses", expanded=True):
        st.write(f"- **Skenario & Model Aktif**: {model_info['selected_scenario']} — {model_info['model_type']}")
        st.write(f"- **Jumlah Fitur Akustik**: {model_info['num_features']} fitur")
        st.write(
            f"- **Performa Uji Model (GTZAN 200 Data Uji)**: "
            f"Accuracy {tm['accuracy'] * 100:.2f}% | "
            f"Macro Precision {tm['macro_precision'] * 100:.2f}% | "
            f"Macro Recall {tm['macro_recall'] * 100:.2f}% | "
            f"Macro F1-Score {tm['macro_f1'] * 100:.2f}%"
        )
        st.write(f"- **Durasi Audio**: {hasil['duration_sec']:.2f} detik")
        st.write(f"- **Waktu Pemrosesan Inferensi**: {hasil['elapsed_sec']:.2f} detik")
        st.write(f"- **Total Distribusi Skor**: {sum(scores_by_genre.values()):.2f}%")

    st.write("---")

    if st.button("Klasifikasi Lagu Baru"):
        st.session_state.pop("hasil", None)
        st.session_state.halaman = "Upload"
        st.rerun()


# Konfigurasi halaman dan alur utama aplikasi Streamlit
def main():
    st.set_page_config(page_title="Klasifikasi Genre Musik", layout="centered")
    st.markdown(APP_CSS, unsafe_allow_html=True)

    # Muat model.json dengan penanganan kesalahan ramah pengguna (KN-03)
    try:
        model_bundle = load_trained_model(MODEL_PATH)
    except Exception as exc:
        st.error(
            f"Gagal memuat parameter model dari `model.json`: {exc}. "
            "Pastikan berkas `model.json` tersedia di direktori utama dan valid."
        )
        return

    if "halaman" not in st.session_state:
        st.session_state.halaman = "Upload"

    if st.session_state.halaman == "Upload":
        halaman_upload(model_bundle)
    elif st.session_state.halaman == "Hasil":
        halaman_hasil()


if __name__ == "__main__":
    main()
