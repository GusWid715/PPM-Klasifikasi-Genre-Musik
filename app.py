import streamlit as st
import numpy as np
import librosa
import time
import io
import hashlib
import pandas as pd

# ----------------------------------------------------------------------
# KONSTANTA
# ----------------------------------------------------------------------
GENRE = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]
DURASI_MIN_DETIK = 25
DURASI_MAKS_DETIK = 35
AMBANG_SENYAP = 0.001
NAMA_MODEL = "Random Forest"

# ----------------------------------------------------------------------
# KONFIGURASI HALAMAN
# ----------------------------------------------------------------------
st.set_page_config(page_title="Klasifikasi Genre Musik", layout="centered")

# Menerapkan sedikit styling minimalis dengan warna yang adaptif untuk Light/Dark mode
st.markdown("""
    <style>
    /* Styling tombol utama (menggunakan warna biru cerah yang cocok di semua tema) */
    div.stButton > button:first-child {
        background-color: #3B82F6; /* Biru terang */
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: bold;
        transition: all 0.3s ease;
        padding: 0.5rem 1rem;
    }
    div.stButton > button:first-child:hover {
        background-color: #2563EB; /* Biru sedikit lebih gelap untuk efek hover */
        color: white;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
        transform: translateY(-2px);
    }
    div.stButton > button:first-child:disabled {
        background-color: rgba(160, 174, 192, 0.3);
        color: rgba(160, 174, 192, 0.8);
        transform: none;
        box-shadow: none;
    }
    /* Mempercantik container metrik menggunakan transparansi (rgba) agar membaur dengan tema gelap/terang */
    [data-testid="stMetric"] {
        background-color: rgba(59, 130, 246, 0.1);
        padding: 15px;
        border-radius: 10px;
        border: 1px solid rgba(59, 130, 246, 0.2);
        text-align: center;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    [data-testid="stMetricValue"] {
        color: #3B82F6;
        font-size: 2.5rem;
        font-weight: 800;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# FUNGSI PENGGANTI (MOCK)
# ----------------------------------------------------------------------
def ekstrak_fitur(path_audio):
    """
    # TODO: ganti dengan ekstraksi fitur asli (MFCC, Tempogram, dll)
    Menerima sinyal y dan sampling rate (sr) atau file path.
    Sementara mengembalikan numpy array berisi nilai acak berukuran 42.
    """
    return np.random.rand(42)

def prediksi_genre(fitur, file_bytes):
    """
    # TODO: ganti dengan inferensi model asli (menggunakan clf.predict_proba dll)
    Mengembalikan dict skor untuk 10 genre yang jumlahnya 1.
    (Data contoh acak, tetapi dengan seed tetap supaya hasil konsisten untuk file yang sama).
    """
    # Menggunakan hash dari bytes audio sebagai seed agar hasilnya konsisten untuk lagu yang sama
    file_hash = int(hashlib.md5(file_bytes).hexdigest(), 16) % (2**32)
    np.random.seed(file_hash)
    
    skor_mentah = np.random.rand(10)
    skor_normalisasi = skor_mentah / np.sum(skor_mentah)
    
    return {GENRE[i]: float(skor_normalisasi[i]) for i in range(10)}

# ----------------------------------------------------------------------
# LOGIKA VALIDASI AUDIO
# ----------------------------------------------------------------------
def validasi_audio(uploaded_file):
    """
    Validasi file audio yang diunggah.
    Mengembalikan (is_valid, pesan_status, y, sr).
    """
    if uploaded_file.size == 0:
        return False, "File kosong dan tidak dapat diproses.", None, None
        
    try:
        bytes_data = uploaded_file.getvalue()
        
        # Baca dengan librosa (menggunakan BytesIO)
        y, sr = librosa.load(io.BytesIO(bytes_data), sr=None)
        
        # 1. Cek durasi
        durasi = librosa.get_duration(y=y, sr=sr)
        if durasi < DURASI_MIN_DETIK or durasi > DURASI_MAKS_DETIK:
            pesan = (f"Durasi audio {durasi:.1f} detik tidak sesuai. "
                     f"Gunakan klip sekitar 30 detik ({DURASI_MIN_DETIK} sampai {DURASI_MAKS_DETIK} detik).")
            return False, pesan, None, None
            
        # 2. Cek kesenyapan menggunakan RMS (Root Mean Square)
        rms = librosa.feature.rms(y=y)
        rata_rms = np.mean(rms)
        if rata_rms < AMBANG_SENYAP:
            return False, "Audio terdeteksi senyap atau tidak memiliki suara.", None, None
            
        return True, "File valid dan siap diklasifikasi.", y, sr
        
    except Exception as e:
        return False, "File audio tidak dapat dibaca. Pastikan file WAV valid.", None, None

# ----------------------------------------------------------------------
# HALAMAN 1: UPLOAD
# ----------------------------------------------------------------------
def halaman_upload():
    # Menghapus hardcode color agar warna teks secara otomatis mengikuti tema pengguna (Light/Dark)
    st.markdown("<h1 style='text-align: center;'>🎵 Klasifikasi Genre Musik</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 1.1rem; opacity: 0.8;'>Unggah klip audio berformat WAV untuk memprediksi genre musiknya secara otomatis menggunakan Machine Learning.</p>", unsafe_allow_html=True)
    st.markdown("<hr style='margin-top: 0.5rem; margin-bottom: 2rem;'>", unsafe_allow_html=True)
    
    # Komponen uploader
    uploaded_file = st.file_uploader("Unggah File", type=["wav"], label_visibility="collapsed")
    
    # Info caption di bawah uploader
    st.caption(f"**Info:** Format WAV | Durasi klip sekitar {DURASI_MIN_DETIK}-{DURASI_MAKS_DETIK} detik | "
               f"10 Genre yang dikenali: {', '.join(GENRE)}")
    
    if uploaded_file is not None:
        file_name = uploaded_file.name
        file_size_kb = uploaded_file.size / 1024
        
        st.write(f"**Nama file:** {file_name} ({file_size_kb:.1f} KB)")
        st.audio(uploaded_file, format='audio/wav')
        
        # Validasi audio
        is_valid, pesan, y, sr = validasi_audio(uploaded_file)
        
        if is_valid:
            st.success(pesan)
        else:
            st.error(pesan)
            
        # Tombol klasifikasi
        if st.button("Klasifikasi", disabled=not is_valid):
            with st.spinner("Memproses audio..."):
                t_mulai = time.perf_counter()
                
                file_bytes = uploaded_file.getvalue()
                
                # Ekstraksi dan prediksi
                fitur = ekstrak_fitur(y)
                skor_genre = prediksi_genre(fitur, file_bytes)
                
                t_selesai = time.perf_counter()
                waktu_proses = t_selesai - t_mulai
                
                # Simpan seluruh hasil di session_state
                st.session_state.hasil = {
                    "file_name": file_name,
                    "file_bytes": file_bytes,
                    "skor_genre": skor_genre,
                    "waktu_proses": waktu_proses,
                    "jumlah_fitur": len(fitur)
                }
                # Ubah status halaman lalu rerun
                st.session_state.halaman = "Hasil"
                st.rerun()

# ----------------------------------------------------------------------
# HALAMAN 2: HASIL
# ----------------------------------------------------------------------
def halaman_hasil():
    # Proteksi: jika diakses langsung (refresh) tanpa hasil, kembali ke Upload
    if "hasil" not in st.session_state:
        st.session_state.halaman = "Upload"
        st.rerun()
        
    hasil = st.session_state.hasil
    skor_genre = hasil["skor_genre"]
    
    # Hitung genre utama
    genre_prediksi = max(skor_genre, key=skor_genre.get)
    skor_tertinggi = skor_genre[genre_prediksi]
    
    st.markdown("<h1 style='text-align: center;'>✨ Hasil Klasifikasi</h1>", unsafe_allow_html=True)
    st.markdown("<hr style='margin-top: 0.5rem; margin-bottom: 1rem;'>", unsafe_allow_html=True)
    
    st.write(f"**Menganalisis berkas:** `{hasil['file_name']}`")
    st.audio(hasil["file_bytes"], format='audio/wav')
    
    # Kartu Hasil Utama (Container ber-border)
    with st.container(border=True):
        col1, col2 = st.columns(2)
        col1.metric("Genre Prediksi", genre_prediksi.capitalize())
        col2.metric("Skor Keyakinan", f"{skor_tertinggi*100:.1f}%")
    st.write("### Distribusi Skor Genre")
    
    # Mengurutkan skor untuk grafik (dari terendah ke tertinggi agar chart horizontal urut dengan benar)
    df_skor = pd.DataFrame(list(skor_genre.items()), columns=["Genre", "Skor"])
    df_skor = df_skor.sort_values(by="Skor", ascending=True).set_index("Genre")
    
    # Render bar chart horizontal
    st.bar_chart(df_skor, horizontal=True, color="#3B82F6")
    
    # Expander detail proses
    with st.expander("Detail proses"):
        st.write(f"- **Model**: {NAMA_MODEL}")
        st.write(f"- **Jumlah fitur diekstraksi**: {hasil['jumlah_fitur']}")
        st.write(f"- **Waktu proses**: {hasil['waktu_proses']:.2f} detik")
        
    st.write("---")
    
    # Tombol reset
    if st.button("Klasifikasi Lagu Baru"):
        del st.session_state.hasil
        st.session_state.halaman = "Upload"
        st.rerun()

# ----------------------------------------------------------------------
# BLOK UTAMA
# ----------------------------------------------------------------------
def main():
    if "halaman" not in st.session_state:
        st.session_state.halaman = "Upload"
        
    if st.session_state.halaman == "Upload":
        halaman_upload()
    elif st.session_state.halaman == "Hasil":
        halaman_hasil()

if __name__ == "__main__":
    main()
