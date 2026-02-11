import os
import numpy as np
import soundfile as sf
import librosa
import scipy.signal
from scipy.spatial.distance import euclidean
from sklearn.metrics.pairwise import cosine_similarity
import Levenshtein
from sentence_transformers import SentenceTransformer
import query_vocal

# ==========================================
# KONFIGURASI FILE
# ==========================================
FILE_QUERY_AUDIO  = "file_testing/teswav13.ogg"  # Rekaman (Reff)
FILE_TARGET_AUDIO = "data/songs/Nadin Amizah - Bertaut.wav" # Lagu Asli (Full)

print("[INFO] Memuat Model AI (Sentence-BERT)...")
model_sbert = SentenceTransformer("all-MiniLM-L6-v2")

# ==========================================
# 1. PRE-PROCESSING & EKSTRAKSI
# ==========================================
def apply_bandpass_filter(audio, sr=16000, lowcut=85.0, highcut=7500.0):
    nyquist = 0.5 * sr
    b, a = scipy.signal.butter(4, [lowcut/nyquist, highcut/nyquist], btype='band')
    return scipy.signal.lfilter(b, a, audio)

def process_audio_file(filepath, label="Audio"):
    if not os.path.exists(filepath):
        print(f"❌ File '{filepath}' tidak ditemukan!")
        return None, None

    print(f"⚙️  Memproses {label}: {filepath}...")
    
    # 1. Load Audio
    y, sr = librosa.load(filepath, sr=16000, mono=True)
    y = apply_bandpass_filter(y, sr) 
    
    # 2. Extract Pitch (Nada)
    try:
        f0, _, _ = librosa.pyin(y, fmin=85, fmax=7500, sr=sr, frame_length=2048)
        pitch = np.nan_to_num(f0)
        pitch = pitch[pitch > 0] # Voiced only
    except:
        pitch = np.array([])

    # 3. Extract Lyrics (Teks) via Whisper
    temp_wav = f"temp_process_{label}.wav"
    sf.write(temp_wav, y, sr)
    try:
        lyrics, _, _ = query_vocal.transcribe_whisper(temp_wav, language="id")
    except:
        lyrics = ""
    if os.path.exists(temp_wav): os.remove(temp_wav)
    
    return pitch, lyrics

# ==========================================
# 2. MODUL EUCLIDEAN GLOBAL (PERBAIKAN MSE)
# ==========================================
def hitung_euclidean_global(q_pitch, t_pitch):
    """
    Metode: Global Comparison dengan Zero Padding.
    PERBAIKAN: Menggunakan Mean Squared Error (MSE) alih-alih Euclidean biasa.
    MSE memberikan penalti lebih berat untuk ketidakcocokan durasi.
    """
    
    # 1. Normalisasi Z-Score
    q_norm = (q_pitch - np.mean(q_pitch)) / (np.std(q_pitch) + 1e-6)
    t_norm = (t_pitch - np.mean(t_pitch)) / (np.std(t_pitch) + 1e-6)
    
    len_q = len(q_norm)
    len_t = len(t_norm)
    
    print(f"\n   [EUCLIDEAN GLOBAL LOG]")
    print(f"   - Panjang Rekaman : {len_q}")
    print(f"   - Panjang Target  : {len_t}")

    # 2. PROSES ZERO PADDING (ISI KEKOSONGAN)
    max_len = max(len_q, len_t)
    
    q_padded = np.zeros(max_len)
    t_padded = np.zeros(max_len)
    
    q_padded[:len_q] = q_norm
    t_padded[:len_t] = t_norm
    
    if len_q < len_t:
        print(f"   - Status: Rekaman lebih pendek.")
        print(f"     Mengisi {len_t - len_q} frame sisa dengan angka 0.")
    
    # 3. HITUNG MEAN SQUARED ERROR (MSE)
    # Rumus: Rata-rata dari (Selisih Kuadrat)
    # Ini mencegah 'pengenceran error' yang terjadi pada Euclidean biasa
    mse = np.mean((q_padded - t_padded) ** 2)
    
    # 4. KONVERSI KE SKOR
    # Menggunakan eksponensial negatif. 
    # Jika MSE naik sedikit saja, skor langsung turun.
    score = np.exp(-mse)
    
    return score

# ==========================================
# 3. MODUL DTW (SUBSEQUENCE)
# ==========================================
def calc_dtw_flexible(q_pitch, t_pitch):
    q_norm = (q_pitch - np.mean(q_pitch)) / (np.std(q_pitch) + 1e-6).reshape(1, -1)
    t_norm = (t_pitch - np.mean(t_pitch)) / (np.std(t_pitch) + 1e-6).reshape(1, -1)
    try:
        D, wp = librosa.sequence.dtw(X=q_norm, Y=t_norm, metric='euclidean', subseq=True)
        min_cost = np.min(D[-1, :])
        return np.exp(-(min_cost / len(q_pitch)))
    except:
        return 0.0

# ==========================================
# 4. MODUL LIRIK
# ==========================================
def calc_lyrics_scores(q_text, t_text):
    if not q_text or not t_text: return 0.0, 0.0
    
    # Levenshtein
    len_q = len(q_text)
    best_lev = 0.0
    for i in range(0, len(t_text) - len_q + 1, 5):
        sub = t_text[i : i + len_q]
        r = Levenshtein.ratio(q_text, sub)
        if r > best_lev: best_lev = r
        
    # Cosine
    q_vec = model_sbert.encode([q_text])
    words = t_text.split()
    chunks = [" ".join(words[i:i+15]) for i in range(0, len(words), 5)]
    if not chunks: chunks = [t_text]
    t_vecs = model_sbert.encode(chunks)
    sims = cosine_similarity(q_vec, t_vecs)[0]
    best_cos = float(np.max(sims))
    
    return best_lev, best_cos

# ==========================================
# 5. HYBRID SYSTEM
# ==========================================
def calc_final_hybrid(score_dtw, score_lev, score_cos):
    score_lyric_final = max(score_lev, score_cos)
    w_pitch, w_lyric = 0.5, 0.5
    
    if score_dtw > 0.75: 
        w_pitch, w_lyric = 0.8, 0.2
        note = "(Nada Dominan)"
    elif score_lyric_final > 0.8:
        w_pitch, w_lyric = 0.2, 0.8
        note = "(Lirik Dominan)"
    else:
        note = "(Seimbang)"
        
    final_score = (score_dtw * w_pitch) + (score_lyric_final * w_lyric)
    return final_score, note

# ==========================================
# MAIN PROGRAM
# ==========================================
def main():
    print("\n" + "="*60)
    print(" 🔬 FINAL SYSTEM: GLOBAL PADDING vs DTW")
    print("="*60)
    
    # --- 1. PROSES QUERY ---
    q_pitch, q_lyrics = process_audio_file(FILE_QUERY_AUDIO, label="Query")
    if q_pitch is None or len(q_pitch) < 5:
        print("❌ Error: Audio Query hening/noise.")
        return
    print(f"   -> Lirik Input   : \"{q_lyrics}\"")

    # --- 2. PROSES TARGET ---
    t_pitch, t_lyrics = process_audio_file(FILE_TARGET_AUDIO, label="Target")
    if t_pitch is None or len(t_pitch) < 5:
        print("❌ Error: Audio Target bermasalah.")
        return
    print(f"   -> Panjang Target: {len(t_pitch)} frame")

    # --- 3. JALANKAN PERBANDINGAN ---
    print("\n⏳ Sedang Menghitung Skor...")
    
    # A. Euclidean Global (Padding + MSE)
    s_euc_global = hitung_euclidean_global(q_pitch, t_pitch)
    
    # B. DTW Flexible
    s_dtw = calc_dtw_flexible(q_pitch, t_pitch)
    
    # C. Lirik & Hybrid
    s_lev, s_cos = calc_lyrics_scores(q_lyrics, t_lyrics)
    s_hybrid, boost_note = calc_final_hybrid(s_dtw, s_lev, s_cos)
    
    # --- 4. LAPORAN HASIL ---
    print("\n" + "-"*60)
    print("A. KOMPARASI PITCH (Nada)")
    print("-"*60)
    
    print(f"1. Euclidean (Global Padding) : {s_euc_global:.4f}")
    print(f"   - Status                   : {'GAGAL' if s_euc_global < 0.3 else 'OK'}")
    print(f"   - Analisis                 : Skor rendah karena durasi berbeda jauh.")
    
    print(f"\n2. DTW (Subsequence)          : {s_dtw:.4f}")
    print(f"   - Status                   : {'SUKSES' if s_dtw > 0.6 else 'GAGAL'}")
    print(f"   - Analisis                 : Berhasil menemukan posisi Reff di dalam lagu.")

    print("\n" + "-"*60)
    print("B. KOMPARASI LIRIK (Teks)")
    print("-"*60)
    print(f"1. Levenshtein       : {s_lev:.4f}")
    print(f"2. Cosine            : {s_cos:.4f}")

    print("\n" + "-"*60)
    print("C. KEPUTUSAN FINAL (HYBRID)")
    print("-"*60)
    print(f"• Skor Nada (DTW)    : {s_dtw:.4f}")
    print(f"• Skor Lirik         : {max(s_lev, s_cos):.4f}")
    print(f"• Strategi           : {boost_note}")
    print("-" * 30)
    print(f"🌟 SKOR FINAL        : {s_hybrid:.4f}")
    print("-" * 30)

if __name__ == "__main__":
    main()