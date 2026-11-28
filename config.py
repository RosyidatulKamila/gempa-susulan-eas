"""
Semua angka penting proyek dikumpulkan di sini, supaya:
1. tidak ada "angka ajaib" yang tersebar di banyak file, dan
2. saat viva, kalau ditanya "kenapa 5,5?", jawabannya ada di satu tempat beserta alasannya.

Tanda [ASUMSI] = pilihan desain kami, bukan fakta. Alasannya ditulis di sebelahnya.
"""
from pathlib import Path

# ---------------------------------------------------------------- lokasi file
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
HASIL_DIR = ROOT / "hasil"          # tabel & grafik untuk laporan
RUNS_DIR = ROOT / "runs"            # log eksperimen
DATASET_FILE = PROCESSED_DIR / "dataset_gempa_utama.csv"
KATALOG_FILE = PROCESSED_DIR / "katalog_bersih.csv"

# ---------------------------------------------------------------- reprodusibilitas
SEED = 42

# ---------------------------------------------------------------- unduhan USGS
# Kotak wilayah "Indonesia dan sekitarnya". Ikut mencakup sebagian Mindanao dan PNG.
MIN_LAT, MAX_LAT = -11.0, 6.0
MIN_LON, MAX_LON = 94.0, 142.0
MIN_MAG_UNDUH = 4.5
# Tanggal akhir DIKUNCI supaya unduhan ulang memberi data yang sama
# (kecuali revisi katalog oleh USGS, lihat bab Keterbatasan).
TANGGAL_MULAI = "1973-01-01"
TANGGAL_AKHIR = "2026-11-24"

# ---------------------------------------------------------------- definisi masalah
# [ASUMSI] Gempa utama minimal M5,5: kompromi antara jumlah sampel dan relevansi.
MAG_UTAMA_MIN = 5.5
# [ASUMSI] Analisis mulai 1990. Alasan dari data (lihat hasil/eda_*): sebelum 1990
# puncak histogram magnitudo ada di ~M4,9 (katalog belum lengkap di M4,5) dan
# magnitudo besar masih didominasi mb/Ms, bukan Mw.
TAHUN_MULAI = 1990

# Jendela waktu (dalam hari). Fitur dan label TIDAK BOLEH beririsan.
JENDELA_FITUR_HARI = 1.0            # 0-24 jam: informasi yang sudah diketahui saat prediksi
JENDELA_LABEL_AWAL_HARI = 1.0       # label mulai jam ke-24 ...
JENDELA_LABEL_AKHIR_HARI = 8.0      # ... sampai hari ke-8

# Fitur sejarah wilayah memakai radius tetap dan M>=5,0, karena di M5,0
# katalog sudah lengkap sejak 1973 (jadi jumlahnya tidak naik hanya karena alat bertambah).
RADIUS_SEJARAH_KM = 100.0
MAG_SEJARAH_MIN = 5.0
# Gempa kecil (>=4,5) hanya dipakai untuk aktivitas 24 jam pertama.
MAG_SUSULAN_FITUR_MIN = 4.5

# Tiga kandidat label. Label utama dipilih dari proporsi positif (Track A = kasus langka).
LABELS = {
    "y_m5": "ada susulan M>=5,0 di jam 24 s.d. hari ke-8",
    "y_m6": "ada susulan M>=6,0 di jam 24 s.d. hari ke-8",
    "y_bath": "ada susulan M>=(M_utama-1) di jam 24 s.d. hari ke-8",
}
# Diputuskan SETELAH melihat hasil/proporsi_label.csv (data 1990-2026, 1.244 gempa utama):
#   y_m5   : 12,5% positif (155)  -> dipakai sebagai label utama
#   y_bath : 10,1% positif (126)  -> analisis sensitivitas
#   y_m6   :  1,2% positif (15; validasi 0) -> terlalu sedikit untuk dievaluasi, hanya dilaporkan
# Kenapa y_m5, bukan y_bath? Untuk gempa utama M5,5, y_bath berarti susulan M>=4,5,
# tepat di batas kelengkapan katalog, jadi labelnya ikut dipengaruhi kemampuan deteksi alat.
# Ambang absolut 5,0 ada di atas batas kelengkapan untuk semua era sejak 1990.
LABEL_UTAMA = "y_m5"
LABEL_SENSITIVITAS = "y_bath"

# ---------------------------------------------------------------- split waktu
# [ASUMSI proporsi] dipilih setelah menghitung jumlah gempa utama per tahun supaya
# test punya cukup positif. Hasilnya (hasil/jumlah_per_split.csv):
#   latih 1990-2010: 766 gempa utama, 97 positif | validasi 2011-2017: 204, 22 | test 2018-2026: 274, 36
TAHUN_AKHIR_LATIH = 2010      # latih: 1990-2010
TAHUN_AKHIR_VALIDASI = 2017   # validasi: 2011-2017, test: 2018-2026

# ---------------------------------------------------------------- Reasenberg-Jones
# Parameter generik (Page et al., 2016) untuk zona subduksi; c dalam hari.
RJ_GENERIK = dict(a=-2.47, b=1.0, c=0.018, p=0.88)

# ---------------------------------------------------------------- kalibrasi
# [v2] Peluang hasil model dibatasi ke [1%, 99%]. Alasan: kalibrasi isotonik berbentuk tangga
# dan di data latih+validasi (out-of-fold, lihat hasil/kasus_positif_terlewat.csv versi 1)
# memberi peluang ~0 untuk gempa yang ternyata POSITIF. Peluang tepat 0% tidak pernah masuk
# akal untuk prakiraan gempa, dan log loss menghukumnya tak terhingga. 1% dipilih karena
# frekuensi positif terendah di subkelompok mana pun (gempa dalam) sekitar 2-3%.
BATAS_PELUANG = 0.01

# ---------------------------------------------------------------- evaluasi
N_BOOTSTRAP = 1000
N_FOLD = 5
OPTUNA_TRIALS = 50            # batas dari aturan dosen
RECALL_AT_K_FRAKSI = 0.10     # recall@k: k = 10% gempa utama dengan skor tertinggi
