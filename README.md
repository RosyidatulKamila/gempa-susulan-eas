# Prediksi Gempa Susulan Besar di Indonesia

**Perbandingan Logistic Regression, Random Forest, dan LightGBM dengan Rumus Statistik Reasenberg–Jones**

Proyek EAS ML Lanjutan, Track A (kasus langka) dengan fokus kalibrasi probabilitas.

> Ini studi metodologi untuk tugas kuliah, **bukan** alat peringatan dini. Prakiraan resmi gempa susulan
> di Indonesia adalah wewenang BMKG.

---

## Pertanyaan

24 jam setelah gempa utama M ≥ 5,5 di Indonesia dan sekitarnya, berapa peluang terjadi gempa susulan
M ≥ 5,0 dalam radius zona susulan antara **jam ke-24 sampai hari ke-8**? Apakah model ML klasik, yang
memakai informasi lebih banyak, memberi peluang lebih baik daripada rumus Reasenberg–Jones (1989)?

**Model memprediksi siapa dan kapan?** Satu gempa utama, tepat 24 jam setelah kejadian, hanya dengan
data yang sudah ada saat itu. Karena itu split dilakukan per waktu, dan CV di dalam data latih
dikelompokkan per rangkaian gempa.

## Cara menjalankan (satu perintah)

Cek dulu versi Python: `python --version`.

| Python | Perintah instal |
|---|---|
| 3.12 atau lebih baru | `pip install -r requirements.txt` |
| 3.11 | `pip install -r requirements-py311.txt` (numpy 2.5 & scipy 1.18 butuh 3.12, jadi diganti numpy 2.4.6 & scipy 1.17.1) |
| 3.10 atau lebih lama | tidak didukung; pasang Python 3.12 |

Lalu jalankan (Windows PowerShell/CMD, macOS, Linux sama):

```bash
python run_all.py            # lengkap, ±7–9 menit di laptop 4 core
python run_all.py --cepat    # uji asap ±2 menit (Optuna 5 percobaan, bootstrap 100)
```

Di Linux/macOS/Git Bash juga bisa `bash run_all.sh`. Kedua cara menjalankan lima langkah yang sama
dan berhenti di langkah pertama yang gagal:

| Langkah | File | Isi |
|---|---|---|
| 1 | `download.py` | Unduh katalog USGS (3 potong, tanggal akhir dikunci). Otomatis dilewati kalau `data/raw/` sudah berisi CSV. |
| 2 | `build_dataset.py` | Bersihkan katalog, EDA, pilih gempa utama, hitung fitur & label → `data/processed/dataset_gempa_utama.csv` |
| 3 | `uji_otomatis.py` | 8 uji: kebocoran waktu (katalog dipotong di jam ke-24, fitur harus identik), kolom terlarang, split & jendela label, gempa utama kausal, rangkaian, rumus RJ, geometri, metrik |
| 4 | `train_eval.py` | Eksperimen E0–E9, semua run dicatat di `runs/log_eksperimen.csv`, tabel di `hasil/` |
| 5 | `visualisasi.py` | Semua grafik dari file di `hasil/` → `hasil/gambar/` (tidak melatih apa pun) |

Seed tetap (`config.SEED = 42`) dipakai di split CV, Optuna, model, SMOTE, dan bootstrap.
Snapshot data mentah yang dipakai di laporan ikut disimpan di `data/raw/` beserta SHA-256 di
`data/raw/manifest.json`, karena USGS bisa merevisi katalog kapan saja.

## Struktur repo

```
config.py          semua ambang & alasan (baca ini dulu)
seismologi.py      haversine, jendela Gardner–Knopoff, panjang ruptur Wells–Coppersmith, rumus RJ
evaluasi.py        metrik, bootstrap per rangkaian, paired bootstrap, McNemar
download.py        langkah 1
build_dataset.py   langkah 2
uji_otomatis.py    langkah 3 (uji kebocoran & logika)
train_eval.py      langkah 4
visualisasi.py     langkah 5 (grafik)
run_all.py         satu perintah (semua OS, termasuk Windows)
run_all.sh         satu perintah (bash)
requirements.txt        versi persis, Python >= 3.12
requirements-py311.txt  versi untuk Python 3.11 (hasil diuji identik)
data/raw/          snapshot CSV USGS + manifest.json
hasil/             tabel untuk laporan; hasil/gambar/ = grafik (dibuat ulang setiap run)
runs/              log_eksperimen.csv (semua run, termasuk gagal & sengaja salah) + percobaan Optuna
docs/              proposal, kerangka laporan IEEE, cek kebocoran, model card, datasheet,
                   pernyataan kontribusi & AI, kerangka presentasi, persiapan viva,
                   audit_v2.md (daftar masalah yang ditemukan & diperbaiki di versi 2)
```

## Keputusan desain dan alasannya

| Keputusan | Pilihan | Alasan | Status |
|---|---|---|---|
| Wilayah | lintang −11…6, bujur 94…142 | Indonesia; ikut mencakup sebagian Mindanao & PNG, jadi disebut "Indonesia dan sekitarnya" | pilihan |
| Tahun analisis | 1990–2026 | Sebelum 1990 puncak histogram magnitudo di M4,9 (katalog belum lengkap di M4,5) dan M ≥ 5,5 masih didominasi mb/Ms. Sejak 1990 puncaknya M4,5 dan mayoritas Mw (`hasil/eda_*`) | dicek ke data |
| Gempa utama | M ≥ 5,5, tidak berada di jendela susulan gempa **sebelumnya** yang ≥ dirinya | Hanya melihat masa lalu. Declustering biasa juga membuang foreshock, padahal itu butuh informasi masa depan dan membuang kasus positif paling penting | pilihan, dijelaskan |
| Jendela declustering | waktu Gardner–Knopoff (1974); jarak = maks(GK, panjang ruptur Wells–Coppersmith 1994) | Radius 100 km tetap terlalu kecil untuk M ≥ 7,5 (Aceh 2004 → radius 849 km) dan terlalu lebar untuk M5,5 (→ 46 km) | pilihan, berbasis literatur |
| Rangkaian | union-find gempa utama yang saling masuk jendela | Untuk GroupKFold dan bootstrap per grup | — |
| Fitur | jam 0–24 saja (kelompok A, B, C) | Saat prediksi, hanya 24 jam pertama yang diketahui | wajib |
| Label utama | `y_m5`: susulan M ≥ 5,0, jam 24 s.d. hari ke-8 | 12,5% positif. `y_m6` hanya 1,2% (15 kasus, validasi 0) → tidak bisa dievaluasi. `y_bath` (≥ M−1) jatuh di batas kelengkapan untuk gempa M5,5 → dipakai sebagai sensitivitas | dicek ke data |
| Split | latih 1990–2010, validasi 2011–2017, test 2018–2026 | Test berisi 274 gempa utama dan 36 positif. Interval tetap lebar, jadi dilaporkan | dicek ke data |
| Pemilihan model akhir | log loss validasi terendah di antara LR/RF/LGBM × {tanpa, Platt, isotonik} | Aturan ditulis di kode sebelum test dibuka, jadi test tidak ikut memilih | wajib |
| Tuning | Optuna TPE, maks 50 percobaan/model, objektif log loss 5-fold StratifiedGroupKFold di latih | Log loss = proper scoring rule, sesuai fokus kalibrasi | sesuai aturan dosen |
| Kalibrasi | Platt/isotonik dilatih di prediksi out-of-fold data latih; peluang dibatasi ke [1%, 99%] | Validasi tetap bersih untuk memilih. Batas 1% karena isotonik bisa memberi tepat 0% (v2) | — |
| Baseline | proporsi, LR magnitudo saja, RJ generik (Page et al. 2016), RJ dikalibrasi (a, b dicari di data latih) | Supaya ML tidak dibandingkan dengan baseline yang sengaja lemah | — |
| Interval & uji | bootstrap 1.000× per rangkaian; paired bootstrap; McNemar eksak; koreksi Holm untuk 12 uji | Gempa dalam satu rangkaian tidak independen | sesuai aturan dosen |
| Conformal prediction | tidak dipakai | Data berurutan waktu & berkelompok (aturan dosen) | ditulis alasannya |

### Kenapa RJ dikalibrasi hanya mencari a dan b?
Dengan satu jendela waktu tetap (hari 1–8), integral Omori hanya konstanta, jadi a dan p tidak bisa
dipisahkan dari label biner. Untuk `y_bath`, M_utama − M_target selalu 1, jadi b juga tidak berpengaruh
dan RJ memberi peluang yang sama untuk semua gempa (PR-AUC = proporsi positif). Ini bukan bug, ini sifat rumusnya.

## Ringkasan hasil (versi 2, run `20261128-150920`, data snapshot 23 Nov 2026)

Data: 41.623 kejadian M ≥ 4,5 → 1.892 gempa utama (1973–2026) → **1.244 gempa utama 1990–2026**
dalam 1.080 rangkaian.

**Validasi 2011–2017 (204 gempa, 22 positif)**

| Model | PR-AUC | Brier | Log loss |
|---|---|---|---|
| Proporsi | 0,108 | 0,0966 | 0,344 |
| RJ generik | 0,211 | 0,1018 | 0,361 |
| RJ dikalibrasi | 0,211 | 0,0962 | 0,339 |
| LR semua fitur | 0,472 | 0,0765 | 0,267 |
| RF + isotonik (terpilih) | 0,468 | 0,0705 | 0,248 |
| LightGBM | 0,542 | 0,0716 | 0,255 |

**Test 2018–2026, dibuka sekali (274 gempa, 36 positif)**

| Model | PR-AUC [CI 95%] | Brier [CI 95%] | Log loss | Recall@10% |
|---|---|---|---|---|
| RF + isotonik | 0,491 [0,319; 0,644] | 0,0949 [0,068; 0,123] | 0,313 | 0,356 |
| RJ dikalibrasi | 0,420 [0,254; 0,574] | 0,0950 [0,070; 0,123] | 0,326 | 0,417 |
| RJ generik | 0,420 [0,254; 0,574] | 0,0973 [0,070; 0,127] | 0,337 | 0,417 |
| LR magnitudo saja | 0,420 [0,254; 0,574] | 0,0946 [0,069; 0,123] | 0,325 | 0,417 |
| Proporsi | 0,131 | 0,1142 | 0,389 | 0,102 |

Paired bootstrap RF+isotonik vs RJ dikalibrasi: ΔPR-AUC +0,070 [−0,041; +0,176], p ≈ 0,24;
ΔBrier −0,0001 [−0,015; +0,016], p ≈ 0,94. Setelah koreksi Holm untuk 12 uji, semua p = 1,0.
**Tidak ada beda yang signifikan.**

Temuan yang perlu dibahas di laporan:
1. Di validasi ML jauh lebih baik dari RJ (Brier 0,070 vs 0,096), tapi di test keunggulan itu hampir hilang.
   Bahkan LR dengan magnitudo saja punya Brier test 0,0946, setara RF. Penurunan ini sendiri adalah hasil,
   bukan kegagalan. Dugaan (belum diuji, dilihat setelah test dibuka): hubungan jumlah susulan 24 jam
   dengan label bergeser di era 2018+ (gempa dengan ≥ 3 susulan: 52% positif di latih, 35% di test),
   mungkin karena deteksi gempa kecil membaik.
2. Importance per kelompok (validasi): aktivitas 24 jam (B) dominan; sejarah wilayah (C) ≈ 0.
3. Track A: `class_weight` dan SMOTE menaikkan Brier hampir 2× (probabilitas rusak) tanpa menaikkan PR-AUC.
   Mengatur threshold dari OOF memberi recall serupa tanpa merusak probabilitas.
4. Demo kebocoran: fitur yang melihat hari 0–8 menaikkan PR-AUC validasi 0,54 → 0,65 (skor palsu).
   Split acak **tidak** menaikkan skor kalau dinilai di baris yang sama (0,539 vs 0,542). Angka 0,58 di
   versi 1 hanya karena dinilai di baris yang berbeda. Penyebabnya: 88% rangkaian hanya berisi satu gempa
   utama, jadi "bocor lewat rangkaian" hampir tidak terjadi di data ini.
5. Kalibrasi isotonik bisa memberi peluang tepat 0%. Di v2 semua peluang dibatasi ke [1%, 99%]
   (lihat `docs/audit_v2.md`, termasuk catatan bahwa ini perubahan setelah test pernah terlihat).
6. Uji tahan wilayah: gabungan PR-AUC 0,53 (ML) vs 0,43 (RJ), tapi di Sumatra-Andaman dan Sulawesi-Maluku RJ lebih baik.

**Reprodusibilitas (sudah diuji).** Versi persis `requirements.txt` di Python 3.12, dan
`requirements-py311.txt` di Python 3.11, memberi tabel validasi dan test yang **identik** dengan tabel di
atas (Python 3.13). Pengujian dilakukan di Linux; Windows belum diuji langsung. Dengan versi mirip bawaan Colab (pandas 2.2, numpy 2.0,
scikit-learn 1.6, lightgbm 4.5) jalur Optuna berubah sehingga model RF sedikit berbeda: test PR-AUC 0,468,
Brier 0,0926, log loss 0,312. Semua baseline identik dan kesimpulannya sama. Kalau data diunduh ulang dari USGS, angka juga bisa berubah karena
revisi katalog. Supaya identik dengan tabel di atas: pakai snapshot `data/raw/` dan `requirements.txt`.

## Metrik evaluasi yang dipakai

| Metrik | Mengukur | Kenapa dipakai |
|---|---|---|
| **PR-AUC** (average precision) | seberapa baik model mengurutkan gempa berisiko di atas yang tidak | Metrik utama Track A; tidak tertipu kelas mayoritas seperti akurasi/ROC-AUC |
| **Recall@10%** | dari 10% gempa dengan skor tertinggi, berapa persen positif tertangkap | Skenario "petugas hanya bisa memantau sedikit gempa" |
| **Brier score** | rata-rata (peluang − kenyataan)² | Fokus kalibrasi: apakah angka peluangnya jujur |
| **Log loss** | menghukum keras peluang yakin yang salah | Proper scoring rule; dipakai untuk tuning & memilih model |
| **ECE** + reliability diagram | selisih peluang prediksi vs frekuensi nyata | Visual kalibrasi |
| Presisi, recall, F1 + **confusion matrix** | kualitas keputusan "alarm / tidak" di satu threshold | Threshold dipilih dari OOF, bukan dari test |

Semua skor punya interval 95% (bootstrap per rangkaian). Perbandingan dua model memakai paired
bootstrap (selisih metrik) dan McNemar (keputusan biner). Akurasi tidak dipakai karena tebak "tidak ada"
untuk semua gempa sudah 87,5% benar.

## Grafik (`hasil/gambar/`)

| File | Isi |
|---|---|
| `fig01_label_per_tahun.png` | Jumlah gempa utama & positif per tahun, dengan batas latih/validasi/test |
| `fig02_peta_gempa_utama.png` | Peta gempa utama (merah = ada susulan besar) dan 6 wilayah uji tahan |
| `fig03_perbandingan_metrik_validasi.png` | 4 metrik × 7 model dengan interval 95%, validasi |
| `fig04_perbandingan_metrik_test.png` | 4 metrik × 5 model dengan interval 95%, test |
| `fig05_validasi_vs_test.png` | Skor turun dari validasi ke test (grafik kunci pembahasan) |
| `fig06_kurva_pr_test.png`, `fig06b_…validasi.png` | Kurva presisi-recall |
| `fig07_reliabilitas_test.png`, `fig07b_…validasi.png` | Reliability diagram + sebaran peluang; efek Platt vs isotonik |
| `fig08_confusion_matrix_test.png` | Confusion matrix model akhir vs RJ vs LR-magnitudo |
| `fig09_track_a_penanganan_kelas.png` | Tanpa vs class_weight vs SMOTE |
| `fig10_demo_kebocoran.png` | Skor palsu dari fitur masa depan; split acak dinilai di baris sama vs berbeda |
| `fig11_uji_tahan_wilayah.png` | Per wilayah: model akhir vs RJ |
| `fig12_importance_kelompok.png` | Importance per kelompok fitur |

Angka di balik grafik 03–04 (dengan batas interval) ada di `hasil/perbandingan_metrik_*.csv`.

## Membaca log eksperimen

`runs/log_eksperimen.csv`: satu baris = satu run. Kolom penting: `run_id` (sesi-nomor), `eksperimen`
(E0–E9), `model`, `varian`, `eval_pada` (validasi / TEST / wilayah_x / oof_…), `status` (ok/gagal),
metrik, `*_ci95`, `params`, `catatan`. Log **tidak pernah ditimpa**, setiap run menambah baris.
Log saat ini berisi 5 sesi: dua uji asap v1 (`-cepat`; sesi pertama memuat 6 run **gagal** karena bug kunci
`threshold` di E2 yang lalu diperbaiki), dua run lengkap v1 (yang kedua hanya menambah penyimpanan prediksi
untuk grafik; metriknya identik), dan satu run lengkap v2. `hasil/ringkasan_run.json` mencatat versi library,
SHA-256 dataset, dan berapa kali test sudah dinilai sebelumnya. Percobaan Optuna per model ada di
`runs/optuna_<model>_<label>.csv`.

## Keterbatasan utama (detail di `docs/laporan_kerangka.md`)

Magnitudo yang dipakai adalah nilai akhir katalog, bukan nilai real-time. Jenis magnitudo masih campur
(mb untuk sebagian gempa). Batas kelengkapan katalog berubah antar-era. RJ yang dipakai di sini tidak
memakai pembaruan Bayesian dari susulan awal seperti versi operasional USGS, jadi baseline ini lebih lemah
daripada sistem USGS yang sebenarnya. Positif di test hanya 36, jadi interval lebar.
