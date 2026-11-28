# Model Card: Peluang Gempa Susulan Besar (RF + kalibrasi isotonik)

*Format mengikuti Mitchell et al. (2019), dipadatkan menjadi ±1 halaman.*

## Detail model
- **Pembuat:** [MENUNGGU: nama kelompok], EAS ML Lanjutan, 2026.
- **Jenis:** Random Forest (300 pohon, `max_depth=10`, `min_samples_leaf=17`, `max_features≈0,41`)
  + kalibrasi isotonik yang dilatih di prediksi out-of-fold; peluang dibatasi ke [1%, 99%]. Dipilih otomatis dari 9 kandidat
  (LR/RF/LightGBM × tanpa/Platt/isotonik) berdasarkan log loss validasi terendah.
- **Versi:** v2, run `20261128-150920`, seed 42. Kode: `train_eval.py`. Perubahan dari v1: `docs/audit_v2.md`.
- **Input:** 18 fitur yang tersedia 24 jam setelah gempa utama (ciri gempa, aktivitas 24 jam, sejarah wilayah).
- **Output:** peluang (0–1) ada susulan M ≥ 5,0 di zona susulan antara jam ke-24 sampai hari ke-8.

## Pemakaian yang dimaksud
- Bahan studi: membandingkan ML klasik dengan rumus Reasenberg–Jones secara jujur.
- **Bukan** untuk peringatan dini, keputusan evakuasi, atau komunikasi publik. Prakiraan resmi = BMKG.

## Data latih & evaluasi
- USGS ComCat, Indonesia dan sekitarnya, gempa utama M ≥ 5,5 (declustering kausal).
- Akhir: dilatih di 1990–2017 (970 gempa, 119 positif); dites di 2018–2026 (274 gempa, 36 positif).
- Detail: `docs/datasheet.md`.

## Metrik (test 2018–2026, interval 95% bootstrap per rangkaian)

| Model | PR-AUC | Brier | Log loss | Recall@10% |
|---|---|---|---|---|
| **RF + isotonik** | 0,491 [0,319; 0,644] | 0,0949 [0,068; 0,123] | 0,313 | 0,36 |
| RJ dikalibrasi | 0,420 [0,254; 0,574] | 0,0950 [0,070; 0,123] | 0,326 | 0,42 |
| RJ generik | 0,420 [0,254; 0,574] | 0,0973 [0,070; 0,127] | 0,337 | 0,42 |

Selisih dengan RJ dikalibrasi **tidak signifikan** (paired bootstrap: ΔPR-AUC p ≈ 0,24; ΔBrier p ≈ 0,94; setelah koreksi Holm semua p = 1,0).

## Faktor yang memengaruhi kinerja (dari analisis galat OOF dan uji tahan wilayah)
- Lebih buruk untuk gempa M6,5–6,9 dan kasus mirip swarm (banyak susulan, selisih magnitudo kecil).
- Gempa menengah/dalam (> 70 km) hampir tidak pernah positif; model mengikuti pola itu.
- Antar-wilayah: lebih baik dari RJ di Jawa-Bali, Nusa Tenggara-Banda, Mindanao-Talaud; lebih buruk di
  Sumatra-Andaman dan Sulawesi-Maluku (PR-AUC).

## Pertimbangan etis & risiko
- Probabilitas yang salah ukuran bisa menimbulkan rasa aman palsu atau kepanikan. Karena itu fokus kami kalibrasi.
- Model memakai magnitudo hasil revisi katalog. Dalam operasi nyata, input real-time lebih berisik, sehingga
  kinerja kemungkinan lebih rendah daripada angka di atas.

## Peringatan
- Kinerja di validasi (Brier 0,070) jauh lebih baik daripada di test (0,095). Jangan mengutip angka validasi.
- Hanya berlaku untuk kotak wilayah, ambang (M5,5 / M5,0), dan jendela waktu yang dipakai.
