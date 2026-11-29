# Proposal Proyek EAS ML Lanjutan

**Judul:** Prediksi Gempa Susulan Besar di Indonesia: Perbandingan Logistic Regression, Random Forest,
dan LightGBM dengan Rumus Statistik Reasenberg–Jones

**Kelompok:** [MENUNGGU: nama & NRP anggota 1] · [MENUNGGU: nama & NRP anggota 2]
**Track:** A, kasus langka (fokus: kalibrasi probabilitas)

> Target 2 halaman. Bagian ini sudah diisi dengan angka dari data, tinggal disesuaikan gaya bahasanya.

## 1. Masalah

Setelah gempa besar, masyarakat dan petugas perlu tahu seberapa besar kemungkinan gempa susulan yang
merusak dalam beberapa hari ke depan. USGS memakai rumus statistik Reasenberg & Jones (1989) untuk
prakiraan resmi. Rumus ini hanya memakai magnitudo gempa utama dan waktu sejak kejadian. Ia tidak tahu
kedalaman, lokasi, atau seberapa ramai aktivitas 24 jam pertama.

**Pertanyaan:** 24 jam setelah gempa utama M ≥ 5,5, berapa peluang ada susulan M ≥ 5,0 di zona susulan
antara jam ke-24 sampai hari ke-8? Apakah ML klasik yang memakai informasi tambahan itu memberi peluang
yang lebih akurat dan lebih terkalibrasi dibanding rumus RJ, jika divalidasi tanpa kebocoran?

**Kenapa penting:** prakiraan berbasis probabilitas hanya berguna kalau angkanya jujur (terkalibrasi).
Hasil "ML tidak menang jauh" tetap bernilai, karena menunjukkan seberapa kuat rumus berumur 35 tahun itu.

## 2. Data

- **Sumber:** USGS ANSS Comprehensive Earthquake Catalog (ComCat), domain publik, via API FDSN.
- **Cakupan:** lintang −11 sampai 6, bujur 94 sampai 142 (Indonesia dan sekitarnya), M ≥ 4,5,
  1973 sampai 23 Nov 2026: 41.623 kejadian.
- **Unit analisis:** satu baris = satu gempa utama. Setelah declustering kausal (jendela Gardner–Knopoff,
  radius bergantung magnitudo): 1.244 gempa utama tahun 1990–2026 dalam 1.080 rangkaian.
- **Label:** 155 positif (12,5%). Kasusnya tidak seimbang, sekitar 1 banding 7.
- **Fitur (18, semua dihitung sendiri):** ciri gempa utama (magnitudo, kedalaman, lokasi, tipe magnitudo),
  aktivitas 24 jam pertama (jumlah susulan, kecepatan peluruhan, susulan terbesar, selisih Båth, sebaran),
  dan sejarah wilayah 10 tahun.
- **Izin & etika:** data publik tanpa data pribadi. Hasil bukan alat peringatan dini resmi.

## 3. Metode

- **Split:** waktu. Latih 1990–2010 (766 gempa, 97 positif), validasi 2011–2017 (204, 22),
  test 2018–2026 (274, 36). CV di data latih memakai StratifiedGroupKFold per rangkaian.
- **Baseline:** proporsi positif; LR dengan magnitudo saja; RJ parameter generik (Page et al., 2016);
  RJ yang a dan b-nya dikalibrasi di data latih.
- **Model:** Logistic Regression, Random Forest, LightGBM. Tuning Optuna maks 50 percobaan.
- **Track A:** bandingkan tanpa penanganan vs class weight vs atur threshold vs SMOTE (SMOTE hanya pembanding).
  Kalibrasi Platt vs isotonik.
- **Metrik:** PR-AUC, recall@k (k = 10%), Brier, log loss, ECE, reliability diagram.
- **Interval & uji:** bootstrap per rangkaian (1.000×); paired bootstrap untuk selisih; McNemar untuk keputusan.
- **Analisis tambahan:** uji tahan satu wilayah, sensitivitas label (susulan ≥ M_utama − 1),
  importance per kelompok fitur, analisis galat (swarm, kedalaman, magnitudo, wilayah).

## 4. Luaran

Repositori satu perintah (`python run_all.py`), log semua run, laporan IEEE 8–12 halaman, model card +
datasheet, presentasi 10–15 menit, pernyataan kontribusi dan pemakaian AI.

## 5. Risiko

ML mungkin tidak lebih baik dari RJ (tetap sah); positif di test sedikit sehingga interval lebar;
katalog berubah kualitasnya antar-era.

**Referensi singkat:** Reasenberg & Jones (1989) *Science*; Page et al. (2016) *BSSA*;
Gardner & Knopoff (1974) *BSSA*; Wells & Coppersmith (1994) *BSSA*; Kapoor & Narayanan (2023) *Patterns*.
