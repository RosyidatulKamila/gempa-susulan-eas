# Kerangka Laporan IEEE (8–12 halaman)

> Pakai template IEEE conference (Overleaf: "IEEE Conference Template"). Struktur di bawah mengikuti
> urutan standar IEEE plus bab Keterbatasan yang diwajibkan dosen.
> **Tanda:** [MENUNGGU] = perlu diisi kalian. [ANGKA] = angka sudah ada dari run v2 `20261128-150920`,
> cek ulang kalau pipeline dijalankan ulang. Perkiraan halaman ada di setiap judul.

---

## Judul
Prediksi Gempa Susulan Besar di Indonesia: Perbandingan Logistic Regression, Random Forest, dan LightGBM
dengan Rumus Statistik Reasenberg–Jones

## Abstrak (±150–200 kata)
Isi: masalah (1 kalimat), data (USGS 1990–2026, 1.244 gempa utama, 12,5% positif), metode (split waktu,
3 model + RJ, kalibrasi), hasil utama [ANGKA: test PR-AUC 0,49 vs 0,42; Brier 0,0949 vs 0,0950,
tidak signifikan], kesimpulan (ML unggul di validasi, keunggulannya hampir hilang di test; rumus RJ yang
dikalibrasi adalah baseline yang kuat).

**Kata kunci:** gempa susulan, Reasenberg–Jones, kalibrasi probabilitas, kelas tidak seimbang, kebocoran data.

## I. Pendahuluan (±1 halaman)
- Konteks: Indonesia, gempa susulan merusak (contoh: Palu 2018, Lombok 2018 [MENUNGGU: cek fakta & sitasi]).
- Prakiraan resmi USGS memakai RJ (Reasenberg & Jones 1989; Page et al. 2016).
- Celah: RJ tidak memakai informasi kedalaman, lokasi, dan aktivitas awal secara langsung.
- Pertanyaan penelitian (salin dari README).
- Kontribusi: (1) dataset gempa utama Indonesia dengan declustering kausal, (2) perbandingan adil ML vs
  RJ generik dan RJ terkalibrasi, (3) audit kebocoran dengan demo terukur, (4) uji tahan wilayah.

## II. Tinjauan Pustaka (±0,75 halaman)
- Hukum Omori–Utsu, Gutenberg–Richter, Båth.
- Reasenberg & Jones (1989); Page et al. (2016) parameter generik per zona tektonik; versi operasional USGS
  (pembaruan Bayesian per rangkaian).
- Declustering: Gardner & Knopoff (1974); Wells & Coppersmith (1994) untuk panjang ruptur.
- ML untuk gempa susulan [MENUNGGU: 2–3 paper, mis. studi ML untuk forecasting aftershock; hati-hati klaim].
- Kebocoran data (Kapoor & Narayanan 2023); evaluasi model (Raschka 2018); kelas langka
  (Chawla 2002 SMOTE, Saito & Rehmsmeier 2015 PR-AUC).

## III. Data (±1 halaman)
### A. Sumber dan cakupan
USGS ComCat, kotak wilayah, M ≥ 4,5, 41.623 kejadian [ANGKA]. Snapshot + SHA-256 di repo.
### B. Kualitas katalog
- Grafik `hasil/eda_katalog.png`: jumlah per tahun & histogram magnitudo per era.
- Puncak histogram (perkiraan Mc): 4,9 untuk 1973–1989, 4,5 sejak 1990 [ANGKA, `hasil/eda_perkiraan_mc_per_era.csv`].
- Tipe magnitudo untuk M ≥ 5,5: 1973–1989 didominasi mb/Ms (631 dari 974); sejak 1990 mayoritas Mw
  [ANGKA, `hasil/eda_tipe_mag_per_era_M5.5.csv`]. → alasan mulai 1990.
### C. Datasheet ringkas
Rujuk ke `docs/datasheet.md`.

## IV. Metode (±2,5 halaman)
### A. Definisi gempa utama (kausal) dan rangkaian
Rumus jendela GK dan radius = maks(GK, Wells–Coppersmith). Jelaskan kenapa hanya melihat ke belakang
(foreshock tidak dibuang). Union-find untuk rangkaian. [ANGKA] 3.256 gempa M ≥ 5,5 → 1.892 gempa utama.
### B. Label
Tiga kandidat dan proporsinya [ANGKA: y_m5 12,5%; y_bath 10,1%; y_m6 1,2%]. Alasan memilih y_m5.
### C. Fitur
Tabel 18 fitur dalam 3 kelompok + alasan fisisnya. Fitur yang sengaja tidak dipakai (nst, gap, dmin, rms,
updated, status).
### D. Split dan validasi
Diagram garis waktu latih/validasi/test. "Model memprediksi siapa dan kapan?"
### E. Baseline dan model
RJ: rumus, parameter generik, versi terkalibrasi (a, b; kenapa p tidak teridentifikasi). LR, RF, LGBM.
Pipeline preprocessing.
### F. Tuning, kalibrasi, dan penanganan kelas langka
Optuna 50 percobaan, objektif log loss. Platt vs isotonik pada OOF. Class weight vs threshold vs SMOTE.
### G. Evaluasi dan uji statistik
Metrik + alasan (PR-AUC untuk ranking kasus langka, Brier/log loss untuk probabilitas). Bootstrap per rangkaian.
Paired bootstrap. McNemar. Kenapa tidak conformal (data berurutan waktu & berkelompok).

## V. Hasil (±2,5 halaman)
### A. Validasi
Tabel `hasil/hasil_validasi.csv` [ANGKA]. Reliability diagram `hasil/gambar/fig07b_reliabilitas_kalibrasi_validasi.png`.
### B. Track A: penanganan kelas langka
Tabel `hasil/track_a_penanganan_kelas.csv` [ANGKA]. Pesan: class weight dan SMOTE menaikkan Brier
(LR 0,077 → 0,148/0,150; LGBM 0,072 → 0,117/0,099) tanpa menaikkan PR-AUC; atur threshold dari OOF
memberi recall setara tanpa merusak probabilitas.
### C. Importance per kelompok fitur
`hasil/importance_kelompok_fitur.csv` [ANGKA]: B (24 jam) dominan, C ≈ 0. Jelaskan kenapa dibaca per kelompok.
### D. Test (dibuka sekali)
Tabel `hasil/hasil_test.csv` + `hasil/uji_statistik_test.csv` [ANGKA]. Reliability diagram test (`hasil/gambar/fig07_reliabilitas_test.png`), kurva PR (`fig06`), confusion matrix (`fig08`), validasi vs test (`fig05`), perbandingan metrik + interval (`fig04`).
### E. Uji tahan satu wilayah
`hasil/uji_tahan_wilayah.csv` [ANGKA].
### F. Sensitivitas label
`hasil/sensitivitas_label.csv` [ANGKA]: untuk y_bath, RJ = konstanta (PR-AUC = proporsi 0,118),
LGBM 0,397.
### G. Demo kebocoran
`hasil/demo_kebocoran.csv` [ANGKA], `hasil/gambar/fig10_demo_kebocoran.png`. Pesan: fitur masa depan
menaikkan PR-AUC 0,54 → 0,65; split acak **tidak** menaikkan skor kalau dinilai di baris yang sama
(0,539 vs 0,542) karena 88% rangkaian hanya berisi satu gempa utama. Tambahkan uji otomatis pemotongan
katalog di jam ke-24 (`uji_otomatis.py`) sebagai bukti tidak ada fitur yang bocor.

## VI. Pembahasan (±1 halaman)
- Kenapa keunggulan di validasi menyusut di test? Hipotesis (post-hoc, tandai jelas): (1) winner's curse saat
  memilih 1 dari 9 kandidat di validasi kecil; (2) perubahan deteksi gempa kecil sehingga arti "jumlah susulan
  24 jam" bergeser; (3) perbedaan komposisi rangkaian 2018–2026
  [MENUNGGU: diskusikan; JANGAN ubah model berdasarkan test].
- Analisis galat (`hasil/analisis_galat.csv`, OOF): galat terbesar di gempa M6,5–6,9 dan kasus mirip swarm
  (Brier 0,27); gempa dalam hampir tidak pernah positif.
- Kasus positif yang terlewat: `hasil/kasus_positif_terlewat.csv` [MENUNGGU: bahas 2–3 contoh].
- Implikasi: kapan ML layak dipakai, kapan RJ cukup.

## VII. Keterbatasan (wajib, ±0,5–0,75 halaman)
1. **Revisi magnitudo:** ComCat menyimpan nilai akhir, bukan nilai yang tersedia 24 jam setelah kejadian.
2. **Jenis magnitudo campur:** mb untuk sebagian gempa; ambang M5,5 tidak persis setara antar-tipe.
3. **Kelengkapan katalog berubah** antar-era, terutama untuk M4,5–4,9 yang dipakai fitur 24 jam.
4. **Ambang label adalah pilihan** (M5,0, hari 1–8, radius); sensitivitas baru diuji untuk satu alternatif.
5. **RJ yang dipakai bukan versi operasional USGS** (tanpa pembaruan Bayesian dari susulan awal), jadi
   baseline ini lebih lemah daripada sistem USGS sebenarnya.
6. **Sampel kecil:** 36 positif di test → interval lebar, daya uji rendah.
7. **Wilayah dan radius** adalah pembagian kasar; kotak ikut mencakup Mindanao dan PNG.
8. **Hiperparameter E7** dipakai ulang dari label utama (tidak di-tuning ulang).
9. **Kalibrasi isotonik berbentuk tangga** dan bisa memberi peluang tepat 0%. Di v2 semua peluang dibatasi
   ke [1%, 99%]. Alasannya dari data latih+validasi, tetapi perubahan ini dibuat setelah test pernah dinilai
   (4 sesi, semua di log), jadi kami sebut sebagai perubahan pasca-test (`docs/audit_v2.md`).
10. **Winner's curse:** model dipilih dari 9 kandidat di 204 baris validasi, jadi skor validasinya cenderung
   terlalu optimis. Ini ikut menjelaskan penurunan validasi → test.
11. **Uji tahan wilayah** memakai hiperparameter yang dipilih di data latih yang ikut berisi wilayah yang ditahan.
12. Bukan sistem peringatan dini.

## VIII. Kesimpulan (±0,25 halaman)
[MENUNGGU: 3–4 kalimat, isi setelah pembahasan disepakati.]

## Pernyataan kontribusi & pemakaian AI
Rujuk `docs/kontribusi_dan_ai.md` (atau tempel di akhir laporan bila format mengizinkan).

## Referensi (format IEEE)
[1] P. A. Reasenberg and L. M. Jones, "Earthquake hazard after a mainshock in California," *Science*, vol. 243, no. 4895, pp. 1173–1176, 1989.
[2] M. T. Page *et al.*, "Three ingredients for improved global aftershock forecasts: Tectonic region, time-dependent catalog incompleteness, and intersequence variability," *Bull. Seismol. Soc. Am.*, vol. 106, no. 5, pp. 2290–2301, 2016.
[3] J. K. Gardner and L. Knopoff, "Is the sequence of earthquakes in Southern California, with aftershocks removed, Poissonian?," *Bull. Seismol. Soc. Am.*, vol. 64, no. 5, pp. 1363–1367, 1974.
[4] D. L. Wells and K. J. Coppersmith, "New empirical relationships among magnitude, rupture length, rupture width, rupture area, and surface displacement," *Bull. Seismol. Soc. Am.*, vol. 84, no. 4, pp. 974–1002, 1994.
[5] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, 2023.
[6] S. Raschka, "Model evaluation, model selection, and algorithm selection in machine learning," arXiv:1811.12808, 2018.
[7] N. V. Chawla *et al.*, "SMOTE: Synthetic minority over-sampling technique," *J. Artif. Intell. Res.*, vol. 16, pp. 321–357, 2002.
[8] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLoS ONE*, vol. 10, no. 3, 2015.
[9] U.S. Geological Survey, "ANSS Comprehensive Earthquake Catalog (ComCat)," https://earthquake.usgs.gov/data/comcat/, diakses 23 Nov 2026.

[MENUNGGU: verifikasi semua detail referensi (volume, halaman) sebelum dikumpulkan; ditulis dari ingatan AI.]
