# Datasheet: Dataset Gempa Utama Indonesia 1990–2026

*Format mengikuti Gebru et al. (2021), dipadatkan.*

## Motivasi
- **Untuk apa dibuat?** Memprediksi peluang gempa susulan besar 24 jam setelah gempa utama, dan
  membandingkan ML klasik dengan rumus Reasenberg–Jones.
- **Pembuat:** [MENUNGGU: nama kelompok]. Tanpa pendanaan.

## Komposisi
- **Satu baris = satu gempa utama** M ≥ 5,5, 1990–2026, lintang −11…6, bujur 94…142. Total 1.244 baris,
  1.080 rangkaian.
- **Kolom:** `id_gempa` (id USGS), `waktu` (UTC), `tahun`, `split`, `id_rangkaian`, `wilayah`, `radius_km`,
  18 fitur (lihat `train_eval.py: FITUR_KELOMPOK`), 3 label (`y_m5`, `y_m6`, `y_bath`), kolom info
  `info_mag_maks_label` (bukan fitur), dan `bocor_jumlah_susulan_8hari` (khusus demo kebocoran, **bukan fitur**).
- **Proporsi label:** y_m5 12,5% (155), y_bath 10,1% (126), y_m6 1,2% (15).
- **Data pribadi:** tidak ada.
- **Nilai pengganti:** tanpa susulan 24 jam → `mag_susulan_maks_24j = 4,4` (di bawah ambang katalog),
  `rasio_6j_24j = 0`, `sebaran_susulan_km = 0`. Tanpa gempa M ≥ 5 dalam 10 tahun → `hari_sejak_M5_terakhir = 3650`.

## Proses pengumpulan
- **Sumber:** USGS ANSS ComCat (domain publik), API FDSN `fdsnws/event/1/query`, format CSV, M ≥ 4,5,
  1973-01-01 s.d. 2026-11-24, diunduh 23 Nov 2026 dalam 3 potong (batas API 20.000 baris).
- **Mentah:** 41.624 baris, tanpa duplikat id. 1 baris dibuang karena lokasinya direvisi keluar kotak.
- **SHA-256 file mentah:** `data/raw/manifest.json`.

## Pemrosesan
1. Buang kolom kualitas jaringan (`nst`, `gap`, `dmin`, `rms`), revisi (`updated`, `status`), dan `place`.
2. Gempa utama kausal: M ≥ 5,5 yang tidak berada di jendela waktu Gardner–Knopoff dan radius
   maks(GK, Wells–Coppersmith) milik gempa sebelumnya yang ≥ dirinya. Katalog 1973–1989 hanya dipakai
   untuk pengecekan ini dan untuk fitur sejarah.
3. Buang gempa utama yang jendela labelnya belum lengkap (8 hari terakhir katalog).
4. Fitur & label dihitung di `build_dataset.py: hitung_fitur_label()`.

## Kualitas yang diketahui
- Batas kelengkapan (puncak histogram) M4,9 untuk 1973–1989, M4,5 sejak 1990.
- Tipe magnitudo campur: sejak 1990, 97% gempa utama bertipe Mw; sisanya mb/Ms.
- 21% gempa utama memiliki kedalaman tepat 10/33/35 km (kemungkinan kedalaman ditetapkan); ditandai `kedalaman_tetap`.
- Magnitudo & lokasi adalah nilai revisi terakhir, bukan nilai real-time.

## Pemakaian
- **Cocok:** riset metodologi, pembelajaran.
- **Tidak cocok:** keputusan keselamatan publik; wilayah lain tanpa validasi ulang.

## Distribusi & pemeliharaan
- Data asal domain publik (USGS). Dataset turunan bisa dibuat ulang dengan `python run_all.py`.
- Pemelihara: [MENUNGGU]. Tidak ada rencana pembaruan setelah EAS.
