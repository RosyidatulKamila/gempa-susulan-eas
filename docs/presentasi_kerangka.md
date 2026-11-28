# Kerangka Presentasi (10–15 menit, ±12 slide)

| # | Judul slide | Isi | Bahan dari repo | Menit |
|---|---|---|---|---|
| 1 | Judul | Judul, nama, Track A | — | 0,5 |
| 2 | Masalah | 24 jam setelah gempa besar: berapa peluang susulan M ≥ 5? RJ (1989) vs ML | — | 1 |
| 3 | Data | USGS ComCat, 41.623 kejadian → 1.244 gempa utama, 12,5% positif | `hasil/gambar/fig01_label_per_tahun.png`, `fig02_peta_gempa_utama.png` | 1 |
| 4 | Kenapa mulai 1990 | Grafik jumlah/tahun & histogram magnitudo per era; tabel magType | `hasil/eda_katalog.png` | 1 |
| 5 | Gempa utama kausal | Jendela GK + Wells–Coppersmith; kenapa foreshock tidak dibuang | gambar sketsa garis waktu [MENUNGGU] | 1,5 |
| 6 | Fitur & label | 3 kelompok fitur; garis waktu jam 0–24 (fitur) vs 24 jam–hari 8 (label) | `train_eval.py: FITUR_KELOMPOK` | 1 |
| 7 | Split & baseline | Latih/validasi/test per waktu; 4 baseline termasuk RJ terkalibrasi | README | 1 |
| 8 | **Demo kebocoran** | Fitur masa depan: 0,54 → 0,65 (palsu). Split acak di baris sama: tidak naik. Uji potong katalog di jam ke-24 | `hasil/gambar/fig10_demo_kebocoran.png` | 1,5 |
| 9 | Track A | class weight / SMOTE merusak Brier; threshold dari OOF cukup | `hasil/gambar/fig09_track_a_penanganan_kelas.png` | 1 |
| 10 | **ML vs rumus 1989 (test)** | Tabel + interval + p-value; reliability diagram | `hasil/gambar/fig04`, `fig05`, `fig07`, `fig08` | 2 |
| 11 | Tahan wilayah & analisis galat | Wilayah di mana RJ menang; swarm & M6,5–6,9 | `hasil/gambar/fig11_uji_tahan_wilayah.png`, `hasil/analisis_galat.csv` | 1,5 |
| 12 | Keterbatasan & kesimpulan | 3 keterbatasan terpenting; pesan utama | laporan bab VII–VIII | 1 |

**Pesan utama yang harus diingat penonton:**
"Di validasi ML jauh lebih baik dari rumus 1989. Di masa depan (test) keunggulannya hampir hilang dan
tidak signifikan. Rumus RJ yang dikalibrasi ternyata baseline yang kuat."
