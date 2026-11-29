# Catatan Audit v2 (28 Nov 2026)

Audit ulang seluruh kode, data, dan dokumen versi 1 (25 Nov 2026). Setiap temuan: apa masalahnya,
seberapa parah, dan apa yang diubah. **Parah** = bisa membuat kesimpulan salah atau pipeline gagal.
**Sedang** = angka atau klaim tertentu menyesatkan. **Kecil** = ketahanan/kerapian.

## Temuan dan perbaikan

| # | Temuan | Tingkat | Perbaikan |
|---|---|---|---|
| 1 | `uji_otomatis.py` (baru) gagal di pandas 2.2 (versi Colab): `parse_dates` diam-diam membiarkan kolom waktu sebagai teks kalau sebagian baris tanpa pecahan detik | Parah (untuk Colab) | Ditemukan saat menguji di lingkungan mirip Colab. Waktu sekarang di-parse eksplisit dengan `format="ISO8601"` |
| 2 | **Klaim "split acak menaikkan PR-AUC 0,54 → 0,58" menyesatkan.** Dua angka itu dinilai di baris berbeda (validasi 204 baris vs semua 1990–2017). Kalau dinilai di baris validasi yang sama, split acak memberi 0,539 vs 0,542, **tidak ada kenaikan** | Sedang | E4 sekarang melaporkan keduanya. Laporan, README, grafik, dan bahan viva dikoreksi: di data ini, kebocoran besar datang dari fitur masa depan, bukan dari split acak (karena hampir semua rangkaian hanya berisi satu gempa utama) |
| 3 | Kalibrasi isotonik memberi peluang **tepat 0** (dan 1). Di data latih+validasi (OOF) ada gempa positif yang diberi ~0% | Sedang | Peluang semua model dibatasi ke [1%, 99%] (`config.BATAS_PELUANG`). Alasan dari data latih+validasi, bukan dari test. Lihat catatan kejujuran di bawah |
| 4 | `recall_at_k` bergantung urutan baris kalau ada skor kembar (RJ, LR-magnitudo, proporsi punya banyak skor sama). Skor proporsi 0,167 di v1 hanya kebetulan urutan file | Sedang | Skor kembar di batas k dihitung dengan nilai harapan. Recall@10% proporsi sekarang 0,102 (= nilai acak yang benar); model akhir 0,356 (v1: 0,361) |
| 5 | 12 uji statistik dilakukan sekaligus tanpa koreksi | Sedang | Kolom `p_value_holm` (Holm–Bonferroni) ditambahkan. Kesimpulan tidak berubah (semua tidak signifikan) |
| 6 | Tidak ada pengujian otomatis; klaim "tidak bocor" hanya berdasarkan membaca kode | Sedang | `uji_otomatis.py` (8 uji). Uji utama memotong katalog tepat di jam ke-24 lalu menghitung ulang fitur 118 gempa utama: semua identik. Uji ini terbukti menangkap kebocoran: kalau fitur hari 0–8 disisipkan, uji gagal. Dijalankan otomatis di `run_all.sh` dan notebook |
| 7 | `download.py`: URL count ikut membawa `orderby`, respons tidak dicek (halaman error USGS bisa tersimpan sebagai CSV) | Sedang | `orderby` dibuang dari URL count; isi dicek harus diawali header CSV USGS; jumlah baris dibandingkan dengan endpoint count |
| 8 | Notebook: mode `upload` tetap menjalankan `download.py` → data snapshot bisa tercampur data unduhan baru | Sedang | Notebook punya 3 sumber data terpisah (`api` / `upload` / `drive`), folder `data/raw` dikosongkan dulu |
| 9 | Hasil run lama di `hasil/` bisa tercampur kalau run baru gagal di tengah | Kecil | `train_eval.py` menghapus dulu file output miliknya sebelum mulai |
| 10 | Tidak tercatat berapa kali test sudah dinilai | Kecil | Skrip menghitung sesi sebelumnya yang menilai test, mencetak peringatan, dan menyimpannya di `ringkasan_run.json` |
| 11 | Versi library dan sidik jari dataset tidak tercatat per run | Kecil | `ringkasan_run.json` sekarang memuat versi library dan SHA-256 dataset |
| 12 | Baris dengan kedalaman kosong tidak dibuang (di data saat ini tidak ada, tapi bisa muncul di unduhan baru) | Kecil | `dropna` termasuk kedalaman; `validasi_dataset()` menghentikan alur kalau ada nilai kosong atau id ganda |
| 13 | Judul grafik memuat angka yang ditulis manual (1.244, 204, 22) | Kecil | Dihitung dari data |
| 14 | Notebook memakai `!python skrip.py`: kalau skrip gagal, notebook **tetap lanjut** ke sel berikutnya dan bisa menampilkan hasil lama | Sedang | Semua skrip di notebook dijalankan lewat `subprocess`; kalau gagal, error ditampilkan dan notebook berhenti |
| 15 | Versi library Colab berbeda dari repo, jadi angka di Colab bisa beda tipis dari laporan, dan ini belum dijelaskan | Sedang | Diuji: versi persis repo di Python 3.12 → tabel test identik. Versi mirip Colab (pandas 2.2, scikit-learn 1.6) → pipeline jalan, RF bergeser sedikit (test PR-AUC 0,468 vs 0,491; Brier 0,0926 vs 0,0949), baseline identik, kesimpulan sama. Notebook punya opsi `SAMAKAN_VERSI = True` untuk memasang versi persis repo; README menjelaskan cara mendapat angka identik |
| 16 | Tabel langkah di README terpotong (baris kosong di tengah tabel) | Kecil | Diperbaiki |
| 17 | README menulis "Python ≥ 3.11", padahal `numpy==2.5.5` dan `scipy==1.18.1` butuh Python ≥ 3.12 → `pip install -r requirements.txt` gagal di Python 3.11 (dilaporkan pengguna, 29 Nov) | Parah | `requirements-py311.txt` (numpy 2.4.6, scipy 1.17.1). Pipeline penuh di Python 3.11 diuji: validasi & test identik. README menjelaskan file mana untuk versi Python mana |
| 18 | Satu-satunya "satu perintah" adalah `run_all.sh` (bash), tidak jalan di PowerShell/CMD Windows | Parah (Windows) | `run_all.py` untuk semua OS; memaksa UTF-8 supaya konsol Windows tidak error karena simbol; simbol non-ASCII di output uji diganti |

## Hal yang sudah dicek dan TIDAK bermasalah
- Fitur hanya memakai jam 0–24, sekarang dibuktikan dengan uji pemotongan katalog.
- Status gempa utama tidak bergantung pada data masa depan (uji: status 1.927 gempa sebelum 2005 identik dengan/tanpa katalog sesudahnya).
- Split berurutan waktu; tidak ada jendela label (8 hari) yang menyeberang batas split.
- Gempa utama yang berdekatan (≤ 8 hari, ≤ radius) selalu satu rangkaian.
- Rumus RJ mereproduksi angka contoh (M5,5 → 2,5%; M6,2 → 11,8%; M7,0 → 54,9%).
- Preprocessing, SMOTE, kalibrasi, threshold, dan tuning tidak menyentuh validasi/test.
- Pipeline deterministik: dua run lengkap v1 dan v2 memberi metrik validasi yang sama untuk semua model yang tidak terpengaruh perubahan.

## Keterbatasan yang tidak bisa "diperbaiki", hanya dilaporkan
- **2 rangkaian melintasi batas split** (2010/2011 dan 2017/2018). Fitur tetap kausal dan jendela label
  tidak menyeberang, jadi ini bukan kebocoran waktu, tapi sampelnya berkorelasi.
- **Hiperparameter di uji tahan wilayah (E6)** dipilih di data latih yang ikut berisi wilayah yang ditahan.
  Tuning ulang per wilayah butuh 6 × 150 percobaan; dampaknya diperkirakan kecil tapi tidak diuji.
- **Tuning CV di data latih mengabaikan urutan waktu di dalam latih** (StratifiedGroupKFold). Ini hanya
  untuk memilih hiperparameter; evaluasi tetap per waktu.
- **Winner's curse:** model akhir dipilih dari 9 kandidat di 204 baris validasi, jadi skor validasinya
  cenderung terlalu optimis. Ini salah satu penjelasan penurunan validasi → test.

## Catatan kejujuran tentang test
Test 2018–2026 sudah dinilai di 4 sesi sebelum versi ini (2 uji asap + 2 run lengkap v1, semua tercatat
di `runs/log_eksperimen.csv`). Perubahan #3 (batas 1%) dibuat setelah angka test pernah terlihat. Alasan
perubahan berasal dari data latih+validasi, dan efeknya di test kecil (log loss 0,3122 → 0,3131, Brier
tetap 0,0949), tapi secara prinsip ini **perubahan pasca-test** dan harus disebut begitu di laporan.
Hasil v1 tetap ada di log untuk perbandingan.
