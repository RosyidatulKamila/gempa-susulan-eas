# Cek Kebocoran

> Bagian wajib laporan (aturan dosen poin 4). Bisa langsung dipindah ke laporan IEEE sebagai satu subbab.
> Setiap baris: apa yang bisa bocor, bagaimana dicegah, bagaimana dicek, dan hasilnya.
> Kolom "Cara cek" yang menyebut `uji_otomatis.py` berarti dicek oleh kode setiap kali `run_all.sh` jalan.

| # | Risiko kebocoran | Pencegahan | Cara cek | Hasil |
|---|---|---|---|---|
| 1 | Fitur memakai gempa setelah jam ke-24 | Fitur B memakai `0 < dt <= 1 hari`; fitur C memakai `dt < 0` | `uji_otomatis.py`: katalog **dipotong tepat di jam ke-24** lalu fitur 118 gempa utama dihitung ulang. Uji ini terbukti bisa menangkap kebocoran: kalau fitur hari 0–8 disisipkan, uji gagal | Semua 18 fitur identik → tidak ada fitur yang memakai masa depan. Demo E4: fitur hari 0–8 menaikkan PR-AUC validasi 0,542 → 0,646 (skor palsu) |
| 2 | Jendela fitur dan label beririsan | Label `1 < dt <= 8` hari, fitur `0 < dt <= 1` | `validasi_dataset()` + konstanta di `config.py` | Tidak beririsan |
| 3 | Seleksi sampel memakai masa depan (membuang foreshock) | Gempa utama hanya ditentukan dari gempa **sebelumnya** yang ≥ dirinya | `uji_otomatis.py`: status 1.927 gempa M ≥ 5,5 sebelum 2005 dihitung dengan dan tanpa katalog sesudahnya | Identik. 9 gempa utama ternyata foreshock dan tetap ada di data |
| 4 | Rangkaian gempa terpecah ke latih dan uji | `id_rangkaian`; CV `StratifiedGroupKFold`; bootstrap per rangkaian | `uji_otomatis.py`: gempa utama yang berjarak ≤ 8 hari dan ≤ radius harus satu rangkaian | Lulus. 2 rangkaian melintasi batas split (2010/11, 2017/18). Ini wajar untuk split waktu (fitur tetap kausal), tapi dilaporkan. Demo E4 split acak, dinilai di baris validasi yang sama: PR-AUC 0,539 vs 0,542 → **tidak ada skor palsu**, karena 88% rangkaian hanya berisi 1 gempa utama |
| 5 | Jendela label menyeberang ke periode split berikutnya | — | `uji_otomatis.py` | Tidak ada gempa utama latih/validasi yang jendela 8 harinya melewati 1 Januari tahun berikutnya |
| 6 | Kedekatan ruang: wilayah yang sama ada di latih dan test | Uji tahan satu wilayah (E6) di data latih+validasi | 6 wilayah, latih di 5, uji di 1 | Gabungan PR-AUC 0,532 (model) vs 0,429 (RJ). Di Sumatra-Andaman dan Sulawesi-Maluku RJ lebih baik. **Catatan:** hiperparameter dipilih di data latih yang ikut berisi wilayah yang ditahan |
| 7 | Preprocessing dipasang di seluruh data | log1p, StandardScaler, SMOTE di **dalam** `Pipeline` / `imblearn.Pipeline`, dipasang ulang tiap fold | `buat_model()` | Aman |
| 8 | Tuning / kalibrasi / threshold memakai validasi atau test | Optuna: CV di latih saja. Kalibrator & threshold: prediksi out-of-fold latih (atau latih+validasi untuk model akhir) | `tuning()`, `Terkalibrasi`, `pilih_threshold()` | Validasi hanya untuk memilih; test hanya untuk laporan akhir. Catatan: CV tuning mengabaikan urutan waktu **di dalam** data latih |
| 9 | Test ikut memilih model | Aturan pemilihan (log loss validasi terendah) di kode, dieksekusi sebelum test diprediksi | Baris "Model terpilih dari validasi" dicetak sebelum E9 | Terpilih RF + isotonik. **Catatan jujur:** test sudah dinilai di 4 sesi sebelum versi 2 (semua di log). Perubahan v2 yang memengaruhi angka (batas peluang 1%) dialasankan dari data latih+validasi, tapi secara prinsip tetap perubahan pasca-test (lihat `docs/audit_v2.md`) |
| 10 | Kolom kualitas jaringan sebagai jalan pintas era (`nst`, `gap`, `dmin`, `rms`) | Dibuang di `muat_katalog()` | `uji_otomatis.py`: kolom terlarang tidak boleh ada di daftar fitur | Dibuang |
| 11 | Kolom revisi pasca-kejadian (`updated`, `status`), label, info label | Dibuang / tidak masuk fitur | Sama | Lulus |
| 12 | Magnitudo adalah nilai akhir katalog, bukan nilai real-time | **Tidak bisa dicegah** dengan data ComCat | — | Ditulis di Keterbatasan. Kemungkinan membuat semua model, termasuk RJ, terlihat sedikit lebih baik daripada di operasi nyata |
| 13 | `tipe_mag_mw` sebagai penanda era | Dibuat biner (Mw vs bukan) | Sejak 1990, 97% gempa utama sudah Mw | Risiko kecil |

## Ringkasan satu paragraf (untuk laporan)

Kami memeriksa 13 jalur kebocoran, delapan di antaranya dengan uji otomatis yang jalan setiap kali pipeline
dijalankan. Uji terkuat memotong katalog tepat di jam ke-24 setelah gempa utama lalu menghitung ulang semua
fitur: hasilnya identik, dan uji yang sama gagal kalau kami sengaja menyisipkan fitur dari hari 0–8. Demo
yang disengaja menunjukkan fitur masa depan menaikkan PR-AUC validasi dari 0,54 ke 0,65. Sebaliknya, split
acak tidak menaikkan skor bila dinilai di baris yang sama, karena hampir semua rangkaian hanya berisi satu
gempa utama. Satu jalur tidak bisa dihindari, yaitu magnitudo yang sudah direvisi, dan kami tulis sebagai
keterbatasan. Pemilihan model akhir dikunci sebagai aturan di kode sebelum test diprediksi.
