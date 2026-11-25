# Cek Kebocoran

> Bagian wajib laporan (aturan dosen poin 4). Bisa langsung dipindah ke laporan IEEE sebagai satu subbab.
> Setiap baris: apa yang bisa bocor, bagaimana dicegah, bagaimana dicek, dan hasilnya.

| # | Risiko kebocoran | Pencegahan | Cara cek | Hasil |
|---|---|---|---|---|
| 1 | Fitur memakai gempa setelah jam ke-24 | Semua fitur B memakai `0 < dt <= JENDELA_FITUR_HARI` (1 hari); fitur C memakai `dt < 0` | Baca `hitung_fitur_label()` di `build_dataset.py`; demo E4 sengaja memasukkan fitur hari 0–8 | Demo bocor menaikkan PR-AUC validasi 0,542 → 0,646 dan menurunkan Brier 0,0716 → 0,0609. Fitur ini tidak dipakai di model sungguhan |
| 2 | Jendela fitur dan label beririsan | Label memakai `1 < dt <= 8` hari, fitur `0 < dt <= 1` | Konstanta di `config.py`; batas pakai `<` vs `<=` sehingga satu kejadian tidak bisa masuk keduanya | Tidak beririsan |
| 3 | Seleksi sampel memakai masa depan (membuang foreshock) | Gempa utama ditentukan hanya dari gempa **sebelumnya** yang ≥ dirinya | `tandai_gempa_utama()` hanya melihat indeks `j < i` | 9 gempa utama ternyata foreshock (label lebih besar dari gempa utamanya) dan tetap ada di data |
| 4 | Rangkaian gempa terpecah ke train dan test | `id_rangkaian` (union-find jendela GK); CV memakai `StratifiedGroupKFold`; bootstrap per rangkaian | Split waktu utama memisahkan periode; di dalam latih fold dikelompokkan | Demo E4 split acak (abaikan waktu & rangkaian): PR-AUC 0,583 vs 0,542 split waktu; jadi split acak memberi angka lebih optimis |
| 5 | Kedekatan ruang: wilayah yang sama ada di latih dan test | Uji tahan satu wilayah (E6) di data latih+validasi | 6 wilayah, latih di 5, uji di 1 | Gabungan PR-AUC 0,532 (model) vs 0,429 (RJ). Di Sumatra-Andaman dan Sulawesi-Maluku RJ lebih baik → model tidak sepenuhnya menggeneralisasi antar-wilayah |
| 6 | Preprocessing dipasang di seluruh data | log1p, StandardScaler, SMOTE ada **di dalam** `Pipeline` / `imblearn.Pipeline`, dipasang ulang di setiap fold | `buat_model()` di `train_eval.py` | Aman |
| 7 | Tuning / kalibrasi / threshold memakai validasi atau test | Optuna: CV di latih saja. Kalibrator: OOF latih. Threshold: OOF latih (atau OOF latih+validasi untuk model akhir) | Lihat `tuning()`, `Terkalibrasi`, `pilih_threshold()` | Validasi hanya untuk memilih; test hanya untuk laporan akhir |
| 8 | Test ikut memilih model | Aturan pemilihan (log loss validasi terendah) ada di kode, dieksekusi sebelum test diprediksi | Baris "Model terpilih dari validasi" dicetak sebelum E9 | Terpilih RF + isotonik. **Catatan jujur:** selama pengembangan pipeline dijalankan 3 kali (2 uji asap + 1 lengkap) sehingga angka test sempat terlihat. Perubahan kode setelah itu hanya perbaikan bug E2 dan memindah demo split acak ke data latih+validasi; aturan pemilihan dan fitur tidak diubah. Semua sesi tercatat di log |
| 9 | Kolom kualitas jaringan sebagai jalan pintas era (`nst`, `gap`, `dmin`, `rms`) | Dibuang di `muat_katalog()` | Daftar kolom yang disimpan | Dibuang |
| 10 | Kolom revisi pasca-kejadian (`updated`, `status`) | Dibuang | Sama | Dibuang |
| 11 | Magnitudo adalah nilai akhir katalog, bukan nilai real-time | **Tidak bisa dicegah** dengan data ComCat | — | Ditulis di Keterbatasan. Efek kemungkinan membuat semua model, termasuk RJ, terlihat sedikit lebih baik daripada di operasi nyata |
| 12 | `tipe_mag_mw` sebagai penanda era | Dibuat biner (Mw vs bukan) | Sejak 1990, 97% gempa utama sudah Mw | Risiko kecil; bisa diuji dengan membuang fitur ini [MENUNGGU: opsional] |

## Ringkasan satu paragraf (untuk laporan)

Kami memeriksa 12 jalur kebocoran. Tiga di antaranya kami demonstrasikan dengan sengaja (E4) supaya
besarnya terlihat: split acak menaikkan PR-AUC validasi sekitar 0,04 dan fitur yang melihat data hari 0–8
menaikkan sekitar 0,10. Satu jalur tidak bisa dihindari, yaitu magnitudo yang sudah direvisi; ini kami tulis
sebagai keterbatasan. Pemilihan model akhir dikunci sebagai aturan di kode sebelum test diprediksi.
