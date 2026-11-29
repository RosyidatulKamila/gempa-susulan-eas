# Persiapan Tanya Jawab (code viva, 20 poin)

Pertanyaan yang kemungkinan muncul, jawaban singkat, dan baris kode yang harus bisa ditunjuk.

**1. Model kalian memprediksi siapa dan kapan?**
Satu gempa utama M ≥ 5,5, tepat 24 jam setelah kejadian. Karena itu split waktu, dan CV dikelompokkan
per rangkaian. → `config.py` (jendela), `fold_cv()` di `train_eval.py`.

**2. Kenapa radius tidak 100 km tetap?**
Gempa M9,1 Aceh rupturnya ±1.300 km; 100 km kehilangan susulannya. Untuk M5,5, 100 km terlalu lebar.
Kami pakai maks(jarak GK, panjang ruptur Wells–Coppersmith). → `radius_zona_susulan_km()`.

**3. Kenapa foreshock tidak dibuang?**
Untuk tahu gempa itu foreshock, kita perlu tahu ada gempa lebih besar sesudahnya = masa depan.
Membuangnya = kebocoran lewat seleksi sampel dan membuang positif paling penting. → `tandai_gempa_utama()`.

**4. Kenapa label M ≥ 5,0, bukan M ≥ 6?**
M ≥ 6 hanya 15 positif (0 di validasi), tidak bisa dievaluasi. ≥ M−1 untuk gempa M5,5 berarti M4,5,
di batas kelengkapan katalog. → `hasil/proporsi_label.csv`.

**5. 12,5% itu langka?**
Tidak ekstrem seperti fraud, tapi 1:7 sudah cukup membuat akurasi tidak berarti (tebak semua 0 → 87,5%).
Itu sebabnya PR-AUC dan Brier. Alternatif yang lebih langka tidak punya cukup positif.

**6. Kenapa RJ dikalibrasi hanya a dan b?**
Satu jendela waktu tetap → integral Omori konstan → a dan p tidak bisa dipisahkan dari label biner.

**7. Kenapa LR-magnitudo dan RJ punya PR-AUC sama persis?**
Keduanya fungsi monoton dari magnitudo saja, jadi urutan (ranking) gempa identik. PR-AUC hanya melihat
urutan; Brier/log loss yang membedakan.

**8. Kenapa tidak SMOTE?**
SMOTE menggeser proporsi kelas sehingga probabilitas jadi terlalu tinggi: Brier LR naik 0,077 → 0,150.
Kami hanya memakainya sebagai pembanding. → `hasil/track_a_penanganan_kelas.csv`.

**9. Kenapa pilih model dengan log loss, padahal Track A pakai PR-AUC?**
Fokus kami probabilitas yang jujur. Log loss adalah proper scoring rule yang menghukum ranking buruk
dan probabilitas salah ukuran sekaligus. PR-AUC tetap dilaporkan.

**10. Isotonik bisa memberi peluang 0%. Bahaya?**
Ya. Isotonik berbentuk tangga; bin tanpa positif → peluang 0. Di data latih+validasi ada gempa positif yang
diberi ~0%. Di v2 semua peluang dibatasi ke [1%, 99%] (`config.BATAS_PELUANG`). Kami akui ini perubahan
setelah test pernah dinilai; efeknya di test kecil (log loss 0,312 → 0,313) dan semuanya tercatat di log.

**10b. Split acak menaikkan skor?**
Di data kami tidak, kalau dinilai di baris yang sama (0,539 vs 0,542), karena 88% rangkaian hanya berisi
satu gempa utama. Kebocoran yang benar-benar menaikkan skor adalah fitur masa depan (0,54 → 0,65).

**10c. Bagaimana kalian BUKTIKAN fitur tidak bocor?**
`uji_otomatis.py` memotong katalog tepat di jam ke-24 lalu menghitung ulang fitur 118 gempa utama: semua
identik. Uji itu kami cek bisa gagal: kalau fitur hari 0–8 disisipkan, uji langsung gagal.

**11. Bagaimana kalian tahu test tidak bocor?**
Model dipilih otomatis dari validasi sebelum test diprediksi; tuning, kalibrasi, dan threshold hanya
memakai data latih (OOF). → `docs/cek_kebocoran.md` baris 7–8.

**12. Kenapa importance dibaca per kelompok?**
Fitur saling berkorelasi (jumlah susulan 6 jam vs 24 jam). Permutasi satu fitur meremehkan pentingnya,
karena kembarannya masih ada. Kami mengacak satu kelompok sekaligus.

**13. Kenapa ML bagus di validasi tapi tidak di test?**
Dugaan (post-hoc, belum diuji): arti jumlah susulan 24 jam berubah karena deteksi gempa kecil membaik.
Kami tidak mengubah model berdasarkan test.

**14. Kenapa tidak conformal prediction?**
Aturan dosen: hanya untuk data yang tidak berkelompok/berurutan waktu. Data kami keduanya.

**15. Bisa diulang?**
`python run_all.py` (atau `bash run_all.sh`), seed 42, snapshot data + SHA-256, versi library dipin. Di mesin & versi sama hasilnya identik (51/51 run). Versi library lain (mis. bawaan Colab) bisa memberi selisih kecil; `ringkasan_run.json` mencatat versi yang dipakai.
