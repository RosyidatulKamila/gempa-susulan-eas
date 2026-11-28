# Pernyataan Kontribusi dan Pemakaian AI

## Kontribusi anggota
> Isi dengan jujur. Nilai bisa berbeda per orang, dan saat viva setiap anggota harus bisa menjelaskan
> bagian mana pun dari kode. Pembagian di bawah hanya contoh.

| Bagian | Anggota 1: [MENUNGGU nama] | Anggota 2: [MENUNGGU nama] |
|---|---|---|
| Pemilihan topik & klaim dataset | [ ] | [ ] |
| Unduh data & EDA (`download.py`, bagian EDA `build_dataset.py`) | [ ] | [ ] |
| Declustering & rangkaian (`tandai_gempa_utama`, `kelompokkan_rangkaian`) | [ ] | [ ] |
| Fitur & label (`hitung_fitur_label`) | [ ] | [ ] |
| Baseline RJ (`seismologi.py`, `ReasenbergJones`) | [ ] | [ ] |
| Model, tuning, kalibrasi, Track A (`train_eval.py` E1–E3) | [ ] | [ ] |
| Evaluasi & uji statistik (`evaluasi.py`, E9) | [ ] | [ ] |
| Cek kebocoran, uji tahan wilayah, analisis galat (E4, E6, E8) | [ ] | [ ] |
| Laporan IEEE | [ ] | [ ] |
| Model card & datasheet | [ ] | [ ] |
| Presentasi | [ ] | [ ] |

Persentase kontribusi keseluruhan: Anggota 1 [MENUNGGU]% · Anggota 2 [MENUNGGU]%

## Pemakaian AI

> Draf berikut menggambarkan pemakaian AI yang **sudah terjadi** dalam pembuatan repo ini. Tambahkan
> pemakaian lain yang kalian lakukan sendiri. Jangan menghapus bagian yang benar terjadi.

**Alat:** Claude (Anthropic), model Claude Opus 5.5, melalui claude.ai, November 2026.

**Untuk apa AI dipakai:**
1. Diskusi pemilihan topik, judul, desain label, fitur, dan daftar cek kebocoran.
2. Menulis kode awal seluruh pipeline (`config.py`, `seismologi.py`, `evaluasi.py`, `download.py`,
   `build_dataset.py`, `train_eval.py`) dan notebook Colab.
3. Menjalankan pipeline pada snapshot data dan merangkum hasilnya.
4. Audit ulang kode (versi 2): menemukan dan memperbaiki 16 masalah, menambah uji otomatis (`docs/audit_v2.md`).
5. Menulis draf dokumen: README, proposal, kerangka laporan, cek kebocoran, model card, datasheet,
   kerangka presentasi, dan dokumen ini.

**Apa yang kami periksa / ubah sendiri:** [MENUNGGU: tulis konkret, misalnya "kami cek ulang rumus GK
dan RJ ke paper aslinya", "kami ubah batas wilayah", "kami menulis ulang bab Pembahasan"].

**Hal yang AI tandai sendiri sebagai belum pasti:** detail referensi (volume/halaman) ditulis dari ingatan
dan perlu diverifikasi; batas wilayah dan beberapa ambang adalah asumsi desain (ditandai [ASUMSI] di `config.py`).

**Tanggung jawab:** kami memahami dan bertanggung jawab atas seluruh isi kode dan laporan, dan
masing-masing anggota sanggup menjelaskannya saat tanya jawab.
