#!/usr/bin/env bash
# Satu perintah untuk seluruh alur (unduh -> dataset -> latih & evaluasi -> grafik): bash run_all.sh
# Tambahkan --cepat untuk uji asap (±2 menit): bash run_all.sh --cepat
set -euo pipefail
cd "$(dirname "$0")"
python download.py          # lewati otomatis kalau data/raw sudah berisi CSV
python build_dataset.py
python uji_otomatis.py      # berhenti kalau ada uji kebocoran/logika yang gagal
python train_eval.py "$@"
python visualisasi.py     # semua grafik -> hasil/gambar/
