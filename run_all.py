"""
Satu perintah untuk seluruh alur, jalan di Windows (PowerShell/CMD), macOS, dan Linux:

    python run_all.py            # lengkap
    python run_all.py --cepat    # uji asap ±2 menit

Isinya sama dengan run_all.sh: unduh -> dataset -> uji otomatis -> latih & evaluasi -> grafik.
Berhenti di langkah pertama yang gagal.
"""
import os
import subprocess
import sys
from pathlib import Path

LANGKAH = ["download.py", "build_dataset.py", "uji_otomatis.py", "train_eval.py", "visualisasi.py"]


def main():
    if sys.version_info < (3, 11):
        sys.exit(f"Butuh Python >= 3.11, sekarang {sys.version.split()[0]}")
    folder = Path(__file__).resolve().parent
    # Konsol Windows kadang memakai cp1252; paksa UTF-8 supaya teks Indonesia/simbol tidak error
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    tambahan = sys.argv[1:]  # mis. --cepat, hanya untuk train_eval.py
    for skrip in LANGKAH:
        args = [sys.executable, skrip] + (tambahan if skrip == "train_eval.py" else [])
        print(f"\n===== {' '.join(args[1:])} =====", flush=True)
        if subprocess.run(args, cwd=folder, env=env).returncode != 0:
            sys.exit(f"\n{skrip} gagal. Alur dihentikan.")
    print("\nSelesai. Tabel di hasil/, grafik di hasil/gambar/, log di runs/log_eksperimen.csv")


if __name__ == "__main__":
    main()
