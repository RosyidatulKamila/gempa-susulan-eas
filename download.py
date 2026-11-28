"""
Langkah 1: unduh katalog gempa USGS ComCat untuk kotak wilayah Indonesia.

API USGS membatasi ±20.000 baris per permintaan, jadi unduhan dipecah menjadi
beberapa rentang tahun. Tanggal akhir dikunci di config.TANGGAL_AKHIR supaya
hasilnya bisa diulang.

Pemakaian:
    python download.py            # unduh kalau file belum ada
    python download.py --paksa    # unduh ulang walaupun file sudah ada

Kalau internet tidak ada, letakkan sendiri file CSV hasil unduhan web USGS
di data/raw/ (nama bebas, berakhiran .csv). build_dataset.py akan membaca
semua CSV di folder itu dan membuang duplikat id.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request

import config

URL_API = "https://earthquake.usgs.gov/fdsnws/event/1/query"
# Rentang dipilih supaya tiap potong jauh di bawah batas 20.000 baris.
RENTANG = [
    ("1973-01-01", "2000-01-01", "usgs_1973_1999.csv"),
    ("2000-01-01", "2012-01-01", "usgs_2000_2011.csv"),
    ("2012-01-01", config.TANGGAL_AKHIR, "usgs_2012_2026.csv"),
]
BATAS_BARIS_USGS = 20000


def buat_url(mulai, akhir, fmt="csv"):
    q = dict(
        starttime=mulai, endtime=akhir,
        minlatitude=config.MIN_LAT, maxlatitude=config.MAX_LAT,
        minlongitude=config.MIN_LON, maxlongitude=config.MAX_LON,
        minmagnitude=config.MIN_MAG_UNDUH, orderby="time-asc",
    )
    if fmt:
        q = {"format": fmt, **q}
    return URL_API + "?" + urllib.parse.urlencode(q)


def ambil(url, percobaan=3):
    for i in range(percobaan):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "eas-ml-gempa-susulan/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # jaringan putus, 503, dsb.
            print(f"  gagal ({e}); coba lagi dalam {5 * (i + 1)} detik")
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"Tidak bisa mengunduh {url}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paksa", action="store_true", help="unduh ulang walau file sudah ada")
    args = ap.parse_args()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    for mulai, akhir, nama in RENTANG:
        path = config.RAW_DIR / nama
        if path.exists() and not args.paksa:
            print(f"[lewati] {nama} sudah ada")
            continue
        # Cek jumlah dulu: kalau mendekati batas, potongannya harus diperkecil.
        # endpoint /count tanpa parameter format mengembalikan angka polos
        url_count = buat_url(mulai, akhir, fmt=None).replace("/query?", "/count?").replace("&orderby=time-asc", "")
        n = int(ambil(url_count).decode().strip())
        print(f"[unduh] {mulai} s.d. {akhir}: {n} kejadian")
        if n >= BATAS_BARIS_USGS:
            sys.exit(f"Rentang {mulai}-{akhir} berisi {n} baris (>= batas USGS). Perkecil rentangnya.")
        isi = ambil(buat_url(mulai, akhir))
        # [v2] pastikan yang diterima benar CSV USGS (bukan halaman error) dan jumlahnya cocok
        if not isi.startswith(b"time,latitude,longitude"):
            sys.exit(f"Respons USGS untuk {mulai}-{akhir} bukan CSV yang diharapkan:\n{isi[:300]!r}")
        n_baris = isi.count(b"\n") - 1
        if abs(n_baris - n) > max(5, 0.001 * n):
            print(f"  PERINGATAN: diterima {n_baris} baris, endpoint count bilang {n}")
        path.write_bytes(isi)
        time.sleep(1)  # sopan ke server

    manifest = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
                for p in sorted(config.RAW_DIR.glob("*.csv"))}
    (config.RAW_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Selesai. Sidik jari file disimpan di data/raw/manifest.json")


if __name__ == "__main__":
    main()
