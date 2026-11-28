"""
Langkah 2: dari katalog mentah -> tabel "satu baris = satu gempa utama".

Urutan kerja:
  1. Gabung semua CSV di data/raw, buang duplikat, filter kotak wilayah.
  2. EDA singkat untuk membenarkan pilihan ambang (tahun mulai, batas kelengkapan, magType).
  3. Pilih gempa utama secara KAUSAL (hanya melihat masa lalu).
  4. Kelompokkan gempa utama yang saling berhubungan menjadi "rangkaian" (untuk GroupKFold & bootstrap).
  5. Hitung fitur (hanya data jam 0-24) dan label (jam 24 s.d. hari ke-8).

Pemakaian:
    python build_dataset.py
"""
import json

import numpy as np
import pandas as pd

import config
from seismologi import gk_waktu_hari, haversine_km, radius_zona_susulan_km



EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def ke_hari(waktu):
    """Waktu UTC -> hari sejak 1970 (float). Satu fungsi untuk semua, supaya presisinya sama
    (unit internal pandas bisa ns atau us tergantung versi, jadi jangan pakai .astype(int))."""
    if isinstance(waktu, pd.Series):
        return ((waktu - EPOCH) / pd.Timedelta(days=1)).to_numpy()
    return (waktu - EPOCH) / pd.Timedelta(days=1)


# ============================================================ 1. muat & bersihkan
def muat_katalog():
    files = sorted(config.RAW_DIR.glob("*.csv"))
    if not files:
        raise SystemExit("Tidak ada CSV di data/raw. Jalankan download.py dulu.")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n_awal = len(df)
    df = df.drop_duplicates("id")
    df["time"] = pd.to_datetime(df["time"], format="ISO8601", utc=True)
    df = df[df["type"] == "earthquake"]
    df = df.dropna(subset=["time", "latitude", "longitude", "depth", "mag"])
    # Beberapa kejadian lokasinya direvisi USGS sampai keluar kotak (mis. lintang 35).
    df = df[df.latitude.between(config.MIN_LAT, config.MAX_LAT)
            & df.longitude.between(config.MIN_LON, config.MAX_LON)]
    df = df[df.mag >= config.MIN_MAG_UNDUH]
    df = df.sort_values("time").reset_index(drop=True)
    # Kolom yang SENGAJA dibuang: nst, gap, dmin, rms (kualitas jaringan = penanda era),
    # updated, status (revisi pasca-kejadian), place (duplikat lokasi).
    df = df[["id", "time", "latitude", "longitude", "depth", "mag", "magType"]].rename(columns={
        "time": "waktu", "latitude": "lintang", "longitude": "bujur",
        "depth": "kedalaman", "magType": "tipe_mag"})
    df["tipe_mag"] = df["tipe_mag"].str.lower()
    print(f"Katalog: {n_awal} baris mentah -> {len(df)} baris bersih "
          f"({df.waktu.min():%Y-%m-%d} s.d. {df.waktu.max():%Y-%m-%d})")
    return df


# ============================================================ 2. EDA
def eda(df):
    """Tabel & grafik yang membenarkan pilihan di config.py."""
    out = config.HASIL_DIR
    out.mkdir(parents=True, exist_ok=True)
    d = df.copy()
    d["tahun"] = d.waktu.dt.year
    d["era"] = pd.cut(d.tahun, [1972, 1989, 1999, 2009, 2019, 2100],
                      labels=["1973-1989", "1990-1999", "2000-2009", "2010-2019", "2020-2026"])

    d.groupby("tahun").size().rename("jumlah").to_csv(out / "eda_jumlah_per_tahun.csv")
    pd.crosstab(d.era, d.tipe_mag).to_csv(out / "eda_tipe_mag_per_era_semua.csv")
    besar = d[d.mag >= config.MAG_UTAMA_MIN]
    pd.crosstab(besar.era, besar.tipe_mag).to_csv(out / "eda_tipe_mag_per_era_M5.5.csv")

    # Gutenberg-Richter per era: puncak histogram ~ batas kelengkapan (Mc).
    gr = d.assign(m=d.mag.round(1)).groupby(["era", "m"], observed=True).size().unstack(0).fillna(0)
    gr.to_csv(out / "eda_histogram_magnitudo_per_era.csv")
    mc = gr.loc[4.5:6.0].idxmax().rename("puncak_histogram (perkiraan Mc)")
    mc.to_csv(out / "eda_perkiraan_mc_per_era.csv")
    print("Perkiraan batas kelengkapan (puncak histogram) per era:")
    print(mc.to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        d.groupby("tahun").size().plot(ax=ax[0], color="#2a6f97")
        ax[0].axvline(config.TAHUN_MULAI, ls="--", c="gray")
        ax[0].set_title("Jumlah gempa M>=4,5 per tahun")
        ax[0].set_xlabel("tahun")
        for era in gr.columns:
            s = gr[era]
            ax[1].semilogy(s.index, s.values, marker=".", label=str(era))
        ax[1].set_title("Histogram magnitudo per era (skala log)")
        ax[1].set_xlabel("magnitudo")
        ax[1].set_xlim(4.4, 7.5)
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "eda_katalog.png", dpi=130)
        plt.close(fig)
    except ImportError:
        print("matplotlib tidak ada, grafik EDA dilewati")


# ============================================================ 3. gempa utama kausal
def tandai_gempa_utama(df):
    """
    Gempa M>=5,5 disebut gempa utama kalau TIDAK berada di jendela susulan
    (Gardner-Knopoff waktu, radius_zona_susulan_km jarak) milik gempa SEBELUMNYA
    yang magnitudonya >= dirinya.

    Kenapa hanya melihat ke belakang? Declustering klasik juga membuang "foreshock"
    (gempa yang nanti disusul gempa lebih besar). Tapi itu memakai informasi masa depan:
    saat jam ke-24 kita belum tahu apakah gempa ini foreshock. Membuang foreshock =
    membuang kasus positif paling penting = kebocoran lewat seleksi sampel.
    """
    besar = df[df.mag >= config.MAG_UTAMA_MIN].copy()
    t = ke_hari(besar.waktu)  # hari
    lat, lon, m = besar.lintang.values, besar.bujur.values, besar.mag.values
    T = gk_waktu_hari(m)
    R = radius_zona_susulan_km(m)
    utama = np.ones(len(besar), dtype=bool)
    induk = np.full(len(besar), -1)
    for i in range(len(besar)):
        j = np.arange(i)                        # semua gempa besar sebelumnya
        j = j[(t[i] - t[j] <= T[j]) & (m[j] >= m[i])]
        if len(j) == 0:
            continue
        dekat = haversine_km(lat[i], lon[i], lat[j], lon[j]) <= R[j]
        if dekat.any():
            utama[i] = False
            induk[i] = j[dekat][-1]
    besar["is_utama"] = utama
    return besar, t


def kelompokkan_rangkaian(utama_df):
    """
    Dua gempa utama dianggap satu 'rangkaian' kalau yang belakangan jatuh di jendela
    waktu GK dan radius (yang terbesar dari keduanya) gempa sebelumnya.
    Contoh: M5,6 lalu 3 hari kemudian M7,0 di dekatnya -> keduanya gempa utama
    (yang kedua lebih besar), tapi satu rangkaian. Tanpa grup ini, keduanya bisa
    terpisah ke train dan test di split acak / fold CV -> kebocoran.
    Diimplementasikan dengan union-find sederhana.
    """
    t = ke_hari(utama_df.waktu)
    lat, lon, m = utama_df.lintang.values, utama_df.bujur.values, utama_df.mag.values
    T, R = gk_waktu_hari(m), radius_zona_susulan_km(m)
    parent = list(range(len(utama_df)))

    def akar(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(utama_df)):
        j = np.arange(i)
        j = j[t[i] - t[j] <= T[j]]
        if len(j) == 0:
            continue
        d = haversine_km(lat[i], lon[i], lat[j], lon[j])
        for jj in j[d <= np.maximum(R[j], R[i])]:
            parent[akar(i)] = akar(jj)
    akar_semua = [akar(i) for i in range(len(utama_df))]
    # beri nomor rapi 0..k-1 sesuai urutan waktu
    peta = {a: k for k, a in enumerate(dict.fromkeys(akar_semua))}
    return np.array([peta[a] for a in akar_semua])


# ============================================================ 4. wilayah
def wilayah(lat, lon):
    """Pembagian kasar untuk uji tahan satu wilayah dan analisis galat. [ASUMSI batas]"""
    if lon < 105.5:
        return "Sumatra-Andaman"
    if lon >= 132.0:
        return "Papua-PNG"
    if lon < 115.0:
        return "Jawa-Bali"            # termasuk sedikit gempa Laut Jawa/Kalimantan
    if lat < -5.0:
        return "NusaTenggara-Banda"
    if lat >= 3.0:
        return "Mindanao-Talaud"
    return "Sulawesi-Maluku"


# ============================================================ 5. fitur & label
def hitung_fitur_label(df, utama, buang_tersensor=True):
    tk = ke_hari(df.waktu)
    lat_k, lon_k, mag_k = df.lintang.values, df.bujur.values, df.mag.values
    id_k = df.id.values
    akhir_katalog = tk.max()
    baris = []
    for _, g in utama.iterrows():
        t0 = ke_hari(g.waktu)
        if buang_tersensor and t0 + config.JENDELA_LABEL_AKHIR_HARI > akhir_katalog:
            continue  # jendela label belum lengkap (tersensor), tidak bisa dipakai
        r = float(radius_zona_susulan_km(g.mag))

        # potong katalog ke rentang waktu yang relevan saja (cepat via searchsorted)
        i0 = np.searchsorted(tk, t0 - 3650.0)
        i1 = np.searchsorted(tk, t0 + config.JENDELA_LABEL_AKHIR_HARI, side="right")
        sl = slice(i0, i1)
        dt = tk[sl] - t0
        dist = haversine_km(g.lintang, g.bujur, lat_k[sl], lon_k[sl])
        mg = mag_k[sl]
        bukan_diri = id_k[sl] != g.id

        # ---- B. aktivitas 24 jam pertama (radius zona susulan)
        zona = (dist <= r) & bukan_diri
        f24 = zona & (dt > 0) & (dt <= config.JENDELA_FITUR_HARI) & (mg >= config.MAG_SUSULAN_FITUR_MIN)
        f6 = f24 & (dt <= 0.25)
        n24, n6 = int(f24.sum()), int(f6.sum())
        mag_maks_24 = float(mg[f24].max()) if n24 else config.MAG_SUSULAN_FITUR_MIN - 0.1
        sebaran = float(np.percentile(dist[f24], 90)) if n24 >= 2 else 0.0

        # ---- label (jam 24 s.d. hari ke-8); TIDAK ikut fitur
        fl = zona & (dt > config.JENDELA_LABEL_AWAL_HARI) & (dt <= config.JENDELA_LABEL_AKHIR_HARI)
        mag_maks_label = float(mg[fl].max()) if fl.any() else np.nan

        # ---- KHUSUS DEMO KEBOCORAN: fitur yang sengaja memakai data masa depan (hari 0-8).
        # Tidak pernah dipakai di model sungguhan; hanya di eksperimen "salah_fitur_bocor".
        bocor_8h = int((zona & (dt > 0) & (dt <= config.JENDELA_LABEL_AKHIR_HARI)
                        & (mg >= config.MAG_SUSULAN_FITUR_MIN)).sum())

        # ---- C. sejarah wilayah (radius tetap 100 km, M>=5,0, sebelum t0)
        sej = (dist <= config.RADIUS_SEJARAH_KM) & (dt < 0) & bukan_diri & (mg >= config.MAG_SEJARAH_MIN)
        s1 = sej & (dt >= -365.25)
        s30 = sej & (dt >= -30)
        hari_sejak = float(-dt[sej].max()) if sej.any() else 3650.0

        baris.append(dict(
            id_gempa=g.id, waktu=g.waktu, tahun=g.waktu.year,
            id_rangkaian=g.id_rangkaian, wilayah=wilayah(g.lintang, g.bujur),
            radius_km=r,
            # A. ciri gempa utama
            mag_utama=g.mag, kedalaman=g.kedalaman,
            dangkal=int(g.kedalaman < 70),
            kedalaman_tetap=int(g.kedalaman in (10.0, 33.0, 35.0)),
            lintang=g.lintang, bujur=g.bujur,
            tipe_mag_mw=int(str(g.tipe_mag).startswith("mw")),
            # B. 24 jam pertama
            jumlah_susulan_6j=n6, jumlah_susulan_24j=n24,
            rasio_6j_24j=n6 / n24 if n24 else 0.0,
            mag_susulan_maks_24j=mag_maks_24,
            selisih_mag_24j=g.mag - mag_maks_24,
            sebaran_susulan_km=sebaran,
            # C. sejarah wilayah
            jml_gempa_30hari=int(s30.sum()), jml_gempa_1thn=int(s1.sum()), jml_gempa_10thn=int(sej.sum()),
            mag_maks_10thn=float(mg[sej].max()) if sej.any() else config.MAG_SEJARAH_MIN - 0.1,
            hari_sejak_M5_terakhir=min(hari_sejak, 3650.0),
            bocor_jumlah_susulan_8hari=bocor_8h,
            # info label (BUKAN fitur)
            info_mag_maks_label=mag_maks_label,
            y_m5=int(mag_maks_label >= 5.0) if fl.any() else 0,
            y_m6=int(mag_maks_label >= 6.0) if fl.any() else 0,
            y_bath=int(mag_maks_label >= g.mag - 1.0) if fl.any() else 0,
        ))
    return pd.DataFrame(baris)


def validasi_dataset(data):
    """[v2] Pemeriksaan wajib sebelum dataset disimpan. Gagal = berhenti, bukan diam-diam lanjut."""
    kolom_wajib_lengkap = [c for c in data.columns if c not in ("info_mag_maks_label",)]
    kosong = data[kolom_wajib_lengkap].isna().sum()
    assert kosong.sum() == 0, f"Ada nilai kosong: {kosong[kosong > 0].to_dict()}"
    assert data.id_gempa.is_unique, "id gempa utama ganda"
    assert (data.mag_utama >= config.MAG_UTAMA_MIN).all()
    assert (data.tahun >= config.TAHUN_MULAI).all()
    assert config.JENDELA_FITUR_HARI <= config.JENDELA_LABEL_AWAL_HARI, "jendela fitur & label beririsan"
    # tiap rangkaian hanya boleh ada di satu split? Tidak wajib (split per waktu), tapi dilaporkan.
    lintas = data.groupby("id_rangkaian").split.nunique()
    print(f"Validasi dataset OK. Rangkaian yang melintasi batas split: {(lintas > 1).sum()}")


def split_waktu(tahun):
    return np.where(tahun <= config.TAHUN_AKHIR_LATIH, "latih",
                    np.where(tahun <= config.TAHUN_AKHIR_VALIDASI, "validasi", "test"))


def main():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = muat_katalog()
    df.to_csv(config.KATALOG_FILE, index=False)
    eda(df)

    besar, _ = tandai_gempa_utama(df)
    utama = besar[besar.is_utama].copy()
    utama["id_rangkaian"] = kelompokkan_rangkaian(utama)
    print(f"Gempa M>={config.MAG_UTAMA_MIN}: {len(besar)}, lolos sebagai gempa utama: {len(utama)} "
          f"(dibuang karena di jendela gempa lebih besar sebelumnya: {(~besar.is_utama).sum()})")
    utama = utama[utama.waktu.dt.year >= config.TAHUN_MULAI]

    data = hitung_fitur_label(df, utama)
    data["split"] = split_waktu(data.tahun)
    validasi_dataset(data)
    data.to_csv(config.DATASET_FILE, index=False)

    # ---- ringkasan proporsi label: dasar pemilihan label utama (Track A = kasus langka)
    ring = data.groupby("split")[list(config.LABELS)].agg(["sum", "mean"])
    ring.loc["SEMUA"] = data[list(config.LABELS)].agg(["sum", "mean"]).T.stack()
    jumlah = data.groupby("split").agg(n_gempa_utama=("id_gempa", "size"),
                                       n_rangkaian=("id_rangkaian", "nunique"),
                                       tahun_min=("tahun", "min"), tahun_max=("tahun", "max"))
    ring.to_csv(config.HASIL_DIR / "proporsi_label.csv")
    jumlah.to_csv(config.HASIL_DIR / "jumlah_per_split.csv")
    data.groupby("tahun")[list(config.LABELS)].agg(["size", "sum"]).to_csv(
        config.HASIL_DIR / "label_per_tahun.csv")
    print(f"\nDataset: {len(data)} gempa utama, {data.id_rangkaian.nunique()} rangkaian")
    print(jumlah.to_string())
    print("\nProporsi label (sum = jumlah positif, mean = proporsi):")
    print(ring.round(3).to_string())
    print(f"\nLabel utama di config: {config.LABEL_UTAMA}")
    meta = dict(n_katalog=len(df), n_gempa_utama=len(data),
                n_rangkaian=int(data.id_rangkaian.nunique()),
                proporsi={k: float(data[k].mean()) for k in config.LABELS})
    (config.HASIL_DIR / "ringkasan_dataset.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
