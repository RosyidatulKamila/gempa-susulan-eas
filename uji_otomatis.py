"""
[v2] Uji otomatis: memeriksa klaim-klaim penting proyek dengan kode, bukan dengan kata-kata.

Dijalankan oleh run_all.sh setelah build_dataset.py. Kalau satu uji gagal, alur berhenti.
Bisa juga dijalankan dengan pytest: `pytest uji_otomatis.py`.

Uji terpenting adalah `uji_tidak_ada_kebocoran_waktu`: katalog DIPOTONG tepat di jam ke-24
setelah gempa utama (semua kejadian sesudahnya dibuang), lalu fitur dihitung ulang.
Kalau ada satu fitur saja yang berubah, berarti fitur itu memakai data masa depan.

Pemakaian:
    python uji_otomatis.py
"""
import numpy as np
import pandas as pd

import config
from build_dataset import EPOCH, hitung_fitur_label, tandai_gempa_utama, kelompokkan_rangkaian
from evaluasi import bootstrap_ci, holm, recall_at_k
from seismologi import haversine_km, prob_reasenberg_jones, radius_zona_susulan_km

N_SAMPEL_KEBOCORAN = 120


def _muat():
    # parse waktu secara eksplisit: parse_dates bawaan di pandas 2.x bisa diam-diam gagal
    # (kolom tetap string) kalau sebagian baris tanpa pecahan detik
    data = pd.read_csv(config.DATASET_FILE)
    katalog = pd.read_csv(config.KATALOG_FILE)
    for d in (data, katalog):
        d["waktu"] = pd.to_datetime(d["waktu"], format="ISO8601", utc=True)
    return data, katalog


def uji_tidak_ada_kebocoran_waktu():
    from train_eval import SEMUA_FITUR
    data, katalog = _muat()
    rng = np.random.default_rng(config.SEED)
    # sampel: semua gempa utama dengan susulan 24 jam (paling berisiko bocor) + sampel acak
    ramai = data[data.jumlah_susulan_24j > 0]
    sampel = pd.concat([ramai.sample(min(len(ramai), N_SAMPEL_KEBOCORAN // 2), random_state=config.SEED),
                        data.sample(N_SAMPEL_KEBOCORAN // 2, random_state=config.SEED)]).drop_duplicates("id_gempa")
    utama = katalog[katalog.id.isin(sampel.id_gempa)].copy()
    utama = utama.merge(sampel[["id_gempa", "id_rangkaian"]], left_on="id", right_on="id_gempa")
    salah = []
    for _, g in utama.iterrows():
        potong = katalog[katalog.waktu <= g.waktu + pd.Timedelta(days=config.JENDELA_FITUR_HARI)]
        ulang = hitung_fitur_label(potong.reset_index(drop=True), g.to_frame().T, buang_tersensor=False)
        asli = sampel.set_index("id_gempa").loc[g.id, SEMUA_FITUR]
        baru = ulang.set_index("id_gempa").loc[g.id, SEMUA_FITUR]
        beda = [f for f in SEMUA_FITUR if not np.isclose(float(asli[f]), float(baru[f]), atol=1e-6)]
        if beda:
            salah.append((g.id, beda))
    assert not salah, f"Fitur berubah setelah katalog dipotong di jam ke-24 (BOCOR): {salah[:5]}"
    return f"{len(utama)} gempa utama dicek, semua {len(SEMUA_FITUR)} fitur identik setelah katalog dipotong di jam ke-24"


def uji_kolom_terlarang_bukan_fitur():
    from train_eval import SEMUA_FITUR
    terlarang = [f for f in SEMUA_FITUR if f.startswith(("y_", "info_", "bocor_")) or f in
                 ("nst", "gap", "dmin", "rms", "updated", "status", "tahun", "waktu", "split", "id_rangkaian")]
    assert not terlarang, f"Kolom terlarang masuk fitur: {terlarang}"
    return f"{len(SEMUA_FITUR)} fitur, tidak ada label/info/bocor/kolom jaringan/kolom waktu"


def uji_split_waktu_dan_jendela_label():
    data, _ = _muat()
    urutan = {"latih": 0, "validasi": 1, "test": 2}
    s = data.sort_values("waktu").split.map(urutan).to_numpy()
    assert (np.diff(s) >= 0).all(), "split tidak berurutan waktu"
    # jendela label (sampai hari ke-8) tidak boleh menyeberang ke periode split berikutnya
    for nama, akhir in [("latih", config.TAHUN_AKHIR_LATIH), ("validasi", config.TAHUN_AKHIR_VALIDASI)]:
        batas = pd.Timestamp(f"{akhir + 1}-01-01", tz="UTC")
        d = data[data.split == nama]
        nyebrang = d[d.waktu + pd.Timedelta(days=config.JENDELA_LABEL_AKHIR_HARI) > batas]
        assert nyebrang.empty, f"jendela label {nama} menyeberang ke split berikutnya: {nyebrang.id_gempa.tolist()}"
    return "split berurutan waktu; tidak ada jendela label yang menyeberang batas split"


def uji_gempa_utama_kausal():
    """Gempa utama tidak boleh berubah status kalau katalog sesudahnya dibuang."""
    _, katalog = _muat()
    batas = pd.Timestamp("2005-01-01", tz="UTC")
    besar_penuh, _ = tandai_gempa_utama(katalog)
    besar_potong, _ = tandai_gempa_utama(katalog[katalog.waktu < batas])
    a = besar_penuh[besar_penuh.waktu < batas].set_index("id").is_utama
    b = besar_potong.set_index("id").is_utama
    assert a.equals(b.loc[a.index]), "status gempa utama bergantung pada data masa depan"
    return f"status {len(a)} gempa M>=5,5 sebelum 2005 identik dengan/tanpa katalog sesudahnya"


def uji_rumus_rj():
    # angka contoh di rangkuman desain: M5,5 -> ~2,5%; M6,2 -> ~12%; M7,0 -> ~55%
    g = config.RJ_GENERIK
    p = prob_reasenberg_jones(np.array([5.5, 6.2, 7.0]), 5.0, g["a"], g["b"], g["c"], g["p"], 1.0, 8.0)
    assert np.allclose(p, [0.025, 0.12, 0.55], atol=0.01), p
    return "RJ generik: " + ", ".join(f"M{m}->{x:.1%}" for m, x in zip([5.5, 6.2, 7.0], p))


def uji_geometri():
    d = haversine_km(0, 100, 0, 101)          # 1 derajat di ekuator ~ 111,2 km
    assert abs(d - 111.19) < 0.5, d
    r = radius_zona_susulan_km(np.array([5.5, 9.1]))
    assert 40 < r[0] < 55 and 700 < r[1] < 1000, r
    return f"haversine 1 derajat = {d:.1f} km; radius M5,5 = {r[0]:.0f} km, M9,1 = {r[1]:.0f} km"


def uji_metrik():
    assert recall_at_k([1, 0, 0, 1, 0, 0, 0, 0, 0, 0], [0.5] * 10, 0.1) == 0.1   # skor kembar -> nilai harapan
    assert recall_at_k([1, 0, 0, 0], [0.9, 0.1, 0.2, 0.3], 0.25) == 1.0
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    y = np.array([0, 1] * 20)
    p = np.linspace(0.1, 0.9, 40)
    a = bootstrap_ci(y, p, np.arange(40) // 2, 50, seed=1)
    b = bootstrap_ci(y, p, np.arange(40) // 2, 50, seed=1)
    assert a == b, "bootstrap tidak deterministik"
    return "recall@k menangani skor kembar; Holm benar; bootstrap deterministik"


def uji_rangkaian():
    data, _ = _muat()
    assert data.id_rangkaian.nunique() <= len(data)
    # dua gempa utama < 8 hari dan < radius satu sama lain WAJIB satu rangkaian
    d = data.sort_values("waktu").reset_index(drop=True)
    t = ((d.waktu - EPOCH) / pd.Timedelta(days=1)).to_numpy()
    for i in range(len(d)):
        j = np.arange(i + 1, len(d))
        j = j[t[j] - t[i] <= config.JENDELA_LABEL_AKHIR_HARI]
        if len(j):
            dist = haversine_km(d.lintang[i], d.bujur[i], d.lintang[j], d.bujur[j])
            dekat = j[dist <= np.maximum(d.radius_km[i], d.radius_km[j])]
            assert (d.id_rangkaian[dekat] == d.id_rangkaian[i]).all(), (d.id_gempa[i], d.id_gempa[dekat].tolist())
    return "gempa utama yang saling berdekatan (<=8 hari, <=radius) selalu satu rangkaian"


UJI = [uji_kolom_terlarang_bukan_fitur, uji_split_waktu_dan_jendela_label, uji_tidak_ada_kebocoran_waktu,
       uji_gempa_utama_kausal, uji_rangkaian, uji_rumus_rj, uji_geometri, uji_metrik]


def main():
    gagal = 0
    for u in UJI:
        try:
            print(f"[LULUS] {u.__name__}: {u()}")
        except AssertionError as e:
            gagal += 1
            print(f"[GAGAL] {u.__name__}: {e}")
    print(f"\n{len(UJI) - gagal}/{len(UJI)} uji lulus")
    if gagal:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
