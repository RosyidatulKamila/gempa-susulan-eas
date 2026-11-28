"""
Metrik, interval kepercayaan, dan uji statistik.

Kenapa bootstrap PER RANGKAIAN? Gempa utama dalam satu rangkaian saling bergantung.
Kalau di-resample per baris, kita pura-pura punya lebih banyak informasi independen
daripada sebenarnya, sehingga interval jadi terlalu sempit.
"""
import math

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

EPS = 1e-6


def recall_at_k(y, p, fraksi=0.10):
    """
    Dari k = fraksi x n gempa utama dengan skor tertinggi, berapa persen semua positif tertangkap.

    Skor KEMBAR ditangani adil: kalau batas k jatuh di tengah sekelompok skor yang sama
    (sering terjadi pada RJ & LR-magnitudo, karena magnitudo dibulatkan 0,1), kelompok itu
    dihitung dengan nilai harapan (seolah diurutkan acak), bukan menurut urutan baris di file.
    Tanpa ini, skor baseline bisa berubah hanya karena urutan data.
    """
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.sum() == 0:
        return np.nan
    k = max(1, int(math.ceil(fraksi * len(y))))
    batas = np.sort(p)[::-1][k - 1]
    di_atas = p > batas
    kembar = p == batas
    sisa = k - di_atas.sum()
    tertangkap = y[di_atas].sum() + sisa * y[kembar].mean()
    return tertangkap / y.sum()


def holm(p_values):
    """Koreksi Holm-Bonferroni untuk banyak uji sekaligus (mengontrol family-wise error)."""
    p = np.asarray(p_values, dtype=float)
    urut = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    maks = 0.0
    for r, i in enumerate(urut):
        maks = max(maks, (m - r) * p[i])
        adj[i] = min(1.0, maks)
    return adj


def ece(y, p, n_bin=10):
    """Expected calibration error dengan bin berisi jumlah sampel sama (kuantil)."""
    y, p = np.asarray(y), np.asarray(p)
    urut = np.argsort(p)
    total = 0.0
    for idx in np.array_split(urut, n_bin):
        if len(idx):
            total += len(idx) * abs(y[idx].mean() - p[idx].mean())
    return total / len(y)


def semua_metrik(y, p, fraksi_k=0.10):
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return dict(
        pr_auc=average_precision_score(y, p) if y.sum() > 0 else np.nan,
        brier=brier_score_loss(y, p),
        log_loss=log_loss(y, p, labels=[0, 1]),
        recall_at_k=recall_at_k(y, p, fraksi_k),
        ece=ece(y, p),
    )


def _indeks_bootstrap(groups, n_boot, seed):
    """Hasilkan indeks baris untuk tiap resample: ambil GRUP dengan pengembalian."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    unik, inv = np.unique(groups, return_inverse=True)
    anggota = [np.flatnonzero(inv == g) for g in range(len(unik))]
    for _ in range(n_boot):
        pilih = rng.integers(0, len(unik), len(unik))
        yield np.concatenate([anggota[g] for g in pilih])


def bootstrap_ci(y, p, groups, n_boot=1000, seed=42, alpha=0.05):
    """Interval persentil 95% untuk tiap metrik."""
    y, p = np.asarray(y), np.asarray(p)
    sampel = {k: [] for k in semua_metrik(y, p)}
    for idx in _indeks_bootstrap(groups, n_boot, seed):
        if y[idx].sum() == 0:
            continue  # PR-AUC tidak terdefinisi tanpa positif
        for k, v in semua_metrik(y[idx], p[idx]).items():
            sampel[k].append(v)
    return {k: (np.nanpercentile(v, 100 * alpha / 2), np.nanpercentile(v, 100 * (1 - alpha / 2)))
            for k, v in sampel.items()}


def paired_bootstrap(y, p_a, p_b, groups, n_boot=1000, seed=42):
    """
    Selisih metrik A - B pada resample yang SAMA (berpasangan).
    p-value dua sisi ~ 2 x proporsi resample di sisi berlawanan dari nol.
    Untuk brier & log_loss: selisih negatif = A lebih baik. Untuk pr_auc: positif = A lebih baik.
    """
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    hasil = {}
    selisih = {"pr_auc": [], "brier": [], "log_loss": []}
    for idx in _indeks_bootstrap(groups, n_boot, seed):
        if y[idx].sum() == 0:
            continue
        ma, mb = semua_metrik(y[idx], p_a[idx]), semua_metrik(y[idx], p_b[idx])
        for k in selisih:
            selisih[k].append(ma[k] - mb[k])
    ma, mb = semua_metrik(y, p_a), semua_metrik(y, p_b)
    for k, v in selisih.items():
        v = np.asarray(v)
        p_val = min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))
        hasil[k] = dict(selisih=ma[k] - mb[k], ci_bawah=np.percentile(v, 2.5),
                        ci_atas=np.percentile(v, 97.5), p_value=p_val)
    return hasil


def mcnemar(y, pred_a, pred_b):
    """Uji McNemar eksak untuk keputusan biner (benar/salah) dua model pada data yang sama."""
    y, pred_a, pred_b = map(np.asarray, (y, pred_a, pred_b))
    benar_a, benar_b = pred_a == y, pred_b == y
    n01 = int((benar_a & ~benar_b).sum())   # A benar, B salah
    n10 = int((~benar_a & benar_b).sum())   # A salah, B benar
    if n01 + n10 == 0:
        return dict(a_benar_b_salah=0, a_salah_b_benar=0, p_value=1.0)
    return dict(a_benar_b_salah=n01, a_salah_b_benar=n10,
                p_value=binomtest(n01, n01 + n10, 0.5).pvalue)


def kurva_reliabilitas(y, p, n_bin=8):
    """Titik untuk reliability diagram (bin kuantil): rata-rata prediksi vs frekuensi nyata."""
    y, p = np.asarray(y), np.asarray(p)
    urut = np.argsort(p)
    titik = [(p[i].mean(), y[i].mean(), len(i)) for i in np.array_split(urut, n_bin) if len(i)]
    return np.array(titik)
