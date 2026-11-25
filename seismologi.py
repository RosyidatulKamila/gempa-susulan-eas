"""
Rumus-rumus seismologi yang dipakai di build_dataset.py dan train_eval.py.
Sengaja dibuat kecil dan bisa dibaca baris per baris.
"""
import numpy as np

R_BUMI_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Jarak lingkaran besar (km) antara titik (lat1, lon1) dan (lat2, lon2). Bisa vektor."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R_BUMI_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# ------------------------------------------------------------------ jendela declustering
def gk_waktu_hari(m):
    """Jendela waktu Gardner & Knopoff (1974), dalam hari."""
    m = np.asarray(m, dtype=float)
    return np.where(m >= 6.5, 10 ** (0.032 * m + 2.7389), 10 ** (0.5409 * m - 0.547))


def gk_jarak_km(m):
    """Jendela jarak Gardner & Knopoff (1974), dalam km."""
    m = np.asarray(m, dtype=float)
    return 10 ** (0.1238 * m + 0.983)


def panjang_ruptur_km(m):
    """Panjang ruptur bawah permukaan, Wells & Coppersmith (1994), semua jenis sesar."""
    m = np.asarray(m, dtype=float)
    return 10 ** (-2.44 + 0.59 * m)


def radius_zona_susulan_km(m):
    """
    Radius zona susulan yang bergantung magnitudo.

    Kenapa tidak 100 km tetap? Untuk M>=7,5 patahan bisa ratusan km
    (Aceh 2004 ~1.300 km), jadi susulan jatuh di luar 100 km. Sebaliknya untuk M5,5
    100 km terlalu lebar dan ikut menangkap gempa yang tidak berhubungan.

    Jendela jarak GK saja juga kurang: untuk M9 hanya ~130 km. Jadi kami ambil
    yang lebih besar dari GK (dominan di M<7,5) dan panjang ruptur Wells-Coppersmith
    (dominan di M besar). Radius dari episenter = panjang ruptur, supaya ruptur
    satu arah (unilateral) tetap tercakup.
    """
    return np.maximum(gk_jarak_km(m), panjang_ruptur_km(m))


# ------------------------------------------------------------------ Reasenberg-Jones
def omori_integral(t1, t2, c, p):
    """Integral (t + c)^(-p) dt dari t1 ke t2 (hari)."""
    if abs(p - 1.0) < 1e-9:
        return np.log((t2 + c) / (t1 + c))
    return ((t2 + c) ** (1 - p) - (t1 + c) ** (1 - p)) / (1 - p)


def prob_reasenberg_jones(mag_utama, mag_target, a, b, c, p, t1=1.0, t2=8.0):
    """
    Peluang minimal satu susulan M>=mag_target di antara hari t1 dan t2.

    Laju susulan (Reasenberg & Jones, 1989):
        R(t, M) = 10^(a + b (M_utama - M)) * (t + c)^(-p)
    Jumlah harapan N = integral R dari t1 ke t2.
    Karena jumlah kejadian dianggap Poisson, P(minimal satu) = 1 - exp(-N).
    """
    mag_utama = np.asarray(mag_utama, dtype=float)
    mag_target = np.asarray(mag_target, dtype=float)
    n = 10 ** (a + b * (mag_utama - mag_target)) * omori_integral(t1, t2, c, p)
    return 1 - np.exp(-n)
