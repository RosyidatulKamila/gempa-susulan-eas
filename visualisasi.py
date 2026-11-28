"""
Langkah 4: semua grafik untuk laporan & presentasi, dibuat dari file di hasil/.

Skrip ini HANYA membaca hasil yang sudah ada (tidak melatih model apa pun),
jadi aman dijalankan berkali-kali dan tidak bisa membocorkan test.

Pemakaian:
    python visualisasi.py        # menulis hasil/gambar/fig01_... sampai fig12_...
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

import config
from evaluasi import bootstrap_ci, kurva_reliabilitas, semua_metrik

H = config.HASIL_DIR
G = H / "gambar"

# Warna mengikuti MODEL (bukan urutan), supaya satu model selalu berwarna sama di semua gambar.
WARNA = {"rf": "#257de0", "rj_kalibrasi": "#f47230", "rj_generik": "#00b894", "lr_mag": "#f2a600",
         "lr": "#6a4ce2", "lgbm": "#008a17", "lr+rj": "#ee7fac", "proporsi": "#9a9a9a"}
NAMA = {"rf": "Random Forest", "rj_kalibrasi": "RJ dikalibrasi", "rj_generik": "RJ generik",
        "lr_mag": "LR magnitudo saja", "lr": "Logistic Regression", "lgbm": "LightGBM",
        "lr+rj": "LR + prob. RJ", "proporsi": "Proporsi (tebak rata-rata)"}
METRIK = [("pr_auc", "PR-AUC", "lebih tinggi = lebih baik"),
          ("brier", "Brier score", "lebih rendah = lebih baik"),
          ("log_loss", "Log loss", "lebih rendah = lebih baik"),
          ("recall_at_k", "Recall@10%", "lebih tinggi = lebih baik")]
TEKS, TEKS2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEKS, "text.color": TEKS,
    "xtick.color": TEKS2, "ytick.color": TEKS2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def kunci(nama_kolom):
    """'rf+isotonik' / 'rf|kalibrasi_platt' -> 'rf' (untuk warna & nama)."""
    k = nama_kolom.split("|")[0]
    return k if k in WARNA else k.split("+")[0]


def label_model(nama_kolom):
    k = kunci(nama_kolom)
    tambahan = ""
    if "|kalibrasi_" in nama_kolom:
        tambahan = " (" + nama_kolom.split("|kalibrasi_")[1] + ")"
    elif "+" in nama_kolom and k != "lr+rj":
        tambahan = " + " + nama_kolom.split("+", 1)[1]
    return NAMA.get(k, k) + tambahan


def simpan(fig, nama):
    G.mkdir(parents=True, exist_ok=True)
    fig.savefig(G / nama)
    plt.close(fig)
    print("  ", G / nama)


# ------------------------------------------------------------------ data & label
def fig_label_per_tahun(data):
    lab = config.LABEL_UTAMA
    t = data.groupby("tahun").agg(n=("id_gempa", "size"), pos=(lab, "sum"))
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar(t.index, t.n - t.pos, color="#c9d9ee", width=0.8, label="negatif", edgecolor="white", linewidth=1)
    ax.bar(t.index, t.pos, bottom=t.n - t.pos, color="#257de0", width=0.8, label="positif (ada susulan M≥5)",
           edgecolor="white", linewidth=1)
    for x0, x1, nm in [(1989.5, config.TAHUN_AKHIR_LATIH + 0.5, "LATIH"),
                       (config.TAHUN_AKHIR_LATIH + 0.5, config.TAHUN_AKHIR_VALIDASI + 0.5, "VALIDASI"),
                       (config.TAHUN_AKHIR_VALIDASI + 0.5, 2026.5, "TEST")]:
        ax.axvline(x0, color=TEKS2, lw=0.8, ls="--")
        ax.text((x0 + x1) / 2, t.n.max() * 1.05, nm, ha="center", color=TEKS2, fontsize=8)
    ax.set_ylim(0, t.n.max() * 1.15)
    ax.set_xlabel("tahun")
    ax.set_ylabel("jumlah gempa utama")
    ax.set_title(f"Gempa utama M≥5,5 per tahun dan label positif ({data[lab].mean() * 100:.1f}% positif)".replace(".", ","), loc="left")
    ax.legend(loc="upper left", fontsize=8)
    simpan(fig, "fig01_label_per_tahun.png")


def fig_peta(data):
    lab = config.LABEL_UTAMA
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for y, warna, nm, z in [(0, "#b8b8b8", "tanpa susulan besar", 1), (1, "#ec4647", "ada susulan M≥5", 2)]:
        d = data[data[lab] == y]
        ax.scatter(d.bujur, d.lintang, s=(d.mag_utama - 5) ** 2.5 * 12, c=warna, alpha=0.65,
                   edgecolors="white", linewidths=0.5, label=nm, zorder=z)
    # batas wilayah untuk uji tahan satu wilayah
    kw = dict(color=TEKS2, lw=0.8, ls=":")
    ax.axvline(105.5, **kw); ax.axvline(115, **kw); ax.axvline(132, **kw)
    ax.plot([115, 132], [-5, -5], **kw); ax.plot([115, 132], [3, 3], **kw)
    for x, y, t in [(98, 5.3, "Sumatra-\nAndaman"), (110, 5.3, "Jawa-Bali"), (123.5, -10.5, "NusaTenggara-Banda"),
                    (123.5, -1, "Sulawesi-Maluku"), (123.5, 5.3, "Mindanao-Talaud"), (137, 5.3, "Papua-PNG")]:
        ax.text(x, y, t, ha="center", va="center", fontsize=7, color=TEKS2)
    ax.set_xlim(config.MIN_LON, config.MAX_LON); ax.set_ylim(config.MIN_LAT, config.MAX_LAT)
    ax.set_aspect("equal")
    ax.set_xlabel("bujur"); ax.set_ylabel("lintang")
    ax.set_title(f"Lokasi {len(data):,} gempa utama {data.tahun.min()}–{data.tahun.max()} (ukuran = magnitudo) "
                 "dan batas wilayah".replace(",", "."), loc="left")
    ax.legend(loc="lower left", fontsize=8, markerscale=0.6)
    simpan(fig, "fig02_peta_gempa_utama.png")


# ------------------------------------------------------------------ perbandingan metrik + CI
def tabel_metrik_ci(pred, kolom, n_boot):
    baris = []
    for k in kolom:
        m = semua_metrik(pred.y, pred[k], config.RECALL_AT_K_FRAKSI)
        ci = bootstrap_ci(pred.y.to_numpy(), pred[k].to_numpy(), pred.id_rangkaian.to_numpy(), n_boot, config.SEED)
        baris.append(dict(model=k, **m, **{f"{mk}_lo": ci[mk][0] for mk in ci}, **{f"{mk}_hi": ci[mk][1] for mk in ci}))
    return pd.DataFrame(baris)


def fig_perbandingan(tab, judul, nama_file):
    fig, axes = plt.subplots(1, 4, figsize=(12, 0.42 * len(tab) + 1.6), sharey=True)
    tab = tab.iloc[::-1].reset_index(drop=True)          # model pertama di atas
    y = np.arange(len(tab))
    for ax, (mk, judul_m, arah) in zip(axes, METRIK):
        warna = [WARNA.get(kunci(m), "#888") for m in tab.model]
        lo, hi = tab[mk] - tab[f"{mk}_lo"], tab[f"{mk}_hi"] - tab[mk]
        ax.barh(y, tab[mk], color=warna, height=0.6, edgecolor="white", linewidth=1)
        ax.errorbar(tab[mk], y, xerr=[lo.clip(lower=0), hi.clip(lower=0)], fmt="none", ecolor=TEKS, elinewidth=0.9, capsize=2.5)
        span = tab[f"{mk}_hi"].max()
        for yi, v, h in zip(y, tab[mk], tab[f"{mk}_hi"]):
            ax.text(h + span * 0.03, yi, f"{v:.3f}", va="center", fontsize=7.5, color=TEKS)
        ax.set_xlim(0, span * 1.3)
        ax.set_title(f"{judul_m}\n({arah})", fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [label_model(m) for m in tab.model])
    fig.suptitle(judul, x=0.01, ha="left", fontsize=10.5)
    fig.text(0.01, -0.02, "Garis hitam = interval 95% bootstrap per rangkaian gempa (1.000 resample).",
             fontsize=7.5, color=TEKS2)
    fig.tight_layout()
    simpan(fig, nama_file)


def fig_validasi_vs_test(tab_v, tab_t):
    """Satu gambar yang paling penting untuk pembahasan: skor turun dari validasi ke test."""
    peta = {"rf+isotonik": "rf|kalibrasi_isotonik", "rj_kalibrasi": "rj_kalibrasi|-",
            "rj_generik": "rj_generik|-", "lr_mag": "lr_mag|-", "proporsi": "proporsi|-"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, (mk, judul_m, arah) in zip(axes, METRIK[:2]):
        for t_nm, v_nm in peta.items():
            if t_nm not in set(tab_t.model) or v_nm not in set(tab_v.model):
                continue
            a = tab_v.set_index("model").loc[v_nm, mk]
            b = tab_t.set_index("model").loc[t_nm, mk]
            w = WARNA[kunci(t_nm)]
            ax.plot([0, 1], [a, b], color=w, lw=2, marker="o", ms=7, markeredgecolor="white",
                    label=label_model(t_nm))
        ax.set_xticks([0, 1], [f"validasi\n{config.TAHUN_AKHIR_LATIH + 1}–{config.TAHUN_AKHIR_VALIDASI}",
                              f"test\n{config.TAHUN_AKHIR_VALIDASI + 1}–2026"])
        ax.set_xlim(-0.2, 1.2)
        ax.set_title(f"{judul_m} ({arah})", loc="left", fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Keunggulan ML di validasi menyusut di test (RJ & LR-magnitudo berimpit di PR-AUC)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    simpan(fig, "fig05_validasi_vs_test.png")


# ------------------------------------------------------------------ kurva PR & reliabilitas
def fig_kurva_pr(pred, kolom, judul, nama_file):
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for k in kolom:
        if kunci(k) == "proporsi":
            continue
        pr, rc, _ = precision_recall_curve(pred.y, pred[k])
        ap = semua_metrik(pred.y, pred[k])["pr_auc"]
        ax.step(rc, pr, where="post", color=WARNA[kunci(k)], lw=2, ls="--" if kunci(k).startswith("rj") else "-",
                label=f"{label_model(k)} (AP {ap:.2f})")
    ax.axhline(pred.y.mean(), color="#9a9a9a", ls="--", lw=1.2, label=f"tebak acak ({pred.y.mean():.2f})")
    ax.set_xlabel("recall (porsi positif yang tertangkap)")
    ax.set_ylabel("presisi (porsi alarm yang benar)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title(judul, loc="left", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")
    fig.text(0.01, -0.03, "RJ dan LR-magnitudo hanya memakai magnitudo, jadi urutannya sama dan kurvanya berimpit.",
             fontsize=7, color=TEKS2)
    simpan(fig, nama_file)


def fig_reliabilitas(pred, kolom, judul, nama_file):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(5.4, 5.6), height_ratios=[3, 1], sharex=True)
    ax.plot([0, 1], [0, 1], ls="--", c="#9a9a9a", lw=1, label="kalibrasi sempurna")
    vmax = 0
    kolom = [k for k in kolom if kunci(k) != "proporsi"]
    # kalau semua kurva dari model yang sama (beda kalibrasi), bedakan dengan gaya garis & penanda
    satu_model = len({kunci(k) for k in kolom}) == 1
    gaya = [("-", "o"), ("--", "s"), (":", "^")]
    for i, k in enumerate(kolom):
        ls, mk = gaya[i % 3] if satu_model else ("-", "o")
        kr = kurva_reliabilitas(pred.y.to_numpy(), pred[k].to_numpy(), n_bin=8)
        ax.plot(kr[:, 0], kr[:, 1], marker=mk, ms=6, lw=2, ls=ls, color=WARNA[kunci(k)],
                markeredgecolor="white", label=label_model(k))
        ax2.hist(pred[k], bins=np.linspace(0, 1, 26), histtype="step", lw=1.5, ls=ls, color=WARNA[kunci(k)])
        vmax = max(vmax, kr[:, :2].max())
    lim = min(1, vmax * 1.1)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_ylabel("frekuensi nyata positif")
    ax.set_title(judul, loc="left", fontsize=10)
    ax.legend(fontsize=7.5)
    ax.set_xlabel("peluang yang diprediksi (rata-rata per bin kuantil)")
    ax.tick_params(labelbottom=True)
    ax2.set_xlabel("peluang yang diprediksi (sebaran semua gempa)")
    ax2.set_ylabel("jumlah")
    ax2.set_yscale("log")
    fig.tight_layout()
    simpan(fig, nama_file)


def fig_confusion(pred, hasil_test, kolom):
    thr = hasil_test.set_index("model")["threshold"]
    kolom = [k for k in kolom if k in thr.index and kunci(k) != "proporsi"]
    fig, axes = plt.subplots(1, len(kolom), figsize=(3.0 * len(kolom), 3.0))
    for ax, k in zip(np.atleast_1d(axes), kolom):
        cm = confusion_matrix(pred.y, (pred[k] >= thr[k]).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.3)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > cm.max() * 0.6 else TEKS)
        ax.set_xticks([0, 1], ["prediksi 0", "prediksi 1"]); ax.set_yticks([0, 1], ["nyata 0", "nyata 1"])
        ax.grid(False)
        rec, pre = cm[1, 1] / max(1, cm[1].sum()), cm[1, 1] / max(1, cm[:, 1].sum())
        ax.set_title(f"{label_model(k)}\nthreshold {thr[k]:.2f} | recall {rec:.2f} | presisi {pre:.2f}", fontsize=8)
    fig.suptitle("Confusion matrix di TEST (threshold dipilih dari OOF latih+validasi, bukan dari test)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    simpan(fig, "fig08_confusion_matrix_test.png")


# ------------------------------------------------------------------ eksperimen pendukung
def fig_track_a():
    d = pd.read_csv(H / "track_a_penanganan_kelas.csv")
    d = d[d.cara_threshold == "threshold_diatur_oof"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    urut = ["tanpa", "class_weight", "smote"]
    x = np.arange(len(urut))
    for ax, (mk, judul) in zip(axes, [("pr_auc", "PR-AUC (↑)"), ("brier", "Brier (↓)"), ("recall", "Recall di threshold OOF (↑)")]):
        for i, (m, off) in enumerate([("lr", -0.18), ("lgbm", 0.18)]):
            v = d[d.model == m].set_index("penanganan").loc[urut, mk]
            ax.bar(x + off, v, width=0.34, color=WARNA[m], label=NAMA[m] if mk == "pr_auc" else None,
                   edgecolor="white", linewidth=1)
            for xi, vi in zip(x + off, v):
                ax.text(xi, vi, f"{vi:.2f}" if mk != "brier" else f"{vi:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, ["tanpa\npenanganan", "class_weight\n'balanced'", "SMOTE"])
        ax.set_title(judul, loc="left", fontsize=9)
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Track A (validasi): class weight & SMOTE merusak probabilitas (Brier naik) tanpa menaikkan PR-AUC",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    simpan(fig, "fig09_track_a_penanganan_kelas.png")


def fig_kebocoran():
    d = pd.read_csv(H / "demo_kebocoran.csv")
    def nama_pendek(sk):
        if sk.startswith("BENAR"):
            return "BENAR\nsplit waktu\n(validasi 2011–17)", "#257de0"
        if "baris 2011" in sk:
            return "SALAH: split acak\n(baris validasi\nyang sama)", "#f47230"
        if "acak" in sk:
            return "SALAH: split acak\n(semua 1990–2017)", "#f2a600"
        return "SALAH: fitur\nhari 0–8\n(validasi 2011–17)", "#ec4647"
    label, warna = zip(*[nama_pendek(sk) for sk in d.skenario])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (mk, judul) in zip(axes, [("pr_auc", "PR-AUC (↑)"), ("brier", "Brier (↓)")]):
        ax.bar(range(len(d)), d[mk], color=warna, width=0.6, edgecolor="white", linewidth=1)
        for i, v in enumerate(d[mk]):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(d)), label, fontsize=7.5)
        ax.set_title(judul, loc="left", fontsize=9)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Demo kebocoran (LightGBM, sengaja salah): fitur masa depan menaikkan skor palsu; split acak "
                 "hanya terlihat lebih baik karena dinilai di baris berbeda",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    simpan(fig, "fig10_demo_kebocoran.png")


def fig_wilayah():
    d = pd.read_csv(H / "uji_tahan_wilayah.csv")
    wil = [w for w in d.wilayah.unique() if w != "GABUNGAN"] + ["GABUNGAN"]
    x = np.arange(len(wil))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2))
    for ax, (mk, judul) in zip(axes, [("pr_auc", "PR-AUC (↑)"), ("brier", "Brier (↓)")]):
        for m, off, w, nm in [("model_akhir", -0.2, WARNA["rf"], "model akhir (RF + isotonik)"),
                              ("rj_kalibrasi", 0.2, WARNA["rj_kalibrasi"], NAMA["rj_kalibrasi"])]:
            v = d[d.model == m].set_index("wilayah").loc[wil, mk]
            ax.bar(x + off, v, width=0.38, color=w, label=nm, edgecolor="white", linewidth=1)
        n = d[d.model == "model_akhir"].set_index("wilayah").loc[wil]
        ax.set_xticks(x, [f"{w}\n(n={r.n}, pos={r.n_pos})" for w, r in n.iterrows()], fontsize=7.5)
        ax.set_title(judul, loc="left", fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=7.5)
    fig.suptitle("Uji tahan satu wilayah (latih di 5 wilayah, uji di wilayah ke-6; data 1990–2017)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    simpan(fig, "fig11_uji_tahan_wilayah.png")


def fig_importance():
    d = pd.read_csv(H / "importance_kelompok_fitur.csv")
    nama = {"A_ciri_gempa_utama": "A. Ciri gempa utama", "B_aktivitas_24jam": "B. Aktivitas 24 jam pertama",
            "C_sejarah_wilayah": "C. Sejarah wilayah"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.6), sharey=True)
    y = np.arange(len(d))[::-1]
    for ax, (mk, sd, judul) in zip(axes, [("kenaikan_log_loss", "sd_log_loss", "kenaikan log loss saat diacak"),
                                          ("penurunan_pr_auc", "sd_pr_auc", "penurunan PR-AUC saat diacak")]):
        ax.barh(y, d[mk], xerr=d[sd], color="#257de0", height=0.55, ecolor=TEKS, capsize=3)
        ax.axvline(0, color=TEKS2, lw=0.8)
        ax.set_title(judul, loc="left", fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [nama[k] for k in d.kelompok])
    fig.suptitle("Importance per kelompok fitur (permutasi satu kelompok sekaligus, validasi, 30 ulangan)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    simpan(fig, "fig12_importance_kelompok.png")


def main():
    print("Membuat grafik di", G)
    data = pd.read_csv(config.DATASET_FILE)
    pv, pt = pd.read_csv(H / "prediksi_validasi.csv"), pd.read_csv(H / "prediksi_test.csv")
    ht = pd.read_csv(H / "hasil_test.csv")
    n_boot = config.N_BOOTSTRAP

    fig_label_per_tahun(data)
    fig_peta(data)

    # validasi: baseline + 3 model (versi kalibrasi terbaik masing-masing menurut log loss)
    kol_v = ["proporsi|-", "rj_generik|-", "rj_kalibrasi|-", "lr_mag|-"]
    for m in ("lr", "rf", "lgbm"):
        kand = [c for c in pv.columns if c.startswith(f"{m}|kalibrasi_")]
        kol_v.append(min(kand, key=lambda c: semua_metrik(pv.y, pv[c])["log_loss"]))
    urut_v = kol_v[::-1]
    tab_v = tabel_metrik_ci(pv, urut_v, n_boot)
    tab_v.round(4).to_csv(H / "perbandingan_metrik_validasi.csv", index=False)
    fig_perbandingan(tab_v, f"Perbandingan metrik di VALIDASI {config.TAHUN_AKHIR_LATIH + 1}–{config.TAHUN_AKHIR_VALIDASI} "
                            f"({len(pv)} gempa utama, {int(pv.y.sum())} positif)",
                     "fig03_perbandingan_metrik_validasi.png")

    kol_t = [c for c in pt.columns if c not in ("id_gempa", "id_rangkaian", "y")]
    tab_t = tabel_metrik_ci(pt, kol_t, n_boot)
    tab_t.round(4).to_csv(H / "perbandingan_metrik_test.csv", index=False)
    fig_perbandingan(tab_t, f"Perbandingan metrik di TEST {config.TAHUN_AKHIR_VALIDASI + 1}–{data.tahun.max()} ({len(pt)} gempa utama, {int(pt.y.sum())} positif), "
                            "dibuka sekali", "fig04_perbandingan_metrik_test.png")
    fig_validasi_vs_test(tab_v, tab_t)

    utama = [c for c in kol_t if "+" in c][0]
    kol_kurva = [utama, "lr_mag", "rj_kalibrasi"]   # RJ generik berimpit persis dengan RJ dikalibrasi
    fig_kurva_pr(pt, kol_kurva, "Kurva presisi-recall, TEST", "fig06_kurva_pr_test.png")
    fig_kurva_pr(pv, urut_v[:3] + ["lr_mag|-", "rj_kalibrasi|-"], "Kurva presisi-recall, VALIDASI", "fig06b_kurva_pr_validasi.png")
    fig_reliabilitas(pt, [utama, "rj_kalibrasi", "rj_generik"], "Reliability diagram, TEST", "fig07_reliabilitas_test.png")
    m_akhir = utama.split("+")[0]
    fig_reliabilitas(pv, [c for c in pv.columns if c.startswith(f"{m_akhir}|kalibrasi_")],
                     f"Pengaruh kalibrasi pada {NAMA[m_akhir]}, VALIDASI", "fig07b_reliabilitas_kalibrasi_validasi.png")
    fig_confusion(pt, ht, [utama, "rj_kalibrasi", "lr_mag"])
    fig_track_a()
    fig_kebocoran()
    fig_wilayah()
    fig_importance()
    print("Selesai.")


if __name__ == "__main__":
    main()
