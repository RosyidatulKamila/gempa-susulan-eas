"""
Langkah 3: latih, evaluasi, dan catat SEMUA run.

Urutan eksperimen (nomor sama dengan kolom 'eksperimen' di runs/log_eksperimen.csv):
  E0  baseline: proporsi, LR magnitudo saja, Reasenberg-Jones generik, RJ dikalibrasi
  E1  tuning (Optuna, GroupKFold di data latih) + kalibrasi (tanpa / Platt / isotonik)
  E2  Track A: tanpa penanganan vs class_weight vs atur threshold vs SMOTE
  E3  LR + prob RJ sebagai fitur ("apakah ML bisa memperbaiki rumus?")
  E4  demo kebocoran yang SENGAJA salah: split acak, fitur masa depan
  E5  importance per kelompok fitur (permutasi kelompok, di validasi)
  E6  uji tahan satu wilayah (leave-one-region-out, data latih+validasi)
  E7  sensitivitas label (y_bath)
  E8  analisis galat (out-of-fold di latih+validasi)
  E9  FINAL: model dipilih OTOMATIS dari skor validasi, lalu test dibuka SEKALI

Pemakaian:
    python train_eval.py            # lengkap (±10-20 menit di Colab gratis)
    python train_eval.py --cepat    # uji asap: Optuna 5 percobaan, bootstrap 100
"""
import argparse
import json
import time
import traceback
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import config
from evaluasi import EPS, bootstrap_ci, holm, mcnemar, paired_bootstrap, semua_metrik
from seismologi import prob_reasenberg_jones

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================ fitur
FITUR_KELOMPOK = {
    "A_ciri_gempa_utama": ["mag_utama", "kedalaman", "dangkal", "kedalaman_tetap",
                           "lintang", "bujur", "tipe_mag_mw"],
    "B_aktivitas_24jam": ["jumlah_susulan_6j", "jumlah_susulan_24j", "rasio_6j_24j",
                          "mag_susulan_maks_24j", "selisih_mag_24j", "sebaran_susulan_km"],
    "C_sejarah_wilayah": ["jml_gempa_30hari", "jml_gempa_1thn", "jml_gempa_10thn",
                          "mag_maks_10thn", "hari_sejak_M5_terakhir"],
}
SEMUA_FITUR = [f for v in FITUR_KELOMPOK.values() for f in v]
# Kolom hitungan/jarak yang miring ke kanan: di-log1p untuk LR (pohon tidak perlu).
KOLOM_LOG = ["kedalaman", "jumlah_susulan_6j", "jumlah_susulan_24j", "sebaran_susulan_km",
             "jml_gempa_30hari", "jml_gempa_1thn", "jml_gempa_10thn", "hari_sejak_M5_terakhir"]
FITUR_BOCOR = "bocor_jumlah_susulan_8hari"   # hanya untuk demo E4
OUTPUT_TRAIN_EVAL = ["hasil_validasi.csv", "prediksi_validasi.csv", "track_a_penanganan_kelas.csv",
                     "demo_kebocoran.csv", "importance_kelompok_fitur.csv", "uji_tahan_wilayah.csv",
                     "sensitivitas_label.csv", "analisis_galat.csv", "kasus_positif_terlewat.csv",
                     "prediksi_test.csv", "hasil_test.csv", "uji_statistik_test.csv", "ringkasan_run.json"]


def mag_target(label, mag_utama):
    """Magnitudo ambang label, dipakai rumus RJ."""
    if label == "y_m5":
        return np.full(len(mag_utama), 5.0)
    if label == "y_m6":
        return np.full(len(mag_utama), 6.0)
    if label == "y_bath":
        return np.asarray(mag_utama) - 1.0
    raise ValueError(label)


# ============================================================ pencatat run
class Log:
    """Setiap run = satu baris di runs/log_eksperimen.csv (ditambahkan, tidak menimpa)."""

    def __init__(self, sesi):
        config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        self.path = config.RUNS_DIR / "log_eksperimen.csv"
        self.sesi = sesi
        self.n = 0
        self.n_gagal = 0

    def catat(self, eksperimen, model, varian, label, eval_pada, y=None, p=None, groups=None,
              params=None, catatan="", status="ok", durasi=0.0, n_boot=0, extra=None):
        self.n += 1
        self.n_gagal += status == "gagal"
        row = dict(run_id=f"{self.sesi}-{self.n:03d}", waktu=datetime.now().isoformat(timespec="seconds"),
                   eksperimen=eksperimen, model=model, varian=varian, label=label, eval_pada=eval_pada,
                   seed=config.SEED, status=status, durasi_detik=round(durasi, 2))
        if y is not None and p is not None:
            m = semua_metrik(y, p, config.RECALL_AT_K_FRAKSI)
            row.update(n=len(y), n_pos=int(np.sum(y)), **{k: round(v, 4) for k, v in m.items()})
            if n_boot and groups is not None:
                ci = bootstrap_ci(y, p, groups, n_boot, config.SEED)
                for k in ("pr_auc", "brier", "log_loss"):
                    row[f"{k}_ci95"] = f"[{ci[k][0]:.3f}, {ci[k][1]:.3f}]"
        if extra:
            row.update(extra)
        row["params"] = json.dumps(params or {}, default=str)
        row["catatan"] = catatan
        df = pd.DataFrame([row])
        tulis_header = not self.path.exists()
        if not tulis_header:  # samakan kolom dengan file lama
            lama = pd.read_csv(self.path, nrows=0).columns.tolist()
            for c in lama:
                if c not in df:
                    df[c] = np.nan
            baru = [c for c in df.columns if c not in lama]
            if baru:  # kolom baru muncul -> tulis ulang file dengan kolom gabungan
                semua = pd.concat([pd.read_csv(self.path), df], ignore_index=True)
                semua.to_csv(self.path, index=False)
                return row
            df = df[lama]
        df.to_csv(self.path, mode="a", header=tulis_header, index=False)
        return row


def jalankan(log, eksperimen, model, varian, label, fungsi):
    """Bungkus satu run: kalau gagal, tetap dicatat (status=gagal) lalu lanjut."""
    t = time.time()
    try:
        return fungsi()
    except Exception as e:
        log.catat(eksperimen, model, varian, label, "-", status="gagal", durasi=time.time() - t,
                  catatan=f"{type(e).__name__}: {e}")
        print(f"  [GAGAL] {eksperimen} {model} {varian}: {e}")
        traceback.print_exc()
        return None


# ============================================================ model
class ReasenbergJones(BaseEstimator, ClassifierMixin):
    """
    Rumus RJ dibungkus seperti model sklearn, supaya bisa dievaluasi dengan cara yang sama.

    kalibrasi=False -> parameter generik Page et al. (2016).
    kalibrasi=True  -> a dan b dicari dari data latih (maximum likelihood untuk label biner),
                       p dan c tetap generik. Kenapa p tidak ikut dicari? Dengan satu jendela
                       waktu tetap (hari 1-8), integral Omori hanya konstanta, jadi a dan p
                       tidak bisa dipisahkan dari data biner (tidak teridentifikasi).
                       Untuk y_bath, M_utama - M_target = 1 selalu, jadi b juga tidak teridentifikasi
                       dan hanya a yang dicari.
    """

    def __init__(self, label="y_m5", kalibrasi=False):
        self.label = label
        self.kalibrasi = kalibrasi

    def _prob(self, mag, a, b):
        g = config.RJ_GENERIK
        p = prob_reasenberg_jones(mag, mag_target(self.label, mag), a, b, g["c"], g["p"],
                                  config.JENDELA_LABEL_AWAL_HARI, config.JENDELA_LABEL_AKHIR_HARI)
        return np.clip(p, EPS, 1 - EPS)

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        g = config.RJ_GENERIK
        self.a_, self.b_ = g["a"], g["b"]
        if self.kalibrasi:
            mag, y = X["mag_utama"].to_numpy(), np.asarray(y)
            cari_b = self.label != "y_bath"

            def nll(theta):
                a, b = (theta[0], theta[1]) if cari_b else (theta[0], g["b"])
                p = self._prob(mag, a, b)
                return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

            x0 = [g["a"], g["b"]] if cari_b else [g["a"]]
            res = minimize(nll, x0, method="Nelder-Mead")
            self.a_ = float(res.x[0])
            self.b_ = float(res.x[1]) if cari_b else g["b"]
        return self

    def predict_proba(self, X):
        p = self._prob(X["mag_utama"].to_numpy(), self.a_, self.b_)
        return np.column_stack([1 - p, p])


class Proporsi(BaseEstimator, ClassifierMixin):
    """Baseline paling bodoh: semua gempa diberi peluang = proporsi positif di data latih."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p_), np.full(len(X), self.p_)])


def buat_model(nama, params=None, fitur=None, class_weight=None, smote=False):
    """Pabrik model. Semua preprocessing ada DI DALAM pipeline (dipasang ulang di tiap fold)."""
    params = dict(params or {})
    fitur = list(fitur or SEMUA_FITUR)
    if nama == "proporsi":
        return Proporsi()
    if nama == "rj_generik":
        return ReasenbergJones(params.get("label", config.LABEL_UTAMA), kalibrasi=False)
    if nama == "rj_kalibrasi":
        return ReasenbergJones(params.get("label", config.LABEL_UTAMA), kalibrasi=True)

    pilih = [("pilih", ColumnTransformer(
        [("log", FunctionTransformer(np.log1p), [c for c in fitur if c in KOLOM_LOG]),
         ("lain", "passthrough", [c for c in fitur if c not in KOLOM_LOG])]))]
    if nama in ("lr", "lr_mag"):
        langkah = pilih + [("skala", StandardScaler())]
        clf = LogisticRegression(C=params.get("C", 1.0), class_weight=class_weight, max_iter=5000)
    elif nama == "rf":
        langkah = pilih
        clf = RandomForestClassifier(n_estimators=300, class_weight=class_weight, n_jobs=-1,
                                     random_state=config.SEED, **params)
    elif nama == "lgbm":
        from lightgbm import LGBMClassifier
        langkah = pilih
        clf = LGBMClassifier(class_weight=class_weight, random_state=config.SEED, n_jobs=1,
                             verbose=-1, subsample_freq=1, **params)
    else:
        raise ValueError(nama)

    if smote:
        # SMOTE harus di dalam pipeline imblearn supaya hanya dipasang di data latih tiap fold.
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline(langkah + [("smote", SMOTE(random_state=config.SEED)), ("model", clf)])
    return Pipeline(langkah + [("model", clf)])


def fold_cv(seed=None):
    return StratifiedGroupKFold(n_splits=config.N_FOLD, shuffle=True,
                                random_state=config.SEED if seed is None else seed)


def oof_proba(model, X, y, groups):
    """Prediksi out-of-fold: tiap baris diprediksi oleh model yang TIDAK melihat rangkaiannya."""
    p = np.zeros(len(y))
    for tr, te in fold_cv().split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
    return p


# ============================================================ kalibrasi
class Terkalibrasi:
    """
    Model + kalibrator. Kalibrator dilatih pada prediksi OUT-OF-FOLD data latih
    (bukan pada prediksi in-sample, yang terlalu percaya diri, dan bukan pada validasi,
    supaya validasi tetap bersih untuk memilih model).
    """

    def __init__(self, model, metode="tanpa"):
        self.model, self.metode = model, metode

    def fit(self, X, y, groups):
        y = np.asarray(y)
        if self.metode != "tanpa":
            p_oof = np.clip(oof_proba(self.model, X, y, groups), EPS, 1 - EPS)
            if self.metode == "platt":
                self.kal = LogisticRegression(C=1e6).fit(logit(p_oof).reshape(-1, 1), y)
            elif self.metode == "isotonik":
                self.kal = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(p_oof, y)
        self.m = clone(self.model).fit(X, y)
        return self

    def predict_proba(self, X):
        p = np.clip(self.m.predict_proba(X)[:, 1], EPS, 1 - EPS)
        if self.metode == "platt":
            p = self.kal.predict_proba(logit(p).reshape(-1, 1))[:, 1]
        elif self.metode == "isotonik":
            p = self.kal.predict(p)
        # [v2] batas [1%, 99%]: lihat config.BATAS_PELUANG (isotonik bisa memberi tepat 0 atau 1)
        return np.clip(p, config.BATAS_PELUANG, 1 - config.BATAS_PELUANG)


# ============================================================ tuning
def ruang_param(trial, nama):
    if nama == "lr":
        return dict(C=trial.suggest_float("C", 1e-3, 10, log=True))
    if nama == "rf":
        return dict(max_depth=trial.suggest_int("max_depth", 2, 12),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 40),
                    max_features=trial.suggest_float("max_features", 0.2, 1.0))
    if nama == "lgbm":
        return dict(n_estimators=trial.suggest_int("n_estimators", 50, 500),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    num_leaves=trial.suggest_int("num_leaves", 4, 32),
                    min_child_samples=trial.suggest_int("min_child_samples", 10, 80),
                    subsample=trial.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True))
    raise ValueError(nama)


def tuning(nama, X, y, groups, n_trials, log, label):
    """
    Optuna (TPE, seed tetap), objektif = log loss rata-rata 5 fold StratifiedGroupKFold
    di data LATIH saja. Log loss dipilih karena proper scoring rule: menghukum ranking
    yang buruk DAN probabilitas yang salah ukuran, sesuai fokus kalibrasi.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    from sklearn.metrics import log_loss

    def objektif(trial):
        p = oof_proba(buat_model(nama, ruang_param(trial, nama)), X, y, groups)
        return log_loss(y, np.clip(p, EPS, 1 - EPS))

    t = time.time()
    studi = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=config.SEED))
    studi.optimize(objektif, n_trials=n_trials)
    studi.trials_dataframe().to_csv(config.RUNS_DIR / f"optuna_{nama}_{label}.csv", index=False)
    log.catat("E1_tuning", nama, f"optuna_{n_trials}_percobaan", label, "cv_latih",
              params=studi.best_params, durasi=time.time() - t,
              extra=dict(log_loss=round(studi.best_value, 4)),
              catatan=f"semua percobaan di runs/optuna_{nama}_{label}.csv")
    return studi.best_params


# ============================================================ util
def pilih_threshold(y, p):
    """Threshold yang memaksimalkan F1 (dicari di prediksi out-of-fold, bukan di validasi/test)."""
    kandidat = np.unique(np.quantile(p, np.linspace(0.5, 0.995, 100)))
    f1 = [f1_score(y, p >= t, zero_division=0) for t in kandidat]
    return float(kandidat[int(np.argmax(f1))])


def keputusan(y, p, thr):
    pred = (p >= thr).astype(int)
    return dict(threshold=round(thr, 4), presisi=round(precision_score(y, pred, zero_division=0), 3),
                recall=round(recall_score(y, pred, zero_division=0), 3),
                f1=round(f1_score(y, pred, zero_division=0), 3), n_alarm=int(pred.sum()))


# ============================================================ utama
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cepat", action="store_true", help="uji asap: sedikit percobaan & bootstrap")
    args = ap.parse_args()
    np.random.seed(config.SEED)
    n_trials = 5 if args.cepat else config.OPTUNA_TRIALS
    n_boot = 100 if args.cepat else config.N_BOOTSTRAP
    sesi = datetime.now().strftime("%Y%m%d-%H%M%S") + ("-cepat" if args.cepat else "")
    log = Log(sesi)
    H = config.HASIL_DIR
    H.mkdir(parents=True, exist_ok=True)
    t_mulai = time.time()

    # [v2] hapus output lama milik skrip ini supaya hasil run yang gagal di tengah tidak
    # tercampur dengan hasil run sebelumnya (hanya nama file yang ditulis skrip ini).
    for nama_file in OUTPUT_TRAIN_EVAL:
        (H / nama_file).unlink(missing_ok=True)
    sesi_test_lama = 0
    if log.path.exists():
        lama = pd.read_csv(log.path, usecols=["run_id", "eksperimen"])
        sesi_test_lama = lama[lama.eksperimen == "E9_FINAL_TEST"].run_id.str.rsplit("-", n=1).str[0].nunique()
    if sesi_test_lama:
        print(f"PERHATIAN: test sudah pernah dinilai di {sesi_test_lama} sesi sebelumnya (lihat log). "
              "Jangan mengubah model berdasarkan angka test.")

    data = pd.read_csv(config.DATASET_FILE)
    lab = config.LABEL_UTAMA
    lat, val, tes = (data[data.split == s].reset_index(drop=True) for s in ("latih", "validasi", "test"))
    dev = pd.concat([lat, val], ignore_index=True)
    Xl, yl, gl = lat, lat[lab].to_numpy(), lat.id_rangkaian.to_numpy()
    Xv, yv, gv = val, val[lab].to_numpy(), val.id_rangkaian.to_numpy()
    print(f"Sesi {sesi} | label {lab} | latih {len(lat)} ({yl.sum()} pos), "
          f"validasi {len(val)} ({yv.sum()} pos), test {len(tes)} (BELUM dibuka)")

    hasil_val = []   # (nama, varian, prediksi validasi) untuk memilih model akhir

    def eval_val(eksperimen, nama, varian, model_terlatih, params=None, catatan="", X=Xv, kal=None):
        p = model_terlatih.predict_proba(X)[:, 1] if kal is None else model_terlatih.predict_proba(X)
        row = log.catat(eksperimen, nama, varian, lab, "validasi", yv, p, gv, params, catatan, n_boot=n_boot)
        hasil_val.append(dict(eksperimen=eksperimen, model=nama, varian=varian, p=p, **{
            k: row[k] for k in ("pr_auc", "brier", "log_loss", "recall_at_k", "ece")}))
        print(f"  {eksperimen:12s} {nama:13s} {varian:22s} PR-AUC {row['pr_auc']:.3f} "
              f"Brier {row['brier']:.4f} LogLoss {row['log_loss']:.4f}")
        return p

    # ------------------------------------------------------------ E0 baseline
    print("\n[E0] baseline")
    for nama, fitur in [("proporsi", None), ("lr_mag", ["mag_utama"]),
                        ("rj_generik", None), ("rj_kalibrasi", None)]:
        def _run(nama=nama, fitur=fitur):
            m = buat_model(nama, {"label": lab}, fitur=fitur).fit(Xl, yl)
            catatan = ""
            if isinstance(m, ReasenbergJones):
                catatan = f"a={m.a_:.3f}, b={m.b_:.3f}, c,p generik"
            return eval_val("E0_baseline", nama, "-", m, catatan=catatan)
        jalankan(log, "E0_baseline", nama, "-", lab, _run)

    # ------------------------------------------------------------ E1 tuning + kalibrasi
    print("\n[E1] tuning (Optuna, GroupKFold di latih) + kalibrasi")
    best = {}
    for nama in ("lr", "rf", "lgbm"):
        best[nama] = jalankan(log, "E1_tuning", nama, "optuna", lab,
                              lambda nama=nama: tuning(nama, Xl, yl, gl, n_trials, log, lab)) or {}
        for metode in ("tanpa", "platt", "isotonik"):
            jalankan(log, "E1_kalibrasi", nama, metode, lab, lambda nama=nama, metode=metode: eval_val(
                "E1_kalibrasi", nama, f"kalibrasi_{metode}",
                Terkalibrasi(buat_model(nama, best[nama]), metode).fit(Xl, yl, gl),
                params=best[nama], kal=True))

    # ------------------------------------------------------------ E2 Track A: penanganan kelas langka
    print("\n[E2] Track A: tanpa vs class_weight vs atur threshold vs SMOTE")
    baris_e2 = []
    for nama in ("lr", "lgbm"):
        for varian, cw, smote in [("tanpa", None, False), ("class_weight", "balanced", False),
                                  ("smote", None, True)]:
            def _run(nama=nama, varian=varian, cw=cw, smote=smote):
                model = buat_model(nama, best[nama], class_weight=cw, smote=smote)
                m = clone(model).fit(Xl, yl)
                p = m.predict_proba(Xv)[:, 1]
                # threshold default 0,5 vs threshold diatur dari OOF latih
                thr_oof = pilih_threshold(yl, oof_proba(model, Xl, yl, gl))
                for cara, thr in [("threshold_0.5", 0.5), ("threshold_diatur_oof", thr_oof)]:
                    k = keputusan(yv, p, thr)
                    log.catat("E2_track_a", nama, f"{varian}+{cara}", lab, "validasi", yv, p, gv,
                              best[nama], extra=k)
                    baris_e2.append(dict(model=nama, penanganan=varian, cara_threshold=cara,
                                         **semua_metrik(yv, p), **k))
                print(f"  E2 {nama:5s} {varian:13s} PR-AUC {baris_e2[-1]['pr_auc']:.3f} "
                      f"Brier {baris_e2[-1]['brier']:.4f} | thr OOF {thr_oof:.3f} "
                      f"recall {baris_e2[-1]['recall']:.2f} presisi {baris_e2[-1]['presisi']:.2f}")
            jalankan(log, "E2_track_a", nama, varian, lab, _run)
    pd.DataFrame(baris_e2).round(4).to_csv(H / "track_a_penanganan_kelas.csv", index=False)

    # ------------------------------------------------------------ E3 RJ sebagai fitur
    print("\n[E3] LR + logit(prob RJ generik) sebagai fitur")

    def tambah_rj(X):
        X = X.copy()
        # parameter generik, tidak dilatih dari data, jadi aman dihitung di mana saja
        X["logit_prob_rj"] = logit(ReasenbergJones(lab).fit(X, None).predict_proba(X)[:, 1])
        return X
    jalankan(log, "E3_rj_fitur", "lr+rj", "-", lab, lambda: eval_val(
        "E3_rj_fitur", "lr+rj", "-",
        buat_model("lr", best["lr"], fitur=SEMUA_FITUR + ["logit_prob_rj"]).fit(tambah_rj(Xl), yl),
        X=tambah_rj(Xv), catatan="Untuk pohon (RF/LGBM) fitur ini tak berguna: monoton terhadap mag_utama"))

    # ------------------------------------------------------------ E4 demo kebocoran (SENGAJA SALAH)
    print("\n[E4] demo kebocoran (sengaja salah)")
    baris_e4 = []

    def _benar():
        m = buat_model("lgbm", best["lgbm"]).fit(Xl, yl)
        p = m.predict_proba(Xv)[:, 1]
        log.catat("E4_kebocoran", "lgbm", "BENAR_split_waktu", lab, "validasi", yv, p, gv, best["lgbm"])
        baris_e4.append(dict(skenario="BENAR: split waktu, fitur jam 0-24", **semua_metrik(yv, p)))
    jalankan(log, "E4_kebocoran", "lgbm", "BENAR_split_waktu", lab, _benar)

    def _acak():
        # 5-fold ACAK di latih+validasi (1990-2017): abaikan waktu dan rangkaian.
        # Test 2018-2026 tetap tidak disentuh. Bandingkan angkanya dengan skor test di E9.
        from sklearn.model_selection import StratifiedKFold
        yd = dev[lab].to_numpy()
        p = np.zeros(len(dev))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=config.SEED).split(dev, yd):
            p[te] = buat_model("lgbm", best["lgbm"]).fit(dev.iloc[tr], yd[tr]).predict_proba(dev.iloc[te])[:, 1]
        log.catat("E4_kebocoran", "lgbm", "SALAH_split_acak", lab, "oof_acak_latih+validasi", yd, p,
                  params=best["lgbm"], catatan="sengaja salah: masa depan ikut melatih, rangkaian terpisah")
        baris_e4.append(dict(skenario="SALAH: 5-fold acak, dinilai di semua 1990-2017", **semua_metrik(yd, p)))
        # [v2] perbandingan apel-ke-apel: nilai prediksi split acak HANYA di baris validasi 2011-2017,
        # yaitu baris yang sama dengan skenario BENAR.
        di_val = (dev.split == "validasi").to_numpy()
        log.catat("E4_kebocoran", "lgbm", "SALAH_split_acak_baris_validasi", lab, "validasi", yd[di_val], p[di_val],
                  params=best["lgbm"], catatan="baris sama dengan skenario BENAR")
        baris_e4.append(dict(skenario="SALAH: 5-fold acak, dinilai di baris 2011-2017 yang sama",
                             **semua_metrik(yd[di_val], p[di_val])))
    jalankan(log, "E4_kebocoran", "lgbm", "SALAH_split_acak", lab, _acak)

    def _bocor():
        f = SEMUA_FITUR + [FITUR_BOCOR]
        m = buat_model("lgbm", best["lgbm"], fitur=f).fit(Xl, yl)
        p = m.predict_proba(Xv)[:, 1]
        log.catat("E4_kebocoran", "lgbm", "SALAH_fitur_hari_0_8", lab, "validasi", yv, p, gv, best["lgbm"],
                  catatan="sengaja salah: jumlah susulan sampai hari ke-8 = beririsan dengan jendela label")
        baris_e4.append(dict(skenario="SALAH: fitur memakai data hari 0-8", **semua_metrik(yv, p)))
    jalankan(log, "E4_kebocoran", "lgbm", "SALAH_fitur_hari_0_8", lab, _bocor)
    if baris_e4:
        e4 = pd.DataFrame(baris_e4).round(4)
        e4.to_csv(H / "demo_kebocoran.csv", index=False)
        print(e4[["skenario", "pr_auc", "brier"]].to_string(index=False))

    # ------------------------------------------------------------ pilih model akhir (ATURAN TETAP)
    # Aturan ditulis sebelum test dibuka: dari LR/RF/LGBM x {tanpa, platt, isotonik},
    # pilih log loss validasi terendah. Test tidak ikut menentukan pilihan apa pun.
    kandidat = [h for h in hasil_val if h["eksperimen"] == "E1_kalibrasi"]
    terpilih = min(kandidat, key=lambda h: h["log_loss"])
    nama_akhir, metode_akhir = terpilih["model"], terpilih["varian"].replace("kalibrasi_", "")
    print(f"\nModel terpilih dari validasi: {nama_akhir} + kalibrasi {metode_akhir} "
          f"(log loss validasi {terpilih['log_loss']:.4f})")
    pd.DataFrame([{k: v for k, v in h.items() if k != "p"} for h in hasil_val]).round(4).to_csv(
        H / "hasil_validasi.csv", index=False)
    # simpan prediksi validasi untuk grafik (pelaporan saja)
    pv = pd.DataFrame({"id_gempa": val.id_gempa, "id_rangkaian": gv, "y": yv})
    for h in hasil_val:
        pv[f"{h['model']}|{h['varian']}"] = h["p"]
    pv.to_csv(H / "prediksi_validasi.csv", index=False)

    # ------------------------------------------------------------ E5 importance per kelompok fitur
    print("\n[E5] importance per kelompok fitur (permutasi kelompok, validasi)")

    def _imp():
        from sklearn.metrics import average_precision_score, log_loss
        m = Terkalibrasi(buat_model(nama_akhir, best[nama_akhir]), metode_akhir).fit(Xl, yl, gl)
        p0 = m.predict_proba(Xv)
        ll0, ap0 = log_loss(yv, p0), average_precision_score(yv, p0)
        rng = np.random.default_rng(config.SEED)
        baris = []
        for kel, kol in FITUR_KELOMPOK.items():
            dll, dap = [], []
            for _ in range(30):
                Xp = Xv.copy()
                perm = rng.permutation(len(Xp))
                Xp[kol] = Xp[kol].to_numpy()[perm]   # kolom satu kelompok diacak BERSAMA
                p = m.predict_proba(Xp)
                dll.append(log_loss(yv, p) - ll0)
                dap.append(ap0 - average_precision_score(yv, p))
            baris.append(dict(kelompok=kel, kenaikan_log_loss=np.mean(dll), sd_log_loss=np.std(dll),
                              penurunan_pr_auc=np.mean(dap), sd_pr_auc=np.std(dap)))
        imp = pd.DataFrame(baris).round(4)
        imp.to_csv(H / "importance_kelompok_fitur.csv", index=False)
        log.catat("E5_importance", nama_akhir, metode_akhir, lab, "validasi", params=best[nama_akhir],
                  catatan=imp.to_json(orient="records"))
        print(imp.to_string(index=False))
    jalankan(log, "E5_importance", nama_akhir, metode_akhir, lab, _imp)

    # ------------------------------------------------------------ E6 uji tahan satu wilayah
    print("\n[E6] uji tahan satu wilayah (latih+validasi; test tetap tertutup)")

    def _loro():
        baris, kumpul = [], {"model_akhir": [], "rj_kalibrasi": [], "y": []}
        for w in sorted(dev.wilayah.unique()):
            tr, te = dev[dev.wilayah != w], dev[dev.wilayah == w]
            ytr, yte = tr[lab].to_numpy(), te[lab].to_numpy()
            m = Terkalibrasi(buat_model(nama_akhir, best[nama_akhir]), metode_akhir).fit(
                tr, ytr, tr.id_rangkaian.to_numpy())
            rj = buat_model("rj_kalibrasi", {"label": lab}).fit(tr, ytr)
            p_m, p_rj = m.predict_proba(te), rj.predict_proba(te)[:, 1]
            for nm, p in (("model_akhir", p_m), ("rj_kalibrasi", p_rj)):
                log.catat("E6_tahan_wilayah", nm if nm != "model_akhir" else nama_akhir, f"tahan_{w}", lab,
                          f"wilayah_{w}", yte, p)
                baris.append(dict(wilayah=w, model=nm, n=len(te), n_pos=int(yte.sum()), **semua_metrik(yte, p)))
            kumpul["model_akhir"].append(p_m)
            kumpul["rj_kalibrasi"].append(p_rj)
            kumpul["y"].append(yte)
        y_all = np.concatenate(kumpul["y"])
        for nm in ("model_akhir", "rj_kalibrasi"):
            baris.append(dict(wilayah="GABUNGAN", model=nm, n=len(y_all), n_pos=int(y_all.sum()),
                              **semua_metrik(y_all, np.concatenate(kumpul[nm]))))
        lo = pd.DataFrame(baris).round(4)
        lo.to_csv(H / "uji_tahan_wilayah.csv", index=False)
        print(lo[["wilayah", "model", "n", "n_pos", "pr_auc", "brier"]].to_string(index=False))
    jalankan(log, "E6_tahan_wilayah", nama_akhir, "loro", lab, _loro)

    # ------------------------------------------------------------ E7 sensitivitas label
    lab2 = config.LABEL_SENSITIVITAS
    print(f"\n[E7] sensitivitas label: {lab2} (hiperparameter dipakai ulang dari {lab})")
    baris_e7 = []
    for nama in ("proporsi", "rj_generik", "rj_kalibrasi", "lr", "lgbm"):
        def _run(nama=nama):
            m = buat_model(nama, {**best.get(nama, {}), "label": lab2} if nama.startswith("rj")
                           else best.get(nama, {})).fit(Xl, lat[lab2])
            p = m.predict_proba(Xv)[:, 1]
            log.catat("E7_sensitivitas_label", nama, "-", lab2, "validasi", val[lab2].to_numpy(), p, gv,
                      n_boot=n_boot)
            baris_e7.append(dict(label=lab2, model=nama, **semua_metrik(val[lab2], p)))
        jalankan(log, "E7_sensitivitas_label", nama, "-", lab2, _run)
    pd.DataFrame(baris_e7).round(4).to_csv(H / "sensitivitas_label.csv", index=False)
    print(pd.DataFrame(baris_e7).round(4)[["model", "pr_auc", "brier", "log_loss"]].to_string(index=False))
    log.catat("E7_sensitivitas_label", "-", "y_m6_tidak_dievaluasi", "y_m6", "-",
              catatan=f"positif: latih {int(lat.y_m6.sum())}, validasi {int(val.y_m6.sum())}, "
                      f"test {int(tes.y_m6.sum())} -> terlalu sedikit")

    # ------------------------------------------------------------ E8 analisis galat (OOF dev)
    print("\n[E8] analisis galat (out-of-fold di latih+validasi)")

    def _galat():
        yd, gd = dev[lab].to_numpy(), dev.id_rangkaian.to_numpy()
        p = np.zeros(len(dev))
        for tr, te in fold_cv().split(dev, yd, gd):
            m = Terkalibrasi(buat_model(nama_akhir, best[nama_akhir]), metode_akhir).fit(
                dev.iloc[tr], yd[tr], gd[tr])
            p[te] = m.predict_proba(dev.iloc[te])
        d = dev.assign(p=p, galat_kuadrat=(p - yd) ** 2)
        d["kelas_kedalaman"] = pd.cut(d.kedalaman, [-1, 70, 300, 1000], labels=["dangkal", "menengah", "dalam"])
        d["kelas_mag"] = pd.cut(d.mag_utama, [5.4, 5.9, 6.4, 6.9, 10], labels=["5.5-5.9", "6.0-6.4", "6.5-6.9", ">=7"])
        d["mirip_swarm"] = np.where((d.jumlah_susulan_24j >= 3) & (d.selisih_mag_24j < 0.5), "ya", "tidak")
        tabel = []
        for kol in ("wilayah", "kelas_kedalaman", "kelas_mag", "mirip_swarm"):
            for nilai, g in d.groupby(kol, observed=True):
                tabel.append(dict(dimensi=kol, nilai=nilai, n=len(g), n_pos=int(g[lab].sum()),
                                  rata_prediksi=g.p.mean(), frekuensi_nyata=g[lab].mean(),
                                  brier=g.galat_kuadrat.mean()))
        tg = pd.DataFrame(tabel).round(4)
        tg.to_csv(H / "analisis_galat.csv", index=False)
        # 10 kasus positif yang paling "terlewat" (peluang terendah)
        d[d[lab] == 1].nsmallest(10, "p")[["id_gempa", "waktu", "wilayah", "mag_utama", "kedalaman",
                                           "jumlah_susulan_24j", "info_mag_maks_label", "p"]].to_csv(
            H / "kasus_positif_terlewat.csv", index=False)
        log.catat("E8_analisis_galat", nama_akhir, metode_akhir, lab, "oof_latih+validasi", yd, p, gd)
        print(tg.to_string(index=False))
    jalankan(log, "E8_analisis_galat", nama_akhir, metode_akhir, lab, _galat)

    # ------------------------------------------------------------ E9 FINAL: buka test sekali
    print("\n[E9] FINAL: latih ulang di latih+validasi, buka test SEKALI")
    yd, gd = dev[lab].to_numpy(), dev.id_rangkaian.to_numpy()
    yt, gt = tes[lab].to_numpy(), tes.id_rangkaian.to_numpy()
    final = {
        f"{nama_akhir}+{metode_akhir}": Terkalibrasi(buat_model(nama_akhir, best[nama_akhir]), metode_akhir),
        "lr_mag": Terkalibrasi(buat_model("lr_mag", fitur=["mag_utama"]), "tanpa"),
        "rj_generik": Terkalibrasi(buat_model("rj_generik", {"label": lab}), "tanpa"),
        "rj_kalibrasi": Terkalibrasi(buat_model("rj_kalibrasi", {"label": lab}), "tanpa"),
        "proporsi": Terkalibrasi(buat_model("proporsi"), "tanpa"),
    }
    pred_t, thr = {}, {}
    baris_t = []
    for nm, m in final.items():
        m.fit(dev, yd, gd)
        pred_t[nm] = m.predict_proba(tes)
        # threshold keputusan dari OOF latih+validasi (bukan dari test)
        p_oof = np.zeros(len(dev))
        for tr, te in fold_cv().split(dev, yd, gd):
            p_oof[te] = Terkalibrasi(m.model, m.metode).fit(dev.iloc[tr], yd[tr], gd[tr]).predict_proba(dev.iloc[te])
        thr[nm] = pilih_threshold(yd, p_oof) if nm != "proporsi" else 0.5
        k = keputusan(yt, pred_t[nm], thr[nm])
        row = log.catat("E9_FINAL_TEST", nm, "dilatih_latih+validasi", lab, "TEST", yt, pred_t[nm], gt,
                        params=best.get(nama_akhir) if nm.startswith(nama_akhir) else {}, n_boot=n_boot,
                        extra=k, catatan="test dibuka sekali; model dipilih dari validasi")
        baris_t.append({c: row.get(c) for c in ("model", "n", "n_pos", "pr_auc", "pr_auc_ci95", "brier",
                                                 "brier_ci95", "log_loss", "log_loss_ci95", "recall_at_k",
                                                 "ece")} | k)
    pd.DataFrame({"id_gempa": tes.id_gempa, "id_rangkaian": gt, "y": yt, **pred_t}).to_csv(
        H / "prediksi_test.csv", index=False)   # untuk grafik (pelaporan saja)
    ht = pd.DataFrame(baris_t)
    ht.to_csv(H / "hasil_test.csv", index=False)
    print(ht.to_string(index=False))

    # uji statistik: model akhir vs pembanding
    utama_nm = f"{nama_akhir}+{metode_akhir}"
    uji = []
    for pemb in ("rj_generik", "rj_kalibrasi", "lr_mag"):
        pb = paired_bootstrap(yt, pred_t[utama_nm], pred_t[pemb], gt, n_boot, config.SEED)
        for metr, v in pb.items():
            uji.append(dict(uji="paired_bootstrap_per_rangkaian", A=utama_nm, B=pemb, metrik=metr,
                            **{k: round(x, 4) for k, x in v.items()}))
        mc = mcnemar(yt, (pred_t[utama_nm] >= thr[utama_nm]).astype(int),
                     (pred_t[pemb] >= thr[pemb]).astype(int))
        uji.append(dict(uji="mcnemar_eksak", A=utama_nm, B=pemb, metrik="akurasi_keputusan",
                        selisih=mc["a_benar_b_salah"] - mc["a_salah_b_benar"], p_value=round(mc["p_value"], 4),
                        ci_bawah=np.nan, ci_atas=np.nan))
    uj = pd.DataFrame(uji)
    # [v2] 12 uji sekaligus -> koreksi Holm supaya tidak "beruntung" menemukan p < 0,05
    uj["p_value_holm"] = holm(uj.p_value.to_numpy()).round(4)
    uj.to_csv(H / "uji_statistik_test.csv", index=False)
    print(uj.to_string(index=False))

    # semua grafik dibuat oleh visualisasi.py dari file di hasil/

    import hashlib
    import importlib
    import platform
    versi = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "optuna", "imblearn"):
        try:
            versi[mod] = importlib.import_module(mod).__version__
        except Exception:
            versi[mod] = "tidak ada"
    ringkas = dict(sesi=sesi, mode="cepat" if args.cepat else "lengkap", label=lab, model_terpilih=utama_nm,
                   best_params=best, durasi_menit=round((time.time() - t_mulai) / 60, 1), n_run_dicatat=log.n,
                   n_run_gagal_sesi_ini=log.n_gagal, test_pernah_dinilai_sebelumnya=int(sesi_test_lama),
                   sha256_dataset=hashlib.sha256(config.DATASET_FILE.read_bytes()).hexdigest(), versi_library=versi)
    (H / "ringkasan_run.json").write_text(json.dumps(ringkas, indent=2, default=str))
    print(f"\nSelesai dalam {ringkas['durasi_menit']} menit. {log.n} run dicatat di runs/log_eksperimen.csv")


if __name__ == "__main__":
    main()
