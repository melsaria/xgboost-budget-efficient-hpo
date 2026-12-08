"""K3.5 hata analizi — S1 (boşluk), S2 (HP önemi), S3 (random-search bütçe eğrisi).

Girdi: sonuclar/hata-analizi-ek/xgb_8set_hp.csv (ham_xgb_hp_cikar.py; Grinsztajn benchmark_total.csv'den XGBoost
satırları), runs/*_baseline_s*/metrics.json (bizim C kolu, VAL). Test skorları yalnız Grinsztajn'ın yayımlanmış ham
sonuçlarıdır (bizim test kilidimiz açılmaz).
Çıktı: sonuclar/hata-analizi-ek/{bosluk.csv, hp_onem.csv, hp_iyi_bolge.csv, butce_esik.csv},
       sonuclar/butce-egrisi-random-search.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

WS = Path(__file__).resolve().parents[2]
EK = WS / "sonuclar" / "hata-analizi-ek"
SETLER = ["MagicTelescope", "electricity", "bank-marketing", "compas-two-years", "eye_movements",
          "cpu_act", "house_sales", "Bike_Sharing_Demand"]
REG = {"cpu_act", "house_sales", "Bike_Sharing_Demand"}
NVAL = {"MagicTelescope": 1203, "electricity": 8542, "bank-marketing": 952, "compas-two-years": 447,
        "eye_movements": 684, "cpu_act": 737, "house_sales": 3483, "Bike_Sharing_Demand": 2213}
NLIST = [1, 2, 5, 10, 20, 50, 100, 200, 400]
B = 1000  # karıştırma sayısı
HP = {  # ad: (sütun, log10 mu, default değeri)
    "learning_rate": ("model__learning_rate", True, 0.3),
    "max_depth": ("model__max_depth", False, 6),
    "min_child_weight": ("model__min_child_weight", True, 1.0),
    "subsample": ("model__subsample", False, 1.0),
    "colsample_bytree": ("model__colsample_bytree", False, 1.0),
    "colsample_bylevel": ("model__colsample_bylevel", False, 1.0),
    "reg_alpha": ("model__reg_alpha", True, 0.0),
    "reg_lambda": ("model__reg_lambda", True, 1.0),
    "gamma": ("model__gamma", True, 0.0),
    "transformed_target": ("transformed_target", False, 0.0),
}

d = pd.read_csv(EK / "xgb_8set_hp.csv")
runs = sorted(WS.glob("runs/*_baseline_s*"))
C = {s: [] for s in SETLER}
for r in runs:
    m = json.loads((r / "metrics.json").read_text())
    for s in SETLER:
        C[s].append(m[f"val_score__{s}"])
assert all(len(v) == 5 for v in C.values()), {s: len(v) for s, v in C.items()}

rng = np.random.default_rng(20261005)
bosluk, onem, iyi, egri, esik = [], [], [], [], []
for s in SETLER:
    ds = d[d.data__keyword == s]
    dft = ds[ds.hp == "default"].iloc[0]
    rnd = ds[ds.hp == "random"].reset_index(drop=True)
    v, t = rnd.mean_val_score.to_numpy(), rnd.mean_test_score.to_numpy()
    k = 1 if pd.isna(dft.val_scores) else len(json.loads(dft.val_scores))
    c = np.array(C[s])

    # ---------- S3 bütçe eğrisi: iterasyon 1 = default, sonra havuzdan yerine koymadan rastgele sıra ----------
    N = 400
    vs = np.empty((B, N)); ts = np.empty((B, N)); orc = np.empty((B, N))
    for b in range(B):
        idx = rng.choice(len(rnd), N - 1, replace=False)
        vv = np.concatenate([[dft.mean_val_score], v[idx]])
        tt = np.concatenate([[dft.mean_test_score], t[idx]])
        # val'de en iyi (eşitlikte ilk bulunan) — Grinsztajn: "best on val -> test"
        best = np.zeros(N, dtype=int); cur = 0
        for i in range(1, N):
            if vv[i] > vv[cur]:
                cur = i
            best[i] = cur
        vs[b] = vv[best]; ts[b] = tt[best]; orc[b] = np.maximum.accumulate(tt)
    # setin yapısal val−test kayması: val'i üst yarıdaki konfigürasyonların medyan (val−test) farkı
    # (reg'de lr≈1e-5 konfig.lerinin −500 R² uç değerleri ortalamayı bozduğu için medyan + üst yarı)
    pool_shift = float(np.median((v - t)[v >= np.median(v)]))
    d_val, d_test = float(dft.mean_val_score), float(dft.mean_test_score)
    t400, v400 = ts[:, -1].mean(), vs[:, -1].mean()
    clos = (ts.mean(0) - d_test) / (t400 - d_test)
    closv = (vs.mean(0) - d_val) / (v400 - d_val)
    for n in NLIST:
        i = n - 1
        egri.append({"set": s, "n": n,
                     "val_ort": vs[:, i].mean(), "val_c25": np.percentile(vs[:, i], 25), "val_c75": np.percentile(vs[:, i], 75),
                     "test_ort": ts[:, i].mean(), "test_c25": np.percentile(ts[:, i], 25), "test_c75": np.percentile(ts[:, i], 75),
                     "test_min": ts[:, i].min(), "test_max": ts[:, i].max(),
                     "oracle_test_ort": orc[:, i].mean(),
                     "secim_kaybi_test": (orc[:, i] - ts[:, i]).mean(),       # val-seçim → test kaybı (oracle'a göre)
                     "iyimserlik_val_minus_test": (vs[:, i] - ts[:, i]).mean() - pool_shift,  # seçim yanlılığı
                     "p_test_default_alti": float(np.mean(ts[:, i] < d_test)),
                     "kapanma_test": clos[i], "kapanma_val": closv[i]})

    def ilk(arr, q):
        w = np.where(arr >= q)[0]
        return int(w[0] + 1) if len(w) else None
    esik.append({"set": s, "n_val": NVAL[s], "default_test": d_test, "rs400_test_ort": t400,
                 "n_%50": ilk(clos, .5), "n_%80": ilk(clos, .8), "n_%90": ilk(clos, .9),
                 "n_%50_val": ilk(closv, .5), "n_%80_val": ilk(closv, .8), "n_%90_val": ilk(closv, .9),
                 "iyimserlik_n400": (vs[:, -1] - ts[:, -1]).mean() - pool_shift,
                 "secim_kaybi_n400": (orc[:, -1] - ts[:, -1]).mean(),
                 "p_test_default_alti_n10": float(np.mean(ts[:, 9] < d_test)),
                 "p_test_default_alti_n400": float(np.mean(ts[:, -1] < d_test))})

    # ---------- S1 boşluk ----------
    ib = int(np.argmax(v))
    gap_val_full = v[ib] - d_val          # en iyi val (yanlı, tam havuz) − default val (aynı k fold)
    gap_test_full = t[ib] - d_test        # en iyi-val konfig. test − default test
    gap_test_400 = t400 - d_test          # 400-iter RS beklenen (1000 karıştırma ort.) test kazancı
    gap_val_400 = v400 - d_val
    sd = c.std(ddof=1)
    # fold-eşleştirilmiş fark (k>=2, clf; val_scores listesi; reg'de RMSE olduğu için atlandı)
    eslesik = None
    if k >= 2 and s not in REG:
        fd = np.array(json.loads(dft.val_scores)); fb = np.array(json.loads(rnd.val_scores[ib]))
        eslesik = float(np.std(fb - fd, ddof=1))
    bosluk.append({"set": s, "gorev": "reg" if s in REG else "clf", "k_fold": k, "n_val": NVAL[s],
                   "C_val_ort5": c.mean(), "C_val_std5": sd, "C_val_ort_ilk_k": c[:k].mean(),
                   "ham_default_val": d_val, "ham_default_test": d_test,
                   "ham_tuned_val(eniyival)": v[ib], "ham_tuned_test(eniyival)": t[ib],
                   "rs400_val_ort": v400, "rs400_test_ort": t400,
                   "bosluk_val_tamhavuz": gap_val_full, "bosluk_val_rs400": gap_val_400,
                   "bosluk_test_tamhavuz": gap_test_full, "bosluk_test_rs400": gap_test_400,
                   "norm_bosluk_test_rs400(kalan_hata_payi)": gap_test_400 / (1 - d_test),
                   "oran_bosluk_test400/std": gap_test_400 / sd,
                   "oran_bosluk_val400/std": gap_val_400 / sd,
                   "oran_bosluk_test400/SE5": gap_test_400 / (sd / np.sqrt(5)),
                   "binom_SE_val": (np.sqrt(c.mean() * (1 - c.mean()) / NVAL[s]) if s not in REG else np.nan),
                   "eslesik_fold_fark_std(clf,k>=2)": eslesik,
                   "olculebilir(bosluk_test400>std)": bool(gap_test_400 > sd)})

    # ---------- S2 HP önemi ----------
    X = pd.DataFrame({h: (np.log10(np.clip(rnd[col].astype(float), 1e-9, None)) if lg else rnd[col].astype(float))
                      for h, (col, lg, _) in HP.items()})
    y = pd.Series(v).rank(pct=True).to_numpy()  # sıra-yüzdeliği (reg'deki −500 R² uç değerlerine dayanıklı)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=4, random_state=0, oob_score=True).fit(X, y)
    pi = permutation_importance(rf, X, y, n_repeats=5, random_state=0, n_jobs=1)
    # koşullu önem: makul lr bölgesi (lr>=0.005; 1000 ağaçla lr<0.005 konfig.leri yetersiz-uyum) içinde ikincil HP'ler
    mk = (rnd.model__learning_rate >= 0.005).to_numpy()
    yk = pd.Series(v[mk]).rank(pct=True).to_numpy()
    rfk = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=4, random_state=0, oob_score=True).fit(X[mk], yk)
    pik = permutation_importance(rfk, X[mk], yk, n_repeats=5, random_state=0, n_jobs=1)
    thr = np.quantile(v, 0.95)
    top = rnd[v >= thr]
    for j, (h, (col, lg, dv)) in enumerate(HP.items()):
        q = pd.qcut(X[h].rank(method="first"), 5, labels=False)
        med = pd.Series(v).groupby(q).median()
        onem.append({"set": s, "hp": h, "rf_perm_onem": pi.importances_mean[j], "rf_oob_r2": rf.oob_score_,
                     "rf_perm_onem_lr>=0.005": pik.importances_mean[j], "rf_oob_r2_lr>=0.005": rfk.oob_score_,
                     "n_lr>=0.005": int(mk.sum()),
                     "kantil_bin_medyan_val_araligi": med.max() - med.min(),
                     "en_iyi_bin": int(med.idxmax()), "en_kotu_bin": int(med.idxmin())})
        tv = top[col].astype(float)
        iyi.append({"set": s, "hp": h, "default": dv, "ust%5_n": len(top),
                    "ust%5_c10": tv.quantile(.1), "ust%5_medyan": tv.median(), "ust%5_c90": tv.quantile(.9),
                    "default_ust%5_yuzdelik": float((tv < dv).mean() + 0.5 * (tv == dv).mean()),
                    "arama_araliginda": bool(rnd[col].min() <= dv <= rnd[col].max())})
    # lr × ağaç sayısı (toplam adım uzunluğu) — default 0.3×100=30
    lrxn = top.model__learning_rate * top.model__n_estimators
    iyi.append({"set": s, "hp": "lr*n_estimators", "default": 30.0, "ust%5_n": len(top),
                "ust%5_c10": lrxn.quantile(.1), "ust%5_medyan": lrxn.median(), "ust%5_c90": lrxn.quantile(.9),
                "default_ust%5_yuzdelik": float((lrxn < 30).mean()), "arama_araliginda": True})
    print(f"{s}: k={k} gap_test400={gap_test_400:+.4f} std={sd:.4f} oran={gap_test_400/sd:.2f} n50/80/90={esik[-1]['n_%50']},{esik[-1]['n_%80']},{esik[-1]['n_%90']}", flush=True)

pd.DataFrame(bosluk).to_csv(EK / "bosluk.csv", index=False, float_format="%.5f")
pd.DataFrame(onem).to_csv(EK / "hp_onem.csv", index=False, float_format="%.5f")
pd.DataFrame(iyi).to_csv(EK / "hp_iyi_bolge.csv", index=False, float_format="%.5g")
pd.DataFrame(esik).to_csv(EK / "butce_esik.csv", index=False, float_format="%.5f")
pd.DataFrame(egri).to_csv(WS / "sonuclar" / "butce-egrisi-random-search.csv", index=False, float_format="%.5f")
print("yazildi")
