"""Kazanan (F1 = h08-tpe-llm-n100 @100) için ÖNCE/SONRA hata kırılımı — makale Figür 2 verisi (analiz, mod 1 tekrarı, K5 sonrası).

Yeni fit / test erişimi YOK. Girdi yalnız kayıtlı çıktılar:
  sonuclar/hata-analizi-ek/kazanan/kirilim_{val,test}_{C,F1}.csv  ← scripts/analiz/hata_kirilim.py (aşağıdaki 4 komut)
  runs/*_k5-test_s*/test_skorlari.csv (donmuş k5_analiz.Tablo ile; seçilen konfigürasyon anahtarı, kayıtlı val/test skoru)
  sonuclar/k5-ek/kalibrasyon_test.csv (ECE/Brier çapraz denetimi), sonuclar/hata-analizi-ek/hp_iyi_bolge.csv

Üretim sırası (WS kökünden):
  P=python; O=sonuclar/hata-analizi-ek/kazanan
  $P scripts/analiz/hata_kirilim.py --kol baseline --kuyruk k3-baseline-c --karsi h08-tpe-llm-n100 --out $O/kirilim_val_C.csv --bayes-out $O/compas_bayes_val_C.csv
  $P scripts/analiz/hata_kirilim.py --kol h08-tpe-llm-n100 --karsi baseline --karsi-kuyruk k3-baseline-c --out $O/kirilim_val_F1.csv --bayes-out $O/compas_bayes_val_F1.csv
  $P scripts/analiz/hata_kirilim.py --bolum test --kol "baseline (C)" --n 1 --karsi "h08-tpe-llm-n100 (F1)" --karsi-n 100 --out $O/kirilim_test_C.csv --bayes-out yok
  $P scripts/analiz/hata_kirilim.py --bolum test --kol "h08-tpe-llm-n100 (F1)" --n 100 --karsi "baseline (C)" --karsi-n 1 --out $O/kirilim_test_F1.csv --bayes-out yok
  $P scripts/analiz/kazanan_once_sonra.py

Çıktı: sonuclar/hata-analizi-kazanan.csv (bolum × set × metrik: C, F1, Δ, seed işaretleri, eşleştirilmiş t ve Wilcoxon p)
       sonuclar/hata-analizi-ek/kazanan/secilen_hp.csv (F1@100 seçilen konfigürasyonlar, set × seed)
       sonuclar/hata-analizi-ek/kazanan/hp_ozet.csv, iyimserlik.csv, denetim.csv
İstatistik notu: n = 5 seed eşleştirilmiş; iki yönlü Wilcoxon'un en küçük p'si .0625 → set düzeyinde "5/5 seed" + t-testi okunur.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import k5_analiz as K  # noqa: E402  (donmuş betik; yalnız içe aktarılır, DEĞİŞTİRİLMEZ)

O = WS / "sonuclar" / "hata-analizi-ek" / "kazanan"
KUCUK4 = K.KUCUK4
# metrik yönü: +1 yüksek iyi, −1 düşük iyi, 0 yönsüz (betimsel)
YON = {"MSE": -1, "acc": 1, "R2": 1, "hata_sinif0(FPR)": -1, "hata_sinif1(FNR)": -1, "ECE15": -1, "ECE15_k5tanim": -1, "Brier": -1,
       "logloss": -1, "asiri_guven(ort_guven-acc)": 0, "RMSE": -1, "MAE": -1, "SSE_payi_en_kotu_%1": 0, "SSE_payi_en_kotu_%5": 0,
       "RMSLE": -1, "negatif_tahmin_orani": -1, "guven>=0.9_acc": 1, "guven<0.6_acc": 1}


def oku(bolum, kol):
    d = pd.read_csv(O / f"kirilim_{bolum}_{kol}.csv")
    d["kolk"] = kol
    d["bolum"] = bolum
    return d


def main():
    D = pd.concat([oku(b, k) for b in ("val", "test") for k in ("C", "F1")])
    D = D[~D.metrik.str.startswith("bayes_")]
    # türetilmiş (reg): MSE'ye katkı = SSE payı × RMSE² → hata azalmasının hangi dilimden geldiği (pay değil mutlak)
    tur = []
    for (b, k, j, s), g in D[D.set.isin(K.REG)].groupby(["bolum", "kolk", "set", "seed"]):
        m = dict(zip(g.metrik, g.deger))
        mse = m["RMSE"] ** 2
        tur.append({"kol": g.kol.iloc[0], "bolum": b, "set": j, "seed": s, "metrik": "MSE", "deger": mse, "kolk": k})
        for ad in ["SSE_payi_en_kotu_%1", "SSE_payi_en_kotu_%5"] + [f"SSE_payi_hedef_q{i}" for i in range(1, 6)] + \
                (["cpu_y<=5_SSE_payi"] if j == "cpu_act" else []):
            tur.append({"kol": g.kol.iloc[0], "bolum": b, "set": j, "seed": s, "metrik": "MSE_katkisi:" + ad.replace("SSE_payi_", "").replace("_SSE_payi", ""),
                        "deger": m[ad] * mse, "kolk": k})
    D = pd.concat([D, pd.DataFrame(tur)], ignore_index=True)
    runs = K.kosumlari_bul(WS, False)
    runs.pop("_basarisiz", None)
    T = K.Tablo(K.skorlari_oku(runs, False))
    den = []

    # ── denetim 1: kırılımdaki skor = donmuş tablodaki kayıtlı skor (val ve test; C@1, F1@100) ──
    for bolum, f in (("val", T.v), ("test", T.t)):
        for kolk, kol, n in (("C", K.C, 1), ("F1", K.F1, 100)):
            mx = 0.0
            for j in K.SETS:
                met = "acc" if j in K.CLF else "R2"
                x = D[(D.bolum == bolum) & (D.kolk == kolk) & (D.set == j) & (D.metrik == met)].sort_values("seed").deger.to_numpy()
                mx = max(mx, float(np.max(np.abs(x - f(kol, n)[j]))))
            den.append({"denetim": f"{bolum} {kolk} skor (acc/R²) = k5 Tablo kayıtlı", "maks_abs_fark": mx, "tamam": mx < 5e-6})
            assert mx < 5e-6, (bolum, kolk, mx)   # CSV 6 ondalık
    # ── denetim 2: test ECE/Brier = k5-ek/kalibrasyon_test.csv (donmuş betik çıktısı) ──
    kal = pd.read_csv(WS / "sonuclar" / "k5-ek" / "kalibrasyon_test.csv")
    for kolk, ad in (("C", "C"), ("F1", "F1@100")):
        for j in K.CLF:
            k = kal[(kal.kol == ad) & (kal.set == j)].iloc[0]
            for met, kk in (("ECE15_k5tanim", "ECE15_test_ort"), ("Brier", "Brier_test_ort")):
                v = D[(D.bolum == "test") & (D.kolk == kolk) & (D.set == j) & (D.metrik == met)].deger.mean()
                ok = abs(round(v, 4) - k[kk]) < 1.5e-4
                den.append({"denetim": f"test {kolk} {j} {met} = kalibrasyon_test {kk}", "maks_abs_fark": abs(v - k[kk]), "tamam": ok})
                assert ok, (kolk, j, met, v, k[kk])

    # ── önce/sonra tablosu ──
    satir = []
    for (bolum, j, met), g in D.groupby(["bolum", "set", "metrik"], sort=False):
        c = g[g.kolk == "C"].sort_values("seed").deger.to_numpy()
        f = g[g.kolk == "F1"].sort_values("seed").deger.to_numpy()
        if len(c) != 5 or len(f) != 5:
            continue
        d = f - c
        ok = ~np.isnan(d)
        dd = d[ok]
        tp = float(stats.ttest_rel(f[ok], c[ok]).pvalue) if len(dd) > 1 and np.std(dd) > 0 else np.nan
        wp = float(stats.wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0
        y = -1 if met.startswith("MSE_katkisi") else YON.get(met, 0)
        satir.append({"bolum": bolum, "set": j, "gorev": "clf" if j in K.CLF else "reg",
                      "val_boyu": "kucuk4" if j in KUCUK4 else "buyuk4", "metrik": met,
                      "C_ort": np.nanmean(c), "C_std": np.nanstd(c, ddof=1), "F1_ort": np.nanmean(f), "F1_std": np.nanstd(f, ddof=1),
                      "delta_ort": np.nanmean(d), "delta_std": np.nanstd(d, ddof=1) if len(dd) > 1 else np.nan,
                      "oran_F1/C": np.nanmean(f) / np.nanmean(c) if np.nanmean(c) != 0 else np.nan,
                      "pozitif_seed": int((dd > 0).sum()), "negatif_seed": int((dd < 0).sum()), "n_cift": int(len(dd)),
                      "t_p_eslestirilmis": tp, "wilcoxon_p": wp, "yon(+1 yuksek iyi)": y,
                      "iyilesti": (None if y == 0 or np.nanmean(d) == 0 else bool(np.nanmean(d) * y > 0)),
                      "iyi_yonde_seed": (None if y == 0 else int(((dd * y) > 0).sum()))})
    S = pd.DataFrame(satir)
    S.to_csv(WS / "sonuclar" / "hata-analizi-kazanan.csv", index=False, float_format="%.6g")

    # ── val → test iyimserliği (set başına; acc/R²): (val − test)_F1 − (val − test)_C ──
    iy = []
    for j in K.SETS:
        vc, tc, vf, tf = T.v(K.C, 1)[j], T.t(K.C, 1)[j], T.v(K.F1, 100)[j], T.t(K.F1, 100)[j]
        d = (vf - tf) - (vc - tc)
        iy.append({"set": j, "val_boyu": "kucuk4" if j in KUCUK4 else "buyuk4", "C_val": vc.mean(), "C_test": tc.mean(),
                   "F1_val": vf.mean(), "F1_test": tf.mean(), "dval": (vf - vc).mean(), "dtest": (tf - tc).mean(),
                   "dtest/dval": (tf - tc).mean() / (vf - vc).mean(), "iyimserlik_farki_ort": d.mean(),
                   "iyimserlik_farki_std": d.std(ddof=1), "pozitif_seed": int((d > 0).sum()), "gT_j": None})
    pd.DataFrame(iy).to_csv(O / "iyimserlik.csv", index=False, float_format="%.6g")

    # ── seçilen konfigürasyonlar (F1@100; test_skorlari anahtarı) ──
    hp = []
    for s in K.S5:
        for r in csv.DictReader(open(runs[s] / "test_skorlari.csv", encoding="utf-8")):
            if r["kol"] != K.F1 or int(r["n"]) != 100 or r["rol"] != "secim":
                continue
            parca = r["anahtar"].split("|")
            cfg = dict(p.split("=", 1) for p in parca[3:] if "=" in p)
            rec = {"set": r["set"], "seed": s, "deneme": int(r["deneme"]),
                   "kaynak": ("C (deneme 0)" if int(r["deneme"]) == 0 else "LLM (1–5)" if int(r["deneme"]) <= 5 else
                              "L_s (6–9)" if int(r["deneme"]) <= 9 else "TPE (10–99)"),
                   "secim": "CS (5-kat CV)" if r["set"] in KUCUK4 else "val-argmax"}
            for k in ("learning_rate", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "colsample_bylevel",
                      "reg_alpha", "reg_lambda", "gamma", "n_estimators", "transformed_target"):
                rec[k] = cfg.get(k, "")
            if rec["kaynak"].startswith("C"):
                rec.update({"learning_rate": 0.3, "max_depth": 6, "min_child_weight": 1, "n_estimators": 100})
            try:
                rec["lr_x_agac"] = float(rec["learning_rate"]) * float(rec["n_estimators"])
            except ValueError:
                rec["lr_x_agac"] = np.nan
            hp.append(rec)
    H = pd.DataFrame(hp).sort_values(["set", "seed"])
    H.to_csv(O / "secilen_hp.csv", index=False)
    ib = pd.read_csv(WS / "sonuclar" / "hata-analizi-ek" / "hp_iyi_bolge.csv")
    hz = []
    for j in K.SETS:
        h = H[H.set == j]
        row = {"set": j, "kaynak_dagilimi": "; ".join(f"{k} {v}" for k, v in h.kaynak.value_counts().items())}
        for k in ("learning_rate", "max_depth", "min_child_weight", "lr_x_agac"):
            row[f"{k}_medyan_F1"] = float(np.median(pd.to_numeric(h[k])))
            m = ib[(ib.set == j) & (ib.hp == k)]
            if len(m):
                row[f"{k}_grinsztajn_ust5_medyan"] = float(m.iloc[0]["ust%5_medyan"])
                row[f"{k}_default"] = float(m.iloc[0]["default"])
        hz.append(row)
    pd.DataFrame(hz).to_csv(O / "hp_ozet.csv", index=False, float_format="%.5g")
    pd.DataFrame(den).to_csv(O / "denetim.csv", index=False)

    # ── stdout özet ──
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 30)
    ana = ["acc", "R2", "hata_sinif0(FPR)", "hata_sinif1(FNR)", "ECE15", "ECE15_k5tanim", "Brier", "logloss", "asiri_guven(ort_guven-acc)",
           "guven<0.6_pay", "guven>=0.9_pay", "kol_uyusmazligi_tahmin_farkli_oran", "kol_uyusmazligi_pred_fark_rmse/y_std",
           "SSE_payi_en_kotu_%1", "SSE_payi_en_kotu_%5", "SSE_payi_hedef_q1", "SSE_payi_hedef_q5", "kalinti_basiklik(fazla)",
           "cpu_y<=5_SSE_payi", "RMSLE", "negatif_tahmin_orani", "RMSE"]
    print(S[S.metrik.isin(ana)][["bolum", "set", "metrik", "C_ort", "F1_ort", "delta_ort", "delta_std", "pozitif_seed",
                                  "t_p_eslestirilmis", "iyilesti"]].to_string(float_format=lambda x: f"{x:.4f}"))
    print(pd.DataFrame(iy).to_string(float_format=lambda x: f"{x:.5f}"))
    print(pd.DataFrame(hz).to_string())
    print(pd.DataFrame(den).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
