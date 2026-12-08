#!/usr/bin/env python
"""H07 "S₋ⱼ kuralı" 1–5 → varyantlar/h07-dar/uzay_lodo.json (KOŞUMDAN ÖNCE bir kez; sonra dondurulur, üzerine yazılmaz).

Kural (hipotezler/H07.md, bağlayıcı):
 1. Kaynak: sonuclar/hata-analizi-ek/xgb_8set_hp.csv (Grinsztajn ham random search). Set t'nin üst-%5 kümesi =
    scripts/analiz/bosluk_hp_butce.py seçimi: hp == "random" satırları, v = mean_val_score, top = v >= quantile(v, .95).
    Set başına 10 HP medyanı + ust%5_n, hp_iyi_bolge.csv'yi (%.5g biçimi) yeniden üretmeli → iyi_bolge_esit (assert).
    YALNIZ VAL: test sütunları okunmaz (usecols süzgeci + assert).
 2. Havuz P₋ⱼ: j dışındaki 7 setin üst-%5 satırları, ağırlık w = 1/(7·n_t) (her set eşit oy).
 3. Aranan 4 HP: lr, mcw, reg_alpha log10 ölçekte; max_depth doğrusal; ağırlıklı q05 / q95. Tam sayılar dışa yuvarlanır
    (depth, mcw: alt floor, üst ceil). Grinsztajn sınırlarıyla kesişim. Dağılım: lr, reg_alpha log-uniform float; mcw log
    int; depth uniform int.
 4. Sabit 6 HP: subsample, colsample_bytree, colsample_bylevel, reg_lambda = P₋ⱼ ağırlıklı medyanı; gamma = log10 ölçekte
    ağırlıklı medyan. transformed_target: regresyon j'de diğer regresyon setlerinin üst-%5 çoğunluk değeri (eşit set oyu;
    eşitlikte False); sınıflandırmada False.
 5. Çıktı: uzay_lodo.json (set başına 4 aralık + 6 sabit, kaynak set listesi (j hariç; assert), sha256).
 6. Tutarlılık kontrolü (kural değil): lr aralığı bir sette > 3 log10 birimi ya da depth alt sınırı > 7 → DUR bayrağı
    (rc=4; dosya yine yazılır, kural değiştirilmez; yazar H07b kararı verir).

Uygulama tanımı (kartta açık değil; beyan): "ağırlıklı kuantil" = ters-CDF (interpolasyonsuz) ağırlıklı kuantil,
numpy.quantile(x, q, weights=w, method="inverted_cdf") — numpy'nin ağırlık destekleyen tek yöntemi. Bu tanım monoton
dönüşümlere değişmezdir: log10 ölçekte hesaplanan kuantil, doğrusal ölçekte hesaplananla aynı veri noktasıdır (assert);
değerler dosyaya veri noktasının kendisi olarak yazılır.

  python varyantlar/h07-dar/uzay_uret.py            # yoksa yazar; varsa yeniden hesaplayıp sha eşitliğini doğrular
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
KAYNAK = WS / "sonuclar" / "hata-analizi-ek" / "xgb_8set_hp.csv"
IYI = WS / "sonuclar" / "hata-analizi-ek" / "hp_iyi_bolge.csv"
CIKTI = HERE / "uzay_lodo.json"
SETLER = ["MagicTelescope", "electricity", "bank-marketing", "compas-two-years", "eye_movements",
          "cpu_act", "house_sales", "Bike_Sharing_Demand"]
REG = {"cpu_act", "house_sales", "Bike_Sharing_Demand"}
HP_COL = {"learning_rate": "model__learning_rate", "max_depth": "model__max_depth",
          "min_child_weight": "model__min_child_weight", "subsample": "model__subsample",
          "colsample_bytree": "model__colsample_bytree", "colsample_bylevel": "model__colsample_bylevel",
          "reg_alpha": "model__reg_alpha", "reg_lambda": "model__reg_lambda", "gamma": "model__gamma",
          "transformed_target": "transformed_target"}
ARANAN = {"learning_rate": ("log_float", 1e-5, 0.7), "max_depth": ("int", 1, 11),
          "min_child_weight": ("log_int", 1, 100), "reg_alpha": ("log_float", 1e-8, 1e2)}
SABIT_LIN = ["subsample", "colsample_bytree", "colsample_bylevel", "reg_lambda"]


def wq(x, w, q):
    return float(np.quantile(np.asarray(x, dtype=np.float64), q, weights=np.asarray(w, dtype=np.float64),
                             method="inverted_cdf"))


def wq_log(x, w, q):
    """log10 ölçekte ağırlıklı kuantil; döndürülen değer veri noktasının kendisi (ters-CDF monoton değişmez)."""
    ql = wq(np.log10(x), w, q)
    qd = wq(x, w, q)
    assert math.isclose(10 ** ql, qd, rel_tol=1e-9), (ql, qd)
    return qd


def ust5(d: pd.DataFrame, s: str) -> pd.DataFrame:
    ds = d[d.data__keyword == s]
    rnd = ds[ds.hp == "random"].reset_index(drop=True)
    v = rnd.mean_val_score.to_numpy()
    thr = np.quantile(v, 0.95)
    return rnd[v >= thr]


def uret() -> dict:
    d = pd.read_csv(KAYNAK, usecols=lambda c: "test" not in c)
    assert not any("test" in c for c in d.columns), "TEST sütunu okunmamalı"
    top = {s: ust5(d, s) for s in SETLER}
    # kural 1: hp_iyi_bolge.csv yeniden üretimi (medyan + n, %.5g)
    with open(IYI, newline="", encoding="utf-8") as f:
        iyi = {(r["set"], r["hp"]): r for r in csv.DictReader(f)}
    fark = []
    for s in SETLER:
        for h, col in HP_COL.items():
            r = iyi[(s, h)]
            med = "%.5g" % float(top[s][col].astype(float).median())
            if med != r["ust%5_medyan"] or str(len(top[s])) != r["ust%5_n"]:
                fark.append((s, h, med, r["ust%5_medyan"], len(top[s]), r["ust%5_n"]))
    iyi_bolge_esit = int(not fark)
    assert iyi_bolge_esit, f"hp_iyi_bolge.csv yeniden üretilemedi: {fark}"

    out = {}
    bayrak = []
    for j in SETLER:
        kaynak = [t for t in SETLER if t != j]
        assert j not in kaynak and len(kaynak) == 7
        P = pd.concat([top[t].assign(_set=t, _w=1.0 / (7 * len(top[t]))) for t in kaynak], ignore_index=True)
        lodo_kendi = int((P._set == j).sum())
        assert lodo_kendi == 0
        w = P._w.to_numpy()
        assert math.isclose(w.sum(), 1.0, rel_tol=1e-12)
        aralik = {}
        for h, (tip, glo, ghi) in ARANAN.items():
            x = P[HP_COL[h]].astype(float).to_numpy()
            if tip == "int":
                lo, hi = wq(x, w, 0.05), wq(x, w, 0.95)
            else:
                lo, hi = wq_log(x, w, 0.05), wq_log(x, w, 0.95)
            if tip in ("int", "log_int"):
                lo, hi = int(math.floor(round(lo, 9))), int(math.ceil(round(hi, 9)))
                lo, hi = max(lo, glo), min(hi, ghi)
            else:
                lo, hi = float(max(lo, glo)), float(min(hi, ghi))
            assert lo <= hi, (j, h, lo, hi)
            aralik[h] = {"alt": lo, "ust": hi, "tip": tip}
        sabit = {}
        for h in SABIT_LIN:
            sabit[h] = wq(P[HP_COL[h]].astype(float).to_numpy(), w, 0.5)
        sabit["gamma"] = wq_log(P[HP_COL["gamma"]].astype(float).to_numpy(), w, 0.5)
        if j in REG:
            rk = [t for t in kaynak if t in REG]
            pay = float(np.mean([top[t]["transformed_target"].astype(float).mean() for t in rk]))  # eşit set oyu
            sabit["transformed_target"] = bool(pay > 0.5)
            tt_not = {"kaynak_reg_setler": rk, "true_payi_esit_oy": pay}
        else:
            sabit["transformed_target"] = False
            tt_not = {"kaynak_reg_setler": [], "not": "sınıflandırma: etkisiz, False"}
        lr_gen = math.log10(aralik["learning_rate"]["ust"] / aralik["learning_rate"]["alt"])
        if lr_gen > 3.0:
            bayrak.append(f"{j}: lr aralığı {lr_gen:.2f} log10 birimi > 3")
        if aralik["max_depth"]["alt"] > 7:
            bayrak.append(f"{j}: depth alt sınırı {aralik['max_depth']['alt']} > 7")
        out[j] = {"kaynak_setler": kaynak, "kaynak_ust5_n": {t: int(len(top[t])) for t in kaynak},
                  "havuz_n": int(len(P)), "lodo_kendi_set_n": lodo_kendi, "aralik": aralik, "sabit": sabit,
                  "transformed_target_turetim": tt_not, "lr_genislik_log10": lr_gen}
    govde = {"setler": out, "iyi_bolge_esit": iyi_bolge_esit, "tutarlilik_bayrak": bayrak,
             "kaynak_csv_sha256": hashlib.sha256(KAYNAK.read_bytes()).hexdigest(),
             "iyi_bolge_csv_sha256": hashlib.sha256(IYI.read_bytes()).hexdigest(),
             "kural": "H07 S₋ⱼ kuralı 1–5; ağırlıklı kuantil = numpy inverted_cdf (interpolasyonsuz; log/doğrusal ölçek aynı nokta)",
             "numpy": np.__version__, "pandas": pd.__version__}
    govde["sha256_govde"] = hashlib.sha256(json.dumps(govde["setler"], sort_keys=True).encode()).hexdigest()
    return govde


def main():
    g = uret()
    if CIKTI.exists():
        eski = json.loads(CIKTI.read_text(encoding="utf-8"))
        assert eski["sha256_govde"] == g["sha256_govde"], "uzay_lodo.json DONDURULMUŞ dosyadan farklı — üzerine yazılmaz"
        print(f"{CIKTI.name}: mevcut, aynı (sha {g['sha256_govde'][:12]})")
    else:
        CIKTI.write_text(json.dumps(g, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"yazıldı: {CIKTI} (sha_govde {g['sha256_govde'][:12]}; dosya sha256 "
              f"{hashlib.sha256(CIKTI.read_bytes()).hexdigest()})")
    for j, v in g["setler"].items():
        a, s = v["aralik"], v["sabit"]
        print(f"{j:20s} lr[{a['learning_rate']['alt']:.3g},{a['learning_rate']['ust']:.3g}] ({v['lr_genislik_log10']:.2f}) "
              f"depth[{a['max_depth']['alt']},{a['max_depth']['ust']}] mcw[{a['min_child_weight']['alt']},"
              f"{a['min_child_weight']['ust']}] ra[{a['reg_alpha']['alt']:.2g},{a['reg_alpha']['ust']:.2g}] | "
              f"ss {s['subsample']:.3f} cbt {s['colsample_bytree']:.3f} cbl {s['colsample_bylevel']:.3f} "
              f"lam {s['reg_lambda']:.3f} gam {s['gamma']:.2g} tt {s['transformed_target']}")
    print(f"iyi_bolge_esit={g['iyi_bolge_esit']}  tutarlılık bayrakları: {g['tutarlilik_bayrak'] or 'yok'}")
    return 4 if g["tutarlilik_bayrak"] else 0


if __name__ == "__main__":
    sys.exit(main())
