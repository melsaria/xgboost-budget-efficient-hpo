"""K3.5 S5 — aşırı/eksik uyum teşhisi + kaba potansiyel (YALNIZ VAL; foreground, <5 dk).

Rakip C yeniden kurulur (xgboost 3.4.1, tree_method=exact, base_score=0.5, n_jobs=4; kategorik benchmark
setlerinde repo'nun one-hot ColumnTransformer'ı: önce one-hot, sonra passthrough) ve önce runs/*_baseline_s*
val skoru bit-bit tekrarlanır (doğrulama). Sonra:
  (a) lr=0.3 eğrisi: aynı modelde ağaç sayısı {25,50,100,200,400} → train/val skoru
  (b) lr=0.05, 1500 ağaç: ES (train'in SON %20'si iç doğrulama, 50 tur; Grinsztajn train.py tarzı) → val
      + val-oracle en iyi kontrol noktası (İYİMSER üst sınır; seçim val'de)
  (c) kategorik setlerde one-hot yerine ordinal (tamsayı kodu) girdisi, default HP
  (d) Bike: log1p hedef (default HP), tahmin expm1 ile geri → val R²
Çıktı: sonuclar/hata-analizi-ek/uyum_teshis.csv (runs/'a yazmaz). Test yüklenmez.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import veri  # noqa: E402

SEEDS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else "0,1,2")]
KAT_BENCH = {ad: h.endswith("kategorik") for ad, (h, _) in veri.SETLER.items()}
RUNS = {int(r.name.split("_s")[-1]): json.loads((r / "metrics.json").read_text()) for r in WS.glob("runs/*_baseline_s*")}
T0 = time.time()
out = []


def numpy_x(df, kat):
    return np.column_stack([df[c].cat.codes.to_numpy().astype(np.float32) if c in kat else df[c].to_numpy().astype(np.float32)
                            for c in df.columns])


def skor(gorev, y, yh):
    return r2_score(y, yh) if gorev == "reg" else float(np.mean(yh == y))


def model(gorev, **kw):
    M = xgb.XGBRegressor if gorev == "reg" else xgb.XGBClassifier
    return M(tree_method="exact", base_score=0.5, n_jobs=4, **kw)


def tahmin(m, gorev, X, it=None):
    ir = None if it is None else (0, it)
    return m.predict(X, iteration_range=ir) if ir else m.predict(X)


for seed in SEEDS:
    for ad, (_, gorev) in veri.SETLER.items():
        Xtr, ytr, Xva, yva, Xte, yte, kat, _ = veri.load(ad, seed)
        assert Xte is None
        xtr, xva = numpy_x(Xtr, kat), numpy_x(Xva, kat)
        ytr = ytr.to_numpy() if gorev == "reg" else ytr.to_numpy().astype(np.int64)
        yva = yva.to_numpy() if gorev == "reg" else yva.to_numpy().astype(np.int64)
        if KAT_BENCH[ad]:
            ci = [i for i, c in enumerate(Xtr.columns) if c in kat]
            ct = ColumnTransformer([("one_hot", OneHotEncoder(categories="auto", handle_unknown="ignore"), ci)],
                                   remainder="passthrough").fit(xtr)
            ftr, fva = ct.transform(xtr), ct.transform(xva)
        else:
            ftr, fva = xtr, xva
        rec = lambda **k: out.append({"set": ad, "gorev": gorev, "seed": seed, **k})  # noqa: E731

        # (a) default lr=0.3, 400 ağaç; ilk 100 = default C
        m = model(gorev, n_estimators=400).fit(ftr, ytr)
        for it in (25, 50, 100, 200, 400):
            rec(deney="lr0.3_agac", agac=it, train=skor(gorev, ytr, tahmin(m, gorev, ftr, it)),
                val=skor(gorev, yva, tahmin(m, gorev, fva, it)))
        v100 = skor(gorev, yva, tahmin(m, gorev, fva, 100))
        ref = RUNS[seed][f"val_score__{ad}"]
        rec(deney="dogrulama_C_tekrar", agac=100, train=np.nan, val=v100, ref_run=ref, fark=v100 - ref)

        # (b) lr=0.05 1500 ağaç + ES (train'in son %20'si) ; val-oracle
        ncut = int(len(ytr) * 0.8)
        m2 = model(gorev, n_estimators=1500, learning_rate=0.05, early_stopping_rounds=50)
        m2.fit(ftr[:ncut], ytr[:ncut], eval_set=[(ftr[ncut:], ytr[ncut:])], verbose=False)
        bi = m2.best_iteration + 1
        rec(deney="lr0.05_ES_ic%20", agac=bi, train=np.nan, val=skor(gorev, yva, tahmin(m2, gorev, fva, bi)))
        m3 = model(gorev, n_estimators=1500, learning_rate=0.05).fit(ftr, ytr)
        cps = (100, 200, 300, 500, 750, 1000, 1500)
        vals = {it: skor(gorev, yva, tahmin(m3, gorev, fva, it)) for it in cps}
        for it in cps:
            rec(deney="lr0.05_tamtrain", agac=it, train=np.nan, val=vals[it])
        rec(deney="lr0.05_tamtrain_ES_agacsayisi", agac=bi, train=np.nan,
            val=skor(gorev, yva, tahmin(m3, gorev, fva, bi)))
        bo = max(vals, key=vals.get)
        rec(deney="lr0.05_val_oracle(iyimser)", agac=bo, train=np.nan, val=vals[bo])

        # (c) ordinal kodlama (one-hot yerine), default HP
        if KAT_BENCH[ad]:
            mo = model(gorev).fit(xtr, ytr)
            rec(deney="ordinal_kodlama_default", agac=100, train=np.nan, val=skor(gorev, yva, mo.predict(xva)))
        # (d) Bike log1p hedef
        if ad == "Bike_Sharing_Demand":
            ml = model(gorev).fit(ftr, np.log1p(ytr))
            rec(deney="log1p_hedef_default", agac=100, train=np.nan, val=r2_score(yva, np.expm1(ml.predict(fva))))
        print(f"s{seed} {ad:20s} C_tekrar_fark={v100-ref:+.2e} ES_agac={bi} t={time.time()-T0:.0f}s", flush=True)
        if time.time() - T0 > 270:
            print("ZAMAN SINIRI (270 s) — durduruldu", flush=True)
            break
    else:
        continue
    break

df = pd.DataFrame(out)
p = WS / "sonuclar" / "hata-analizi-ek" / "uyum_teshis.csv"
if p.exists() and len(sys.argv) > 2 and sys.argv[2] == "ekle":
    df = pd.concat([pd.read_csv(p), df])
df.to_csv(p, index=False, float_format="%.6f")
print(f"bitti {time.time()-T0:.0f}s")
