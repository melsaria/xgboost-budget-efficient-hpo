#!/usr/bin/env python
"""H01 köprüsü — `--rejim default` (= rakip C, bit-bit) | `--rejim es` (= H01: lr 0.05 + iç-%20 ES → tam train refit).

Kart: hipotezler/H01.md (ön-kayıt). Tek değişen: boosting adım rejimi. Diğer her şey C ile aynı (repo create_model/
train_model, exact, base_score 0.5, max_depth 6, mcw 1, one-hot, n_jobs 4).

es modu = scripts/analiz/uyum_teshis.py satır 80–92:
  ncut = int(0.8*len(ytr)); one-hot ColumnTransformer TÜM train'de fit (repo train.py sırası: önce one-hot, sonra sayısal);
  XGB(n_estimators=1500, learning_rate=0.05, early_stopping_rounds=50).fit(ftr[:ncut], eval_set=[(ftr[ncut:], ytr[ncut:])])
  bi = best_iteration + 1; tam train'de repo train_model ile model__n_estimators=bi, model__learning_rate=0.05 (kartın
  birincil yolu; uyum_teshis'in 1500-ağaç + iteration_range=(0,bi) yoluyla eşdeğer). Val yalnız en sonda skorlanır.
Ölçüm: val_Gw (Ek A), agac_sayisi__<set>, fit_sn__<set>, train_score__<set>; es modunda aynı süreçte C'nin fit süresi de
ölçülür (sure_orani_vs_C, kartın kill (c) kuralı için; sonuç metriklerini etkilemez).
Doğrulama anahtarları: default → k3_max_abs_fark (K3 `baseline` koşumuna göre, seed 0–4);
es → kesif_max_abs_fark, kesif_agac_farkli_n (uyum_teshis.csv `lr0.05_tamtrain_ES_agacsayisi`, seed 0–4; CSV 6 hane).
Test yüklenmez (veri.load test=None + assert). metrics.json'da test_ anahtarı yok.

  python varyantlar/h01-es-lr005/kos.py --rejim es --seed 0 --setler all --out {RUN_DIR}/metrics.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
import ortak  # noqa: E402

LR, NMAX, SABIR, IC_ORAN = 0.05, 1500, 50, 0.8


def k3_baseline(seed: int):
    for d in sorted((ortak.WS / "runs").glob(f"*_baseline_s{seed}")):
        c = ortak.run_dir_bilgi(d)
        if c.get("kuyruk") == "k3-baseline-c" and (d / "metrics.json").exists():
            return json.loads((d / "metrics.json").read_text())
    return None


def kesif(seed: int):
    yol = ortak.WS / "sonuclar" / "hata-analizi-ek" / "uyum_teshis.csv"
    out = {}
    with open(yol, newline="") as f:
        for r in csv.DictReader(f):
            if r["deney"] == "lr0.05_tamtrain_ES_agacsayisi" and int(r["seed"]) == seed:
                out[r["set"]] = (float(r["val"]), int(float(r["agac"])))
    return out


def es_fit(h: ortak.Hazir):
    """ES ile ağaç sayısını train içinden seç, sonra tam train'de repo yoluyla yeniden eğit."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    train_model, _, _, mkd, _ = ortak.repo()
    x_tr, y_tr = h.x_tr, h.y_tr
    if h.categorical:  # repo train.py satır 164-167 ile aynı kurulum
        ct = ColumnTransformer([("one_hot", OneHotEncoder(categories="auto", handle_unknown="ignore"),
                                 [i for i in range(x_tr.shape[1]) if h.cat_ind[i]]),
                                ("numerical", "passthrough", [i for i in range(x_tr.shape[1]) if not h.cat_ind[i]])])
        ftr = ct.fit_transform(x_tr)
    else:
        ftr = x_tr
    ncut = int(len(y_tr) * IC_ORAN)
    t0 = time.time()
    m_es = mkd["xgb_r" if h.regression else "xgb_c"](n_estimators=NMAX, learning_rate=LR, early_stopping_rounds=SABIR)
    m_es.fit(ftr[:ncut], y_tr[:ncut], eval_set=[(ftr[ncut:], y_tr[ncut:])], verbose=False)
    bi = int(m_es.best_iteration) + 1
    es_sn = time.time() - t0
    cfg = ortak.default_config(h)
    cfg["model__n_estimators"] = bi
    cfg["model__learning_rate"] = LR
    t1 = time.time()
    model = train_model(h.seed, x_tr, y_tr, h.cat_ind, cfg, 0)
    refit_sn = time.time() - t1
    return model, bi, es_sn, refit_sn


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rejim", choices=["default", "es"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--setler", default="all")
    p.add_argument("--out", required=True)
    p.add_argument("--tahmin-dizin", default="tahmin", help="val tahminlerinin RUN_DIR altındaki klasörü (tur 2: tahmin_val)")
    a = p.parse_args()
    import xgboost
    t_bas = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    (rd / a.tahmin_dizin).mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler)
    train_model, _, _, _, _ = ortak.repo()
    m: dict = {}
    skorlar = {}
    meta = {"kart": "H01", "rejim": a.rejim, "seed": a.seed, "setler": setler, "lr": LR, "n_max": NMAX, "sabir": SABIR,
            "ic_dogrulama": "train'in son %20'si", "xgboost": xgboost.__version__, "setler_detay": {}}
    fit_top, fit_c_top = 0.0, 0.0
    for i, ad in enumerate(setler):
        h = ortak.Hazir(ad, a.seed)
        if a.rejim == "default":
            t0 = time.time()
            model = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, ortak.default_config(h), 0)
            fit_sn = time.time() - t0
            agac = 100
            ek_meta = {}
        else:
            model, agac, es_sn, refit_sn = es_fit(h)
            fit_sn = es_sn + refit_sn
            t0 = time.time()
            train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, ortak.default_config(h), 0)  # yalnız süre (kill c)
            fit_c = time.time() - t0
            fit_c_top += fit_c
            m[f"fit_sn_C__{ad}"] = round(fit_c, 3)
            ek_meta = {"es_sn": round(es_sn, 3), "refit_sn": round(refit_sn, 3)}
        fit_top += fit_sn
        xgbm = model.named_steps["model"] if hasattr(model, "named_steps") else model
        assert int(xgbm.get_booster().num_boosted_rounds()) == agac
        yh_va, yh_tr = model.predict(h.x_va), model.predict(h.x_tr)
        v, t = h.skor(h.y_va, yh_va), h.skor(h.y_tr, yh_tr)
        ek = {}
        if h.regression:
            m[f"val_rmse__{ad}"] = float(np.sqrt(np.mean((yh_va.reshape(-1) - h.y_va) ** 2)))
        else:
            ek["p1"] = model.predict_proba(h.x_va)[:, 1].astype(np.float32)
        np.savez_compressed(rd / a.tahmin_dizin / f"{ad}.npz", val_idx=h.val_idx, y_val=h.y_va, y_pred=np.asarray(yh_va), **ek)
        skorlar[ad] = v
        m[f"train_score__{ad}"] = t
        m[f"fit_sn__{ad}"] = round(fit_sn, 3)
        m[f"agac_sayisi__{ad}"] = agac
        meta["setler_detay"][ad] = {"n_train": int(len(h.y_tr)), "n_val": int(len(h.y_va)), "agac": agac,
                                    "val": v, "train": t, **ek_meta}
        print(f"[h01] {i+1}/{len(setler)} {ad:22s} rejim={a.rejim} agac={agac} val={v:.6f} train={t:.4f} fit={fit_sn:.2f}s",
              flush=True)
        ortak.progress_yaz(rd, {"adim": i + 1, "toplam": len(setler), "set": ad, "val_score": v, "loss": 1.0 - v})

    son = {**ortak.ozet_ort(skorlar)}
    k, gw = ortak.val_gw(skorlar)
    son[k] = gw
    son.update({f"val_score__{s}": skorlar[s] for s in setler})
    son.update(m)
    # doğrulamalar (seed 0-4)
    if a.rejim == "default" and a.seed <= 4:
        ref = k3_baseline(a.seed)
        if ref:
            son["k3_max_abs_fark"] = float(max(abs(skorlar[s] - ref[f"val_score__{s}"]) for s in setler))
    if a.rejim == "es" and a.seed <= 4:
        ks = kesif(a.seed)
        if ks:
            son["kesif_max_abs_fark"] = float(max(abs(skorlar[s] - ks[s][0]) for s in setler))
            son["kesif_agac_farkli_n"] = int(sum(m[f"agac_sayisi__{s}"] != ks[s][1] for s in setler))
    if a.rejim == "es":
        son["sure_orani_vs_C"] = float(fit_top / max(fit_c_top, 1e-9))
    sure = round(time.time() - t_bas, 2)
    son.update({"egitim_sure_sn": sure, "fit_sn_toplam": round(fit_top, 3), "n_set": len(setler),
                "param_sayisi": int(sum(m[f"agac_sayisi__{s}"] for s in setler)),  # ağaç toplamı (model boyutu vekili)
                "rejim": a.rejim, "cihaz": ortak.cihaz(), "xgboost_surum": xgboost.__version__,
                "tree_method": "exact", "base_score": 0.5, "alt_grup": "8 set: 5 clf (acc) + 3 reg (R2); val"})
    meta["egitim_sure_sn"] = sure
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[h01] bitti {sure}s {json.dumps({k: son[k] for k in son if k.startswith(('val_score_ort', 'val_Gw', 'k3_', 'kesif', 'sure_orani'))})}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
