#!/usr/bin/env python
"""H05 köprüsü — Probst, Boulesteix & Bischl 2019 (JMLR 20(53)) Tablo 7 (accuracy) "optimal default" HP vektörü, n = 1.

Ebeveyn: baseline (rakip C: xgboost 3.4.1, exact, base_score 0.5, lr 0.3, 100 ağaç, depth 6, mcw 1, one-hot, ES yok).
Tek değişen: C'nin kütüphane-default HP vektörü yerine PROBST_T7 (aşağıda). Diğer her şey C ile aynı: ortak.default_config
(repo config_*_default; exact, base_score 0.5, gamma 0, one-hot, ES yok, transformed_target False; random_state
ayarlanmaz) + model__* geçersiz kılmaları; repo train_model.
Kontroller: probst_param_esit (kurulan XGB get_params() == PROBST_T7, 8/8 set), agac_sayisi_probst (num_boosted_rounds;
8 sette aynıysa o değer, değilse en küçüğü), maliyet_tahmin_orani = egitim_sure_sn / 120 (kart).
Çıktı: metrics.json, meta.json, tahmin_val/<set>.npz (val_idx, y_val, y_pred, clf p1; M7). Test yüklenmez.

  python varyantlar/h05-probst/kos.py --seed 0 --setler all --out {RUN_DIR}/metrics.json
  tur2-v3 (Bike hariç 7 set; kullanıcı kararı 2026-10-06):
  python varyantlar/h05-probst/kos.py --seed 1 --setler MagicTelescope,electricity,bank-marketing,compas-two-years,eye_movements,cpu_act,house_sales --out {RUN_DIR}/metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h04-es-hpo"))
import cs_ortak as co  # noqa: E402
from cs_ortak import ortak  # noqa: E402

# Probst et al. 2019, Tablo 7 (s. 24), xgboost satırı, Def.O sütunu (accuracy). R → Python: eta→learning_rate,
# lambda→reg_lambda, alpha→reg_alpha, nrounds→n_estimators; booster gbtree (varsayılan).
PROBST_T7 = {"n_estimators": 3342, "learning_rate": 0.031, "subsample": 0.89, "max_depth": 14,
             "min_child_weight": 1.264, "colsample_bytree": 0.712, "colsample_bylevel": 0.827,
             "reg_lambda": 2.224, "reg_alpha": 0.021}


def ozet_anahtarlar(skor: dict, setler) -> dict:
    """Özet anahtarları (tur2-v3, kullanıcı kararı 2026-10-06: H05 Bike hariç 7 sette).
    * 8 set (tur2-v2 s0): eski anahtarlar aynen — val_score_ort_clf, val_score_ort_reg (3 reg), val_Gw (8 set).
    * 7 set = ortak.SET7_BIKESIZ: val_score_ort_clf (5 clf; Bike reg olduğu için tanım değişmez), val_Gw7
      (1/7 Σ_{j≠Bike} val_score__j/g_j), val_score_ort_reg7 (cpu_act, house_sales). 3-reg tanımlı val_score_ort_reg ve
      8-set val_Gw YAZILMAZ (ebeveynin 8-set değerleriyle karşılaştırılamaz; eşleştirilmiş G = Δ val_Gw7, baseline'ın
      val_Gw7'si val_score__* anahtarlarından türetilir: h05-probst/gw7_turet.py).
    * Diğer alt kümeler (duman): eski davranış (ozet_ort + val_Gw_altkume).
    h05_bike_haric (0/1) her durumda yazılır (tur2-v3 beklenti kapısı: 1 olmalı)."""
    son = {}
    if set(setler) == set(ortak.SET7_BIKESIZ):
        son["val_score_ort_clf"] = ortak.ozet_ort(skor)["val_score_ort_clf"]
        son.update(ortak.ozet7(skor))
    else:
        son.update(ortak.ozet_ort(skor))
        k, g = ortak.val_gw(skor)
        son[k] = g
    son["h05_bike_haric"] = int(ortak.BIKE not in setler)
    return son


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--setler", default="all")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t_bas = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler)
    train_model, *_ = ortak.repo()
    son, skor, meta = {}, {}, {"kart": "H05", "kol": "h05-probst", "seed": a.seed, "setler": setler, "probst_t7": PROBST_T7,
                                "surum": co.surum_bilgi(), "setler_detay": {}}
    esit, agaclar = [], []
    for j, s in enumerate(setler):
        h = ortak.Hazir(s, a.seed)
        cfg = ortak.default_config(h)
        cfg.update({f"model__{k}": v for k, v in PROBST_T7.items()})
        t0 = time.time()
        m = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, cfg, 0)
        fs = time.time() - t0
        x = co.xgb_ic(m)
        gp = x.get_params()
        esit.append(all(gp.get(k) == v for k, v in PROBST_T7.items()) and gp.get("tree_method") == "exact"
                    and gp.get("base_score") == 0.5 and gp.get("early_stopping_rounds") is None)
        nb = int(x.get_booster().num_boosted_rounds())
        agaclar.append(nb)
        v = co.tahmin_yaz(rd, s, h, m)
        tr = h.skor(h.y_tr, np.asarray(m.predict(h.x_tr)).reshape(-1))
        skor[s] = v
        son[f"train_score__{s}"] = tr
        son[f"fit_sn__{s}"] = round(fs, 3)
        meta["setler_detay"][s] = {"val": v, "train": tr, "fit_sn": round(fs, 3), "agac": nb,
                                   "get_params_secili": {k: gp.get(k) for k in list(PROBST_T7) + ["tree_method", "base_score", "gamma"]}}
        print(f"[h05] {j+1}/{len(setler)} {s:22s} val={v:.6f} train={tr:.4f} fit={fs:.1f}s agac={nb}", flush=True)
        ortak.progress_yaz(rd, {"adim": j + 1, "toplam": len(setler), "set": s, "val_score": v, "fit_sn": round(fs, 2)})
    son.update(ozet_anahtarlar(skor, setler))
    son.update({f"val_score__{s}": skor[s] for s in setler})
    son["probst_param_esit"] = int(all(esit))
    son["agac_sayisi_probst"] = agaclar[0] if len(set(agaclar)) == 1 else min(agaclar)
    son["param_sayisi"] = int(sum(agaclar))
    son["fit_sn_toplam"] = round(float(sum(son[f"fit_sn__{s}"] for s in setler)), 3)
    alt = f"{len(setler)} set; aramasız n=1 (Probst 2019 T7)"
    if ortak.BIKE not in setler:
        alt += "; Bike hariç (kullanıcı kararı 2026-10-06: Probst default bu donanımda >2 GB model, uygulanamadı)"
    co.ortak_metrik(son, "h05-probst", setler, time.time() - t_bas, alt)
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[h05] bitti {son['egitim_sure_sn']}s " + json.dumps({k: son[k] for k in son if k.startswith(
        ("val_score_ort", "val_Gw", "probst", "agac_sayisi", "maliyet"))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
