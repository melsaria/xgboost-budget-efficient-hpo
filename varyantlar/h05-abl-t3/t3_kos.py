#!/usr/bin/env python
"""H05 ablasyon (1) — Probst et al. 2019 Tablo 3 (AUC) "optimal default" HP vektörü, n = 1, 7 set (Bike hariç).

H05 kartı "Ablasyon planı" (1): "Tablo 3 (AUC) default'ları (nrounds 4168, eta 0.018, subsample 0.839, max_depth 13,
mcw 2.06, colsample_bytree 0.752, colsample_bylevel 0.585, lambda 0.982, alpha 1.113): default'un hangi metrikle
meta-öğrenildiğine duyarlılık" — TUT ya da ÖLDÜR fark etmeksizin, ayrı varyant adıyla. Kullanıcı kararı 2026-10-06:
H05 Bike hariç 7 sette (Probst default Bike'ta > 2 GB model). Tahlil-tur3 §7–8: F5, hiçbir kolla eşzamanlı değil.

Ebeveyn: h05-probst (aynı seed; final haritası). TEK FARK: HP vektörü T7 (accuracy) → T3 (AUC). Diğer her şey h05-probst ile
aynı: ortak.default_config (rakip C: exact, base_score 0.5, gamma 0, one-hot, ES yok, transformed_target False) + model__*
geçersiz kılmaları; repo train_model; setler ortak.SET7_BIKESIZ; özet anahtarları h05-probst/kos.ozet_anahtarlar ile aynı
(val_score_ort_clf, val_Gw7, val_score_ort_reg7).
Kontroller: probst_t3_param_esit (kurulan XGB get_params() == PROBST_T3, exact, base_score 0.5, ES yok; 7/7),
agac_sayisi_t3 (num_boosted_rounds), h05t3_bike_haric, rss_maks_mb (ru_maxrss; her fit sonrası del + gc).
Betimsel: d_vs_t7__<set> = val(T3) − val(T7, ebeveyn koşum), G7_t3_vsC = val_Gw7(T3) − val_Gw7(baseline).
maliyet_tahmin_orani = egitim_sure_sn / 100 (tahlil-tur3 §8: 79 s × 4168/3342). Test yüklenmez; test_ anahtarı yok.

  python varyantlar/h05-abl-t3/t3_kos.py --seed 0 --out {RUN_DIR}/metrics.json
"""
from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "final-n100"))
sys.path.insert(0, str(HERE.parent / "h05-probst"))
import n100_ortak as no  # noqa: E402
from n100_ortak import co, ortak  # noqa: E402
import kos as h05  # noqa: E402  (ozet_anahtarlar, PROBST_T7 — ebeveyn kodu, değiştirilmez)

# Probst et al. 2019, Tablo 3 (s. 15), xgboost Def.O (AUC); H05 kartı Ablasyon planı (1) birebir.
# R → Python: nrounds→n_estimators, eta→learning_rate, lambda→reg_lambda, alpha→reg_alpha.
PROBST_T3 = {"n_estimators": 4168, "learning_rate": 0.018, "subsample": 0.839, "max_depth": 13,
             "min_child_weight": 2.06, "colsample_bytree": 0.752, "colsample_bylevel": 0.585,
             "reg_lambda": 0.982, "reg_alpha": 1.113}
TAHMIN_SN = 100.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--setler", default=",".join(ortak.SET7_BIKESIZ))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t_bas = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler)
    if ortak.BIKE in setler:
        raise SystemExit("HATA: Bike bu kolda koşulmaz (kullanıcı kararı 2026-10-06; > 2 GB model)")
    assert set(PROBST_T3) == set(h05.PROBST_T7)
    train_model, *_ = ortak.repo()
    P = no.harita("h05-probst", a.seed)
    pm = no.metrics(P)
    base_d = no.harita("baseline", a.seed)
    bm = no.metrics(base_d)
    son, skor = {}, {}
    meta = {"kart": "H05 ablasyon (1)", "kol": "h05-abl-t3", "seed": a.seed, "setler": setler, "probst_t3": PROBST_T3,
            "ebeveyn_run": P.name, "baseline_run": base_d.name, "surum": co.surum_bilgi(), "setler_detay": {}}
    esit, agaclar = [], []
    ortak.progress_yaz(rd, {"adim": 0, "toplam": len(setler), "val_score": 1.0})
    for j, s in enumerate(setler):
        h = ortak.Hazir(s, a.seed)
        cfg = ortak.default_config(h)
        cfg.update({f"model__{k}": v for k, v in PROBST_T3.items()})
        t0 = time.time()
        m = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, cfg, 0)
        fs = time.time() - t0
        x = co.xgb_ic(m)
        gp = x.get_params()
        esit.append(all(gp.get(k) == v for k, v in PROBST_T3.items()) and gp.get("tree_method") == "exact"
                    and gp.get("base_score") == 0.5 and gp.get("early_stopping_rounds") is None)
        nb = int(x.get_booster().num_boosted_rounds())
        agaclar.append(nb)
        v = co.tahmin_yaz(rd, s, h, m)
        tr = h.skor(h.y_tr, np.asarray(m.predict(h.x_tr)).reshape(-1))
        del m, x
        gc.collect()
        skor[s] = v
        son[f"train_score__{s}"] = tr
        son[f"fit_sn__{s}"] = round(fs, 3)
        son[f"d_vs_t7__{s}"] = v - pm[f"val_score__{s}"]
        rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        meta["setler_detay"][s] = {"val": v, "train": tr, "fit_sn": round(fs, 3), "agac": nb, "rss_sonra_mb": rss,
                                   "get_params_secili": {k: gp.get(k) for k in list(PROBST_T3) + ["tree_method", "base_score", "gamma"]}}
        print(f"[h05-t3] {j+1}/{len(setler)} {s:22s} val={v:.6f} (T7 {pm[f'val_score__{s}']:.6f}) train={tr:.4f} "
              f"fit={fs:.1f}s agac={nb} rss_maks={rss:.0f}MB", flush=True)
        ortak.progress_yaz(rd, {"adim": j + 1, "toplam": len(setler), "set": s, "val_score": v, "fit_sn": round(fs, 2)})
    son.update(h05.ozet_anahtarlar(skor, setler))
    son.update({f"val_score__{s}": skor[s] for s in setler})
    son["h05t3_bike_haric"] = son.pop("h05_bike_haric")
    son["probst_t3_param_esit"] = int(all(esit))
    son["agac_sayisi_t3"] = agaclar[0] if len(set(agaclar)) == 1 else min(agaclar)
    son["param_sayisi"] = int(sum(agaclar))
    son["fit_sn_toplam"] = round(float(sum(son[f"fit_sn__{s}"] for s in setler)), 3)
    if set(setler) == set(ortak.SET7_BIKESIZ):
        gw7_base = ortak.ozet7({s: bm[f"val_score__{s}"] for s in setler})["val_Gw7"]
        gw7_t7 = ortak.ozet7({s: pm[f"val_score__{s}"] for s in setler})["val_Gw7"]
        son["G7_t3_vsC"] = son["val_Gw7"] - gw7_base
        son["G7_t3_vs_t7"] = son["val_Gw7"] - gw7_t7
    son["rss_maks_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    alt = f"{len(setler)} set; aramasız n=1 (Probst 2019 T3, AUC); Bike hariç (kullanıcı kararı 2026-10-06)"
    co.ortak_metrik(son, "h05-abl-t3", setler, time.time() - t_bas, alt)
    son["maliyet_tahmin_orani"] = float(son["egitim_sure_sn"] / TAHMIN_SN)
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[h05-t3] bitti {son['egitim_sure_sn']}s " + json.dumps({k: son[k] for k in son if k.startswith(
        ("val_score_ort", "val_Gw7", "G7_", "probst", "agac_sayisi", "maliyet", "rss", "h05t3"))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
