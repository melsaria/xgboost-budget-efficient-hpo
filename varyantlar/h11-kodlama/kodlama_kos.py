#!/usr/bin/env python
"""H11 — kategorik kodlama eşdeğerlik negatif kontrolü (kart hipotezler/H11.md; ön-kayıt mtime 2026-10-07 09:42:23 UTC).

Ebeveyn θ_{j,s}: F1 (`h08-tpe-llm-n100`, aynı seed, aynı kuyruk; ortak.kardes_bekle) koşumunun n = 100 CS seçimi
(secilen_deneme__<set>@n100 → F1 trials.csv satırı; meta.json secilen ile eşitliği = h11_secim_ayni). Seçim yeniden
YAPILMAZ. Her set (compas, eye, Bike) için 6 fit (Kol yapısı tablosu):
  ebeveyn        exact + OHE (repo)                          → val, F1'in val_score__<set>@n100'üyle repr (h11_ebeveyn_yeniden_esit)
  ordinal        exact + one_hot_encoder=False               → BİRİNCİL Δ = ordinal − ebeveyn
  hist_ohe       model__tree_method=hist + OHE               → köprü (Δ = hist_ohe − ebeveyn, betimsel)
  hist_ordinal   hist + one_hot_encoder=False                → betimsel (Δ vs hist_ohe)
  yerel          hist + one_hot_encoder=False + enable_categorical + feature_types ('c'/'q')  → İKİNCİL Δ = yerel − hist_ohe
  c_ordinal      rakip C default + one_hot_encoder=False     → betimsel (Δ vs seed'in tur-2 baseline'ı; Z8 tekrarı)
model__* geçersiz kılmaları vekil XGB fabrikasının (functools.partial; tree_method=exact, base_score=0.5, n_jobs=4)
anahtarlarını çağrı anında ezer; rakip/ dokunulmaz. max_cat_to_onehot ayarlanmaz (efektif değer booster config'inden).
Target encoding YOK (h11_te_kullanildi = 0). veri.load(test=None) (ortak.Hazir assert; h11_test_yuklendi = 0).
Her fit sonrası del + gc. Tahminler tahmin_val/<set>__<kol>.npy (+ clf _p1).

  python varyantlar/h11-kodlama/kodlama_kos.py --seed 0 --out {RUN_DIR}/metrics.json
  duman (kuyruksuz): --f1-dir runs/<F1 ya da tur3 h08 koşumu> --f1-n 50
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "final-n100"))
import n100_ortak as no  # noqa: E402
from n100_ortak import co, ortak, hpo_kos  # noqa: E402

SETLER = ["compas-two-years", "eye_movements", "Bike_Sharing_Demand"]
KAT_N = {"compas-two-years": 8, "eye_movements": 3, "Bike_Sharing_Demand": 5}       # data_manifest
ORD_GEN = {"compas-two-years": 11, "eye_movements": 23, "Bike_Sharing_Demand": 11}   # ordinal genişlik
TAHMIN_SN = 60.0
KOLLAR = ["ebeveyn", "ordinal", "hist_ohe", "hist_ordinal", "yerel", "c_ordinal"]
TM_BEK = {"ebeveyn": "exact", "ordinal": "exact", "c_ordinal": "exact", "hist_ohe": "hist", "hist_ordinal": "hist", "yerel": "hist"}
# Δ referansı (kart "Kol yapısı"): kol → kolun ebeveyni
REF = {"ordinal": "ebeveyn", "hist_ohe": "ebeveyn", "hist_ordinal": "hist_ohe", "yerel": "hist_ohe"}
D_AD = {"ordinal": "h11_d_ordinal", "yerel": "h11_d_yerel", "hist_ordinal": "h11_d_hist_ordinal", "hist_ohe": "h11_d_histohe"}


def ece15(y, p):  # scripts/analiz/tahlil_tur3.py ile aynı tanım
    p = np.clip(p, 0, 1)
    conf = np.where(p >= .5, p, 1 - p)
    pred = (p >= .5).astype(int)
    bins = np.linspace(.5, 1, 16)
    e = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        k = (conf > a) & (conf <= b) if a > .5 else (conf >= a) & (conf <= b)
        if k.any():
            e += k.mean() * abs((pred[k] == y[k]).mean() - conf[k].mean())
    return float(e)


def booster_bilgi(model):
    x = co.xgb_ic(model)
    b = x.get_booster()
    cfg = json.loads(b.save_config())
    gb = cfg["learner"]["gradient_booster"]
    tm = gb.get("gbtree_train_param", {}).get("tree_method") or gb.get("updater", {})
    mcto = gb.get("tree_train_param", {}).get("max_cat_to_onehot")
    ft = list(b.feature_types or [])
    return {"tree_method": tm, "max_cat_to_onehot": None if mcto is None else int(mcto), "feature_types": ft,
            "num_features": int(b.num_features())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--setler", default=",".join(SETLER))
    p.add_argument("--f1-varyant", default="h08-tpe-llm-n100")
    p.add_argument("--f1-dir", default=None, help="(duman) F1 RUN_DIR'ı doğrudan")
    p.add_argument("--f1-n", type=int, default=100)
    p.add_argument("--bekle-sn", type=float, default=7200)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t_bas = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    (rd / "tahmin_val").mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler)
    assert set(setler) <= set(SETLER)
    ortak.progress_yaz(rd, {"adim": 0, "toplam": 6 * len(setler), "val_score": 1.0, "asama": "F1 bekleniyor"})
    tb = time.time()
    if a.f1_dir:
        F1 = Path(a.f1_dir).resolve()
    else:
        F1 = ortak.kardes_bekle(rd, a.f1_varyant, a.seed, a.bekle_sn, {"adim": 0, "toplam": 6 * len(setler), "val_score": 1.0})
    bekleme = time.time() - tb
    fm = no.metrics(F1)
    fmeta = json.loads((F1 / "meta.json").read_text(encoding="utf-8"))
    base_d = no.harita("baseline", a.seed)
    base_m = no.metrics(base_d)
    L, _ = hpo_kos.liste_oku(ortak.WS / "varyantlar" / "h02-hpo" / f"liste_s{a.seed}.json", 10)
    rows = {}
    with open(F1 / "trials.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["set"], int(r["deneme"]))] = r
    train_model, *_ = ortak.repo()
    import xgboost
    meta = {"kart": "H11", "kol": "h11-kodlama", "seed": a.seed, "setler": setler, "f1_run": F1.name, "f1_n": a.f1_n,
            "baseline_run": base_d.name, "xgboost": xgboost.__version__, "theta": {}, "booster": {}}
    son, Ns = {}, f"@n{a.f1_n}"
    ok = {k: [] for k in ("ebv", "secim", "kat_sutun", "ordkod", "yerel_kat", "tm")}
    adim = 0
    for s in setler:
        i = int(fm[f"secilen_deneme__{s}{Ns}"])
        r = rows[(s, i)]
        if r["kaynak"] == "C":
            c = L[0]
        else:
            c = {**co.satir_param(r), "n_estimators": 1000}
        sec_meta = fmeta["secilen"][s]
        sec_meta = sec_meta.get(str(a.f1_n), sec_meta) if isinstance(sec_meta, dict) and str(a.f1_n) in sec_meta else sec_meta
        ok["secim"].append(int(sec_meta["deneme"]) == i and
                           all((bool(sec_meta["config"][k]) if k == "transformed_target" else sec_meta["config"][k]) ==
                               (bool(c[k]) if k == "transformed_target" else c[k]) for k in hpo_kos.UZAY_ANAHTAR))
        meta["theta"][s] = {"deneme": i, "config": c, "f1_val": fm[f"val_score__{s}{Ns}"]}
        h = ortak.Hazir(s, a.seed)
        kat = h.cat_ind
        assert kat is not None and int(kat.sum()) == KAT_N[s], f"{s}: kategorik sütun {None if kat is None else kat.sum()}"
        xk_tr, xk_va = h.x_tr[:, kat], h.x_va[:, kat]
        ok["ordkod"].append(bool(np.all(xk_tr == np.round(xk_tr)) and np.all(xk_va == np.round(xk_va))
                                 and xk_tr.min() >= 0 and xk_va.min() >= 0 and max(xk_tr.max(), xk_va.max()) <= 3))
        gor = [set(np.unique(xk_tr[:, j]).tolist()) for j in range(xk_tr.shape[1])]
        son[f"h11_val_gorulmemis_kat_n__{s}"] = int(sum(any(xk_va[q, j] not in gor[j] for j in range(len(gor)))
                                                       for q in range(len(xk_va))))
        ohe_bek = int((~kat).sum()) + int(sum(len(g) for g in gor))
        base_cfg = hpo_kos.config_kur(h, c)
        cfgs = {"ebeveyn": dict(base_cfg),
                "ordinal": {**base_cfg, "one_hot_encoder": False},
                "hist_ohe": {**base_cfg, "model__tree_method": "hist"},
                "hist_ordinal": {**base_cfg, "model__tree_method": "hist", "one_hot_encoder": False},
                "yerel": {**base_cfg, "model__tree_method": "hist", "one_hot_encoder": False, "model__enable_categorical": True,
                          "model__feature_types": ["c" if b else "q" for b in kat]},
                "c_ordinal": {**ortak.default_config(h), "one_hot_encoder": False}}
        val, yh_d, p1_d = {}, {}, {}
        meta["booster"][s] = {}
        for kol in KOLLAR:
            t0 = time.time()
            m = train_model(a.seed, h.x_tr, h.y_tr, kat, cfgs[kol], 0)
            fs = time.time() - t0
            yh = np.asarray(m.predict(h.x_va)).reshape(-1)
            val[kol] = h.skor(h.y_va, yh)
            yh_d[kol] = yh
            np.save(rd / "tahmin_val" / f"{s}__{kol}.npy", yh.astype(np.float64) if h.regression else yh.astype(np.int8))
            if not h.regression:
                p1_d[kol] = m.predict_proba(h.x_va)[:, 1].astype(np.float32)
                np.save(rd / "tahmin_val" / f"{s}__{kol}_p1.npy", p1_d[kol])
            bb = booster_bilgi(m)
            meta["booster"][s][kol] = {k: v for k, v in bb.items() if k != "feature_types"}
            ok["tm"].append(bb["tree_method"] == TM_BEK[kol])
            ohe = kol in ("ebeveyn", "hist_ohe")
            ok["kat_sutun"].append(bb["num_features"] == (ohe_bek if ohe else ORD_GEN[s]))
            if kol == "yerel":
                ok["yerel_kat"].append(sum(t == "c" for t in bb["feature_types"]) == KAT_N[s])
                son["h11_max_cat_to_onehot"] = bb["max_cat_to_onehot"]
            son[f"val__{s}__{kol}"] = val[kol]
            son[f"fit_sn__{s}__{kol}"] = round(fs, 3)
            del m
            gc.collect()
            adim += 1
            ortak.progress_yaz(rd, {"adim": adim, "toplam": 6 * len(setler), "set": s, "kol": kol, "val_score": val[kol]})
        ok["ebv"].append(repr(val["ebeveyn"]) == repr(float(fm[f"val_score__{s}{Ns}"])))
        for kol, ref in REF.items():
            son[f"{D_AD[kol]}__{s}"] = val[kol] - val[ref]
        bm = base_m[f"val_score__{s}"]
        son[f"h11_d_c_ordinal__{s}"] = val["c_ordinal"] - bm

        def degisen(x, y):
            return float(np.mean(x != y)) if not h.regression else float(np.mean(np.abs(x - y) > 1e-9))
        for kol, ref in REF.items():
            son[f"h11_tahmin_degisen_oran__{s}__{kol}"] = degisen(yh_d[kol], yh_d[ref])
        bt = np.load(base_d / "tahmin_val" / f"{s}.npz")
        assert np.array_equal(bt["val_idx"], h.val_idx)
        son[f"h11_tahmin_degisen_oran__{s}__c_ordinal"] = degisen(yh_d["c_ordinal"], np.asarray(bt["y_pred"]).reshape(-1))
        son[f"h11_yerel_vs_histord_ayni_oran__{s}"] = 1.0 - degisen(yh_d["yerel"], yh_d["hist_ordinal"])
        if not h.regression:
            for kol in ("ebeveyn", "ordinal"):
                son[f"h11_ece15__{s}__{kol}"] = ece15(h.y_va, p1_d[kol])
        print(f"[h11] {s:22s} θ=deneme {i} ebv={val['ebeveyn']:.6f} (F1 {fm[f'val_score__{s}{Ns}']:.6f}) "
              f"ord Δ={val['ordinal'] - val['ebeveyn']:+.5f} hist_ohe Δ={val['hist_ohe'] - val['ebeveyn']:+.5f} "
              f"yerel Δ={val['yerel'] - val['hist_ohe']:+.5f} c_ord Δ={val['c_ordinal'] - bm:+.5f} "
              f"fit={sum(son[f'fit_sn__{s}__{k}'] for k in KOLLAR):.1f}s", flush=True)
        del h, yh_d, p1_d
        gc.collect()
    for k, ad in (("ordinal", "h11_d_ordinal"), ("yerel", "h11_d_yerel")):
        son[f"{ad}_ort"] = float(np.mean([son[f"{ad}__{s}"] for s in setler]))
    son["h11_ebeveyn_yeniden_esit"] = int(all(ok["ebv"]))
    son["h11_secim_ayni"] = int(all(ok["secim"]))
    son["h11_kat_sutun_ok"] = int(all(ok["kat_sutun"]))
    son["h11_ordinal_kod_ok"] = int(all(ok["ordkod"]))
    son["h11_yerel_kat_n_ok"] = int(all(ok["yerel_kat"]))
    son["h11_tree_method_ok"] = int(all(ok["tm"]))
    son["h11_te_kullanildi"] = 0
    son["h11_test_yuklendi"] = 0  # ortak.Hazir: veri.load(test=None), Xte is None assert
    clf = [s for s in setler if ortak.gorev(s) == "clf"]
    if clf:
        son["val_score_ort_clf"] = float(np.mean([son[f"val__{s}__ordinal"] for s in clf]))
    son["h11_rss_maks_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    son["rss_maks_mb"] = son["h11_rss_maks_mb"]
    son["bekleme_sn"] = round(bekleme, 1)
    hesap = time.time() - t_bas - bekleme
    son.update({"egitim_sure_sn": round(hesap, 2), "maliyet_tahmin_orani": float(hesap / TAHMIN_SN), "n_set": len(setler),
                "kol": "h11-kodlama", "cihaz": ortak.cihaz(), "param_sayisi": 6 * len(setler),
                "alt_grup": f"{len(setler)} set (kategorik); θ = {F1.name} n={a.f1_n} CS seçimi; 6 kol refit; "
                            "val_score_ort_clf = h11-ordinal compas+eye ortalaması (kapı içindir)"})
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print("[h11] bitti " + json.dumps({k: son[k] for k in son if k.startswith(("h11_", "val_score", "maliyet")) and "__" not in k}),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
