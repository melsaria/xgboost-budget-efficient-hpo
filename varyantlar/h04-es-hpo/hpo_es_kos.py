#!/usr/bin/env python
"""H04 ES kolları — deneme-içi erken durdurmalı HPO (Grinsztajn config_random uzayı, n = 50), CS seçimi.

  --kol rs-g-es    : L_s[0:n] (h02-hpo/liste_s{s}.json, dondurulmuş) sırayla; ebeveyn rs-g-cs (tek fark: ES).
  --kol h04-tpe-es : deneme 0–9 = L_s[0..9] (enqueue, izdüşümlü), 10..n-1 = Optuna TPESampler(seed=1000+s), amaç = refit
                     modelinin val skoru; ebeveyn tpe-cs (tek fark: ES). n_estimators Optuna parametresi değildir.
Her deneme (deneme 0 = C'nin HP'leri dahil): cs_ortak.es_egit — train'in son %20'sinde ES (tavan 1000, sabır 50,
kütüphane varsayılanı eval metriği) → bi = best_iteration+1 → repo train_model ile tam train'de refit (bi ağaç).
CS için küçük-4 sette iç-içe 5-kat CV (KFold(5, shuffle=True, random_state=s); her katta ES + kat-train refit).
h04-tpe-es deneme 0–9 CV'sini kardeş rs-g-es'in cv_skorlari.csv'sinden okur (aynı konfigürasyon + aynı ES kuralı;
ilk10_ayni = val'lerin repr eşitliği); kardeş --bekle-sn içinde bitmezse kendisi hesaplar.

Çıktılar (RUN_DIR): metrics.json, meta.json, trials.csv (deneme başı agac/es_tur/es_sn/refit_sn), cv_skorlari.csv,
tahmin_val/<set>.npy (n × n_val; clf etiket int8, reg tahmin) + <set>_p1.npy (clf olasılık, float32) + <set>_y.npz,
tahmin_val/<set>.npz (seçilen n_max konfigürasyonun yeniden fit'i; y_pred, p1), progress.json. Test yüklenmez.

  python varyantlar/h04-es-hpo/hpo_es_kos.py --kol rs-g-es --seed 0 --n 50 --setler all --out {RUN_DIR}/metrics.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cs_ortak as co  # noqa: E402
from cs_ortak import ortak, hpo_kos  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kol", choices=["rs-g-es", "h04-tpe-es"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--setler", default="all")
    p.add_argument("--cv-n", type=int, default=None, help="CV hesaplanan ilk aday sayısı (varsayılan n; duman: 2)")
    p.add_argument("--kardes-varyant", default="rs-g-es")
    p.add_argument("--kardes-dir", default=None)
    p.add_argument("--bekle-sn", type=float, default=3600)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t_bas = time.time()
    bekleme = 0.0
    out = Path(a.out).resolve()
    rd = out.parent
    (rd / "tahmin_val").mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler)
    kucuk = [s for s in setler if s in ortak.KUCUK4]
    cvn = min(a.cv_n or a.n, a.n)
    ns = [N for N in co.NS_CS if N <= a.n and (N <= cvn or not kucuk)]
    if not kucuk and a.n not in ns:
        ns.append(a.n)
    if kucuk and cvn == a.n and a.n not in ns:
        ns.append(a.n)
    tpe = a.kol == "h04-tpe-es"
    L, ld = hpo_kos.liste_oku(ortak.WS / "varyantlar" / "h02-hpo" / f"liste_s{a.seed}.json", a.n)
    train_model, *_ = ortak.repo()
    meta = {"kart": "H04", "kol": a.kol, "seed": a.seed, "n": a.n, "cv_n": cvn, "setler": setler, "ns": ns,
            "liste_sha256": ld["sha256_liste"], "surum": co.surum_bilgi(),
            "es": {"tavan": co.ES_TAVAN, "sabir": co.ES_SABIR, "ic": "train'in son %20'si (satır sırası)", "refit": "tam train, bi ağaç"},
            "cv": f"KFold(5, shuffle=True, random_state={a.seed}) yalnız train; iç-içe ES"}
    if tpe:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        dist = hpo_kos.optuna_uzay()
        meta["sampler"] = {"sinif": "TPESampler", "seed": 1000 + a.seed, "enqueue": "deneme 0..9 = L_s[0..9] (izdüşümlü)"}
    vals, cfgs, rows = {}, {}, []
    agac, es_tur, fit = {}, {}, {}
    kesisim = 0
    adim, toplam = 0, a.n * len(setler)
    for s in setler:
        h = ortak.Hazir(s, a.seed)
        vals[s], cfgs[s], agac[s], es_tur[s], fit[s] = [], [], [], [], []
        preds, p1s = [], []
        best = -np.inf
        if tpe:
            st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 + a.seed))
            for i in range(min(10, a.n)):
                st.enqueue_trial(hpo_kos.izdusum(L[i]))
        for i in range(a.n):
            if not tpe:
                c, kaynak = L[i], ("C" if i == 0 else "liste")
            else:
                t = st.ask(dist)
                if i < 10:
                    assert t.params == hpo_kos.izdusum(L[i]), f"enqueue edilen deneme {i} farklı"
                    c, kaynak = L[i], ("C" if i == 0 else "liste")
                else:
                    c, kaynak = {**t.params, "n_estimators": 1000}, "tpe"
                    c["max_depth"] = int(c["max_depth"]); c["min_child_weight"] = int(c["min_child_weight"])
            cfg = hpo_kos.config_kur(h, c)
            model, bi, et, es_sn, refit_sn, k = co.es_egit(a.seed, h, cfg, h.x_tr, h.y_tr, h.val_idx, h.train_idx)
            kesisim += k
            yh = np.asarray(model.predict(h.x_va)).reshape(-1)
            v = h.skor(h.y_va, yh)
            if not np.isfinite(v):
                raise SystemExit(f"HATA: {s} deneme {i} val sonlu değil: {v}")
            if tpe:
                st.tell(t, v)
            preds.append(yh.astype(np.float64) if h.regression else yh.astype(np.int8))
            if not h.regression:
                p1s.append(model.predict_proba(h.x_va)[:, 1].astype(np.float32))
            best = max(best, v)
            vals[s].append(v); cfgs[s].append(c); agac[s].append(bi); es_tur[s].append(et); fit[s].append(es_sn + refit_sn)
            rows.append({"set": s, "deneme": i, "kaynak": kaynak, **{kk: c[kk] for kk in hpo_kos.UZAY_ANAHTAR},
                         "n_estimators": co.ES_TAVAN, "agac": bi, "es_tur": et, "val": repr(v), "es_sn": round(es_sn, 4),
                         "refit_sn": round(refit_sn, 4), "fit_sn": round(es_sn + refit_sn, 4)})
            adim += 1
            ortak.progress_yaz(rd, {"adim": adim, "toplam": toplam, "set": s, "deneme": i, "en_iyi_val": best,
                                    "val_score": best, "agac": bi, "fit_sn": round(es_sn + refit_sn, 3)})
        np.save(rd / "tahmin_val" / f"{s}.npy", np.stack(preds))
        if p1s:
            np.save(rd / "tahmin_val" / f"{s}_p1.npy", np.stack(p1s))
        np.savez(rd / "tahmin_val" / f"{s}_y.npz", val_idx=h.val_idx, y_val=h.y_va)
        print(f"[{a.kol}] {s:22s} n={a.n} val-max={max(vals[s]):.5f} agac_ort={np.mean(agac[s]):.0f} "
              f"tavan={np.mean(np.asarray(es_tur[s]) >= co.ES_TAVAN):.2f} fit_top={np.sum(fit[s]):.0f}s t={time.time()-t_bas:.0f}s",
              flush=True)
    with open(rd / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ── iç-içe CV (küçük-4) ──
    cv = {s: [None] * cvn for s in kucuk}
    cv_rows, cv_sn = [], []
    bas = 10 if tpe else 0
    toplam_cv = sum(len(range(bas, cvn)) for _ in kucuk)
    adim_cv = 0

    def cv_hesapla(s, idx):
        nonlocal adim_cv
        h = ortak.Hazir(s, a.seed)
        kf = co.katlar(h, a.seed)
        for i in idx:
            sk, c, sn, ag = co.cv_aday(h, hpo_kos.config_kur(h, cfgs[s][i]), kf, a.seed, es=True)
            cv[s][i] = c
            cv_rows.append(co.cv_satir(s, i, "hesap", sk, c, sn, ag)); cv_sn.append(sn)
            adim_cv += 1
            ortak.progress_yaz(rd, {"adim": adim + adim_cv, "toplam": toplam + toplam_cv, "asama": "cv", "set": s,
                                    "aday": i, "cv": c, "val_score": max([max(vals[s])] + [x for x in cv[s] if x is not None])})
        print(f"[{a.kol}] {s:22s} CV {len(idx)} aday bitti t={time.time()-t_bas:.0f}s", flush=True)

    for s in kucuk:
        if bas < cvn:
            cv_hesapla(s, list(range(bas, cvn)))
    hesap_once = time.time() - t_bas

    son = {}
    if tpe:  # kardeş rs-g-es: ilk-10 özdeşliği + deneme 0–9 CV'si
        tb = time.time()
        en = float(min(max(v) for v in vals.values()))
        d = co.kardes(rd, a.kardes_varyant, a.seed, a.bekle_sn, {"adim": adim, "toplam": toplam, "val_score": en},
                      a.kardes_dir, zorunlu=False)
        bekleme += time.time() - tb
        k10 = min(10, a.n)
        if d is not None:
            rs = {}
            with open(d / "trials.csv", newline="") as f:
                for r in csv.DictReader(f):
                    rs[(r["set"], int(r["deneme"]))] = r["val"]
            son["ilk10_ayni"] = int(all(rs.get((s, i)) == repr(vals[s][i]) for s in setler for i in range(k10)))
            meta["kardes_run"] = d.name
            kc = co.cv_oku(d / "cv_skorlari.csv") if (d / "cv_skorlari.csv").exists() else {}
            kopya_ok = all((s, i) in kc for s in kucuk for i in range(min(k10, cvn)))
        else:
            kopya_ok = False
        if kopya_ok:
            for s in kucuk:
                for i in range(min(k10, cvn)):
                    c, r = kc[(s, i)]
                    cv[s][i] = c
                    cv_rows.append({**r, "kaynak": f"kopya:{d.name}"})
        else:
            meta["cv_0_9_kaynak"] = "kendisi"
            for s in kucuk:
                cv_hesapla(s, list(range(min(k10, cvn))))
        son["cv_0_9_kopya"] = int(kopya_ok)

    assert all(x is not None for s in kucuk for x in cv[s])
    sec = co.cs_secim(vals, cv, ns)
    son.update(co.cs_metrikler(vals, sec, ns))
    Nt = max(ns)
    for s in kucuk:
        son[f"cv_skor__{s}@n{Nt}"] = cv[s][sec[s][Nt]]

    # ── seçilenlerin yeniden fit'i (M7 tahmini, train skoru, determinizm) ──
    esit_n = 0
    t_r = time.time()
    for s in setler:
        h = ortak.Hazir(s, a.seed)
        i = sec[s][Nt]
        m, bi, *_ = co.es_egit(a.seed, h, hpo_kos.config_kur(h, cfgs[s][i]), h.x_tr, h.y_tr, h.val_idx, h.train_idx)
        v = co.tahmin_yaz(rd, s, h, m, {"deneme": i, "agac": bi})
        esit_n += int(repr(v) == repr(vals[s][i]) and bi == agac[s][i])
        son[f"train_score__{s}"] = h.skor(h.y_tr, np.asarray(m.predict(h.x_tr)).reshape(-1))
        son[f"agac_secilen__{s}"] = bi
    son["secilen_yeniden_fit_esit"] = int(esit_n == len(setler))
    refit_sn = time.time() - t_r
    if cv_rows:
        co.cv_yaz(rd / "cv_skorlari.csv", cv_rows)

    # ── ES / maliyet metrikleri ──
    for N in sorted(set(ns) | {a.n}):
        son[f"sure@n{N}"] = round(float(sum(np.sum(fit[s][:N]) for s in setler)), 3)
    for s in setler:
        son[f"agac_ort__{s}"] = float(np.mean(agac[s]))
        son[f"fit_sn__{s}"] = round(float(np.sum(fit[s])), 3)
        son[f"es_tavan_payi__{s}"] = float(np.mean(np.asarray(es_tur[s]) >= co.ES_TAVAN))
    son["es_tavan_payi"] = float(np.mean([x >= co.ES_TAVAN for s in setler for x in es_tur[s]]))
    son["es_val_kesisim_n"] = int(kesisim)
    lrs = np.asarray([c["learning_rate"] for s in setler for c in cfgs[s][1:]])
    son["lr_kucuk_pay"] = float(np.mean(lrs < 1e-3)) if len(lrs) else 0.0
    son["lr_1e2_alti_pay"] = float(np.mean(lrs < 1e-2)) if len(lrs) else 0.0
    if cv_sn:
        son["cv_sn_aday_set"] = float(np.mean(cv_sn))
        son["cv_hesap_n"] = len(cv_sn)
        son["cv_sure_sn"] = round(float(np.sum(cv_sn)), 2)
    ebeveyn = co.tur1_run("rs-g" if not tpe else "h02-tpe", a.seed)
    erows = co.trials_oku(ebeveyn, setler, a.n)
    payda = float(sum(float(erows[s][i]["fit_sn"]) for s in setler for i in range(a.n)))
    oran = float(son[f"sure@n{a.n}"] / max(payda, 1e-9))
    son["sure_orani_rsges_vs_rsg" if not tpe else "sure_orani_tpees_vs_tpe"] = oran
    meta["sure_orani_payda"] = {"run": ebeveyn.name, "sn": payda, "tanim": f"ilk {a.n} deneme × {len(setler)} set fit_sn toplamı"}
    son["refit_sn"] = round(refit_sn, 2)
    son["param_sayisi"] = int(sum(son[f"agac_secilen__{s}"] for s in setler))
    son["bekleme_sn"] = round(bekleme, 1)
    hesap = time.time() - t_bas - bekleme
    co.ortak_metrik(son, a.kol, setler, hesap, f"{len(setler)} set; deneme-içi ES; CS seçim; n={a.n}, cv_n={cvn}")
    meta["secilen"] = {s: {"deneme": sec[s][Nt], "agac": son[f"agac_secilen__{s}"], "config": cfgs[s][sec[s][Nt]]} for s in setler}
    meta["hesap_once_sn"] = round(hesap_once, 1)
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[{a.kol}] bitti hesap={hesap:.0f}s bekleme={bekleme:.0f}s " + json.dumps(
        {k: son[k] for k in son if k.startswith(("val_score_ort", "val_Gw_cs@n", "val_AUBC", "ilk10", "sure_orani", "es_tavan_payi",
                                                 "es_val", "cs_mek", "secilen_yen", "cv_sn", "maliyet"))
         and "__" not in k}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
