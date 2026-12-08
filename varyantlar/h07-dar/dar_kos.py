#!/usr/bin/env python
"""H07 kolları — LODO-öğrenilmiş dar arama uzayı S₋ⱼ (4D; uzay_lodo.json), ES yok, n = 50, CS seçimi.

  --kol rs-dar  : L^dar_{s,j}[0:n] (liste_dar_s{s}.json, dondurulmuş) sırayla. Ebeveyn rs-g-cs (tek fark: uzay).
                  Küçük-4 CV 0..n-1 hesaplanır; deneme 0 = C → CV'si tur-2 rs-g-cs cv_skorlari.csv deneme 0 ile
                  bit-bit (c_cv_esit).
  --kol tpe-dar : deneme 0 = C (değerlendirilir, aday havuzunda; study'ye VERİLMEZ). Study dağılımları yalnız S₋ⱼ'nin 4
                  HP'si. Deneme 1–10 = L^dar[1..10] (enqueue → Optuna n_startup_trials=10 dolar), TPESampler(seed=1000+s)
                  deneme 11..n-1. Ebeveyn tpe-cs (tek fark: uzay). Deneme 0–10 val'i kendi fit'iyle; kardeş rs-dar
                  (aynı kuyruk, aynı seed) trials.csv ile repr eşit (ilk11_ayni); 0–10 CV'si rs-dar'dan okunur.
Sabit 6 HP her konfigürasyonda (config_kur → model__*). Eğitim: repo train_model (rakip C ayarları; h02-hpo yolu).
CS: küçük-4 ilk N adayın 5-kat CV argmax'ı (H03 katları), diğer 4 sette val argmax; N ∈ {1,2,5,10,20,50}.

Çıktılar (RUN_DIR): metrics.json, meta.json, trials.csv, cv_skorlari.csv, tahmin_val/<set>.npy (n × n_val; clf int8 /
reg float64) + <set>_p1.npy (clf) + <set>_y.npz, tahmin_val/<set>.npz (seçilen n_max yeniden fit; y_pred, p1),
progress.json. Test yüklenmez; test_ anahtarı yok.

  python varyantlar/h07-dar/dar_kos.py --kol rs-dar  --seed 0 --n 50 --setler all --out {RUN_DIR}/metrics.json
  python varyantlar/h07-dar/dar_kos.py --kol tpe-dar --seed 0 --n 50 --setler all --kardes-varyant rs-dar --out ...
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "h04-es-hpo"))
sys.path.insert(0, str(HERE.parent / "ortak"))
import cs_ortak as co  # noqa: E402
from cs_ortak import ortak, hpo_kos  # noqa: E402
import tur3_ortak as t3  # noqa: E402

TAHMIN_SN = {"rs-dar": 1710.0, "tpe-dar": 1460.0}  # H07 Bütçe: seed başı tahmin (maliyet_tahmin_orani paydası)
ARANAN = ["max_depth", "learning_rate", "min_child_weight", "reg_alpha"]
SABIT = ["subsample", "colsample_bytree", "colsample_bylevel", "reg_lambda", "gamma", "transformed_target"]
N_ENQ = 10  # deneme 1..10 enqueue (tpe-dar)


def uzay_ve_liste(seed: int):
    u = json.loads((HERE / "uzay_lodo.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(json.dumps(u["setler"], sort_keys=True).encode()).hexdigest() == u["sha256_govde"]
    ld = json.loads((HERE / f"liste_dar_s{seed}.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(json.dumps(ld["liste"], sort_keys=True).encode()).hexdigest() == ld["sha256_liste"]
    assert ld["uzay_sha256_govde"] == u["sha256_govde"], "liste başka bir uzaydan üretilmiş"
    return u, ld


def optuna_dar(ar: dict):
    from optuna.distributions import FloatDistribution, IntDistribution
    return {"max_depth": IntDistribution(ar["max_depth"]["alt"], ar["max_depth"]["ust"]),
            "learning_rate": FloatDistribution(ar["learning_rate"]["alt"], ar["learning_rate"]["ust"], log=True),
            "min_child_weight": IntDistribution(ar["min_child_weight"]["alt"], ar["min_child_weight"]["ust"], log=True),
            "reg_alpha": FloatDistribution(ar["reg_alpha"]["alt"], ar["reg_alpha"]["ust"], log=True)}


def uzay_disi(c: dict, ar: dict, sabit: dict) -> int:
    for k in ARANAN:
        if not (ar[k]["alt"] <= c[k] <= ar[k]["ust"]):
            return 1
    for k in SABIT:
        if c[k] != sabit[k]:
            return 1
    return int(c.get("n_estimators") != 1000)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kol", choices=["rs-dar", "tpe-dar"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--setler", default="all")
    p.add_argument("--cv-n", type=int, default=None, help="CV hesaplanan ilk aday sayısı (varsayılan n)")
    p.add_argument("--kardes-varyant", default="rs-dar", help="tpe-dar: kardeş rs-dar koşumunun varyant adı")
    p.add_argument("--kardes-dir", default=None, help="(test) kardeş rs-dar RUN_DIR'ı doğrudan")
    p.add_argument("--rs-g-cs-dir", default=None, help="kuyruksuz koşumda tur-2 rs-g-cs RUN_DIR'ı (haritayla eşit olmalı)")
    p.add_argument("--baseline-dir", default=None, help="kuyruksuz koşumda tur-2 baseline RUN_DIR'ı (haritayla eşit olmalı)")
    p.add_argument("--bekle-sn", type=float, default=3600)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import optuna
    t_bas = time.time()
    bekleme = 0.0
    out = Path(a.out).resolve()
    rd = out.parent
    (rd / "tahmin_val").mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler)
    kucuk = [s for s in setler if s in ortak.KUCUK4]
    cvn = min(a.cv_n or a.n, a.n)
    ns = [N for N in co.NS_CS if N <= a.n and (N <= cvn or not kucuk)]
    if a.n not in ns and (cvn == a.n or not kucuk):
        ns.append(a.n)
    tpe = a.kol == "tpe-dar"
    u, ld = uzay_ve_liste(a.seed)
    train_model, *_ = ortak.repo()
    base_d = t3.tur2_ebeveyn(rd, "baseline", a.seed, a.baseline_dir)
    base_m = t3.metrics(base_d)
    meta = {"kart": "H07", "kol": a.kol, "seed": a.seed, "n": a.n, "cv_n": cvn, "setler": setler, "ns": ns,
            "uzay_sha256_govde": u["sha256_govde"], "liste_sha256": ld["sha256_liste"], "surum": co.surum_bilgi(),
            "baseline_run": base_d.name, "cv": f"KFold(5, shuffle=True, random_state={a.seed}) yalnız train; ES yok"}
    if tpe:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        meta["sampler"] = {"sinif": "TPESampler", "optuna": optuna.__version__, "seed": 1000 + a.seed,
                           "enqueue": "deneme 1..10 = L^dar[1..10] (4 HP); deneme 0 = C study dışı",
                           "oneri": f"deneme 11..{a.n - 1} ({max(0, a.n - 11)} öneri)"}
    vals, cfgs, fit, rows = {}, {}, {}, []
    disi = 0
    adim, toplam = 0, a.n * len(setler)
    for s in setler:
        h = ortak.Hazir(s, a.seed)
        sj = u["setler"][s]
        ar, sabit = sj["aralik"], sj["sabit"]
        L = ld["liste"][s][:a.n]
        assert len(L) == a.n and L[0].get("_C_default")
        vals[s], cfgs[s], fit[s] = [], [], []
        preds, p1s = [], []
        best = -np.inf
        if tpe:
            dist = optuna_dar(ar)
            st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 + a.seed))
            for i in range(1, min(N_ENQ + 1, a.n)):
                st.enqueue_trial({k: L[i][k] for k in ARANAN})
        for i in range(a.n):
            t = None
            if not tpe or i == 0:
                c, kaynak = L[i], ("C" if i == 0 else "liste")
            else:
                t = st.ask(dist)
                if i <= N_ENQ:
                    assert t.params == {k: L[i][k] for k in ARANAN}, f"enqueue edilen deneme {i} farklı: {t.params}"
                    c, kaynak = L[i], "liste"
                else:
                    c = {**t.params, **{k: sabit[k] for k in SABIT}, "n_estimators": 1000}
                    c["max_depth"] = int(c["max_depth"]); c["min_child_weight"] = int(c["min_child_weight"])
                    kaynak = "tpe"
            if i > 0:
                disi += uzay_disi(c, ar, sabit)
            cfg = hpo_kos.config_kur(h, c)
            t0 = time.time()
            model = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, cfg, 0)
            fs = time.time() - t0
            yh = np.asarray(model.predict(h.x_va)).reshape(-1)
            v = h.skor(h.y_va, yh)
            if not np.isfinite(v):
                raise SystemExit(f"HATA: {s} deneme {i} val sonlu değil: {v}")
            if t is not None:
                st.tell(t, v)
            preds.append(yh.astype(np.float64) if h.regression else yh.astype(np.int8))
            if not h.regression:
                p1s.append(model.predict_proba(h.x_va)[:, 1].astype(np.float32))
            del model
            best = max(best, v)
            vals[s].append(v); cfgs[s].append(c); fit[s].append(fs)
            rows.append({"set": s, "deneme": i, "kaynak": kaynak, **{k: c[k] for k in hpo_kos.UZAY_ANAHTAR},
                         "n_estimators": c.get("n_estimators", 1000), "val": repr(v), "fit_sn": round(fs, 4)})
            adim += 1
            ortak.progress_yaz(rd, {"adim": adim, "toplam": toplam, "set": s, "deneme": i, "en_iyi_val": best,
                                    "val_score": best, "fit_sn": round(fs, 3)})
        np.save(rd / "tahmin_val" / f"{s}.npy", np.stack(preds))
        if p1s:
            np.save(rd / "tahmin_val" / f"{s}_p1.npy", np.stack(p1s))
        np.savez(rd / "tahmin_val" / f"{s}_y.npz", val_idx=h.val_idx, y_val=h.y_va)
        print(f"[{a.kol}] {s:22s} n={a.n} val-max={max(vals[s]):.5f} C={vals[s][0]:.5f} fit_top={np.sum(fit[s]):.0f}s "
              f"t={time.time()-t_bas:.0f}s", flush=True)
    with open(rd / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ── küçük-4 CV ──
    cv = {s: [None] * cvn for s in kucuk}
    cv_rows, cv_sn = [], []
    bas = (N_ENQ + 1) if tpe else 0
    toplam_cv = sum(max(0, cvn - bas) for _ in kucuk)
    adim_cv = 0

    def cv_hesapla(s, idx):
        nonlocal adim_cv
        h = ortak.Hazir(s, a.seed)
        kf = co.katlar(h, a.seed)
        for i in idx:
            sk, c, sn, _ = co.cv_aday(h, hpo_kos.config_kur(h, cfgs[s][i]), kf, a.seed, es=False)
            cv[s][i] = c
            cv_rows.append(co.cv_satir(s, i, "hesap", sk, c, sn, None)); cv_sn.append(sn)
            adim_cv += 1
            ortak.progress_yaz(rd, {"adim": adim + adim_cv, "toplam": toplam + toplam_cv, "asama": "cv", "set": s,
                                    "aday": i, "cv": c, "val_score": max(vals[s])})
        print(f"[{a.kol}] {s:22s} CV {len(idx)} aday bitti t={time.time()-t_bas:.0f}s", flush=True)

    for s in kucuk:
        if bas < cvn:
            cv_hesapla(s, list(range(bas, cvn)))

    son = {}
    if not tpe and kucuk:  # c_cv_esit: deneme 0 (C) CV'si = tur-2 rs-g-cs cv_skorlari.csv deneme 0 (bit-bit)
        rsg = t3.tur2_ebeveyn(rd, "rs-g-cs", a.seed, a.rs_g_cs_dir)
        kc = co.cv_oku(rsg / "cv_skorlari.csv")
        bizim = {(r["set"], int(r["deneme"])): r for r in cv_rows}
        esit = all(all(bizim[(s, 0)][k] == kc[(s, 0)][1][k] for k in ["ort"] + [f"k{q}" for q in range(co.KAT)])
                   for s in kucuk)
        son["c_cv_esit"] = int(esit)
        meta["rs_g_cs_run"] = rsg.name
    if tpe:  # kardeş rs-dar: ilk11_ayni + deneme 0–10 CV'si
        tb = time.time()
        en = float(min(max(v) for v in vals.values()))
        d = co.kardes(rd, a.kardes_varyant, a.seed, a.bekle_sn, {"adim": adim, "toplam": toplam, "val_score": en},
                      a.kardes_dir, zorunlu=False)
        bekleme += time.time() - tb
        k11 = min(N_ENQ + 1, a.n)
        if d is not None:
            rs = {}
            with open(d / "trials.csv", newline="") as f:
                for r in csv.DictReader(f):
                    rs[(r["set"], int(r["deneme"]))] = r["val"]
            son["ilk11_ayni"] = int(all(rs.get((s, i)) == repr(vals[s][i]) for s in setler for i in range(k11)))
            meta["kardes_run"] = d.name
            km = t3.metrics(d)
            kc = co.cv_oku(d / "cv_skorlari.csv") if (d / "cv_skorlari.csv").exists() else {}
            kopya_ok = all((s, i) in kc for s in kucuk for i in range(min(k11, cvn)))
            Nr = a.n
            if f"sure@n{Nr}" in km:
                pay = float(sum(np.sum(fit[s][:Nr]) for s in setler))
                son["sure_orani_tpedar_vs_rsdar"] = float(pay / max(km[f"sure@n{Nr}"], 1e-9))
                meta["sure_orani_payda"] = {"run": d.name, "anahtar": f"sure@n{Nr}", "sn": km[f"sure@n{Nr}"]}
        else:
            son["ilk11_ayni"] = 0  # kardeş yok → mekanik eşitlik sınanamadı (kapıda İHLAL)
            kopya_ok = False
            meta["kardes_run"] = None
        if kopya_ok:
            for s in kucuk:
                for i in range(min(k11, cvn)):
                    c, r = kc[(s, i)]
                    cv[s][i] = c
                    cv_rows.append({**r, "kaynak": f"kopya:{d.name}"})
        else:
            meta["cv_0_10_kaynak"] = "kendisi"
            for s in kucuk:
                cv_hesapla(s, list(range(min(k11, cvn))))
        son["cv_0_10_kopya"] = int(kopya_ok)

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
        m = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, hpo_kos.config_kur(h, cfgs[s][i]), 0)
        v = co.tahmin_yaz(rd, s, h, m, {"deneme": i})
        esit_n += int(repr(v) == repr(vals[s][i]))
        son[f"train_score__{s}"] = h.skor(h.y_tr, np.asarray(m.predict(h.x_tr)).reshape(-1))
        del m
        ortak.progress_yaz(rd, {"adim": toplam + toplam_cv, "toplam": toplam + toplam_cv, "asama": "refit", "set": s,
                                "val_score": max(vals[s])})
    son["secilen_yeniden_fit_esit"] = int(esit_n == len(setler))
    son["refit_sn"] = round(time.time() - t_r, 2)
    if cv_rows:
        co.cv_yaz(rd / "cv_skorlari.csv", cv_rows)

    # ── kol anahtarları ──
    gk = f"G_cs_vsC@n{Nt}_" + ("dar" if tpe else "rsdar")
    son[gk] = t3.g_vs_c(son, base_m, setler, Nt)
    son["c_baseline_esit"] = t3.c_baseline_esit({s: vals[s][0] for s in setler}, base_m)
    son["uzay_disi_n"] = int(disi)
    son["lodo_kendi_set_n"] = int(sum(u["setler"][s]["lodo_kendi_set_n"] for s in setler)
                                  + sum(s in u["setler"][s]["kaynak_setler"] for s in setler))
    son["iyi_bolge_esit"] = int(u["iyi_bolge_esit"])
    for N in sorted(set(ns) | {a.n}):
        son[f"sure@n{N}"] = round(float(sum(np.sum(fit[s][:N]) for s in setler)), 3)
    for s in setler:
        son[f"fit_sn__{s}"] = round(float(np.sum(fit[s])), 3)
    son["fit_sn_ort"] = round(float(np.mean([x for s in setler for x in fit[s]])), 4)
    lrs = np.asarray([c["learning_rate"] for s in setler for c in cfgs[s][1:]])
    son["lr_kucuk_pay"] = float(np.mean(lrs < 1e-3)) if len(lrs) else 0.0
    dps = np.asarray([c["max_depth"] for s in setler for c in cfgs[s][1:]])
    son["derinlik_ort"] = float(np.mean(dps)) if len(dps) else 0.0
    if cv_sn:
        son["cv_sn_aday_set"] = float(np.mean(cv_sn))
        son["cv_hesap_n"] = len(cv_sn)
        son["cv_sure_sn"] = round(float(np.sum(cv_sn)), 2)
    son["param_sayisi"] = int(sum(cfgs[s][sec[s][Nt]].get("n_estimators", 1000) if not cfgs[s][sec[s][Nt]].get("_C_default")
                                  else 100 for s in setler))
    son["bekleme_sn"] = round(bekleme, 1)
    hesap = time.time() - t_bas - bekleme
    co.ortak_metrik(son, a.kol, setler, hesap, f"{len(setler)} set; LODO dar uzay (4D); ES yok; CS seçim; n={a.n}, cv_n={cvn}")
    son["maliyet_tahmin_orani"] = float(hesap / TAHMIN_SN[a.kol])
    meta["secilen"] = {s: {"deneme": sec[s][Nt], "config": cfgs[s][sec[s][Nt]]} for s in setler}
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[{a.kol}] bitti hesap={hesap:.0f}s bekleme={bekleme:.0f}s " + json.dumps(
        {k: son[k] for k in son if k.startswith(("val_score_ort", "val_Gw_cs@n", "val_AUBC", "ilk11", "c_cv", "uzay_disi",
                                                 "lodo", "iyi_bolge", "sure_orani", "cs_mek", "secilen_yen", "cv_sn",
                                                 "maliyet", "G_cs_vsC", "c_baseline", "lr_kucuk", "derinlik"))
         and "__" not in k}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
