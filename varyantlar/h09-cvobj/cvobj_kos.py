#!/usr/bin/env python
"""H09 kolu h09-tpe-cvobj — küçük-val 4 sette (bank, compas, eye, cpu) TPE'nin amacı val → train-içi 5-kat CV ortalaması.

Küçük-4, set başına: Optuna study TPESampler(seed=1000+s); deneme 0–9 = L_s[0..9] (hpo_kos.izdusum, enqueue); bunların
amaç değeri = tur-2 rs-g-cs cv_skorlari.csv 'ort' (aynı konfig., H03 katları; cvobj_ilk10_cv_esit: dosyadaki 5 kat
skorunun ortalaması yeniden hesaplanır, repr eşit). Deneme 10..n-1: study.ask → cs_ortak.cv_aday (KFold(5, shuffle=True,
random_state=s), kat-içi tam fit, ES yok) → study.tell(cv_ort). Her adayın kat skorları cv_skorlari.csv'ye.
CS (n ∈ {1,2,5,10,20,50}) = CV argmax (eşitlikte ilk). n ≤ 10 seçimleri ebeveyn tpe-cs ile aynı olmalı (cvobj_n10_esit);
değerleri tur-1 h02-tpe trials'tan kopyalanır. n > 10 seçimleri tam train'de fit edilir, val ölçülür, tahmin_val yazılır.
Büyük-4 (Magic, electricity, house, Bike): yeni eğitim yok; val_score__<set>@n ve secilen_deneme tur-2 tpe-cs
metrics'inden kopyalanır, tur-1 h02-tpe trials val-argmax'ıyla yeniden hesaplanarak doğrulanır (cvobj_buyuk4_esit);
tahmin_val/<set>.npz tpe-cs koşumundan kopyalanır (n=50).
Sızıntı koruması: her katta (kat-train ∪ kat-val) indeksleri ∩ val indeksleri = ∅ (cvobj_kat_val_kesisim_n).
val_Gw@n50 (val-argmax) ve cs_mekanik_ihlal_n bu kolda YAZILMAZ (kart). Test yüklenmez; test_ anahtarı yok.

  python varyantlar/h09-cvobj/cvobj_kos.py --seed 0 --n 50 --setler all --out {RUN_DIR}/metrics.json
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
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

TAHMIN_SN = 1015.0  # H09 Bütçe: seed başı tahmin


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--setler", default="all")
    p.add_argument("--rs-g-cs-dir", default=None)
    p.add_argument("--tpe-cs-dir", default=None)
    p.add_argument("--baseline-dir", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t_bas = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    (rd / "tahmin_val").mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler)
    kucuk = [s for s in setler if s in ortak.KUCUK4]
    buyuk = [s for s in setler if s not in ortak.KUCUK4]
    ns = [N for N in co.NS_CS if N <= a.n]
    if a.n not in ns:
        ns.append(a.n)
    Nt = max(ns)
    L, ld = hpo_kos.liste_oku(ortak.WS / "varyantlar" / "h02-hpo" / f"liste_s{a.seed}.json", max(a.n, 10))
    h02 = co.tur1_run("h02-tpe", a.seed)
    h02_rows = co.trials_oku(h02, setler, a.n)
    h02_val = {s: [float(r["val"]) for r in h02_rows[s]] for s in setler}
    rsg = t3.tur2_ebeveyn(rd, "rs-g-cs", a.seed, a.rs_g_cs_dir)
    tpe_d = t3.tur2_ebeveyn(rd, "tpe-cs", a.seed, a.tpe_cs_dir)
    base_d = t3.tur2_ebeveyn(rd, "baseline", a.seed, a.baseline_dir)
    tpe_m, base_m = t3.metrics(tpe_d), t3.metrics(base_d)
    kc = co.cv_oku(rsg / "cv_skorlari.csv")
    train_model, *_ = ortak.repo()
    dist = hpo_kos.optuna_uzay()
    meta = {"kart": "H09", "kol": "h09-tpe-cvobj", "seed": a.seed, "n": a.n, "setler": setler, "ns": ns,
            "liste_sha256": ld["sha256_liste"], "h02_tpe_run": h02.name, "rs_g_cs_run": rsg.name, "tpe_cs_run": tpe_d.name,
            "baseline_run": base_d.name, "surum": co.surum_bilgi(),
            "sampler": {"sinif": "TPESampler", "optuna": optuna.__version__, "seed": 1000 + a.seed,
                        "enqueue": "deneme 0..9 = L_s[0..9] (izdüşümlü); amaç = 5-kat CV ort (0–9: rs-g-cs dosyası)"},
            "cv": f"KFold(5, shuffle=True, random_state={a.seed}) yalnız train; ES yok"}
    son = {}
    cv, cfgs, cv_rows, cv_sn = {}, {}, [], []
    ilk10_esit, kesisim = True, 0
    adim, toplam = 0, max(0, a.n - 10) * len(kucuk)
    for s in kucuk:
        h = ortak.Hazir(s, a.seed)
        kf = co.katlar(h, a.seed)
        val_set = set(h.val_idx.tolist())
        for tr, te in kf:
            kesisim += len(set(h.train_idx[tr].tolist()) & val_set) + len(set(h.train_idx[te].tolist()) & val_set)
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 + a.seed))
        for i in range(min(10, a.n)):
            st.enqueue_trial(hpo_kos.izdusum(L[i]))
        cv[s], cfgs[s] = [], []
        for i in range(a.n):
            t = st.ask(dist)
            if i < 10:
                assert t.params == hpo_kos.izdusum(L[i]), f"enqueue edilen deneme {i} farklı: {t.params}"
                c = L[i]
                deger, r = kc[(s, i)]
                yeniden = float(np.mean([float(r[f"k{q}"]) for q in range(co.KAT)]))
                ilk10_esit &= repr(yeniden) == r["ort"]
                cv_rows.append({**r, "kaynak": f"kopya:{rsg.name}"})
            else:
                c = {**t.params, "n_estimators": 1000}
                c["max_depth"] = int(c["max_depth"]); c["min_child_weight"] = int(c["min_child_weight"])
                sk, deger, sn, _ = co.cv_aday(h, hpo_kos.config_kur(h, c), kf, a.seed, es=False)
                cv_rows.append(co.cv_satir(s, i, "hesap", sk, deger, sn, None)); cv_sn.append(sn)
                adim += 1
            st.tell(t, deger)
            cv[s].append(deger); cfgs[s].append(c)
            ortak.progress_yaz(rd, {"adim": adim, "toplam": toplam, "set": s, "deneme": i, "cv": deger,
                                    "val_score": float(max(cv[s]))})
        print(f"[h09] {s:22s} n={a.n} cv-max={max(cv[s]):.5f} (deneme {co.argmax_ilk(cv[s])}) t={time.time()-t_bas:.0f}s",
              flush=True)
    son["cvobj_ilk10_cv_esit"] = int(ilk10_esit)
    son["cvobj_kat_val_kesisim_n"] = int(kesisim)

    # ── seçim ──
    sec = {s: {N: co.argmax_ilk(cv[s][:N]) for N in ns} for s in kucuk}
    n10 = [N for N in ns if N <= 10]
    son["cvobj_n10_esit"] = int(all(sec[s][N] == int(tpe_m[f"secilen_deneme__{s}@n{N}"]) for s in kucuk for N in n10
                                    if f"secilen_deneme__{s}@n{N}" in tpe_m))
    val_sec, fitler = {s: {} for s in setler}, {}
    kopya_fit_esit = True
    t_r = time.time()
    for s in kucuk:
        h = None
        for N in sorted(ns, reverse=True):  # n_max önce → tahmin_val/<set>.npz; farklı küçük N seçimleri <set>@n<N>.npz
            i = sec[s][N]
            if N <= 10:
                val_sec[s][N] = h02_val[s][i]  # yapı gereği ebeveynle aynı (tur-1 val, i < 10)
                continue
            if i not in fitler.get(s, {}):
                h = h or ortak.Hazir(s, a.seed)
                m = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, hpo_kos.config_kur(h, cfgs[s][i]), 0)
                ek_ad = "" if (N == Nt) else f"@n{N}"
                v = co.tahmin_yaz(rd, s, h, m, {"deneme": i}, ad_ek=ek_ad)
                tr = h.skor(h.y_tr, np.asarray(m.predict(h.x_tr)).reshape(-1))
                del m
                fitler.setdefault(s, {})[i] = (v, tr)
                if i < 10:
                    kopya_fit_esit &= repr(v) == repr(h02_val[s][i])
                ortak.progress_yaz(rd, {"adim": toplam, "toplam": toplam, "asama": "refit", "set": s, "val_score": float(max(cv[s]))})
            val_sec[s][N] = fitler[s][i][0]
        if sec[s][Nt] in fitler.get(s, {}):
            son[f"train_score__{s}"] = fitler[s][sec[s][Nt]][1]
    son["cvobj_kopya_fit_esit"] = int(kopya_fit_esit)
    son["refit_sn"] = round(time.time() - t_r, 2)

    buyuk_esit = True
    for s in buyuk:
        for N in ns:
            vi = co.argmax_ilk(h02_val[s][:N])
            val_sec[s][N] = h02_val[s][vi]
            sec.setdefault(s, {})[N] = vi
            kv, ki = f"val_score__{s}@n{N}", f"secilen_deneme__{s}@n{N}"
            if kv in tpe_m:
                buyuk_esit &= repr(float(tpe_m[kv])) == repr(val_sec[s][N]) and int(tpe_m[ki]) == vi
        if a.n == 50 and (tpe_d / "tahmin_val" / f"{s}.npz").exists() and sec[s][Nt] == int(tpe_m[f"secilen_deneme__{s}"]):
            shutil.copyfile(tpe_d / "tahmin_val" / f"{s}.npz", rd / "tahmin_val" / f"{s}.npz")
        if f"train_score__{s}" in tpe_m:
            son[f"train_score__{s}"] = tpe_m[f"train_score__{s}"]
    son["cvobj_buyuk4_esit"] = int(buyuk_esit)

    # ── metrikler (cs_metrikler'in val-argmax'sız karşılığı) ──
    tam8 = set(setler) == set(ortak.SETLER)
    gcs = {}
    for N in ns:
        sN = {s: val_sec[s][N] for s in setler}
        k, g = ortak.val_gw(sN)
        gcs[N] = g
        son[f"{k.replace('val_Gw', 'val_Gw_cs')}@n{N}"] = g
        for s in setler:
            son[f"val_score__{s}@n{N}"] = sN[s]
            son[f"secilen_deneme__{s}@n{N}"] = sec[s][N]
        for s in kucuk:
            son[f"cv_secilen__{s}@n{N}"] = cv[s][sec[s][N]]
    son["val_AUBC_cs" if (tam8 and ns == co.NS_CS) else "val_AUBC_cs_kismi"] = float(np.mean([gcs[N] for N in ns]))
    son_sec = {s: val_sec[s][Nt] for s in setler}
    son.update({f"val_score__{s}": son_sec[s] for s in setler})
    son.update({f"secilen_deneme__{s}": sec[s][Nt] for s in setler})
    son.update(ortak.ozet_ort(son_sec))
    k, g = ortak.val_gw(son_sec)
    son[k] = g
    son["n_deneme"] = Nt
    son[f"G_cs_vsC@n{Nt}_cvobj"] = t3.g_vs_c(son, base_m, setler, Nt)
    if kucuk:
        lrs = np.asarray([c["learning_rate"] for s in kucuk for c in cfgs[s][10:]])
        son["lr_kucuk_pay_tpe"] = float(np.mean(lrs < 1e-3)) if len(lrs) else 0.0
    if cv_sn:
        son["cv_sn_aday_set"] = float(np.mean(cv_sn))
        son["cv_hesap_n"] = len(cv_sn)
        son["cv_sure_sn"] = round(float(np.sum(cv_sn)), 2)
    if cv_rows:
        co.cv_yaz(rd / "cv_skorlari.csv", cv_rows)
    son["param_sayisi"] = int(sum((100 if cfgs[s][sec[s][Nt]].get("_C_default") else 1000) if s in cfgs
                                  else int(float(h02_rows[s][sec[s][Nt]]["n_estimators"])) for s in setler))
    hesap = time.time() - t_bas
    co.ortak_metrik(son, "h09-tpe-cvobj", setler, hesap,
                    f"{len(setler)} set; küçük-4 TPE amacı 5-kat CV (büyük-4 tpe-cs kopyası); CS seçim; n={a.n}")
    son["maliyet_tahmin_orani"] = float(hesap / TAHMIN_SN)
    meta["secilen"] = {s: {"deneme": sec[s][Nt], "config": cfgs[s][sec[s][Nt]] if s in cfgs else "tpe-cs kopyası"}
                       for s in setler}
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[h09] bitti hesap={hesap:.0f}s " + json.dumps(
        {k: son[k] for k in son if k.startswith(("val_score_ort", "val_Gw_cs@n", "val_AUBC", "cvobj_", "cv_sn", "maliyet",
                                                 "G_cs"))
         and "__" not in k}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
