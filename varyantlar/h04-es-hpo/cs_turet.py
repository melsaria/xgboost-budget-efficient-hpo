#!/usr/bin/env python
"""H04 türetilmiş kollar (yeni HPO eğitimi yok; tur-1 havuzu + CS seçimi, n = 50).

  --kol rs-g-cs : rs-g'nin ilk n denemesi (tur-1 run, varyantlar/ortak/tur1_kosum_haritasi.json) + H03 seçimleri
                  (secilen_deneme__<set>@n{20,50}). L_s[0:10]'un küçük-4 CV'si yeniden hesaplanır (n = 1, 2, 5, 10
                  seçimleri için; H03 kodu birebir). max'ı H03 cv_skor__<set>@n10 ile repr eşitliği → h03_cv_n10_esit
                  (argmax eşitliği → h03_secim_n10_esit). cv_skorlari.csv: deneme 0–9.
  --kol tpe-cs  : h02-tpe'nin ilk n denemesi. Önce eğitimsiz TPE yeniden oynatması (TPESampler(seed=1000+s), enqueue
                  L_s[0..9] izdüşümlü; study.ask(dist) == trials.csv satırı; study.tell(kayıtlı val)) → tpe_onek_esit.
                  Sonra deneme 10..n-1'in küçük-4 CV'si; 0–9 kardeş rs-g-cs'in cv_skorlari.csv'sinden (bulunamazsa
                  kendisi hesaplar). cv_skorlari.csv: deneme 0..n-1.
Her iki kol: CS seçimi n ∈ {1,2,5,10,20,50}; seçilen (n_max) 8 konfigürasyon tam train'de yeniden fit edilir →
tahmin_val/<set>.npz (y_pred, clf p1; M7) ve val'in tur-1 değeriyle repr eşitliği → secilen_yeniden_fit_esit.
Test yüklenmez; test_ anahtarı yok.

  python varyantlar/h04-es-hpo/cs_turet.py --kol tpe-cs --seed 0 --n 50 --setler all --out {RUN_DIR}/metrics.json
"""
from __future__ import annotations

import argparse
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
    p.add_argument("--kol", choices=["rs-g-cs", "tpe-cs"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--setler", default="all")
    p.add_argument("--kardes-varyant", default="rs-g-cs", help="tpe-cs: deneme 0–9 CV'si için kardeş varyant adı")
    p.add_argument("--kardes-dir", default=None, help="(test) kardeş RUN_DIR'ı doğrudan")
    p.add_argument("--bekle-sn", type=float, default=1800)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t_bas = time.time()
    bekleme = 0.0
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler)
    kucuk = [s for s in setler if s in ortak.KUCUK4]
    ns = [N for N in co.NS_CS if N <= a.n]
    if a.n not in ns:
        ns.append(a.n)
    L, ld = hpo_kos.liste_oku(ortak.WS / "varyantlar" / "h02-hpo" / f"liste_s{a.seed}.json", a.n)
    ebeveyn = co.tur1_run("rs-g" if a.kol == "rs-g-cs" else "h02-tpe", a.seed)
    rows = co.trials_oku(ebeveyn, setler, a.n)
    vals = {s: [float(r["val"]) for r in rows[s]] for s in setler}
    cfgs = {s: [co.satir_config(r, L, i) for i, r in enumerate(rows[s])] for s in setler}
    meta = {"kart": "H04", "kol": a.kol, "seed": a.seed, "n": a.n, "setler": setler, "ns": ns,
            "liste_sha256": ld["sha256_liste"], "ebeveyn_run": ebeveyn.name, "surum": co.surum_bilgi(),
            "cv": f"KFold(5, shuffle=True, random_state={a.seed}) yalnız train; küçük-4 = {ortak.KUCUK4}"}
    son = {}
    en_iyi = float(max(max(v) for v in vals.values()))
    ilerleme = {"adim": 0, "toplam": 1, "val_score": en_iyi}
    ortak.progress_yaz(rd, ilerleme)

    # ── tpe-cs: eğitimsiz yeniden oynatma ──
    if a.kol == "tpe-cs":
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        dist = hpo_kos.optuna_uzay()
        esit, farkli = True, []
        for s in setler:
            st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 + a.seed))
            for i in range(min(10, a.n)):
                st.enqueue_trial(hpo_kos.izdusum(L[i]))
            for i in range(a.n):
                t = st.ask(dist)
                bek = hpo_kos.izdusum(L[i]) if i < 10 else co.satir_param(rows[s][i])
                if t.params != bek:
                    esit = False; farkli.append((s, i))
                st.tell(t, vals[s][i])
        son["tpe_onek_esit"] = int(esit)
        meta["tpe_yeniden_oynatma"] = {"esit": esit, "farkli_ilk20": farkli[:20], "sampler_seed": 1000 + a.seed}
        print(f"[tpe-cs] yeniden oynatma: tpe_onek_esit={int(esit)} ({len(farkli)} farklı)", flush=True)

    # ── CV ──
    cv = {s: [None] * a.n for s in kucuk}
    cv_rows, cv_sn = [], []
    if a.kol == "rs-g-cs":
        hesapla = {s: list(range(min(10, a.n))) for s in kucuk}
    else:
        hesapla = {s: list(range(10, a.n)) for s in kucuk}
    toplam = sum(len(v) for v in hesapla.values())
    adim = 0

    def cv_hesapla(s, idx, kaynak="hesap"):
        nonlocal adim
        h = ortak.Hazir(s, a.seed)
        kf = co.katlar(h, a.seed)
        for i in idx:
            sk, c, sn, _ = co.cv_aday(h, hpo_kos.config_kur(h, cfgs[s][i]), kf, a.seed, es=False)
            cv[s][i] = c
            cv_rows.append(co.cv_satir(s, i, kaynak, sk, c, sn, None)); cv_sn.append(sn)
            adim += 1
            ortak.progress_yaz(rd, {"adim": adim, "toplam": toplam, "set": s, "aday": i, "cv": c,
                                    "val_score": max([max(vals[s])] + [x for x in cv[s] if x is not None])})
        print(f"[{a.kol}] {s:22s} CV {len(idx)} aday bitti t={time.time()-t_bas:.0f}s", flush=True)

    for s in kucuk:
        cv_hesapla(s, hesapla[s])

    if a.kol == "tpe-cs" and kucuk:  # deneme 0–9: kardeş rs-g-cs (aynı konfigürasyonlar L_s[0..9])
        tb = time.time()
        d = co.kardes(rd, a.kardes_varyant, a.seed, a.bekle_sn, {"adim": adim, "toplam": toplam, "val_score": en_iyi},
                      a.kardes_dir, zorunlu=False)
        bekleme += time.time() - tb
        k10 = min(10, a.n)
        if d is not None and (d / "cv_skorlari.csv").exists():
            kc = co.cv_oku(d / "cv_skorlari.csv")
            kopya_ok = all((s, i) in kc for s in kucuk for i in range(k10))
        else:
            kopya_ok = False
        if kopya_ok:
            for s in kucuk:
                for i in range(k10):
                    c, r = kc[(s, i)]
                    cv[s][i] = c
                    cv_rows.append({**r, "kaynak": f"kopya:{d.name}"})
            meta["cv_0_9_kaynak"] = d.name
        else:
            meta["cv_0_9_kaynak"] = "kendisi (kardeş bulunamadı)"
            for s in kucuk:
                cv_hesapla(s, list(range(k10)))
        son["cv_0_9_kopya"] = int(kopya_ok)

    # ── seçim ──
    ozel = {}
    if a.kol == "rs-g-cs":
        h03 = co.tur1_run("h03-cvsec", a.seed)
        hm = json.loads((h03 / "metrics.json").read_text())
        meta["h03_run"] = h03.name
        if a.n >= 10 and kucuk:
            son["h03_cv_n10_esit"] = int(all(repr(max(cv[s][:10])) == repr(hm[f"cv_skor__{s}@n10"]) for s in kucuk))
            son["h03_secim_n10_esit"] = int(all(co.argmax_ilk(cv[s][:10]) == hm[f"secilen_deneme__{s}@n10"] for s in kucuk))
        for s in kucuk:
            for N in ns:
                if N > 10:
                    assert N in (20, 50), f"rs-g-cs: H03 yalnız n∈{{10,20,50}} seçimini kaydetti (istenen {N})"
                    ozel[(s, N)] = hm[f"secilen_deneme__{s}@n{N}"]
        cvl = {s: [x for x in cv[s] if x is not None] for s in kucuk}
    else:
        assert all(x is not None for s in kucuk for x in cv[s])
        cvl = cv
    sec = co.cs_secim(vals, cvl, ns, ozel)
    son.update(co.cs_metrikler(vals, sec, ns))
    Nt = max(ns)
    for s in kucuk:
        son[f"cv_skor__{s}@n{Nt}"] = cv[s][sec[s][Nt]] if cv[s][sec[s][Nt]] is not None else hm[f"cv_skor__{s}@n{Nt}"]

    # ── seçilenlerin yeniden fit'i (M7 tahminleri + determinizm kontrolü) ──
    train_model, *_ = ortak.repo()
    esit_n = 0
    t_refit = time.time()
    for s in setler:
        h = ortak.Hazir(s, a.seed)
        i = sec[s][Nt]
        m = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, hpo_kos.config_kur(h, cfgs[s][i]), 0)
        v = co.tahmin_yaz(rd, s, h, m, {"deneme": i})
        esit_n += int(repr(v) == repr(vals[s][i]))
        son[f"train_score__{s}"] = h.skor(h.y_tr, np.asarray(m.predict(h.x_tr)).reshape(-1))
        ortak.progress_yaz(rd, {"adim": toplam, "toplam": toplam, "asama": "refit", "set": s, "val_score": v})
    son["secilen_yeniden_fit_esit"] = int(esit_n == len(setler))
    son["refit_sn"] = round(time.time() - t_refit, 2)
    if cv_rows:
        co.cv_yaz(rd / "cv_skorlari.csv", cv_rows)
    if cv_sn:
        son["cv_sn_aday_set"] = float(np.mean(cv_sn))
        son["cv_hesap_n"] = len(cv_sn)
    for N in ns:  # ebeveyn havuzunun tam-train maliyeti (tur 1 ölçümü; bu koşumda eğitilmedi)
        son[f"sure_havuz@n{N}"] = round(float(sum(float(rows[s][i]["fit_sn"]) for s in setler for i in range(N))), 3)
    son["param_sayisi"] = int(sum(cfgs[s][sec[s][Nt]].get("n_estimators", 1000) if not cfgs[s][sec[s][Nt]].get("_C_default")
                                  else 100 for s in setler))
    son["bekleme_sn"] = round(bekleme, 1)
    hesap = time.time() - t_bas - bekleme
    co.ortak_metrik(son, a.kol, setler, hesap, f"{len(setler)} set; CS seçim (küçük-4 CV, diğer val); n={a.n}; türetilmiş")
    meta["secilen"] = {s: {"deneme": sec[s][Nt], "config": cfgs[s][sec[s][Nt]]} for s in setler}
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[{a.kol}] bitti hesap={hesap:.0f}s bekleme={bekleme:.0f}s " + json.dumps(
        {k: son[k] for k in son if k.startswith(("val_score_ort", "val_Gw_cs@n", "val_AUBC", "tpe_onek", "h03_", "secilen_yen",
                                                 "cs_mek", "maliyet"))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
