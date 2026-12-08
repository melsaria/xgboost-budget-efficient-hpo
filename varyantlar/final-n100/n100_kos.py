#!/usr/bin/env python
"""Final turu n = 100 kolları (tahlil-tur3 §7 F1–F3; SIRALAMA §7 "F (final)" satırı). Her kol, ebeveyninin n = 50
koşumunu (final haritası, ortak/kardes_haritasi_final.json) ÖNEK olarak yeniden kullanır, yalnız 50..n-1'i hesaplar ve
öneki mekanik eşitliklerle doğrular. Seçim kuralı CS (küçük-4 train-içi 5-kat CV argmax, diğer 4 set val argmax),
n ızgarası {1, 2, 5, 10, 20, 50, 100}.

  --kol h08-tpe-llm-n100 (F1, boru hattı; ebeveyn tur3 h08-tpe-llm):
      TPESampler(seed=1000+s), deneme 0–9 = [L_s[0], 5 kör LLM önerisi (oneriler.json, sha256 doğrulanır), L_s[6..9]]
      enqueue. EĞİTİMSİZ YENİDEN OYNATMA: deneme 0–49 için study.ask(dist) == kayıtlı HP (h08_onek_esit; değilse DUR),
      study.tell(kayıtlı val). Böylece sampler durumu ve geçmiş, ebeveynin 50. denemesinden sonraki hâliyle aynıdır;
      TPE 50..n-1'i önerir (tam-train, 1000 ağaç, ES yok). Küçük-4 CV: 0–49 ebeveyn cv_skorlari.csv'den, 50..n-1 hesap.
  --kol rs-g-es-n100 (F2, M3 referansı; ebeveyn tur2 rs-g-es): L_s[0..n-1] sırayla; deneme-içi ES (son %20, sabır 50,
      tavan 1000) + bi ağaçla refit (cs_ortak.es_egit). 0–49 ebeveyn trials/cv (ES iç-içe CV), 50..n-1 hesap.
  --kol rs-g-cs-n100 (F3; ebeveyn tur2 rs-g-cs): tur-1 rs-g n = 100 havuzu (yeni tam-train yok). Küçük-4 CV: 0–9
      ebeveyn cv_skorlari.csv, n ∈ {20, 50} seçimleri H03 (tur-1 h03-cvsec; ebeveynle aynı), 50..n-1 hesap; n = 100
      seçimi = argmax(H03 cv_skor@n50 [indeks secilen@n50], CV[50..99]) (eşitlikte önceki indeks = argmax_ilk).
Ortak mekanik anahtarlar: n100_onek_esit (önek HP/liste eşitliği), n50_esit (n ≤ 50 seçim + val ebeveyn metrics.json ile
repr eşit), onek_refit_esit (ebeveynin n = 50 seçiminin bugünkü yeniden fit'i kayıtlı val'e repr eşit; ES kolunda ağaç
sayısı da), secilen_yeniden_fit_esit (n_max seçimi), cs_mekanik_ihlal_n, rss_maks_mb. trials.csv 0..n-1'in TAMAMINI
(HP + val + fit_sn + kaynak_run) içerir (tahlil-tur3 Y9 dersi). Test yüklenmez; test_ anahtarı yok.

  python varyantlar/final-n100/n100_kos.py --kol h08-tpe-llm-n100 --seed 0 --n 100 --setler all --out {RUN_DIR}/metrics.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "h08-llm"))
import n100_ortak as no  # noqa: E402
from n100_ortak import co, ortak, hpo_kos  # noqa: E402

KOLLAR = {"h08-tpe-llm-n100": "h08-tpe-llm", "rs-g-es-n100": "rs-g-es", "rs-g-cs-n100": "rs-g-cs"}
# tahlil-tur3 §8 seed-başı tahminleri (s): F1 50×8×1.97 + 50×4×6.1 + 40; F2 ölçülen 1840; F3 50×4×3.59 + 30
TAHMIN_SN = {"h08-tpe-llm-n100": 2053.0, "rs-g-es-n100": 1840.0, "rs-g-cs-n100": 748.0}
G_EK = {"h08-tpe-llm-n100": "llm", "rs-g-es-n100": "rsges", "rs-g-cs-n100": "rsgcs"}
ONEK = 50


def param_esit(r: dict, c: dict) -> bool:
    if c.get("_C_default"):
        return r["kaynak"] == "C"
    return co.satir_param(r) == {k: (bool(c[k]) if k == "transformed_target" else c[k]) for k in hpo_kos.UZAY_ANAHTAR}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kol", choices=list(KOLLAR), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--setler", default="all")
    p.add_argument("--cv-n", type=int, default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert a.n > ONEK, "n > 50 olmalı (önek 0–49 ebeveynden)"
    t_bas = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    (rd / "tahmin_val").mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler)
    kucuk = [s for s in setler if s in ortak.KUCUK4]
    cvn = min(a.cv_n or a.n, a.n)
    assert cvn > ONEK
    ns = no.ns_kur(a.n, cvn, kucuk)
    Nt = max(ns)
    kol, ebv = a.kol, KOLLAR[a.kol]
    P = no.harita(ebv, a.seed)
    em = no.metrics(P)
    base_d = no.harita("baseline", a.seed)
    base_m = no.metrics(base_d)
    L, ld = hpo_kos.liste_oku(ortak.WS / "varyantlar" / "h02-hpo" / f"liste_s{a.seed}.json", max(a.n, 10))
    train_model, *_ = ortak.repo()
    meta = {"kart": "final (tahlil-tur3 §7)", "kol": kol, "seed": a.seed, "n": a.n, "cv_n": cvn, "setler": setler, "ns": ns,
            "ebeveyn_run": P.name, "baseline_run": base_d.name, "liste_sha256": ld["sha256_liste"], "surum": co.surum_bilgi(),
            "harita": str(no.HARITA.relative_to(ortak.WS))}
    son = {}
    vals, cfgs, rows = {}, {}, []
    fit_yeni = {s: [] for s in setler}
    onek_fark = []
    agac, es_tur = {}, {}
    kesisim = 0
    ilerleme_toplam = (a.n - ONEK) * len(setler) if kol != "rs-g-cs-n100" else 1
    adim = 0
    ortak.progress_yaz(rd, {"adim": 0, "toplam": ilerleme_toplam, "val_score": 1.0, "asama": "onek"})

    if kol == "h08-tpe-llm-n100":
        import optuna
        import llm_kos as llm
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        O, sha = llm.oneriler_oku()
        meta["oneriler_sha256"] = sha
        meta["sampler"] = {"sinif": "TPESampler", "optuna": optuna.__version__, "seed": 1000 + a.seed,
                           "enqueue": "deneme 0..9 = [L_s[0], öneri_1..5, L_s[6..9]] (izdüşümlü)",
                           "onek": "deneme 0–49 eğitimsiz yeniden oynatma (ask == kayıtlı HP; tell kayıtlı val)"}
        dist = hpo_kos.optuna_uzay()
        prow = co.trials_oku(P, setler, ONEK)
        aralik_n, sayi, arac = [], [], []
        for s in setler:
            os_ = O[s]
            yeniden = int(len(os_["oneriler"]) == 5 and all(llm.aralik_ici(o) for o in os_["oneriler"]))
            assert yeniden == int(os_["llm_oneri_aralik_ici"])
            aralik_n.append(int(os_["llm_oneri_aralik_ici"])); sayi.append(int(os_["llm_oneri_sayisi"]))
            arac.append(int(os_["llm_arac_cagrisi_n"]))
            Lp = list(L[:10])
            for q, i in enumerate(llm.LLM_IDX):
                Lp[i] = llm.oneri_config(os_["oneriler"][q])
            st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 + a.seed))
            for i in range(10):
                st.enqueue_trial(hpo_kos.izdusum(Lp[i]))
            vals[s], cfgs[s] = [], []
            for i in range(ONEK):
                t = st.ask(dist)
                r = prow[s][i]
                if i < 10:
                    bek, c = hpo_kos.izdusum(Lp[i]), Lp[i]
                    if not param_esit(r, c):
                        onek_fark.append((s, i, "satir≠liste"))
                else:
                    bek = co.satir_param(r)
                    c = {**bek, "n_estimators": 1000}
                if t.params != bek:
                    onek_fark.append((s, i, "ask≠kayıt"))
                st.tell(t, float(r["val"]))
                vals[s].append(float(r["val"])); cfgs[s].append(c)
                rows.append({**{k: r[k] for k in ["set", "deneme", "kaynak"] + hpo_kos.UZAY_ANAHTAR + ["n_estimators", "val", "fit_sn"]},
                             "kaynak_run": P.name})
            if onek_fark:
                meta["onek_fark"] = onek_fark[:20]
                ortak.json_yaz(rd / "meta.json", meta)
                raise SystemExit(f"HATA: h08_onek_esit = 0 — TPE yeniden oynatması kayıtlı yörüngeyi vermedi: {onek_fark[:5]}")
            h = ortak.Hazir(s, a.seed)
            preds, p1s, best = [], [], max(vals[s])
            for i in range(ONEK, a.n):
                t = st.ask(dist)
                c = {**t.params, "n_estimators": 1000}
                c["max_depth"] = int(c["max_depth"]); c["min_child_weight"] = int(c["min_child_weight"])
                t0 = time.time()
                model = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, hpo_kos.config_kur(h, c), 0)
                fs = time.time() - t0
                yh = np.asarray(model.predict(h.x_va)).reshape(-1)
                v = h.skor(h.y_va, yh)
                if not np.isfinite(v):
                    raise SystemExit(f"HATA: {s} deneme {i} val sonlu değil: {v}")
                st.tell(t, v)
                preds.append(yh.astype(np.float64) if h.regression else yh.astype(np.int8))
                if not h.regression:
                    p1s.append(model.predict_proba(h.x_va)[:, 1].astype(np.float32))
                del model
                best = max(best, v)
                vals[s].append(v); cfgs[s].append(c); fit_yeni[s].append(fs)
                rows.append({"set": s, "deneme": i, "kaynak": "tpe", **{k: c[k] for k in hpo_kos.UZAY_ANAHTAR},
                             "n_estimators": 1000, "val": repr(v), "fit_sn": round(fs, 4), "kaynak_run": ""})
                adim += 1
                ortak.progress_yaz(rd, {"adim": adim, "toplam": ilerleme_toplam, "set": s, "deneme": i, "en_iyi_val": best,
                                        "val_score": best, "fit_sn": round(fs, 3)})
            np.save(rd / "tahmin_val" / f"{s}_yeni.npy", np.stack(preds))
            if p1s:
                np.save(rd / "tahmin_val" / f"{s}_yeni_p1.npy", np.stack(p1s))
            np.savez(rd / "tahmin_val" / f"{s}_y.npz", val_idx=h.val_idx, y_val=h.y_va)
            print(f"[{kol}] {s:22s} önek 0–49 OK, yeni {a.n - ONEK} deneme fit_top={np.sum(fit_yeni[s]):.0f}s "
                  f"val-max@{a.n}={max(vals[s]):.5f} (@50 {max(vals[s][:ONEK]):.5f}) t={time.time()-t_bas:.0f}s", flush=True)
        son["h08_onek_esit"] = 1
        h02 = co.tur1_run("h02-tpe", a.seed)
        h02_rows = co.trials_oku(h02, setler, 10)
        son["llm_l69_ayni"] = int(all(h02_rows[s][i]["val"] == repr(vals[s][i]) for s in setler for i in llm.KOPYA_IDX))
        son["llm_oneri_aralik_ici"] = int(min(aralik_n))
        son["llm_oneri_sayisi"] = int(min(sayi)) if min(sayi) == max(sayi) else -1
        son["llm_arac_cagrisi_n"] = int(max(arac))
        son["llm_gecersiz_n"] = int(O["_meta"]["llm_gecersiz_n"])
        meta["h02_tpe_run"] = h02.name

    elif kol == "rs-g-es-n100":
        prow = co.trials_oku(P, setler, ONEK)
        meta["es"] = {"tavan": co.ES_TAVAN, "sabir": co.ES_SABIR, "ic": "train'in son %20'si (satır sırası)", "refit": "tam train, bi ağaç"}
        for s in setler:
            vals[s], cfgs[s], agac[s], es_tur[s] = [], [], [], []
            for i in range(ONEK):
                r = prow[s][i]
                if not param_esit(r, L[i]) or r["kaynak"] != ("C" if i == 0 else "liste"):
                    onek_fark.append((s, i))
                vals[s].append(float(r["val"])); cfgs[s].append(L[i])
                agac[s].append(int(r["agac"])); es_tur[s].append(int(r["es_tur"]))
                rows.append({**{k: r[k] for k in ["set", "deneme", "kaynak"] + hpo_kos.UZAY_ANAHTAR +
                                ["n_estimators", "agac", "es_tur", "val", "es_sn", "refit_sn", "fit_sn"]}, "kaynak_run": P.name})
            if onek_fark:
                raise SystemExit(f"HATA: n100_onek_esit = 0 — ebeveyn trials ≠ L_s: {onek_fark[:5]}")
            h = ortak.Hazir(s, a.seed)
            preds, p1s, best = [], [], max(vals[s])
            for i in range(ONEK, a.n):
                c = L[i]
                model, bi, et, es_sn, refit_sn, k = co.es_egit(a.seed, h, hpo_kos.config_kur(h, c), h.x_tr, h.y_tr,
                                                               h.val_idx, h.train_idx)
                kesisim += k
                yh = np.asarray(model.predict(h.x_va)).reshape(-1)
                v = h.skor(h.y_va, yh)
                if not np.isfinite(v):
                    raise SystemExit(f"HATA: {s} deneme {i} val sonlu değil: {v}")
                preds.append(yh.astype(np.float64) if h.regression else yh.astype(np.int8))
                if not h.regression:
                    p1s.append(model.predict_proba(h.x_va)[:, 1].astype(np.float32))
                del model
                best = max(best, v)
                vals[s].append(v); cfgs[s].append(c); agac[s].append(bi); es_tur[s].append(et)
                fit_yeni[s].append(es_sn + refit_sn)
                rows.append({"set": s, "deneme": i, "kaynak": "liste", **{kk: c[kk] for kk in hpo_kos.UZAY_ANAHTAR},
                             "n_estimators": co.ES_TAVAN, "agac": bi, "es_tur": et, "val": repr(v), "es_sn": round(es_sn, 4),
                             "refit_sn": round(refit_sn, 4), "fit_sn": round(es_sn + refit_sn, 4), "kaynak_run": ""})
                adim += 1
                ortak.progress_yaz(rd, {"adim": adim, "toplam": ilerleme_toplam, "set": s, "deneme": i, "en_iyi_val": best,
                                        "val_score": best, "agac": bi, "fit_sn": round(es_sn + refit_sn, 3)})
            np.save(rd / "tahmin_val" / f"{s}_yeni.npy", np.stack(preds))
            if p1s:
                np.save(rd / "tahmin_val" / f"{s}_yeni_p1.npy", np.stack(p1s))
            np.savez(rd / "tahmin_val" / f"{s}_y.npz", val_idx=h.val_idx, y_val=h.y_va)
            print(f"[{kol}] {s:22s} önek 0–49 OK, yeni {a.n - ONEK} ES denemesi fit_top={np.sum(fit_yeni[s]):.0f}s "
                  f"agac_ort_yeni={np.mean(agac[s][ONEK:]):.0f} val-max@{a.n}={max(vals[s]):.5f} t={time.time()-t_bas:.0f}s",
                  flush=True)
        son["es_val_kesisim_n"] = int(kesisim)
        son["es_tavan_payi"] = float(np.mean([x >= co.ES_TAVAN for s in setler for x in es_tur[s]]))
        son["es_tavan_payi_yeni"] = float(np.mean([x >= co.ES_TAVAN for s in setler for x in es_tur[s][ONEK:]]))
        rsg = co.tur1_run("rs-g", a.seed)
        rr = co.trials_oku(rsg, setler, a.n)
        payda = float(sum(float(rr[s][i]["fit_sn"]) for s in setler for i in range(ONEK, a.n)))
        son["sure_orani_rsges_vs_rsg"] = float(sum(np.sum(fit_yeni[s]) for s in setler) / max(payda, 1e-9))
        meta["sure_orani_payda"] = {"run": rsg.name, "sn": payda, "tanim": f"deneme {ONEK}..{a.n - 1} × {len(setler)} set fit_sn "
                                    "(tur-1, paralel 2; betimsel)"}

    else:  # rs-g-cs-n100: tur-1 rs-g havuzu, yalnız CV
        rsg = co.tur1_run("rs-g", a.seed)
        rr = co.trials_oku(rsg, setler, a.n)
        meta["rsg_run"] = rsg.name
        for s in setler:
            vals[s] = [float(r["val"]) for r in rr[s]]
            cfgs[s] = []
            for i, r in enumerate(rr[s]):
                if not param_esit(r, L[i]):
                    onek_fark.append((s, i))
                cfgs[s].append(L[i])
            rows += [{**r, "kaynak_run": rsg.name} for r in rr[s]]
        if onek_fark:
            raise SystemExit(f"HATA: n100_onek_esit = 0 — tur-1 rs-g trials ≠ L_s: {onek_fark[:5]}")
    son["n100_onek_esit"] = int(not onek_fark)

    with open(rd / "trials.csv", "w", newline="") as f:
        alanlar = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader(); w.writerows(rows)

    # ── küçük-4 CV ──
    cv, cv_rows, cv_sn = {}, [], []
    ozel = {}
    es = kol == "rs-g-es-n100"
    if kucuk:
        kc = co.cv_oku(P / "cv_skorlari.csv")
        kopya_son = 10 if kol == "rs-g-cs-n100" else ONEK
        for s in kucuk:
            cv[s] = [None] * cvn
            for i in range(kopya_son):
                c_, r_ = kc[(s, i)]
                cv[s][i] = c_
                cv_rows.append({**r_, "kaynak": f"kopya:{P.name}"})
        toplam_cv = (cvn - ONEK) * len(kucuk)
        adim_cv = 0
        for s in kucuk:
            h = ortak.Hazir(s, a.seed)
            kf = co.katlar(h, a.seed)
            for i in range(ONEK, cvn):
                sk, c_, sn, ag = co.cv_aday(h, hpo_kos.config_kur(h, cfgs[s][i]), kf, a.seed, es=es)
                cv[s][i] = c_
                cv_rows.append(co.cv_satir(s, i, "hesap", sk, c_, sn, ag)); cv_sn.append(sn)
                adim_cv += 1
                ortak.progress_yaz(rd, {"adim": adim + adim_cv, "toplam": ilerleme_toplam + toplam_cv, "asama": "cv",
                                        "set": s, "aday": i, "cv": c_, "val_score": max(vals[s][:cvn])})
            print(f"[{kol}] {s:22s} CV {cvn - ONEK} aday bitti t={time.time()-t_bas:.0f}s", flush=True)
        if kol == "rs-g-cs-n100":
            h03 = co.tur1_run("h03-cvsec", a.seed)
            hm = json.loads((h03 / "metrics.json").read_text(encoding="utf-8"))
            meta["h03_run"] = h03.name
            tut = []
            for s in kucuk:
                for N in (20, 50):
                    ozel[(s, N)] = int(hm[f"secilen_deneme__{s}@n{N}"])
                b50, i50 = float(hm[f"cv_skor__{s}@n50"]), int(hm[f"secilen_deneme__{s}@n50"])
                tut.append(repr(em[f"cv_skor__{s}@n50"]) == repr(hm[f"cv_skor__{s}@n50"])
                           and em[f"secilen_deneme__{s}@n50"] == i50)
                for N in [N for N in ns if N > ONEK]:
                    yeni = cv[s][ONEK:N]
                    j = co.argmax_ilk(yeni)
                    ozel[(s, N)] = ONEK + j if yeni[j] > b50 else i50
                    son[f"cv_skor__{s}@n{N}"] = max(b50, float(yeni[j]))
            son["h03_n50_tutarli"] = int(all(tut))
            cvl = {s: cv[s][:10] for s in kucuk}
        else:
            assert all(x is not None for s in kucuk for x in cv[s])
            cvl = cv
    else:
        cvl = {}
    sec = co.cs_secim(vals, cvl, ns, ozel)
    son.update(co.cs_metrikler(vals, sec, ns))
    no.aubc_ekle(son, setler, ns)
    if kol != "rs-g-cs-n100":
        for s in kucuk:
            son[f"cv_skor__{s}@n{Nt}"] = cv[s][sec[s][Nt]]
    son["n50_esit"], fark50 = no.n50_esit(son, em, setler, ns)
    if fark50:
        meta["n50_fark"] = fark50

    # ── yeniden fit: n_max seçimi + ebeveynin n = 50 seçimi (öneki bugün yeniden üretir mi) ──
    esit_n, onek_ok, t_r = 0, 0, time.time()
    for s in setler:
        h = ortak.Hazir(s, a.seed)
        sonuc = {}
        for etiket, i, ad_ek in (("Nt", sec[s][Nt], ""), ("n50", sec[s][ONEK], "@n50")):
            if i not in sonuc:
                cfg = hpo_kos.config_kur(h, cfgs[s][i])
                if es:
                    m_, bi_, *_ = co.es_egit(a.seed, h, cfg, h.x_tr, h.y_tr, h.val_idx, h.train_idx)
                else:
                    m_, bi_ = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, cfg, 0), None
                sonuc[i] = (m_, bi_)
            m, bi = sonuc[i]
            v = co.tahmin_yaz(rd, s, h, m, {"deneme": i, **({"agac": bi} if es else {})}, ad_ek=ad_ek)
            ok = repr(v) == repr(vals[s][i]) and (not es or bi == agac[s][i])
            if etiket == "Nt":
                esit_n += int(ok)
                son[f"train_score__{s}"] = h.skor(h.y_tr, np.asarray(m.predict(h.x_tr)).reshape(-1))
                if es:
                    son[f"agac_secilen__{s}"] = bi
            else:
                onek_ok += int(ok)
        del sonuc, m
        ortak.progress_yaz(rd, {"adim": ilerleme_toplam, "toplam": ilerleme_toplam, "asama": "refit", "set": s,
                                "val_score": max(vals[s])})
    son["secilen_yeniden_fit_esit"] = int(esit_n == len(setler))
    son["onek_refit_esit"] = int(onek_ok == len(setler))
    son["refit_sn"] = round(time.time() - t_r, 2)
    if cv_rows:
        co.cv_yaz(rd / "cv_skorlari.csv", cv_rows)

    # ── kol anahtarları ──
    son[f"G_cs_vsC@n{Nt}_{G_EK[kol]}"] = no.g_vs_c(son, base_m, setler, Nt)
    son[f"G_cs_vsC@n50_{G_EK[kol]}"] = no.g_vs_c(son, base_m, setler, ONEK)
    if kol != "rs-g-es-n100":
        import tur3_ortak as t3
        son["c_baseline_esit"] = t3.c_baseline_esit({s: vals[s][0] for s in setler}, base_m)
    if kol != "rs-g-cs-n100":
        yeni = [x for s in setler for x in fit_yeni[s]]
        son["sure_yeni_sn"] = round(float(np.sum(yeni)), 2)
        son["fit_sn_ort_yeni"] = round(float(np.mean(yeni)), 4)
        for s in setler:
            son[f"fit_sn_yeni__{s}"] = round(float(np.sum(fit_yeni[s])), 3)
        son["lr_kucuk_pay_yeni"] = float(np.mean([cfgs[s][i]["learning_rate"] < 1e-3 for s in setler for i in range(ONEK, a.n)]))
    if es:
        for s in setler:
            son[f"agac_ort__{s}"] = float(np.mean(agac[s]))
    if cv_sn:
        son["cv_sn_aday_set"] = float(np.mean(cv_sn))
        son["cv_hesap_n"] = len(cv_sn)
        son["cv_sure_sn"] = round(float(np.sum(cv_sn)), 2)
    son["param_sayisi"] = int(sum((son.get(f"agac_secilen__{s}") if es else
                                   (100 if cfgs[s][sec[s][Nt]].get("_C_default") else 1000)) for s in setler))
    son["rss_maks_mb"] = no.rss_mb()
    hesap = time.time() - t_bas
    co.ortak_metrik(son, kol, setler, hesap, f"{len(setler)} set; {kol}: önek 0–49 = {P.name}, yeni {ONEK}..{a.n - 1}; "
                                             f"CS seçim; n={a.n}, cv_n={cvn}")
    son["maliyet_tahmin_orani"] = float(hesap / TAHMIN_SN[kol])
    meta["secilen"] = {s: {str(N): {"deneme": sec[s][N], "config": cfgs[s][sec[s][N]]} for N in ns} for s in setler}
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[{kol}] bitti hesap={hesap:.0f}s " + json.dumps(
        {k: son[k] for k in son if k.startswith(("val_score_ort", "val_Gw_cs@n", "val_AUBC", "G_cs_vsC", "h08_onek", "n100_", "n50_",
                                                 "onek_", "secilen_yen", "cs_mek", "cv_sn", "maliyet", "rss", "llm_l69",
                                                 "c_baseline", "h03_", "es_", "sure_"))
         and "__" not in k}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
