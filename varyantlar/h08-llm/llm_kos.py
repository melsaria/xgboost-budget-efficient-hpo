#!/usr/bin/env python
"""H08 kolu h08-tpe-llm — kör LLM warm-start: TPE'nin deneme 1–5'i L_s[1..5] yerine dondurulmuş LLM önerileri.

Liste L'_s = [L_s[0] (C), öneri_1..5 (oneriler.json, set başına; seed'ler arası ortak), L_s[6..9]]; L'_s[0..9] enqueue
(hpo_kos.izdusum), TPESampler(seed=1000+s) deneme 10..n-1. Grinsztajn uzayı (hpo_kos.optuna_uzay), amaç = val, n = 50,
CS seçimi, eğitim kodu (repo train_model) ebeveyn tpe-cs ile aynı. Tek fark: deneme 1–5'in kaynağı.

* Her koşumda oneriler.json sha256 = oneriler.sha256'daki değer (dondurulmuş; değilse çıkış).
* llm_oneri_aralik_ici / llm_oneri_sayisi / llm_arac_cagrisi_n oneriler.json'dan (set başına; koşulan setlerin min/max'ı),
  llm_gecersiz_n _meta'dan. Aralık-içi değeri bu koşumda yeniden hesaplanıp dosyadakiyle eşitliği assert edilir.
* Tam-train: 50 deneme × set (deneme 0 ve 6–9 eşitlik için yeniden fit) → llm_l69_ayni: deneme 0, 6–9 val'i tur-1 h02-tpe
  trials.csv ile repr eşit (ortak/tur1_kosum_haritasi.json).
* Küçük-4 CV: deneme 0 ve 6–9 tur-2 rs-g-cs cv_skorlari.csv'den (kardes_haritasi_tur3.json; aynı konfig., H03 katları);
  1–5 ve 10..n-1 hesaplanır.
* --plasebo (yalnız duman; kuyruğa girmez): öneri yerine L_s[1..5] → yörünge tur-1 h02-tpe ile bütünüyle repr eşit olmalı
  (plasebo_h02_esit; kod yolu sınaması). CV ve seçim yapılmaz.

  python varyantlar/h08-llm/llm_kos.py --seed 0 --n 50 --setler all --out {RUN_DIR}/metrics.json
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

TAHMIN_SN = 1890.0  # H08 Bütçe: seed başı tahmin
LLM_IDX = [1, 2, 3, 4, 5]
KOPYA_IDX = [0, 6, 7, 8, 9]
SINIR = {"max_depth": (1, 11, int), "learning_rate": (1e-5, 0.7, float), "min_child_weight": (1, 100, int),
         "subsample": (0.5, 1.0, float), "colsample_bytree": (0.5, 1.0, float), "colsample_bylevel": (0.5, 1.0, float),
         "gamma": (1e-8, 7.0, float), "reg_alpha": (1e-8, 100.0, float), "reg_lambda": (1.0, 4.0, float)}


def oneriler_oku():
    yol = HERE / "oneriler.json"
    sha = hashlib.sha256(yol.read_bytes()).hexdigest()
    beklenen = None
    for ln in (HERE / "oneriler.sha256").read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if len(p) == 2 and p[1] == "oneriler.json":
            beklenen = p[0]
    if sha != beklenen:
        raise SystemExit(f"HATA: oneriler.json sha256 {sha} ≠ dondurulmuş {beklenen}")
    return json.loads(yol.read_text(encoding="utf-8")), sha


def aralik_ici(o: dict) -> bool:
    if set(o) != set(hpo_kos.UZAY_ANAHTAR):
        return False
    for k, (lo, hi, tip) in SINIR.items():
        x = o[k]
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return False
        if tip is int and float(x) != int(x):
            return False
        if not (lo <= x <= hi):
            return False
    return isinstance(o["transformed_target"], bool)


def oneri_config(o: dict) -> dict:
    c = {k: o[k] for k in hpo_kos.UZAY_ANAHTAR}
    c["max_depth"] = int(c["max_depth"]); c["min_child_weight"] = int(c["min_child_weight"])
    c["transformed_target"] = bool(c["transformed_target"])
    c["n_estimators"] = 1000
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--setler", default="all")
    p.add_argument("--cv-n", type=int, default=None)
    p.add_argument("--rs-g-cs-dir", default=None, help="kuyruksuz koşumda tur-2 rs-g-cs RUN_DIR'ı (haritayla eşit olmalı)")
    p.add_argument("--baseline-dir", default=None, help="kuyruksuz koşumda tur-2 baseline RUN_DIR'ı (haritayla eşit olmalı)")
    p.add_argument("--plasebo", action="store_true", help="(duman) öneri yerine L_s[1..5]; h02-tpe yörüngesiyle eşitlik")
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
    cvn = min(a.cv_n or a.n, a.n)
    ns = [N for N in co.NS_CS if N <= a.n and (N <= cvn or not kucuk)]
    if a.n not in ns and (cvn == a.n or not kucuk):
        ns.append(a.n)
    O, sha = oneriler_oku()
    L, ld = hpo_kos.liste_oku(ortak.WS / "varyantlar" / "h02-hpo" / f"liste_s{a.seed}.json", max(a.n, 10))
    h02 = co.tur1_run("h02-tpe", a.seed)
    h02_rows = co.trials_oku(h02, setler, a.n)
    train_model, *_ = ortak.repo()
    dist = hpo_kos.optuna_uzay()
    meta = {"kart": "H08", "kol": "h08-tpe-llm", "seed": a.seed, "n": a.n, "cv_n": cvn, "setler": setler, "ns": ns,
            "oneriler_sha256": sha, "liste_sha256": ld["sha256_liste"], "h02_tpe_run": h02.name, "plasebo": a.plasebo,
            "surum": co.surum_bilgi(), "llm_meta": O.get("_meta"),
            "sampler": {"sinif": "TPESampler", "optuna": optuna.__version__, "seed": 1000 + a.seed,
                        "enqueue": "deneme 0..9 = [L_s[0], öneri_1..5, L_s[6..9]] (izdüşümlü)"}}
    aralik_n, sayi, arac = [], [], []
    vals, cfgs, fit, rows = {}, {}, {}, []
    adim, toplam = 0, a.n * len(setler)
    for s in setler:
        os_ = O[s]
        oneri = os_["oneriler"]
        yeniden = int(len(oneri) == 5 and all(aralik_ici(o) for o in oneri))
        assert yeniden == int(os_["llm_oneri_aralik_ici"]), f"{s}: aralık-içi yeniden hesap {yeniden} ≠ dosya"
        assert len(oneri) == int(os_["llm_oneri_sayisi"])
        aralik_n.append(int(os_["llm_oneri_aralik_ici"])); sayi.append(int(os_["llm_oneri_sayisi"]))
        arac.append(int(os_["llm_arac_cagrisi_n"]))
        Lp = list(L[:10])
        if not a.plasebo:
            for q, i in enumerate(LLM_IDX):
                Lp[i] = oneri_config(oneri[q])
        h = ortak.Hazir(s, a.seed)
        vals[s], cfgs[s], fit[s] = [], [], []
        preds, p1s = [], []
        best = -np.inf
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 + a.seed))
        for i in range(min(10, a.n)):
            st.enqueue_trial(hpo_kos.izdusum(Lp[i]))
        for i in range(a.n):
            t = st.ask(dist)
            if i < 10:
                assert t.params == hpo_kos.izdusum(Lp[i]), f"enqueue edilen deneme {i} farklı: {t.params}"
                c = Lp[i]
                kaynak = "C" if i == 0 else ("llm" if (i in LLM_IDX and not a.plasebo) else "liste")
            else:
                c, kaynak = {**t.params, "n_estimators": 1000}, "tpe"
                c["max_depth"] = int(c["max_depth"]); c["min_child_weight"] = int(c["min_child_weight"])
            cfg = hpo_kos.config_kur(h, c)
            t0 = time.time()
            model = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, cfg, 0)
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
            vals[s].append(v); cfgs[s].append(c); fit[s].append(fs)
            rows.append({"set": s, "deneme": i, "kaynak": kaynak, **{k: c[k] for k in hpo_kos.UZAY_ANAHTAR},
                         "n_estimators": c.get("n_estimators", 1000), "val": repr(v), "fit_sn": round(fs, 4)})
            adim += 1
            ortak.progress_yaz(rd, {"adim": adim, "toplam": toplam, "set": s, "deneme": i, "en_iyi_val": best,
                                    "val_score": best, "fit_sn": round(fs, 3)})
        if not a.plasebo:
            np.save(rd / "tahmin_val" / f"{s}.npy", np.stack(preds))
            if p1s:
                np.save(rd / "tahmin_val" / f"{s}_p1.npy", np.stack(p1s))
            np.savez(rd / "tahmin_val" / f"{s}_y.npz", val_idx=h.val_idx, y_val=h.y_va)
        print(f"[h08] {s:22s} n={a.n} val-max={max(vals[s]):.5f} C={vals[s][0]:.5f} llm1={vals[s][1]:.5f} "
              f"fit_top={np.sum(fit[s]):.0f}s t={time.time()-t_bas:.0f}s", flush=True)
    with open(rd / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    son = {}
    son["llm_l69_ayni"] = int(all(h02_rows[s][i]["val"] == repr(vals[s][i]) for s in setler for i in KOPYA_IDX if i < a.n))
    if a.plasebo:  # kod yolu sınaması: bütün yörünge h02-tpe ile aynı olmalı
        son["plasebo_h02_esit"] = int(all(h02_rows[s][i]["val"] == repr(vals[s][i]) for s in setler for i in range(a.n)))
        son["plasebo_esit_n"] = int(sum(h02_rows[s][i]["val"] == repr(vals[s][i]) for s in setler for i in range(a.n)))
        son["n_deneme"] = a.n
        son.update(ortak.ozet_ort({s: max(vals[s]) for s in setler}))
        co.ortak_metrik(son, "duman-h08-plasebo", setler, time.time() - t_bas, f"{len(setler)} set; PLASEBO (L_s[1..5]); n={a.n}")
        ortak.json_yaz(rd / "meta.json", meta)
        ortak.json_yaz(out, son)
        print(f"[h08-plasebo] llm_l69_ayni={son['llm_l69_ayni']} plasebo_h02_esit={son['plasebo_h02_esit']} "
              f"({son['plasebo_esit_n']}/{a.n * len(setler)})", flush=True)
        return 0

    # ── küçük-4 CV: 0, 6–9 tur-2 rs-g-cs'ten kopya; 1–5, 10..cvn-1 hesap ──
    cv = {s: [None] * cvn for s in kucuk}
    cv_rows, cv_sn = [], []
    if kucuk:
        rsg = t3.tur2_ebeveyn(rd, "rs-g-cs", a.seed, a.rs_g_cs_dir)
        kc = co.cv_oku(rsg / "cv_skorlari.csv")
        meta["rs_g_cs_run"] = rsg.name
        for s in kucuk:
            for i in KOPYA_IDX:
                if i < cvn:
                    c, r = kc[(s, i)]
                    cv[s][i] = c
                    cv_rows.append({**r, "kaynak": f"kopya:{rsg.name}"})
    hesap_idx = [i for i in LLM_IDX + list(range(10, cvn)) if i < cvn]
    toplam_cv = len(hesap_idx) * len(kucuk)
    adim_cv = 0
    for s in kucuk:
        h = ortak.Hazir(s, a.seed)
        kf = co.katlar(h, a.seed)
        for i in hesap_idx:
            sk, c, sn, _ = co.cv_aday(h, hpo_kos.config_kur(h, cfgs[s][i]), kf, a.seed, es=False)
            cv[s][i] = c
            cv_rows.append(co.cv_satir(s, i, "hesap", sk, c, sn, None)); cv_sn.append(sn)
            adim_cv += 1
            ortak.progress_yaz(rd, {"adim": adim + adim_cv, "toplam": toplam + toplam_cv, "asama": "cv", "set": s,
                                    "aday": i, "cv": c, "val_score": max(vals[s])})
        print(f"[h08] {s:22s} CV {len(hesap_idx)} aday bitti t={time.time()-t_bas:.0f}s", flush=True)
    assert all(x is not None for s in kucuk for x in cv[s])
    sec = co.cs_secim(vals, cv, ns)
    son.update(co.cs_metrikler(vals, sec, ns))
    Nt = max(ns)
    for s in kucuk:
        son[f"cv_skor__{s}@n{Nt}"] = cv[s][sec[s][Nt]]

    # ── seçilenlerin yeniden fit'i (M7) ──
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
    base_d = t3.tur2_ebeveyn(rd, "baseline", a.seed, a.baseline_dir)
    base_m = t3.metrics(base_d)
    meta["baseline_run"] = base_d.name
    N5 = 5 if 5 in ns else max(ns)
    son[f"G_cs_vsC@n{N5}_llm"] = t3.g_vs_c(son, base_m, setler, N5)
    son["c_baseline_esit"] = t3.c_baseline_esit({s: vals[s][0] for s in setler}, base_m)
    son["llm_oneri_aralik_ici"] = int(min(aralik_n))
    son["llm_oneri_sayisi"] = int(min(sayi)) if min(sayi) == max(sayi) else -1
    son["llm_arac_cagrisi_n"] = int(max(arac))
    son["llm_gecersiz_n"] = int(O["_meta"]["llm_gecersiz_n"])
    for s in setler:  # aramasız eksen: "LLM default" (deneme 1) ve 5 önerinin en iyisi (betimsel)
        son[f"llm_d1_val__{s}"] = vals[s][1]
        son[f"llm_best5_val__{s}"] = float(max(vals[s][1:6]))
    son["G_llm_d1_vsC"] = float(np.mean([(vals[s][1] - base_m[f"val_score__{s}"]) / ortak.G[s] for s in setler]))
    son["G_llm_best5_vsC"] = float(np.mean([(max(vals[s][1:6]) - base_m[f"val_score__{s}"]) / ortak.G[s] for s in setler]))
    son["llm_lr_kucuk_pay"] = float(np.mean([cfgs[s][i]["learning_rate"] < 1e-3 for s in setler for i in LLM_IDX]))
    for N in sorted(set(ns) | {a.n}):
        son[f"sure@n{N}"] = round(float(sum(np.sum(fit[s][:N]) for s in setler)), 3)
    for s in setler:
        son[f"fit_sn__{s}"] = round(float(np.sum(fit[s])), 3)
    son["fit_sn_ort"] = round(float(np.mean([x for s in setler for x in fit[s]])), 4)
    lrs = np.asarray([c["learning_rate"] for s in setler for c in cfgs[s][1:]])
    son["lr_kucuk_pay"] = float(np.mean(lrs < 1e-3)) if len(lrs) else 0.0
    if cv_sn:
        son["cv_sn_aday_set"] = float(np.mean(cv_sn))
        son["cv_hesap_n"] = len(cv_sn)
        son["cv_sure_sn"] = round(float(np.sum(cv_sn)), 2)
    son["param_sayisi"] = int(sum(cfgs[s][sec[s][Nt]].get("n_estimators", 1000) if not cfgs[s][sec[s][Nt]].get("_C_default")
                                  else 100 for s in setler))
    hesap = time.time() - t_bas
    co.ortak_metrik(son, "h08-tpe-llm", setler, hesap, f"{len(setler)} set; TPE, deneme 1–5 kör LLM önerisi; CS seçim; n={a.n}, cv_n={cvn}")
    son["maliyet_tahmin_orani"] = float(hesap / TAHMIN_SN)
    meta["secilen"] = {s: {"deneme": sec[s][Nt], "config": cfgs[s][sec[s][Nt]]} for s in setler}
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[h08] bitti hesap={hesap:.0f}s " + json.dumps(
        {k: son[k] for k in son if k.startswith(("val_score_ort", "val_Gw_cs@n", "val_AUBC", "llm_", "cs_mek", "secilen_yen",
                                                 "cv_sn", "maliyet", "G_", "c_baseline"))
         and "__" not in k}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
