#!/usr/bin/env python
"""H03 köprüsü — seçim protokolü: aynı aday havuzunda (L_s[0:n], rs-g'nin tam-train modelleri) val-argmax yerine
train-içi 5-kat CV argmax.

  --kol rs-g-valsec : ebeveyn. rs-g koşumunun trials.csv'sinden türetilir (yeni eğitim yok): ilk n ∈ {10,20,50} içinde
                      val argmax (eşitlikte ilk).
  --kol h03-cvsec   : her aday için KFold(5, shuffle=True, random_state=s) yalnız TRAIN satırlarında; her katta repo
                      train_model yeni Pipeline kurar (one-hot / QuantileTransformer kat içinde fit). CV skoru = 5 kat
                      ortalaması (acc / R²). Seçilenin val skoru rs-g trials.csv'den (aynı tam-train modeli); kontrol için
                      1 aday/seed yeniden fit edilip bit-bit eşitlik doğrulanır (rsg_yeniden_fit_esit).
                      Vekil (K4 kararı): proxy_dB__<set> = 200 val yarılaması (default_rng(2000+s), set başına taze
                      üreteç) ortalaması [B-skoru(CV-seçilen) − B-skoru(A'da val-argmax)], n=50; tahminler rs-g'nin
                      tahmin_val/<set>.npy dosyasından. proxy_dB_kucuk4 = (bank, compas, eye, cpu) ortalaması.
Bağımlılık: rs-g (aynı seed, aynı kuyruk) bitmeden seçim yapılamaz; h03-cvsec önce CV'yi hesaplar, sonra bekler.
Val/test satırı CV'ye girmez (assert); test yüklenmez; test_ anahtarı yok.
Kapı uyumu: val_score_ort_clf / val_score_ort_reg bu koşumun setleri üzerinden (clf: bank, compas, eye; reg: cpu, house),
rakip_kos.py'deki "koşulan setlerin ortalaması" tanımıyla. Kartın ana özeti val_score_ort_h03 (5 set, n=50).

  python varyantlar/h03-cvsec/cvsec_kos.py --kol h03-cvsec --seed 0 --n 50 --out {RUN_DIR}/metrics.json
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
sys.path.insert(0, str(HERE.parent / "ortak"))
sys.path.insert(0, str(HERE.parent / "h02-hpo"))
import ortak  # noqa: E402
import hpo_kos  # noqa: E402  (config_kur, liste_oku — H02 ile aynı eğitim yolu)

N_YARILAMA = 200


def secim_listesi(n):
    ns = [x for x in (10, 20, 50) if x <= n]
    return ns if ns else [n]


def argmax_ilk(v):
    return int(np.argmax(np.asarray(v)))


def rsg_oku(d: Path, setler, n):
    vals = {s: {} for s in setler}
    with open(d / "trials.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["set"] in vals and int(r["deneme"]) < n:
                vals[r["set"]][int(r["deneme"])] = float(r["val"])
    out = {}
    for s in setler:
        assert len(vals[s]) == n, f"rs-g {d.name}: {s} için {len(vals[s])} < n={n} deneme"
        out[s] = [vals[s][i] for i in range(n)]
    return out


def b_skor(regression, y, P):
    """P: (k, m) tahmin; y: (m,) -> (k,) skor (acc ya da R²)."""
    if regression:
        ss_tot = np.sum((y - y.mean()) ** 2)
        return 1.0 - np.sum((P - y[None, :]) ** 2, axis=1) / ss_tot
    return np.mean(P == y[None, :], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kol", choices=["rs-g-valsec", "h03-cvsec"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--setler", default=",".join(ortak.H03_SETLER))
    p.add_argument("--liste", default=None)
    p.add_argument("--rsg-varyant", default="rs-g")
    p.add_argument("--rsg-dir", default=None, help="(test) kardeş rs-g RUN_DIR'ı; beklemez")
    p.add_argument("--bekle-sn", type=float, default=5400)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from sklearn.model_selection import KFold
    t_bas = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler, ortak.H03_SETLER)
    L, ld = hpo_kos.liste_oku(Path(a.liste) if a.liste else ortak.WS / "varyantlar" / "h02-hpo" / f"liste_s{a.seed}.json", a.n)
    NS = secim_listesi(a.n)
    meta = {"kart": "H03", "kol": a.kol, "seed": a.seed, "n": a.n, "setler": setler, "liste_sha256": ld["sha256_liste"],
            "cv": f"KFold(5, shuffle=True, random_state={a.seed}) yalnız train", "secim_n": NS}
    cv, hz = {}, {}
    adim, toplam = 0, a.n * len(setler)
    if a.kol == "h03-cvsec":
        train_model, *_ = ortak.repo()
        for ad in setler:
            h = ortak.Hazir(ad, a.seed)
            hz[ad] = h
            kf = list(KFold(5, shuffle=True, random_state=a.seed).split(h.x_tr))
            for tr, te in kf:  # katlar train içinde; val satırları train_idx'te yok (Hazir assert)
                assert not (set(h.train_idx[tr].tolist()) & set(h.val_idx.tolist()))
            cv[ad] = []
            best = -np.inf
            for i in range(a.n):
                cfg = hpo_kos.config_kur(h, L[i])
                sk = []
                for tr, te in kf:
                    m = train_model(a.seed, h.x_tr[tr], h.y_tr[tr], h.cat_ind, cfg, 0)
                    sk.append(h.skor(h.y_tr[te], np.asarray(m.predict(h.x_tr[te])).reshape(-1)))
                c = float(np.mean(sk))
                if not np.isfinite(c):
                    c = -1e9  # R² taşması: seçilmez, ama sonlu tutulur (progress NaN kuralı)
                cv[ad].append(c)
                best = max(best, c)
                adim += 1
                ortak.progress_yaz(rd, {"adim": adim, "toplam": toplam, "set": ad, "aday": i, "en_iyi_cv": best,
                                        "val_score": best})
            print(f"[h03-cvsec] {ad:22s} CV bitti: en iyi CV {best:.5f} (aday {argmax_ilk(cv[ad])}) t={time.time()-t_bas:.0f}s",
                  flush=True)
    hesap_sn = time.time() - t_bas

    ilerleme = {"adim": adim, "toplam": toplam, "en_iyi_cv": 1.0, "val_score": 1.0}
    d = Path(a.rsg_dir) if a.rsg_dir else ortak.kardes_bekle(rd, a.rsg_varyant, a.seed, a.bekle_sn, ilerleme)
    meta["rsg_kardes_run"] = d.name
    vals = rsg_oku(d, setler, a.n)
    son, secimler = {}, {}
    for N in NS:
        vsec = {s: argmax_ilk(vals[s][:N]) for s in setler}
        if a.kol == "rs-g-valsec":
            sec = vsec
        else:
            sec = {s: argmax_ilk(cv[s][:N]) for s in setler}
            ayni = [sec[s] == vsec[s] for s in setler if s in ortak.KUCUK4]
            if ayni:
                son[f"ayni_secim_orani@n{N}"] = float(np.mean(ayni))
            son[f"mekanik_ihlal@n{N}"] = int(sum(vals[s][sec[s]] > vals[s][vsec[s]] for s in setler))
            for s in setler:
                son[f"cv_skor__{s}@n{N}"] = cv[s][sec[s]]
        secimler[N] = sec
        for s in setler:
            son[f"val_score__{s}@n{N}"] = vals[s][sec[s]]
            son[f"secilen_deneme__{s}@n{N}"] = sec[s]
    Nmax = NS[-1]
    secim = {s: vals[s][secimler[Nmax][s]] for s in setler}
    son.update({f"val_score__{s}": secim[s] for s in setler})
    son["val_score_ort_h03"] = float(np.mean(list(secim.values())))
    son.update(ortak.ozet_ort(secim))
    meta["secilen"] = {s: {"deneme": secimler[Nmax][s], "config": L[secimler[Nmax][s]]} for s in setler}

    if a.kol == "h03-cvsec":
        from scipy.stats import spearmanr
        vsel = {s: argmax_ilk(vals[s][:Nmax]) for s in setler}
        if f"ayni_secim_orani@n{Nmax}" in son:
            son["ayni_secim_orani"] = son[f"ayni_secim_orani@n{Nmax}"]
        son["mekanik_ihlal_n"] = int(sum(son[f"mekanik_ihlal@n{N}"] for N in NS))
        son["val_fark_vs_valsec"] = float(son["val_score_ort_h03"] - np.mean([vals[s][vsel[s]] for s in setler]))
        for s in setler:
            son[f"iyimserlik_val__{s}"] = float(vals[s][vsel[s]] - secim[s])
            rho = spearmanr(cv[s][:Nmax], vals[s][:Nmax]).correlation
            son[f"spearman_cv_val__{s}"] = float(rho) if np.isfinite(rho) else 0.0
        # vekil: val yarılaması (rs-g'nin val tahminleri, ilk Nmax aday)
        pdb = {}
        for s in setler:
            P = np.load(d / "tahmin_val" / f"{s}.npy")[:Nmax].astype(np.float64)
            yz = np.load(d / "tahmin_val" / f"{s}_y.npz")
            y = yz["y_val"].astype(np.float64)
            assert np.array_equal(yz["val_idx"], hz[s].val_idx) and P.shape == (Nmax, len(y))
            reg = ortak.gorev(s) == "reg"
            # tahmin dosyası ile trials.csv tutarlı mı (tam val skoru)
            assert np.allclose(b_skor(reg, y, P), vals[s][:Nmax], rtol=0, atol=1e-9), f"{s}: tahmin_val ≠ trials.csv"
            rng = np.random.default_rng(2000 + a.seed)
            m = len(y)
            c_sel = secimler[Nmax][s]
            dB = []
            for _ in range(N_YARILAMA):
                pr = rng.permutation(m)
                A, B = pr[: m // 2], pr[m // 2:]
                a_sel = argmax_ilk(b_skor(reg, y[A], P[:, A]))
                sB = b_skor(reg, y[B], P[[c_sel, a_sel]][:, B])
                dB.append(float(sB[0] - sB[1]))
            pdb[s] = float(np.mean(dB))
            son[f"proxy_dB__{s}"] = pdb[s]
        k4 = [s for s in ortak.KUCUK4 if s in pdb]
        son["proxy_dB_kucuk4" if len(k4) == 4 else "proxy_dB_altkume"] = float(np.mean([pdb[s] for s in k4])) if k4 else 0.0
        # kontrol: 1 aday yeniden fit -> rs-g val'i ile bit-bit
        s0 = setler[0]
        i0 = secimler[Nmax][s0]
        train_model, *_ = ortak.repo()
        h = hz[s0]
        mm = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, hpo_kos.config_kur(h, L[i0]), 0)
        v0 = h.skor(h.y_va, np.asarray(mm.predict(h.x_va)).reshape(-1))
        son["rsg_yeniden_fit_esit"] = int(repr(v0) == repr(vals[s0][i0]))
        meta["yeniden_fit_kontrol"] = {"set": s0, "aday": i0, "val_yeni": v0, "val_rsg": vals[s0][i0]}
        meta["vekil"] = {"n_yarilama": N_YARILAMA, "rng": f"default_rng({2000 + a.seed}) set başına taze", "n": Nmax}
    son.update({"n_aday": a.n, "egitim_sure_sn": round(hesap_sn, 2), "bekleme_sn": round(time.time() - t_bas - hesap_sn, 1),
                "n_set": len(setler), "param_sayisi": int(sum(L[secimler[Nmax][s]].get("n_estimators", 1000) for s in setler)),
                "kol": a.kol, "cihaz": ortak.cihaz(), "tree_method": "exact", "base_score": 0.5,
                "alt_grup": f"{len(setler)} set (H03); seçim n={Nmax}"})
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[{a.kol}] bitti hesap={hesap_sn:.0f}s " + json.dumps({k: son[k] for k in son if k.startswith(
        ("val_score_ort", "proxy_dB_k", "ayni_secim_orani", "mekanik_ihlal_n", "val_fark", "rsg_yeniden"))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
