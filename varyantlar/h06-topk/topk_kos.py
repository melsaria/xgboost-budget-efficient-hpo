#!/usr/bin/env python
"""H06 köprüsü — seçim sonrası en iyi-k (k = 5) konfigürasyonun tahmin ortalaması (ebeveyn tpe-cs, n = 50).

Sıralama ebeveynle özdeş: küçük-val 4 sette kardeş tpe-cs RUN_DIR'ındaki cv_skorlari.csv (deneme 0..n-1), diğer 4 sette
h02-tpe tur-1 trials.csv (ilk n; varyantlar/ortak/tur1_kosum_haritasi.json) val'i; skor azalan, eşitlikte deneme no.
artan. İlk k konfigürasyon hpo_kos.config_kur + repo train_model ile tam train'de fit edilir (tpe-cs/h02 ile aynı yol).
Clf: predict_proba[:,1] ortalaması ≥ 0.5 → 1. Reg: predict ortalaması (TransformedTargetRegressor ters dönüşümü dahil).
Kontrol: 1. üyenin tek başına val'i = tpe-cs'in seçtiğinin val'i (repr) ve deneme no. eşit → top1_yeniden_fit_esit.
uye_uyusmazlik__<set>: clf üyeler arası ortalama ikili etiket uyuşmazlığı; reg 1 − ortalama ikili Pearson korelasyonu.
Çıktı: metrics.json, meta.json (uye_denemeler), tahmin_val/<set>.npz (y_pred, ensemble p1, üye tahminleri). Test yok.

  python varyantlar/h06-topk/topk_kos.py --ebeveyn tpe-cs --seed 0 --k 5 --out {RUN_DIR}/metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h04-es-hpo"))
import cs_ortak as co  # noqa: E402
from cs_ortak import ortak, hpo_kos  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ebeveyn", default="tpe-cs", help="kardeş tpe-cs koşumunun varyant adı (aynı kuyruk, aynı seed)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--setler", default="all")
    p.add_argument("--kardes-dir", default=None)
    p.add_argument("--bekle-sn", type=float, default=3600)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t_bas = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler)
    L, ld = hpo_kos.liste_oku(ortak.WS / "varyantlar" / "h02-hpo" / f"liste_s{a.seed}.json", a.n)
    havuz = co.tur1_run("h02-tpe", a.seed)
    rows = co.trials_oku(havuz, setler, a.n)
    vals = {s: [float(r["val"]) for r in rows[s]] for s in setler}
    cfgs = {s: [co.satir_config(r, L, i) for i, r in enumerate(rows[s])] for s in setler}
    tb = time.time()
    d = co.kardes(rd, a.ebeveyn, a.seed, a.bekle_sn, {"adim": 0, "toplam": len(setler), "val_score": 1.0}, a.kardes_dir)
    bekleme = time.time() - tb
    em = json.loads((d / "metrics.json").read_text())
    assert int(em.get("n_deneme", a.n)) == a.n, f"ebeveyn n {em.get('n_deneme')} ≠ {a.n}"
    kc = co.cv_oku(d / "cv_skorlari.csv") if any(s in ortak.KUCUK4 for s in setler) else {}
    train_model, *_ = ortak.repo()
    son, skor, meta = {}, {}, {"kart": "H06", "kol": "h06-tpe-cs-top5", "seed": a.seed, "k": a.k, "n": a.n,
                               "ebeveyn_run": d.name, "havuz_run": havuz.name, "surum": co.surum_bilgi(), "uye_denemeler": {}}
    top1 = []
    for j, s in enumerate(setler):
        h = ortak.Hazir(s, a.seed)
        olcut = [kc[(s, i)][0] for i in range(a.n)] if s in ortak.KUCUK4 else vals[s]
        sira = sorted(range(a.n), key=lambda i: (-olcut[i], i))[: a.k]
        meta["uye_denemeler"][s] = sira
        P, Pt, uv = [], [], []
        t0 = time.time()
        for i in sira:
            m = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, hpo_kos.config_kur(h, cfgs[s][i]), 0)
            yh = np.asarray(m.predict(h.x_va)).reshape(-1)
            uv.append(h.skor(h.y_va, yh))
            if h.regression:
                P.append(yh.astype(np.float64)); Pt.append(np.asarray(m.predict(h.x_tr)).reshape(-1).astype(np.float64))
            else:
                P.append(m.predict_proba(h.x_va)[:, 1].astype(np.float64)); Pt.append(m.predict_proba(h.x_tr)[:, 1].astype(np.float64))
            ortak.progress_yaz(rd, {"adim": j + 1, "toplam": len(setler), "set": s, "uye": len(uv), "val_score": max(uv)})
        fs = time.time() - t0
        P, Pt = np.stack(P), np.stack(Pt)
        top1.append(repr(uv[0]) == repr(em[f"val_score__{s}"]) and sira[0] == int(em[f"secilen_deneme__{s}"]))
        if h.regression:
            ens, ens_tr = P.mean(0), Pt.mean(0)
            cor = [np.corrcoef(P[x], P[y])[0, 1] for x, y in combinations(range(len(P)), 2)]
            son[f"uye_uyusmazlik__{s}"] = float(1.0 - np.mean(cor)) if cor else 0.0
            ek = {"uye_pred": P.astype(np.float32)}
            yh_e, yh_tr = ens, ens_tr
        else:
            pe, pe_tr = P.mean(0), Pt.mean(0)
            yh_e, yh_tr = (pe >= 0.5).astype(np.int64), (pe_tr >= 0.5).astype(np.int64)
            lab = (P > 0.5).astype(np.int8)  # üye etiketleri (XGBClassifier.predict ile aynı eşik)
            dis = [np.mean(lab[x] != lab[y]) for x, y in combinations(range(len(lab)), 2)]
            son[f"uye_uyusmazlik__{s}"] = float(np.mean(dis)) if dis else 0.0
            ek = {"p1": pe.astype(np.float32), "uye_p1": P.astype(np.float32)}
        v = h.skor(h.y_va, yh_e)
        (rd / "tahmin_val").mkdir(exist_ok=True)
        np.savez_compressed(rd / "tahmin_val" / f"{s}.npz",
                            val_idx=h.val_idx, y_val=h.y_va, y_pred=yh_e, uye_deneme=np.asarray(sira), uye_val=np.asarray(uv), **ek)
        skor[s] = v
        son[f"train_score__{s}"] = h.skor(h.y_tr, yh_tr)
        son[f"fit_sn__{s}"] = round(fs, 3)
        son[f"uye1_val__{s}"] = uv[0]
        print(f"[h06] {j+1}/{len(setler)} {s:22s} üyeler={sira} üye_val={[round(x, 4) for x in uv]} ens={v:.5f} "
              f"(tpe-cs {em[f'val_score__{s}']:.5f}) fit={fs:.0f}s", flush=True)
    son.update(ortak.ozet_ort(skor))
    k, g = ortak.val_gw(skor)
    son[k] = g
    son[f"{k.replace('val_Gw', 'val_Gw_cs')}@n{a.n}"] = g
    son.update({f"val_score__{s}": skor[s] for s in setler})
    son["top1_yeniden_fit_esit"] = int(all(top1))
    son["topk_k"] = a.k
    son["n_deneme"] = a.n
    son["param_sayisi"] = int(sum(cfgs[s][i].get("n_estimators", 1000) if not cfgs[s][i].get("_C_default") else 100
                                  for s in setler for i in meta["uye_denemeler"][s]))
    son["bekleme_sn"] = round(bekleme, 1)
    co.ortak_metrik(son, "h06-tpe-cs-top5", setler, time.time() - t_bas - bekleme,
                    f"{len(setler)} set; top-{a.k} ortalaması (tpe-cs sıralaması); n={a.n}")
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[h06] bitti " + json.dumps({k: son[k] for k in son if k.startswith(
        ("val_score_ort", "val_Gw", "top1", "maliyet", "egitim"))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
