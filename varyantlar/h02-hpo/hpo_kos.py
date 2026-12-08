#!/usr/bin/env python
"""H02 köprüsü — bütçeli HPO, Grinsztajn config_random uzayı (n_estimators 1000, ES YOK), val-argmax seçim.

  --kol rs-g     : L_s (liste_s{s}.json, dondurulmuş) sırayla değerlendirilir. M3 adil referans (baseline_tuned).
  --kol h02-tpe  : deneme 0–9 = L_s[0..9] (study.enqueue_trial), 10..n-1 = Optuna 5.0.0 TPESampler(seed=1000+s),
                   Optuna varsayılanları. Her set için ayrı study (amaç: o setin val skoru, maximize).
Tek değişen (kart H02): 10–99 numaralı denemelerin kaynağı. Uzay, n, seed, eğitim kodu, seçim kuralı aynı.

Eğitim: rakip_kos.sweep_to_config (config_random'un sabit anahtarları) + repo create_model/train_model (vekil: exact,
base_score 0.5, n_jobs 4). transformed_target (QuantileTransformer) ve öneksiz early_stopping_rounds'un etkisizliği
"uygulandığı gibi" korunur. Deneme 0 = rakip C default'u (sweep_to_config(config_*_default)) -> baseline ile bit-bit aynı.
Optuna'ya deneme 0 şu izdüşümle bildirilir: gamma 0 -> 1e-8, reg_alpha 0 -> 1e-8 (log-uzay alt sınırı; C'de 0 log
uzayında temsil edilemez); n_estimators=100 Optuna'ya parametre olarak verilmez (uzayda sabit 1000). Değerlendirilen
konfigürasyon her iki kolda da tam C'dir.

Çıktılar (RUN_DIR): metrics.json, meta.json, trials.csv, tahmin_val/<set>.npy (H03 setleri, ilk min(50,n) deneme, satır =
deneme) + tahmin_val/<set>_y.npz (val_idx, y_val), progress.json. Test yüklenmez; test_ anahtarı yok.

  python varyantlar/h02-hpo/hpo_kos.py --kol rs-g --seed 0 --n 100 --setler all --out {RUN_DIR}/metrics.json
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
import ortak  # noqa: E402

NLIST = [1, 2, 5, 10, 20, 50, 100]
H03_K = 50  # H03 için kaydedilen ilk deneme sayısı
UZAY_ANAHTAR = ["max_depth", "learning_rate", "gamma", "min_child_weight", "subsample", "colsample_bytree",
                "colsample_bylevel", "reg_alpha", "reg_lambda", "transformed_target"]


def liste_oku(yol: Path, n: int):
    d = json.loads(yol.read_text())
    L = d["liste"]
    assert len(L) >= n, f"liste {len(L)} < n {n}"
    assert L[0].get("_C_default"), "L_s[0] C default olmalı"
    return L[:n], d


def config_kur(h: ortak.Hazir, c: dict) -> dict:
    if c.get("_C_default"):
        return ortak.default_config(h)
    import rakip_kos
    _, _, _, _, xc = ortak.repo()
    sweep = xc.config_regression if h.regression else xc.config_classif
    sabit = rakip_kos.sweep_to_config({k: v for k, v in sweep.items() if "value" in v})
    for k in UZAY_ANAHTAR:
        if k == "transformed_target":
            sabit["transformed_target"] = bool(c[k])
        else:
            sabit[f"model__{k}"] = c[k]
    assert sabit["model__n_estimators"] == 1000 and sabit["one_hot_encoder"] is True
    assert "model__early_stopping_rounds" not in sabit  # öneksiz anahtar train.py'ye ulaşmaz (KURULUM §10)
    return h.config_ekle(sabit)


def optuna_uzay():
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
    return {"max_depth": IntDistribution(1, 11),
            "learning_rate": FloatDistribution(1e-5, 0.7, log=True),
            "gamma": FloatDistribution(1e-8, 7.0, log=True),
            "min_child_weight": IntDistribution(1, 100, log=True),
            "subsample": FloatDistribution(0.5, 1.0),
            "colsample_bytree": FloatDistribution(0.5, 1.0),
            "colsample_bylevel": FloatDistribution(0.5, 1.0),
            "reg_alpha": FloatDistribution(1e-8, 1e2, log=True),
            "reg_lambda": FloatDistribution(1.0, 4.0, log=True),
            "transformed_target": CategoricalDistribution([False, True])}


def izdusum(c: dict) -> dict:
    p = {k: c[k] for k in UZAY_ANAHTAR}
    if c.get("_C_default"):
        p["gamma"] = max(p["gamma"], 1e-8)
        p["reg_alpha"] = max(p["reg_alpha"], 1e-8)
    return p


def en_iyi_n(vals, N):
    v = np.asarray(vals[:N])
    i = int(np.argmax(v))  # eşitlikte ilk
    return float(v[i]), i


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kol", choices=["rs-g", "h02-tpe"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--setler", default="all")
    p.add_argument("--liste", default=None, help="varsayılan varyantlar/h02-hpo/liste_s{seed}.json")
    p.add_argument("--rsg-varyant", default="rs-g", help="tpe: ilk-10 özdeşlik kontrolü için kardeş rs-g koşumunun varyant adı")
    p.add_argument("--rsg-dir", default=None, help="(test) kardeş rs-g RUN_DIR'ı doğrudan ver; beklemez")
    p.add_argument("--bekle-sn", type=float, default=5400)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import xgboost
    t_bas = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    (rd / "tahmin_val").mkdir(parents=True, exist_ok=True)
    setler = ortak.setler_ayikla(a.setler)
    L, ld = liste_oku(Path(a.liste) if a.liste else HERE / f"liste_s{a.seed}.json", a.n)
    train_model, *_ = ortak.repo()
    meta = {"kart": "H02", "kol": a.kol, "seed": a.seed, "n": a.n, "setler": setler, "liste_sha256": ld["sha256_liste"],
            "liste_rng": ld["rng"], "xgboost": xgboost.__version__, "secilen": {}}
    if a.kol == "h02-tpe":
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        dist = optuna_uzay()
        ornek_s = optuna.samplers.TPESampler(seed=1000 + a.seed)
        meta["sampler"] = {"sinif": "TPESampler", "optuna": optuna.__version__, "seed": 1000 + a.seed,
                           "ayarlar": {k.lstrip("_"): v for k, v in vars(ornek_s).items()
                                       if isinstance(v, (int, float, bool, str, type(None)))},
                           "enqueue": "deneme 0..9 = L_s[0..9] (deneme 0 izdüşümlü: gamma,reg_alpha 0->1e-8)"}
    vals, fits, trains, cfgs = {}, {}, {}, {}
    trial_rows = []
    adim, toplam = 0, a.n * len(setler)
    for ad in setler:
        h = ortak.Hazir(ad, a.seed)
        vals[ad], fits[ad], cfgs[ad] = [], [], []
        best, best_tr = -np.inf, None
        kayit = ad in ortak.H03_SETLER
        preds = []
        if a.kol == "h02-tpe":
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 + a.seed))
            for i in range(min(10, a.n)):
                study.enqueue_trial(izdusum(L[i]))
        for i in range(a.n):
            if a.kol == "rs-g":
                c, kaynak = L[i], ("C" if i == 0 else "liste")
            else:
                t = study.ask(dist)
                if i < 10:
                    assert t.params == izdusum(L[i]), f"enqueue edilen deneme {i} farklı: {t.params}"
                    c, kaynak = L[i], ("C" if i == 0 else "liste")
                else:
                    c, kaynak = {**t.params, "n_estimators": 1000}, "tpe"
                    c["max_depth"] = int(c["max_depth"]); c["min_child_weight"] = int(c["min_child_weight"])
            cfg = config_kur(h, c)
            t0 = time.time()
            model = train_model(a.seed, h.x_tr, h.y_tr, h.cat_ind, cfg, 0)
            fs = time.time() - t0
            yh = np.asarray(model.predict(h.x_va)).reshape(-1)
            v = h.skor(h.y_va, yh)
            if not np.isfinite(v):
                raise SystemExit(f"HATA: {ad} deneme {i} val sonlu değil: {v}")
            tr = None
            if v > best:  # yeni val-argmax -> seçilenin train skoru (aşırı uyum izlemesi)
                best = v
                tr = h.skor(h.y_tr, np.asarray(model.predict(h.x_tr)).reshape(-1))
                best_tr = tr
            if a.kol == "h02-tpe":
                study.tell(t, v)
            if kayit and i < H03_K:
                preds.append(yh.astype(np.float64) if h.regression else yh.astype(np.int8))
            vals[ad].append(v); fits[ad].append(fs); cfgs[ad].append(c)
            trial_rows.append({"set": ad, "deneme": i, "kaynak": kaynak, **{k: c[k] for k in UZAY_ANAHTAR},
                               "n_estimators": c.get("n_estimators", 1000), "val": repr(v), "fit_sn": round(fs, 4),
                               "train_secilen": "" if tr is None else repr(tr)})
            adim += 1
            ortak.progress_yaz(rd, {"adim": adim, "toplam": toplam, "set": ad, "deneme": i, "en_iyi_val": best,
                                    "val_score": best, "fit_sn": round(fs, 3)})
        trains[ad] = best_tr
        if kayit:
            np.save(rd / "tahmin_val" / f"{ad}.npy", np.stack(preds))
            np.savez(rd / "tahmin_val" / f"{ad}_y.npz", val_idx=h.val_idx, y_val=h.y_va)
        bv, bi = en_iyi_n(vals[ad], a.n)
        meta["secilen"][ad] = {"deneme": bi, "val": bv, "config": cfgs[ad][bi]}
        print(f"[{a.kol}] {ad:22s} n={a.n} en_iyi={bv:.5f} (deneme {bi}) C={vals[ad][0]:.5f} "
              f"fit_ort={np.mean(fits[ad]):.2f}s toplam={np.sum(fits[ad]):.0f}s", flush=True)

    with open(rd / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        w.writeheader(); w.writerows(trial_rows)
    hesap_sn = time.time() - t_bas

    son = {}
    secim = {s: en_iyi_n(vals[s], a.n)[0] for s in setler}
    son.update(ortak.ozet_ort(secim))
    k, gw = ortak.val_gw(secim)
    son[k] = gw
    son.update({f"val_score__{s}": secim[s] for s in setler})
    tam = (a.n >= 100) and set(setler) == set(ortak.SETLER)
    ns = [N for N in NLIST if N <= a.n]
    gw_n = {}
    for N in ns:
        sN = {s: en_iyi_n(vals[s], N)[0] for s in setler}
        kN, gN = ortak.val_gw(sN)
        gw_n[N] = gN
        son[f"{kN}@n{N}"] = gN
        for s in setler:
            son[f"val_score__{s}@n{N}"] = sN[s]
        son[f"sure@n{N}"] = round(float(sum(np.sum(fits[s][:N]) for s in setler)), 3)
    son["val_AUBC" if tam else "val_AUBC_kismi"] = float(np.mean([gw_n[N] for N in ns]))
    if a.kol == "rs-g" and a.n > 1:  # karıştırma bandı: L_s[1..n-1]'in 200 permütasyonu, deneme 0 başta sabit
        rng = np.random.default_rng(3000 + a.seed)
        perms = [np.concatenate([[0], 1 + rng.permutation(a.n - 1)]) for _ in range(200)]
        for N in ns:
            g_perm = []
            for pr in perms:
                g_perm.append(ortak.val_gw({s: float(np.max(np.asarray(vals[s])[pr[:N]])) for s in setler})[1])
            kN = "val_Gw" if set(setler) == set(ortak.SETLER) else "val_Gw_altkume"
            son[f"{kN}@n{N}_q25"] = float(np.quantile(g_perm, 0.25))
            son[f"{kN}@n{N}_q75"] = float(np.quantile(g_perm, 0.75))
        meta["karistirma"] = {"rng": f"default_rng({3000 + a.seed})", "n_perm": 200}
    for s in setler:
        son[f"train_score__{s}"] = trains[s]
        son[f"secilen_deneme__{s}"] = en_iyi_n(vals[s], a.n)[1]
        son[f"fit_sn__{s}"] = round(float(np.sum(fits[s])), 3)
    lrs = [c["learning_rate"] for s in setler for c in cfgs[s][1:]]
    son["lr_kucuk_pay"] = float(np.mean(np.asarray(lrs) < 1e-3)) if lrs else 0.0
    son["n_deneme"] = a.n
    son["fit_sn_ort"] = round(float(np.mean([x for s in setler for x in fits[s]])), 4)
    son["egitim_sure_sn"] = round(hesap_sn, 2)

    if a.kol == "h02-tpe":  # ilk-10 özdeşlik: kardeş rs-g koşumunun trials.csv'si (aynı seed, aynı kuyruk)
        ilerleme = {"adim": adim, "toplam": toplam, "en_iyi_val": float(min(secim.values())), "val_score": float(min(secim.values()))}
        d = Path(a.rsg_dir) if a.rsg_dir else ortak.kardes_bekle(rd, a.rsg_varyant, a.seed, a.bekle_sn, ilerleme)
        rs = {}
        with open(d / "trials.csv", newline="") as f:
            for r in csv.DictReader(f):
                rs[(r["set"], int(r["deneme"]))] = r["val"]
        k10 = min(10, a.n)
        ayni = all(rs.get((s, i)) == repr(vals[s][i]) for s in setler for i in range(k10))
        son["ilk10_ayni"] = int(ayni)
        rm = json.loads((d / "metrics.json").read_text())
        son["sure_orani_vs_rsg"] = float(hesap_sn / max(rm["egitim_sure_sn"], 1e-9))
        meta["rsg_kardes_run"] = d.name
        son["bekleme_sn"] = round(time.time() - t_bas - hesap_sn, 1)
    son.update({"n_set": len(setler), "param_sayisi": int(sum(cfgs[s][en_iyi_n(vals[s], a.n)[1]].get("n_estimators", 1000)
                                                            for s in setler)),
                "kol": a.kol, "cihaz": ortak.cihaz(), "xgboost_surum": xgboost.__version__, "tree_method": "exact",
                "base_score": 0.5, "alt_grup": f"{len(setler)} set; val-argmax seçim; n={a.n}"})
    ortak.json_yaz(rd / "meta.json", meta)
    ortak.json_yaz(out, son)
    print(f"[{a.kol}] bitti hesap={hesap_sn:.0f}s " + json.dumps({k: son[k] for k in son if k.startswith(
        ("val_score_ort", "val_Gw@n100", "val_Gw ", "val_AUBC", "ilk10", "sure_orani", "lr_kucuk"))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
