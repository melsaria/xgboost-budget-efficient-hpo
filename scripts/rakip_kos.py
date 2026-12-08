#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""rakip_kos.py — K3 metrik köprüsü: default XGBoost (Grinsztajn et al. 2022 protokolü) × 8 set, tek seed.

Rakip kodu: rakip/tabular-benchmark @ 9d54cf53d9fd3159e367e70a00005f4fcbf2c79d (DOKUNULMAZ).
Bu betik repo'yu DEĞİŞTİRMEDEN içe aktarır:
  * default konfigürasyon  -> src/configs/model_configs/xgb_config.py :: config_{classif,regression}_default
  * modelin kurulması      -> src/create_models.py :: create_model   (model__* anahtarları -> XGB kurucusu)
  * eğitim (one-hot + fit) -> src/train.py :: train_model           (ColumnTransformer/OneHotEncoder + Pipeline)
Repo'nun `configs/all_model_configs.py` modülü torch/skorch/SAINT içe aktardığı için (bu ortamda yok,
konu da gerektirmiyor) sys.modules'a yalnız `model_keyword_dic = {"xgb_c": XGBClassifier, "xgb_r": XGBRegressor}`
içeren bir vekil modül konur; repo dosyalarının hiçbiri değişmez (bkz. rakip/KURULUM.md, rakip/YAMALAR.md).
Vekil, kurucuya yalnız hesaplama ayarı `n_jobs` (ve teşhis kolu için `tree_method`) ekler.

Değerlendirme repo'nun `sklearn_evaluation` formülüyle aynıdır (clf: sum(y_hat==y)/n, reg: r2_score) ama
YALNIZ VALIDATION üzerinde hesaplanır; test kümesi hiç yüklenmez (veri.load(..., test=None)).

Kullanım:
  python scripts/rakip_kos.py --seed 0 --setler all --out {RUN_DIR}/metrics.json [--tree-method none|exact|hist]
                              [--base-score 0.5]   # yalnız teşhis (xgboost 1.x-eşdeğeri)

Çıktılar ({RUN_DIR} = --out'un klasörü):
  metrics.json        düz sözlük: val_score__<set>, val_score_ort_clf, val_score_ort_reg, fit_sn__<set>,
                      train_score__<set>, val_rmse__<set> (reg), egitim_sure_sn, cihaz, xgboost_surum
  meta.json           sürümler, etkin tree_method/updater, base_score, özellik sayıları, satır sayıları
  tahmin/<set>.npz    val_idx (OpenML satır pozisyonu), y_val, y_pred, [p1 = P(y=1), clf]
  progress.json       {"adim","toplam","set","val_score"} — kosum.py --kural canlı denetimi için
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import os
import platform
import sys
import time
import types
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
REPO = WS / "rakip" / "tabular-benchmark"
REPO_COMMIT = "9d54cf53d9fd3159e367e70a00005f4fcbf2c79d"
sys.path.insert(0, str(WS / "scripts"))
import veri  # noqa: E402

# Grinsztajn benchmark'ında veri setinin bulunduğu suite -> data__categorical bayrağı
# (launch_benchmarks.py: categorical benchmark'larda True; numerical'da False ve categorical_indicator=None)
KATEGORIK_BENCHMARK = {ad: (h.endswith("kategorik")) for ad, (h, _) in veri.SETLER.items()}


def repo_yukle(n_jobs: int, tree_method: str | None, base_score: float | None = None):
    """Repo modüllerini dokunmadan içe aktar; (train_model, config_classif_default, config_regression_default)."""
    import xgboost
    src = REPO / "src"
    if not (src / "train.py").exists():
        raise SystemExit(f"HATA: rakip repo yok: {REPO}")
    sys.dont_write_bytecode = True  # rakip/ ağacına __pycache__ bile yazılmaz (R2)
    sys.path.insert(0, str(src))
    ek = {"n_jobs": n_jobs}
    if tree_method:
        ek["tree_method"] = tree_method
    if base_score is not None:  # yalnız teşhis: xgboost 1.x davranışı (sabit 0.5), 2.0+ intercept tahmini yerine
        ek["base_score"] = base_score
    vekil = types.ModuleType("configs.all_model_configs")
    vekil.model_keyword_dic = {"xgb_c": functools.partial(xgboost.XGBClassifier, **ek),
                               "xgb_r": functools.partial(xgboost.XGBRegressor, **ek)}
    vekil.total_config = {}
    import configs  # repo/src/configs (boş __init__)
    sys.modules["configs.all_model_configs"] = vekil
    configs.all_model_configs = vekil
    spec = importlib.util.spec_from_file_location("rakip_xgb_config", src / "configs" / "model_configs" / "xgb_config.py")
    xc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xc)
    import train as repo_train  # repo/src/train.py (create_models'ı içe aktarır)
    return repo_train.train_model, xc.config_classif_default, xc.config_regression_default


def sweep_to_config(sweep: dict) -> dict:
    """wandb sweep sözlüğü -> tek konfigürasyon ('value' ya da 'values'[0]; default'ta her liste tek elemanlı)."""
    out = {}
    for k, v in sweep.items():
        if "value" in v:
            out[k] = v["value"]
        elif "values" in v:
            assert len(v["values"]) == 1, f"default config'te çok değerli anahtar: {k}"
            out[k] = v["values"][0]
        else:
            raise ValueError(f"default config'te dağılım var: {k}")
    return out


def numpy_x(df, kategorik):
    """Repo'nun girdisini taklit et: OpenML dataset_format='array' -> kategorikler tamsayı kodu, hepsi float32."""
    cols = []
    for c in df.columns:
        if c in kategorik:
            cols.append(df[c].cat.codes.to_numpy().astype(np.float32))
        else:
            cols.append(df[c].to_numpy().astype(np.float32))
    return np.column_stack(cols)


def progress_yaz(rd: Path, d: dict):
    tmp = rd / "progress.json.tmp"
    tmp.write_text(json.dumps(d), encoding="utf-8")
    os.replace(tmp, rd / "progress.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--setler", default="all", help="virgüllü liste ya da 'all'")
    p.add_argument("--out", required=True, help="{RUN_DIR}/metrics.json")
    p.add_argument("--tree-method", default="none", choices=["none", "exact", "hist", "approx"],
                   help="none = kurulu xgboost'un kütüphane varsayılanı (3.x: auto->hist)")
    p.add_argument("--base-score", type=float, default=None,
                   help="TEŞHİS: verilmezse kütüphane varsayılanı (3.x: veriden tahmin); 0.5 = xgboost 1.x davranışı")
    p.add_argument("--n-jobs", type=int, default=4)
    a = p.parse_args()

    import sklearn
    import xgboost
    from sklearn.metrics import r2_score
    import scipy.sparse as sp

    t_bas = time.time()
    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "tahmin").mkdir(exist_ok=True)
    setler = list(veri.SETLER) if a.setler == "all" else [s.strip() for s in a.setler.split(",") if s.strip()]
    for s in setler:
        if s not in veri.SETLER:
            raise SystemExit(f"HATA: bilinmeyen set {s}")
    tm = None if a.tree_method == "none" else a.tree_method
    train_model, cfg_c, cfg_r = repo_yukle(a.n_jobs, tm, a.base_score)

    metrics: dict = {}
    meta = {"repo": str(REPO), "repo_commit": REPO_COMMIT, "seed": a.seed, "setler": setler,
            "tree_method_istenen": a.tree_method, "base_score_istenen": a.base_score, "n_jobs": a.n_jobs,
            "surumler": {"xgboost": xgboost.__version__, "sklearn": sklearn.__version__,
                         "numpy": np.__version__, "python": platform.python_version()},
            "makine": {"platform": platform.platform(), "islemci": platform.machine(), "cekirdek": os.cpu_count()},
            "setler_detay": {}}
    print(f"[rakip_kos] seed={a.seed} setler={setler} tree_method={a.tree_method} xgboost={xgboost.__version__}", flush=True)

    for i, ad in enumerate(setler):
        Xtr, ytr, Xva, yva, Xte, yte, kat, gorev = veri.load(ad, a.seed)
        assert Xte is None and yte is None, "TEST KİLİDİ: test yüklenmemeli"
        regression = gorev == "reg"
        config = sweep_to_config(cfg_r if regression else cfg_c)
        config["regression"] = regression
        config["data__categorical"] = KATEGORIK_BENCHMARK[ad]
        config["data__keyword"] = ad
        assert config["transformed_target"] is False and config["one_hot_encoder"] is True
        assert not any(k.startswith("model__") for k in config), "default config model HP'si içermemeli"
        x_tr, x_va = numpy_x(Xtr, kat), numpy_x(Xva, kat)
        if regression:
            y_tr, y_va = ytr.to_numpy().reshape(-1), yva.to_numpy().reshape(-1)
        else:
            y_tr, y_va = ytr.to_numpy().astype(np.int64).reshape(-1), yva.to_numpy().astype(np.int64).reshape(-1)
        if config["data__categorical"]:
            cat_ind = np.array([c in kat for c in Xtr.columns], dtype=bool)
        else:
            assert not kat, f"{ad}: sayısal benchmark'ta kategorik sütun olmamalı"
            cat_ind = None

        t0 = time.time()
        model = train_model(a.seed, x_tr, y_tr, cat_ind, config, 0)
        fit_sn = time.time() - t0
        y_hat_va = model.predict(x_va)
        y_hat_tr = model.predict(x_tr)
        if regression:
            val_score = float(r2_score(y_va.reshape(-1), y_hat_va.reshape(-1)))
            train_score = float(r2_score(y_tr.reshape(-1), y_hat_tr.reshape(-1)))
            metrics[f"val_rmse__{ad}"] = float(np.sqrt(np.mean((y_hat_va.reshape(-1) - y_va.reshape(-1)) ** 2)))
            ek = {}
        else:
            val_score = float(np.sum(y_hat_va == y_va) / len(y_va))
            train_score = float(np.sum(y_hat_tr == y_tr) / len(y_tr))
            ek = {"p1": model.predict_proba(x_va)[:, 1].astype(np.float32)}
        np.savez_compressed(rd / "tahmin" / f"{ad}.npz", val_idx=Xva.index.to_numpy(), y_val=y_va,
                            y_pred=np.asarray(y_hat_va), **ek)

        # etkin ayarlar (booster config) -> meta
        xgbm = model.named_steps["model"] if hasattr(model, "named_steps") else model
        bc = json.loads(xgbm.get_booster().save_config())
        gb = bc["learner"]["gradient_booster"]
        tp = gb.get("tree_train_param", {})
        x_fit = model.named_steps["preprocessor"].transform(x_va[:5]) if hasattr(model, "named_steps") else x_va[:5]
        meta["setler_detay"][ad] = {
            "gorev": gorev, "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
            "n_ozellik_ham": int(x_tr.shape[1]), "n_ozellik_model": int(xgbm.n_features_in_),
            "one_hot": bool(hasattr(model, "named_steps")), "girdi_seyrek": bool(sp.issparse(x_fit)),
            "tree_method_etkin": gb["gbtree_train_param"].get("tree_method"),
            "updater": gb["gbtree_train_param"].get("updater"),
            "base_score": bc["learner"]["learner_model_param"].get("base_score"),
            "n_estimators": int(xgbm.get_booster().num_boosted_rounds()),
            "max_depth": tp.get("max_depth"), "eta": tp.get("eta"), "max_bin": tp.get("max_bin"),
            "fit_sn": round(fit_sn, 3), "val_score": val_score, "train_score": train_score}
        metrics[f"val_score__{ad}"] = val_score
        metrics[f"train_score__{ad}"] = train_score
        metrics[f"fit_sn__{ad}"] = round(fit_sn, 3)
        print(f"[rakip_kos] {i+1}/{len(setler)} {ad:22s} {gorev} val={val_score:.4f} train={train_score:.4f} "
              f"fit={fit_sn:.1f}s tree_method={meta['setler_detay'][ad]['tree_method_etkin']} "
              f"updater={meta['setler_detay'][ad]['updater']} özellik={xgbm.n_features_in_}", flush=True)
        progress_yaz(rd, {"adim": i + 1, "toplam": len(setler), "set": ad, "val_score": val_score,
                          "loss": 1.0 - val_score})

    clf = [metrics[f"val_score__{s}"] for s in setler if veri.SETLER[s][1] == "clf"]
    reg = [metrics[f"val_score__{s}"] for s in setler if veri.SETLER[s][1] == "reg"]
    ozet = {}
    if clf:
        ozet["val_score_ort_clf"] = float(np.mean(clf))
    if reg:
        ozet["val_score_ort_reg"] = float(np.mean(reg))
    sure = round(time.time() - t_bas, 2)
    son = {**ozet, **{k: metrics[k] for k in metrics if k.startswith("val_score__")},
           **{k: v for k, v in metrics.items() if not k.startswith("val_score__")},
           "egitim_sure_sn": sure, "n_set": len(setler),
           "cihaz": f"cpu ({platform.machine()}, {os.cpu_count()} çekirdek, n_jobs={a.n_jobs}; GPU yok)",
           "xgboost_surum": xgboost.__version__, "tree_method": a.tree_method,
           "base_score": "varsayilan" if a.base_score is None else a.base_score}
    meta["egitim_sure_sn"] = sure
    (rd / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(son, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    print(f"[rakip_kos] bitti {sure}s  ort_clf={ozet.get('val_score_ort_clf')}  ort_reg={ozet.get('val_score_ort_reg')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
