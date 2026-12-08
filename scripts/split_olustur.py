"""OpenML onbelleginden 8 seti okuyup (cevrimdisi) yerel tablo anlik goruntusu ve
Grinsztajn protokolune birebir uyan seed'li split indekslerini uretir.

Kullanim (WS kokunden; once scripts/indir.py):
    python scripts/split_olustur.py

Protokol (LeoGrin/tabular-benchmark @ 9d54cf53, src/run_experiment.py + src/generate_dataset_pipeline.py):
    rng = np.random.RandomState(seed); rng.randn(1)            # run_experiment.py: print(rng.randn(1))
    train_prop = min(max_train_samples / n, 0.70)              # medium rejim: max_train_samples = 10_000
    idx_train, idx_rest = train_test_split(idx, train_size=train_prop, random_state=rng)
    idx_val, idx_test  = train_test_split(idx_rest, train_size=0.30, random_state=rng)   # val_test_prop
    val/test [:50_000] kesmesi (max_val_samples / max_test_samples)
Stratifikasyon yok (repo da kullanmaz). Seed = repo'daki iterasyon indeksi i.

Ciktilar:
    data/tablolar/<ad>.parquet           (OpenML satir sirasi korunur; kategorik = category dtype; hedef 'y')
    data/splits/<ad>_seed<k>.npz         (train/val/test pozisyon indeksleri + meta)
    data/splits/split_ozet.json
"""
import json
from pathlib import Path

import numpy as np
import openml
import pandas as pd
from sklearn.model_selection import train_test_split

WS = Path(__file__).resolve().parents[1]
openml.config.set_root_cache_directory(str(WS / "data" / "openml_cache"))

PROTOKOL = {"train_prop": 0.70, "max_train_samples": 10_000, "val_test_prop": 0.30,
            "max_val_samples": 50_000, "max_test_samples": 50_000,
            "repo": "https://github.com/LeoGrin/tabular-benchmark",
            "repo_commit": "9d54cf53d9fd3159e367e70a00005f4fcbf2c79d"}
SEEDLER = [0, 1, 2, 3, 4]


def grinsztajn_split(n, seed):
    rng = np.random.RandomState(seed)
    rng.randn(1)  # repo bu cekimi split'ten once yapar (run_experiment.py)
    idx = np.arange(n)
    train_prop = min(PROTOKOL["max_train_samples"] / n, PROTOKOL["train_prop"])
    tr, rest = train_test_split(idx, train_size=train_prop, random_state=rng)
    va, te = train_test_split(rest, train_size=PROTOKOL["val_test_prop"], random_state=rng)
    va, te = va[:PROTOKOL["max_val_samples"]], te[:PROTOKOL["max_test_samples"]]
    return tr, va, te, train_prop


def repo_n_iter(n_test_seed0):
    # run_experiment.py, n_iter == "auto"
    if n_test_seed0 > 6000:
        return 1
    if n_test_seed0 > 3000:
        return 2
    if n_test_seed0 > 1000:
        return 3
    return 5


def main():
    kayit = json.loads((WS / "data" / "indirme_kaydi.json").read_text())
    (WS / "data" / "tablolar").mkdir(parents=True, exist_ok=True)
    (WS / "data" / "splits").mkdir(parents=True, exist_ok=True)
    ozet = {"protokol": PROTOKOL, "seedler": SEEDLER, "setler": {}}
    for ad, s in kayit["setler"].items():
        ds = openml.datasets.get_dataset(s["dataset_id"], download_data=True, download_qualities=False,
                                         download_features_meta_data=False)
        X, y, cat_ind, names = ds.get_data(target=s["hedef"])
        gorev = "clf" if "Classification" in s["task_tipi"] else "reg"
        df = X.copy()
        for c, k in zip(names, cat_ind):
            if k:
                df[c] = df[c].astype("category").cat.as_unordered()
        if gorev == "clf":
            y = y.astype("category")
            etiket = {int(i): str(c) for i, c in enumerate(y.cat.categories)}
            df["y"] = y.cat.codes.astype("int64")  # repo: dataset_format='array' -> ARFF nominal sirasi kodlari
        else:
            etiket = None
            df["y"] = y.astype("float64")
        yol = WS / "data" / "tablolar" / f"{ad}.parquet"
        df.to_parquet(yol, index=False)
        n = len(df)
        bilgi = {"gorev": gorev, "n": n, "etiket_kodlari": etiket, "seed": {}}
        for k in SEEDLER:
            tr, va, te, tp = grinsztajn_split(n, k)
            assert len(set(tr) | set(va) | set(te)) == len(tr) + len(va) + len(te)
            np.savez(WS / "data" / "splits" / f"{ad}_seed{k}.npz", train=tr, val=va, test=te,
                     seed=k, n=n, train_prop=tp, val_test_prop=PROTOKOL["val_test_prop"],
                     repo_commit=PROTOKOL["repo_commit"])
            bilgi["seed"][k] = {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te)),
                                "train_prop_kullanilan": tp}
        bilgi["repo_n_iter_auto"] = repo_n_iter(bilgi["seed"][0]["test"])
        ozet["setler"][ad] = bilgi
        print(ad, gorev, n, {k: (v["train"], v["val"], v["test"]) for k, v in bilgi["seed"].items()},
              "repo n_iter:", bilgi["repo_n_iter_auto"])
    (WS / "data" / "splits" / "split_ozet.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
