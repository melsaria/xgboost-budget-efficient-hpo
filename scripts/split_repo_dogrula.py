"""Kaydedilen split'lerin resmi repo fonksiyonuyla birebir ayni oldugunu dogrular.

Kullanim:
    git clone https://github.com/LeoGrin/tabular-benchmark.git <REPO>   # commit 9d54cf53
    python scripts/split_repo_dogrula.py <REPO>

Repo'nun src/generate_dataset_pipeline.py::data_to_train_test fonksiyonu AST ile cikarilir (repo'nun
agir bagimliliklari import edilmeden), satir-kimligi sutunu eklenmis X ile cagrilir ve donen
train/val/test satir kimlikleri data/splits/<ad>_seed<k>.npz ile karsilastirilir.
Ayrica her set icin seed'lerin birbirinden farkli bolme urettigi ve parquet <-> ARFF iceriginin ayni
oldugu kontrol edilir. Cikti: data/splits/repo_dogrulama.json
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import openml
import pandas as pd
from sklearn.model_selection import train_test_split

WS = Path(__file__).resolve().parents[1]
openml.config.set_root_cache_directory(str(WS / "data" / "openml_cache"))


def repo_fonksiyonu(repo):
    kaynak = (Path(repo) / "src" / "generate_dataset_pipeline.py").read_text()
    agac = ast.parse(kaynak)
    fn = next(n for n in agac.body if isinstance(n, ast.FunctionDef) and n.name == "data_to_train_test")
    ns = {"train_test_split": train_test_split, "np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "repo", "exec"), ns)
    return ns["data_to_train_test"]


def main(repo):
    commit = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    f = repo_fonksiyonu(repo)
    config = {"train_prop": 0.70, "val_test_prop": 0.3, "max_val_samples": 50000, "max_test_samples": 50000,
              "max_train_samples": 10000}
    ozet = json.loads((WS / "data" / "splits" / "split_ozet.json").read_text())
    kayit = json.loads((WS / "data" / "indirme_kaydi.json").read_text())
    sonuc = {"repo_commit": commit, "setler": {}}
    for ad in ozet["setler"]:
        n = ozet["setler"][ad]["n"]
        satir_id = np.arange(n).reshape(-1, 1).astype(np.float64)
        y = np.zeros(n)
        esit, train_kumeleri = [], []
        for k in ozet["seedler"]:
            rng = np.random.RandomState(k)
            rng.randn(1)  # run_experiment.py ile ayni
            xtr, xva, xte, *_ = f(satir_id, y, config, rng=rng)
            s = np.load(WS / "data" / "splits" / f"{ad}_seed{k}.npz")
            esit.append(bool(np.array_equal(xtr[:, 0].astype(int), s["train"]) and
                             np.array_equal(xva[:, 0].astype(int), s["val"]) and
                             np.array_equal(xte[:, 0].astype(int), s["test"])))
            train_kumeleri.append(frozenset(s["train"].tolist()))
        farkli = len(set(train_kumeleri)) == len(train_kumeleri)
        # parquet (openml get_data) <-> ARFF icerik esitligi
        ds = openml.datasets.get_dataset(kayit["setler"][ad]["dataset_id"], download_data=False,
                                         download_qualities=False, download_features_meta_data=False)
        arff_yol = WS / "data" / "openml_cache" / "org" / "openml" / "www" / "datasets" / str(ds.dataset_id) / "dataset.arff"
        ds.data_file = str(arff_yol)
        df_arff, _, _ = ds._parse_data_from_arff(arff_yol)
        df_pq = pd.read_parquet(arff_yol.parent / f"dataset_{ds.dataset_id}.pq")
        ayni = bool(df_arff.shape == df_pq.shape and all(
            np.allclose(pd.to_numeric(df_arff[c], errors="coerce").fillna(-9e9).astype(float),
                        pd.to_numeric(df_pq[c], errors="coerce").fillna(-9e9).astype(float))
            if not (isinstance(df_arff[c].dtype, pd.CategoricalDtype) or df_arff[c].dtype == object)
            else (df_arff[c].astype(str).values == df_pq[c].astype(str).values).all()
            for c in df_arff.columns))
        sonuc["setler"][ad] = {"repo_ile_birebir_seed": dict(zip(ozet["seedler"], esit)),
                               "seedler_farkli_train": farkli, "parquet_arff_icerik_ayni": ayni}
        print(ad, "repo esit:", esit, "seedler farkli:", farkli, "parquet==arff:", ayni)
    (WS / "data" / "splits" / "repo_dogrulama.json").write_text(json.dumps(sonuc, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
