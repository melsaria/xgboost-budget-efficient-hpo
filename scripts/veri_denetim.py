"""Veri denetimi (V2 butunluk, V3 split, V5 sizinti) -> data/data_manifest.json

Kullanim (WS kokunden; indir.py, split_olustur.py, split_repo_dogrula.py sonrasinda):
    python scripts/veri_denetim.py

Test kumesine yalniz SAYIM amacli dokunulur (boyut, satir-hash cakismasi); model/istatistik secimi yok.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
from veri import SETLER, SEEDLER  # noqa: E402


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def satir_hash(df):
    return pd.util.hash_pandas_object(df.astype(str), index=False).values


def kesisim(a, b):
    """b'deki satirlardan kaci a'da da geciyor (b tarafindan sayim)."""
    return int(np.isin(b, a).sum())


def main():
    kayit = json.loads((WS / "data" / "indirme_kaydi.json").read_text())
    ozet = json.loads((WS / "data" / "splits" / "split_ozet.json").read_text())
    dogr = json.loads((WS / "data" / "splits" / "repo_dogrulama.json").read_text())
    cache = WS / "data" / "openml_cache"
    cache_dosyalar = [p for p in cache.rglob("*") if p.is_file()]
    out = {
        "openml_cache": {"dosya_sayisi": len(cache_dosyalar),
                         "toplam_bayt": int(sum(p.stat().st_size for p in cache_dosyalar))},
        "protokol": ozet["protokol"], "seedler": ozet["seedler"],
        "repo_dogrulama_commit": dogr["repo_commit"], "setler": {},
    }
    for ad, (hucre, gorev) in SETLER.items():
        k = kayit["setler"][ad]
        tablo = WS / "data" / "tablolar" / f"{ad}.parquet"
        df = pd.read_parquet(tablo)
        X, y = df.drop(columns="y"), df["y"]
        kat = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        hx = satir_hash(X)
        hxy = satir_hash(df)
        dup_xy = int(pd.Series(hxy).duplicated().sum())
        dup_x = int(pd.Series(hx).duplicated().sum())
        # ayni X, farkli y (etiket celiskisi)
        g = pd.DataFrame({"hx": hx, "y": y.values}).groupby("hx")["y"].nunique()
        celiski_grup = int((g > 1).sum())
        s = {
            "hucre": hucre, "gorev": gorev, "suite_id": k["suite_id"], "task_id": k["task_id"],
            "dataset_id": k["dataset_id"], "surum": k["surum"], "hedef": k["hedef"],
            "openml_url": k["openml_url"], "lisans_openml": k["lisans"], "atif_openml": k["atif"],
            "md5_resmi": k["md5_resmi"], "md5_olculen_arff": k["md5_olculen_arff"], "md5_esles": k["md5_esles"],
            "cache_dosyalar": k["dosyalar"],
            "tablo_parquet": {"yol": str(tablo.relative_to(WS)), "bayt": tablo.stat().st_size, "sha256": sha256(tablo)},
            "n_satir": int(len(df)), "n_ozellik": int(X.shape[1]), "n_kategorik": len(kat),
            "kategorik_sutunlar": kat,
            "kategorik_kardinalite": {c: int(X[c].cat.categories.size) for c in kat},
            "eksik_deger_hucre": int(df.isna().sum().sum()),
            "yinelenen_satir_Xy": dup_xy, "yinelenen_satir_X": dup_x, "ayni_X_farkli_y_grup": celiski_grup,
            "repo_ile_birebir": dogr["setler"][ad]["repo_ile_birebir_seed"],
            "seedler_farkli_train": dogr["setler"][ad]["seedler_farkli_train"],
            "parquet_arff_icerik_ayni": dogr["setler"][ad]["parquet_arff_icerik_ayni"],
            "repo_n_iter_auto": ozet["setler"][ad]["repo_n_iter_auto"],
            "etiket_kodlari": ozet["setler"][ad]["etiket_kodlari"],
        }
        if gorev == "clf":
            vc = y.value_counts().sort_index()
            s["sinif_sayilari_tum"] = {int(i): int(v) for i, v in vc.items()}
            s["dengesizlik_orani_tum"] = round(float(vc.max() / vc.min()), 4)
        else:
            s["hedef_ist_tum"] = {"ort": float(y.mean()), "std": float(y.std()), "min": float(y.min()),
                                  "medyan": float(y.median()), "max": float(y.max()), "carpiklik": float(y.skew()),
                                  "benzersiz": int(y.nunique())}
        s["seed"] = {}
        for sd in SEEDLER:
            p = WS / "data" / "splits" / f"{ad}_seed{sd}.npz"
            z = np.load(p)
            tr, va, te = z["train"], z["val"], z["test"]
            r = {"dosya": str(p.relative_to(WS)), "sha256": sha256(p),
                 "train": int(len(tr)), "val": int(len(va)), "test": int(len(te)),
                 "kapsanan_satir": int(len(tr) + len(va) + len(te)),
                 "indeks_cakisma": int(len(np.intersect1d(tr, va)) + len(np.intersect1d(tr, te)) + len(np.intersect1d(va, te))),
                 "Xy_cakisma": {"val_in_train": kesisim(hxy[tr], hxy[va]), "test_in_train": kesisim(hxy[tr], hxy[te]),
                                "test_in_val": kesisim(hxy[va], hxy[te])},
                 "X_cakisma": {"val_in_train": kesisim(hx[tr], hx[va]), "test_in_train": kesisim(hx[tr], hx[te]),
                               "test_in_val": kesisim(hx[va], hx[te])}}
            if gorev == "clf":
                r["train_sinif"] = {int(i): int(v) for i, v in y.iloc[tr].value_counts().sort_index().items()}
                r["val_sinif"] = {int(i): int(v) for i, v in y.iloc[va].value_counts().sort_index().items()}
            else:
                r["train_hedef_ort_std"] = [float(y.iloc[tr].mean()), float(y.iloc[tr].std())]
            s["seed"][sd] = r
        out["setler"][ad] = s
        print(ad, "eksik:", s["eksik_deger_hucre"], "dupXy:", dup_xy, "dupX:", dup_x, "celiski:", celiski_grup,
              "seed0 Xy test_in_train:", s["seed"][0]["Xy_cakisma"]["test_in_train"],
              "X test_in_train:", s["seed"][0]["X_cakisma"]["test_in_train"])
    (WS / "data" / "data_manifest.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("yazildi: data/data_manifest.json")


if __name__ == "__main__":
    main()
