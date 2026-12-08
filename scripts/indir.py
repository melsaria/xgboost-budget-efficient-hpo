"""Grinsztajn et al. (2022) tablo benchmark'indan 8 veri setini OpenML API ile programatik indirir.

Kullanim (WS kokunden):
    python scripts/indir.py

- Onbellek: data/openml_cache (openml.config.set_root_cache_directory)
- Suite'ler ve task id'leri API'den dogrulanir (suite 334/335/336/337).
- ARFF dosyasi icin OpenML'in resmi md5_checksum'u dogrulanir; parquet + ARFF icin sha256 ve boyut olculur.
- Cikti: data/indirme_kaydi.json (her set icin id, lisans, atif, hash, boyut, sutun bilgisi).
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import openml

WS = Path(__file__).resolve().parents[1]
CACHE = WS / "data" / "openml_cache"
openml.config.set_root_cache_directory(str(CACHE))

# (ad, suite_id, OpenML dataset adi, hucre)
SECIM = [
    ("MagicTelescope", 337, "MagicTelescope", "clf-sayisal"),
    ("electricity", 337, "electricity", "clf-sayisal"),
    ("bank-marketing", 337, "bank-marketing", "clf-sayisal"),
    ("compas-two-years", 334, "compas-two-years", "clf-kategorik"),
    ("eye_movements", 334, "eye_movements", "clf-kategorik"),
    ("cpu_act", 336, "cpu_act", "reg-sayisal"),
    ("house_sales", 336, "house_sales", "reg-sayisal"),
    ("Bike_Sharing_Demand", 335, "Bike_Sharing_Demand", "reg-kategorik"),
]


def dosya_hash(p, algo):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def main():
    kayit = {"openml_version": openml.__version__, "zaman_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "suites": {}, "setler": {}}
    suite_tasks = {}
    for sid in sorted({s[1] for s in SECIM}):
        s = openml.study.get_suite(sid)
        suite_tasks[sid] = list(s.tasks)
        kayit["suites"][sid] = {"ad": s.name, "n_task": len(s.tasks)}

    for ad, sid, oml_ad, hucre in SECIM:
        tl = openml.tasks.list_tasks(task_id=suite_tasks[sid], output_format="dataframe")
        sat = tl[tl["name"] == oml_ad]
        assert len(sat) == 1, (ad, sid, len(sat))
        task_id, did = int(sat.iloc[0]["tid"]), int(sat.iloc[0]["did"])
        task = openml.tasks.get_task(task_id, download_data=False)
        assert int(task.dataset_id) == did
        ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=True,
                                         download_features_meta_data=True)
        # Resmi md5 dogrulamasi icin ARFF'i de indir (openml-python md5_checksum'u kontrol eder)
        from openml.datasets.functions import _get_dataset_arff, _get_dataset_description
        desc = _get_dataset_description(openml.utils._create_cache_directory_for_id("datasets", did), did)
        arff_yol = _get_dataset_arff(desc)  # md5 uyusmazsa hata firlatir
        arff_md5_olculen = dosya_hash(arff_yol, "md5")
        target = task.target_name
        assert target == ds.default_target_attribute, (target, ds.default_target_attribute)
        X, y, cat_ind, names = ds.get_data(target=target)
        dosyalar = {}
        for p in [ds.parquet_file, str(arff_yol)]:
            if p and os.path.exists(p):
                dosyalar[os.path.relpath(p, WS)] = {"bayt": os.path.getsize(p), "sha256": dosya_hash(p, "sha256")}
        kayit["setler"][ad] = {
            "hucre": hucre, "suite_id": sid, "task_id": task_id, "dataset_id": did,
            "openml_ad": ds.name, "surum": ds.version, "hedef": target,
            "task_tipi": str(task.task_type),
            "lisans": ds.licence, "atif": ds.citation, "orijinal_url": ds.original_data_url,
            "openml_url": f"https://www.openml.org/d/{did}",
            "yukleme_tarihi": ds.upload_date, "format": ds.format,
            "md5_resmi": desc.get("oml:md5_checksum"), "md5_olculen_arff": arff_md5_olculen,
            "md5_esles": desc.get("oml:md5_checksum") == arff_md5_olculen,
            "dosyalar": dosyalar,
            "n_satir": int(X.shape[0]), "n_ozellik": int(X.shape[1]),
            "n_kategorik": int(sum(cat_ind)),
            "kategorik_sutunlar": [n for n, c in zip(names, cat_ind) if c],
            "aciklama_ilk400": (ds.description or "")[:400],
        }
        print(ad, sid, task_id, did, X.shape, "kat:", sum(cat_ind), "md5 esles:", kayit["setler"][ad]["md5_esles"],
              "lisans:", ds.licence, flush=True)

    out = WS / "data" / "indirme_kaydi.json"
    out.write_text(json.dumps(kayit, indent=2, ensure_ascii=False, default=str))
    print("yazildi:", out)


if __name__ == "__main__":
    sys.exit(main())
