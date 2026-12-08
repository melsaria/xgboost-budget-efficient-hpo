"""Taze split'ler (seed 5..9) — KULLANICI ONAYI (2026-10-05, H01 Ek D onay kolu).

scripts/split_olustur.py'nin AYNI fonksiyonu (grinsztajn_split: RandomState(k); rng.randn(1); train_prop=min(10000/n,0.7);
val_test_prop=0.30) içe aktarılır; scripts/ değişmez. split_olustur.main() ÇAĞRILMAZ (o, parquet ve seed 0-4'ü yeniden yazar).
n = data/tablolar/<ad>.parquet satır sayısı (split_ozet.json'daki n ile assert edilir).

Doğrulama: (i) seed 0-4 aynı fonksiyonla bellekte yeniden üretilir ve mevcut npz'lerle dizi-dizi eşit olmalı;
(ii) mevcut 0-4 npz dosyalarının sha256'sı çalıştırma öncesi/sonrası aynı olmalı. Yeni dosya varsa üzerine yazılmaz.
Çıktı: data/splits/<ad>_seed{5..9}.npz, data/splits/split_ozet_taze.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import split_olustur as so  # noqa: E402  (main() çağrılmaz)

SP = WS / "data" / "splits"
YENI = [5, 6, 7, 8, 9]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    oz = json.loads((SP / "split_ozet.json").read_text())
    eski = sorted(SP.glob("*_seed[0-4].npz"))
    assert len(eski) == 40, len(eski)
    once = {p.name: sha(p) for p in eski}
    rapor = {"protokol": so.PROTOKOL, "seedler": YENI, "kaynak_fonksiyon": "scripts/split_olustur.py::grinsztajn_split",
             "dogrulama_seed0_4_yeniden_uretim": {}, "setler": {}}
    for ad, b in oz["setler"].items():
        n = len(pd.read_parquet(WS / "data" / "tablolar" / f"{ad}.parquet"))
        assert n == b["n"], (ad, n, b["n"])
        for k in range(5):
            tr, va, te, tp = so.grinsztajn_split(n, k)
            f = np.load(SP / f"{ad}_seed{k}.npz")
            ok = bool(np.array_equal(tr, f["train"]) and np.array_equal(va, f["val"]) and np.array_equal(te, f["test"]))
            assert ok, f"{ad} seed{k}: yeniden üretim mevcut dosyayla AYNI DEĞİL"
            rapor["dogrulama_seed0_4_yeniden_uretim"][f"{ad}_seed{k}"] = ok
        rapor["setler"][ad] = {"n": n, "seed": {}}
        for k in YENI:
            yol = SP / f"{ad}_seed{k}.npz"
            tr, va, te, tp = so.grinsztajn_split(n, k)
            assert len(set(tr) | set(va) | set(te)) == len(tr) + len(va) + len(te) == n
            if yol.exists():
                g = np.load(yol)
                assert np.array_equal(g["train"], tr) and np.array_equal(g["val"], va) and np.array_equal(g["test"], te)
            else:
                np.savez(yol, train=tr, val=va, test=te, seed=k, n=n, train_prop=tp,
                         val_test_prop=so.PROTOKOL["val_test_prop"], repo_commit=so.PROTOKOL["repo_commit"])
            rapor["setler"][ad]["seed"][k] = {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te)),
                                              "train_prop_kullanilan": tp, "sha256": sha(yol)}
    sonra = {p.name: sha(p) for p in sorted(SP.glob("*_seed[0-4].npz"))}
    assert once == sonra, "seed 0-4 dosyaları DEĞİŞTİ"
    rapor["seed0_4_sha256_once_sonra_ayni"] = True
    rapor["seed0_4_sha256"] = once
    (SP / "split_ozet_taze.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False))
    print("OK: seed 0-4 yeniden üretim 40/40 eşit; sha256 öncesi/sonrası aynı; seed 5-9 yazıldı")
    for ad, r in rapor["setler"].items():
        print(ad, r["n"], {k: (v["train"], v["val"], v["test"]) for k, v in r["seed"].items()})


if __name__ == "__main__":
    main()
