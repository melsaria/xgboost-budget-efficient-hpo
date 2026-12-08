"""Ortak veri yukleyici — 6.1 (Grinsztajn medium rejimi, 8 OpenML seti).

Tum kosumlar yalniz bu modulu kullanir. Split'ler data/splits/<ad>_seed<k>.npz dosyalarindan okunur
(scripts/split_olustur.py ile bir kez uretildi; yeniden rastgele uretilmez).

TEST KILIDI: load(...) varsayilan olarak X_test, y_test = None dondurur. Test kumesi yalniz
test=True ile acilir; bu yalniz K5 (nihai degerlendirme) asamasinda kullanilmalidir. test=True
cagrilari data/test_erisim_gunlugu.tsv dosyasina zaman damgasi + cagiran betikle yazilir.

    from veri import load, SETLER
    Xtr, ytr, Xva, yva, Xte, yte, kat, gorev = load("electricity", seed=0)          # Xte, yte = None
    Xtr, ytr, Xva, yva, Xte, yte, kat, gorev = load("electricity", seed=0, test=True)  # yalniz K5
"""
from __future__ import annotations

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[1]
VERI = WS / "data"
SEEDLER = (0, 1, 2, 3, 4)

# ad -> (hucre, gorev)
SETLER = {
    "MagicTelescope": ("clf-sayisal", "clf"),
    "electricity": ("clf-sayisal", "clf"),
    "bank-marketing": ("clf-sayisal", "clf"),
    "compas-two-years": ("clf-kategorik", "clf"),
    "eye_movements": ("clf-kategorik", "clf"),
    "cpu_act": ("reg-sayisal", "reg"),
    "house_sales": ("reg-sayisal", "reg"),
    "Bike_Sharing_Demand": ("reg-kategorik", "reg"),
}


@lru_cache(maxsize=None)
def _tablo(ad: str) -> pd.DataFrame:
    return pd.read_parquet(VERI / "tablolar" / f"{ad}.parquet")


def _test_erisimi_kaydet(ad: str, seed: int) -> None:
    satir = "\t".join([time.strftime("%Y-%m-%dT%H:%M:%S"), ad, str(seed),
                       os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else "<interaktif>"])
    with open(VERI / "test_erisim_gunlugu.tsv", "a") as f:
        f.write(satir + "\n")


def load(ad: str, seed: int, test: bool | None = None):
    """-> X_train, y_train, X_val, y_val, X_test, y_test, kategorik_sutunlar, gorev ('clf'|'reg').

    X_*: pandas DataFrame (kategorik sutunlar 'category' dtype, tum bolumlerde ayni kategori listesi);
    y_*: pandas Series (clf: int64 0/1; reg: float64). Satir indeksi = OpenML satir sirasi (pozisyon).
    test=None/False -> X_test = y_test = None (test kilitli).
    """
    if ad not in SETLER:
        raise KeyError(f"Bilinmeyen set: {ad}. Secenekler: {list(SETLER)}")
    if seed not in SEEDLER:
        raise ValueError(f"seed {seed} icin split dosyasi yok; {SEEDLER}")
    gorev = SETLER[ad][1]
    df = _tablo(ad)
    s = np.load(VERI / "splits" / f"{ad}_seed{seed}.npz")
    X = df.drop(columns="y")
    y = df["y"]
    kategorik = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]

    def al(idx):
        return X.iloc[idx].copy(), y.iloc[idx].copy()

    X_train, y_train = al(s["train"])
    X_val, y_val = al(s["val"])
    X_test = y_test = None
    if test is True:
        _test_erisimi_kaydet(ad, seed)
        X_test, y_test = al(s["test"])
    return X_train, y_train, X_val, y_val, X_test, y_test, kategorik, gorev


def bilgi(ad: str) -> dict:
    """Split ozeti (boyutlar, etiket kodlari) — test icerigine dokunmaz."""
    oz = json.loads((VERI / "splits" / "split_ozet.json").read_text())
    return oz["setler"][ad]


if __name__ == "__main__":
    for ad in SETLER:
        Xtr, ytr, Xva, yva, Xte, yte, kat, g = load(ad, 0)
        assert Xte is None and yte is None
        print(f"{ad:22s} {g} train={Xtr.shape} val={Xva.shape} kategorik={len(kat)}")
