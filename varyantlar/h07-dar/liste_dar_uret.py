#!/usr/bin/env python
"""H07 dondurulmuş dar-uzay aday listesi L^dar_{s,j} (kart H07 "Uygulama notu"). KOŞUMDAN ÖNCE bir kez; sonra değişmez.

Deneme 0 = rakip C default (_C_default; h02-hpo/liste_olustur.C_DEFAULT ile aynı sözlük).
Deneme 1..49: uzay_lodo.json S₋ⱼ'den, set başına bağımsız numpy.random.default_rng(3000 + 10*s + set_indeksi)
(set_indeksi = ortak.SETLER sırası 0..7). Çekiliş sırası (deneme başına): max_depth (uniform int), learning_rate
(log-uniform), min_child_weight (log int: round(exp(U(log a, log b))) — Grinsztajn q_log_uniform q=1 ile aynı biçim),
reg_alpha (log-uniform). Sabit 6 HP (subsample, colsample_bytree, colsample_bylevel, reg_lambda, gamma,
transformed_target) her konfigürasyona yazılır; n_estimators = 1000.

  python varyantlar/h07-dar/liste_dar_uret.py --seedler 0,1,2,3,4
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "h02-hpo"))
from liste_olustur import C_DEFAULT  # noqa: E402

SETLER = ["MagicTelescope", "electricity", "bank-marketing", "compas-two-years", "eye_movements",
          "cpu_act", "house_sales", "Bike_Sharing_Demand"]
N = 50
SIRA = ["max_depth", "learning_rate", "min_child_weight", "reg_alpha"]


def uzay_oku():
    u = json.loads((HERE / "uzay_lodo.json").read_text(encoding="utf-8"))
    g = hashlib.sha256(json.dumps(u["setler"], sort_keys=True).encode()).hexdigest()
    assert g == u["sha256_govde"], "uzay_lodo.json gövde sha256 tutmuyor"
    return u


def ornek(rng, ar: dict, sabit: dict) -> dict:
    c = {}
    for k in SIRA:
        a, b, tip = ar[k]["alt"], ar[k]["ust"], ar[k]["tip"]
        if tip == "int":
            c[k] = int(rng.integers(a, b + 1))
        elif tip == "log_float":
            c[k] = float(math.exp(rng.uniform(math.log(a), math.log(b))))
        elif tip == "log_int":
            c[k] = int(round(math.exp(rng.uniform(math.log(a), math.log(b)))))
        else:
            raise ValueError(tip)
    for k, v in sabit.items():
        c[k] = bool(v) if k == "transformed_target" else float(v)
    c["n_estimators"] = 1000
    return c


def uret(s: int, u: dict) -> dict:
    liste, rngs = {}, {}
    for si, j in enumerate(SETLER):
        rng = np.random.default_rng(3000 + 10 * s + si)
        rngs[j] = f"numpy.random.default_rng({3000 + 10 * s + si})"
        sj = u["setler"][j]
        liste[j] = [dict(C_DEFAULT)] + [ornek(rng, sj["aralik"], sj["sabit"]) for _ in range(N - 1)]
    govde = json.dumps(liste, sort_keys=True)
    return {"seed": s, "n": N, "rng": rngs, "uzay_sha256_govde": u["sha256_govde"],
            "sha256_liste": hashlib.sha256(govde.encode()).hexdigest(), "liste": liste}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seedler", default="0,1,2,3,4")
    a = p.parse_args()
    u = uzay_oku()
    for s in [int(x) for x in a.seedler.split(",")]:
        yol = HERE / f"liste_dar_s{s}.json"
        d = uret(s, u)
        if yol.exists():
            eski = json.loads(yol.read_text())
            assert eski["sha256_liste"] == d["sha256_liste"], f"{yol} DONDURULMUŞ liste ile farklı — üzerine yazılmaz"
            print(f"{yol.name}: mevcut, aynı (sha {d['sha256_liste'][:12]})")
            continue
        yol.write_text(json.dumps(d, indent=1))
        lr = np.array([c["learning_rate"] for j in SETLER for c in d["liste"][j][1:]])
        dp = np.array([c["max_depth"] for j in SETLER for c in d["liste"][j][1:]])
        print(f"{yol.name}: 8×{N} aday, sha {d['sha256_liste'][:12]}, lr<1e-3 payı {np.mean(lr < 1e-3):.2f}, "
              f"depth ort {dp.mean():.2f}")


if __name__ == "__main__":
    main()
