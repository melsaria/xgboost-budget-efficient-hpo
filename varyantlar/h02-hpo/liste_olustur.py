#!/usr/bin/env python
"""H02/H03 dondurulmuş aday listesi L_s (kart H02 "Rastgele liste"). KOŞUMDAN ÖNCE bir kez üretilir, sonra değiştirilmez.

L_s[0]  = rakip C default'u (n_estimators 100, lr 0.3, depth 6, mcw 1, subsample/colsample 1, gamma 0, alpha 0, lambda 1,
          transformed_target False) -> değerlendirmede rakip_kos.sweep_to_config(config_*_default) kullanılır.
L_s[1..99] numpy.random.default_rng(1000+s) ile Grinsztajn config_random dağılımlarından (rakip/.../xgb_config.py):
  max_depth U{1..11}; learning_rate LogU[1e-5,0.7]; gamma LogU[1e-8,7]; min_child_weight q-LogU[1,100] q=1
  (wandb q_log_uniform_values: round(exp(U(log a, log b))/q)*q); subsample, colsample_bytree, colsample_bylevel U[0.5,1];
  reg_alpha LogU[1e-8,1e2]; reg_lambda LogU[1,4]; transformed_target {False,True} eşit olasılık; n_estimators = 1000 (sabit).
Çekiliş sırası (deneme başına, sabit): max_depth, learning_rate, gamma, min_child_weight, subsample, colsample_bytree,
  colsample_bylevel, reg_alpha, reg_lambda, transformed_target.
H03 aynı listenin ilk 50'sini kullanır.

  python varyantlar/h02-hpo/liste_olustur.py --seedler 0,1,2,3,4 [--n 100]
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
UZAY = {  # (tip, alt, üst) — Optuna uzayı da buradan kurulur (hpo_kos.py)
    "max_depth": ("int", 1, 11),
    "learning_rate": ("logu", 1e-5, 0.7),
    "gamma": ("logu", 1e-8, 7.0),
    "min_child_weight": ("qlogu_int", 1, 100),
    "subsample": ("u", 0.5, 1.0),
    "colsample_bytree": ("u", 0.5, 1.0),
    "colsample_bylevel": ("u", 0.5, 1.0),
    "reg_alpha": ("logu", 1e-8, 1e2),
    "reg_lambda": ("logu", 1.0, 4.0),
    "transformed_target": ("cat", [False, True], None),
}
C_DEFAULT = {"_C_default": True, "max_depth": 6, "learning_rate": 0.3, "gamma": 0.0, "min_child_weight": 1, "subsample": 1.0,
             "colsample_bytree": 1.0, "colsample_bylevel": 1.0, "reg_alpha": 0.0, "reg_lambda": 1.0,
             "transformed_target": False, "n_estimators": 100}


def ornek(rng):
    c = {}
    for k, (tip, a, b) in UZAY.items():
        if tip == "int":
            c[k] = int(rng.integers(a, b + 1))
        elif tip == "logu":
            c[k] = float(math.exp(rng.uniform(math.log(a), math.log(b))))
        elif tip == "qlogu_int":
            c[k] = int(round(math.exp(rng.uniform(math.log(a), math.log(b)))))
        elif tip == "u":
            c[k] = float(rng.uniform(a, b))
        elif tip == "cat":
            c[k] = bool(a[int(rng.integers(0, len(a)))])
    c["n_estimators"] = 1000
    return c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seedler", default="0,1,2,3,4")
    p.add_argument("--n", type=int, default=100)
    a = p.parse_args()
    for s in [int(x) for x in a.seedler.split(",")]:
        yol = HERE / f"liste_s{s}.json"
        rng = np.random.default_rng(1000 + s)
        L = [dict(C_DEFAULT)] + [ornek(rng) for _ in range(a.n - 1)]
        govde = json.dumps(L, sort_keys=True)
        d = {"seed": s, "rng": f"numpy.random.default_rng({1000+s})", "n": len(L), "uzay": {k: list(v) for k, v in UZAY.items()},
             "sha256_liste": hashlib.sha256(govde.encode()).hexdigest(), "liste": L}
        if yol.exists():
            eski = json.loads(yol.read_text())
            assert eski["sha256_liste"] == d["sha256_liste"], f"{yol} DONDURULMUŞ liste ile farklı — üzerine yazılmaz"
            print(f"{yol.name}: mevcut, aynı (sha {d['sha256_liste'][:12]})")
            continue
        yol.write_text(json.dumps(d, indent=1))
        lr = np.array([c["learning_rate"] for c in L[1:]])
        print(f"{yol.name}: {len(L)} aday, sha {d['sha256_liste'][:12]}, lr<1e-3 payı (1..99) {np.mean(lr < 1e-3):.2f}")


if __name__ == "__main__":
    main()
