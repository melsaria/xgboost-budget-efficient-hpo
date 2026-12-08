"""H08 kör önerici protokolü adım 2: seed-0 split'inden mekanik meta-veri (ad içermez) → meta.json.
Prompt alanları: task, n_train, n_val, d_num, d_cat, k_max. Test'e bakılmaz (veri.load test=None)."""
import json, sys
from pathlib import Path
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import veri

SETLER = ["MagicTelescope", "electricity", "bank-marketing", "compas-two-years", "eye_movements",
          "cpu_act", "house_sales", "Bike_Sharing_Demand"]
GOREV = {"clf": "binary classification, balanced classes, metric = accuracy",
         "reg": "regression, metric = R^2 on the original target scale"}

meta = {}
for ad in SETLER:
    Xtr, ytr, Xva, yva, Xte, yte, kat, gorev = veri.load(ad, 0)
    assert Xte is None and yte is None
    k_max = max((int(Xtr[c].nunique()) for c in kat), default=0)
    meta[ad] = {"task": GOREV[gorev], "n_train": int(len(Xtr)), "n_val": int(len(Xva)),
                "d_num": int(Xtr.shape[1] - len(kat)), "d_cat": int(len(kat)), "k_max": k_max}
(Path(__file__).parent / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print(json.dumps(meta, indent=1))
