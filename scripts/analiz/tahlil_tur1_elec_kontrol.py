"""H02 İNCELE (electricity G_j=2.66>1.5) için ölçülebilir test — yalnız VAL, seed 0 (= Grinsztajn fold 0).

Soru: Bizim boru hattımız (3.4.1 exact + bs0.5 + repo train_model) Grinsztajn ham havuzundaki electricity
konfigürasyonlarını fold 0'da yeniden üretiyor mu? Üretiyorsa TPE'nin .8778'i boru hattı şişmesi değil,
Grinsztajn havuzunun hiç örneklemediği bir bölge demektir. Üretmiyorsa (bizimki sistematik yüksek) → arıza.
Ek: TPE s0 seçilen konfigürasyonun yeniden fit'i (trials.csv ile bit-bit).
Çalıştır: python scripts/analiz/tahlil_tur1_elec_kontrol.py   (~1 dk, foreground)
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "varyantlar" / "h02-hpo"))
sys.path.insert(0, str(WS / "varyantlar" / "ortak"))
import ortak  # noqa
import hpo_kos  # noqa

h = ortak.Hazir("electricity", 0)
train_model, *_ = ortak.repo()
d = pd.read_csv(WS / "sonuclar/hata-analizi-ek/xgb_8set_hp.csv")
e = d[(d.data__keyword == "electricity") & (d.hp == "random")].sort_values("mean_val_score", ascending=False)
# en iyi 3 + TPE bölgesindeki mcw=1 en iyi 2 (lr .04-.25, depth>=8)
sec = list(e.index[:3]) + list(e[(e.model__learning_rate.between(.04, .25)) & (e.model__max_depth >= 8)
                                 & (e.model__min_child_weight == 1)].index[:2])
out = []
for i in sec:
    r = e.loc[i]
    c = {k: (int(r[f"model__{k}"]) if k in ("max_depth", "min_child_weight") else float(r[f"model__{k}"]))
         for k in ("max_depth", "learning_rate", "gamma", "min_child_weight", "subsample", "colsample_bytree",
                   "colsample_bylevel", "reg_alpha", "reg_lambda")}
    c["transformed_target"] = bool(r["transformed_target"])
    c["n_estimators"] = 1000
    m = train_model(0, h.x_tr, h.y_tr, h.cat_ind, hpo_kos.config_kur(h, c), 0)
    v = h.skor(h.y_va, np.asarray(m.predict(h.x_va)).reshape(-1))
    out.append({"kaynak": f"grinsztajn_ham#{i}", "val_ham_csv": float(r["mean_val_score"]), "val_bizim": v,
                "fark": v - float(r["mean_val_score"]), **c})
    print(out[-1], flush=True)
meta = json.load(open(next(p for p in (WS / "runs").glob("*_h02-tpe_s0")
                           if json.load(open(p / "config.json")).get("kuyruk") == "tur1") / "meta.json"))
c = meta["secilen"]["electricity"]["config"]
m = train_model(0, h.x_tr, h.y_tr, h.cat_ind, hpo_kos.config_kur(h, c), 0)
v = h.skor(h.y_va, np.asarray(m.predict(h.x_va)).reshape(-1))
out.append({"kaynak": "h02-tpe_s0_secilen", "val_ham_csv": meta["secilen"]["electricity"]["val"], "val_bizim": v,
            "fark": v - meta["secilen"]["electricity"]["val"], **c})
print(out[-1], flush=True)
pd.DataFrame(out).to_csv(WS / "sonuclar/tahlil-tur1-ek/H02_elec_grinsztajn_yeniden.csv", index=False)
