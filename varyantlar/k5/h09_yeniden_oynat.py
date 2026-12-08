#!/usr/bin/env python
"""H09 n = 20 konfigürasyonlarının EĞİTİMSİZ geri kazanımı (k5-plan §5 adım 2, karar noktası 5; tahlil-tur3 Y9).

h09-tpe-cvobj koşumu (tur3) küçük-4 sette TPE amacını 5-kat CV ortalamasıyla besledi ama n = 20 seçimlerinin HP'sini kaydetmedi
(yalnız n = 50 seçimi meta.json 'secilen'de). Burada study, kayıtlı CV değerleriyle yeniden oynatılır:
  TPESampler(seed = 1000 + s); deneme 0–9 = hpo_kos.izdusum(L_s[i]) enqueue (cvobj_kos.py ile birebir);
  i = 0..49: t = study.ask(hpo_kos.optuna_uzay()); i < 10 → t.params == izdusum(L_s[i]) (assert);
  study.tell(t, float(cv_skorlari.csv 'ort'))  (h09 koşumunun kendi dosyası; 0–9 satırları rs-g-cs kopyası).
Kurtarılan konfigürasyon (i ≥ 10) = {**t.params, n_estimators: 1000} (max_depth, min_child_weight int) — cvobj_kos.py ile aynı.

Mekanik denetimler (hepsi raporlanır; biri tutmazsa dosya YAZILMAZ ve çıkış kodu 2):
  M1 deneme 0–9 ask == izdusum(L_s[i])  (20 set-seed × 10)
  M2 n = 50 seçiminin (metrics secilen_deneme__<set>@n50) yeniden oynatılan HP'si == meta.json secilen[set].config (20/20)
  M3 tur3 kayıtlarıyla tutarlılık: argmax_ilk(cv[:N]) == metrics secilen_deneme__<set>@n<N>, N ∈ {1,2,5,10,20,50} (120/120)
     ve metrics cv_secilen__<set>@n<N> == cv[seçilen] (repr; 120/120)
  M4 cv_skorlari.csv 0–49 tam; 'ort' sonlu (−1e9 dahil sonlu)
Kurtarılan n = 20 HP'lerinin val eşitliği (refit val == metrics val_score__<set>@n20, repr) EĞİTİM gerektirir; o denetim
k5_test_kos.py --dry-val ile (test=None) yapılır.
Test okunmaz; veri yüklenmez; model eğitilmez.

  python varyantlar/k5/h09_yeniden_oynat.py [--yaz]
Çıktı: varyantlar/k5/h09_kurtarma.json (salt-okunur): {seed: {set: {deneme: config}}} n ∈ {20, 50} seçimleri + denetimler.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(WS / "varyantlar" / "h02-hpo"))
sys.path.insert(0, str(WS / "varyantlar" / "ortak"))
CIKTI = HERE / "h09_kurtarma.json"
KUCUK4 = ["bank-marketing", "compas-two-years", "eye_movements", "cpu_act"]
NS = [1, 2, 5, 10, 20, 50]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yaz", action="store_true")
    a = p.parse_args()
    import optuna
    import hpo_kos  # noqa: E402  (izdusum, optuna_uzay, liste_oku — h09 ile aynı)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    H = json.loads((HERE / "k5_kosum_haritasi.json").read_text(encoding="utf-8"))["harita"]
    dist = hpo_kos.optuna_uzay()
    sonuc, den = {}, {"M1_enqueue": [0, 0], "M2_n50_meta": [0, 0], "M3_secim": [0, 0], "M3_cv_secilen": [0, 0], "M4_cv_tam": [0, 0]}
    for s in range(5):
        d = WS / "runs" / H["h09-tpe-cvobj"][str(s)]
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        assert meta["sampler"]["seed"] == 1000 + s
        L, _ = hpo_kos.liste_oku(WS / "varyantlar" / "h02-hpo" / f"liste_s{s}.json", 50)
        cvr = {}
        with open(d / "cv_skorlari.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cvr[(r["set"], int(r["deneme"]))] = r
        sonuc[str(s)] = {"run": d.name}
        for j in KUCUK4:
            tam = all((j, i) in cvr for i in range(50)) and all(np.isfinite(float(cvr[(j, i)]["ort"])) for i in range(50))
            den["M4_cv_tam"][0] += int(tam); den["M4_cv_tam"][1] += 1
            st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1000 + s))
            for i in range(10):
                st.enqueue_trial(hpo_kos.izdusum(L[i]))
            cfgs, cv = [], []
            for i in range(50):
                t = st.ask(dist)
                if i < 10:
                    ok = t.params == hpo_kos.izdusum(L[i])
                    den["M1_enqueue"][0] += int(ok); den["M1_enqueue"][1] += 1
                    c = L[i]
                else:
                    c = {**t.params, "n_estimators": 1000}
                    c["max_depth"] = int(c["max_depth"]); c["min_child_weight"] = int(c["min_child_weight"])
                deger = float(cvr[(j, i)]["ort"])
                st.tell(t, deger)
                cfgs.append(c); cv.append(deger)
            sec = {}
            for N in NS:
                i = int(np.argmax(np.asarray(cv[:N], dtype=np.float64)))
                sec[N] = i
                den["M3_secim"][0] += int(i == int(m[f"secilen_deneme__{j}@n{N}"])); den["M3_secim"][1] += 1
                den["M3_cv_secilen"][0] += int(repr(cv[i]) == repr(float(m[f"cv_secilen__{j}@n{N}"]))); den["M3_cv_secilen"][1] += 1
            i50 = int(m[f"secilen_deneme__{j}@n50"])
            mc = meta["secilen"][j]
            ok50 = mc["deneme"] == i50 and isinstance(mc["config"], dict) and all(
                (bool(mc["config"][k]) if k == "transformed_target" else mc["config"][k]) ==
                (bool(cfgs[i50][k]) if k == "transformed_target" else cfgs[i50][k]) for k in hpo_kos.UZAY_ANAHTAR)
            den["M2_n50_meta"][0] += int(ok50); den["M2_n50_meta"][1] += 1
            i20 = int(m[f"secilen_deneme__{j}@n20"])
            sonuc[str(s)][j] = {"n20": {"deneme": i20, "config": cfgs[i20], "kayitli_val": m[f"val_score__{j}@n20"],
                                        "cv": cv[i20], "kaynak": "L_s (i<10)" if i20 < 10 else "yeniden oynatma"},
                                "n50": {"deneme": i50, "config": cfgs[i50], "kayitli_val": m[f"val_score__{j}@n50"],
                                        "meta_esit": int(ok50)}}
    tamam = all(v[0] == v[1] for v in den.values())
    kurtarilan = sum(1 for s in sonuc for j in KUCUK4 if sonuc[s][j]["n20"]["deneme"] >= 10
                     and sonuc[s][j]["n20"]["deneme"] != sonuc[s][j]["n50"]["deneme"])
    out = {"_aciklama": "H09 küçük-4 n = 20 / n = 50 seçimlerinin eğitimsiz ask/tell yeniden oynatmayla kurtarılan HP'leri "
                        "(k5-plan §5 adım 2). Üretici: varyantlar/k5/h09_yeniden_oynat.py --yaz. Salt-okunur. Val eşitliği "
                        "k5_test_kos.py --dry-val ile sınandı (README).",
           "optuna": optuna.__version__, "denetim": {k: f"{v[0]}/{v[1]}" for k, v in den.items()}, "tamam": int(tamam),
           "kurtarilan_n20_kayitsiz": kurtarilan, "sure_sn": round(time.time() - t0, 1), "secim": sonuc}
    print(json.dumps({k: out[k] for k in ("optuna", "denetim", "tamam", "kurtarilan_n20_kayitsiz", "sure_sn")}, ensure_ascii=False))
    for s in sonuc:
        print(f"  s{s}: " + "  ".join(f"{j[:6]} n20={sonuc[s][j]['n20']['deneme']} n50={sonuc[s][j]['n50']['deneme']}" for j in KUCUK4))
    if not tamam:
        print("HATA: mekanik denetim tutmadı — dosya yazılmadı")
        return 2
    if a.yaz:
        if CIKTI.exists():
            os.chmod(CIKTI, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
        CIKTI.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        os.chmod(CIKTI, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        print(f"yazıldı {CIKTI} sha256 {hashlib.sha256(CIKTI.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
