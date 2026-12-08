#!/usr/bin/env python
"""kardes_haritasi_tur3.json üreticisi — tur 3 (H07/H08/H09) ebeveynlerinin açık (varyant, seed) → run_id eşlemesi
(SIRALAMA §4 tablosu; tahlil-tur2 kosum_secimi.csv ile birebir).

Kapsam: rs-g-cs, tpe-cs, baseline × s0–4; kaynak kuyruklar tur2-v2 + tur2-v3. Tur 3 içi kardeşler (rs-dar → tpe-dar)
haritada YOK (aynı kuyrukta, sırada önce). Tur-1 kaynakları ortak/tur1_kosum_haritasi.json'dan.

Doğrulama (kod; tur-2 üreticisiyle aynı): her girdi config varyant/seed eşit, kuyruk ∈ kaynak, .done rc=0, metrics_var,
metrics.json var; kaynak kuyruklarda (varyant, seed) başına tek rc=0 koşum; eşleme SIRALAMA §4 tablosuna ve
sonuclar/tahlil-tur2-ek/kosum_secimi.csv'ye birebir eşit.

  python varyantlar/ortak/kardes_haritasi_tur3_uret.py [--yaz]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
KAYNAK = ["tur2-v2", "tur2-v3"]
KAPSAM = ["tur3", "tur3-duman", "tur3-onucus"]
KOLLAR = ["rs-g-cs", "tpe-cs", "baseline"]
SIRALAMA4 = {  # hipotezler/SIRALAMA.md §4 tablosu (birebir)
    "rs-g-cs": ["20261006-100850_rs-g-cs_s0", "20261006-111513_rs-g-cs_s1", "20261006-130653_rs-g-cs_s2",
                "20261006-143502_rs-g-cs_s3", "20261006-160645_rs-g-cs_s4"],
    "tpe-cs": ["20261006-101055_tpe-cs_s0", "20261006-111802_tpe-cs_s1", "20261006-130945_tpe-cs_s2",
               "20261006-143739_tpe-cs_s3", "20261006-160945_tpe-cs_s4"],
    "baseline": ["20261006-111159_baseline_s0", "20261006-124541_baseline_s1", "20261006-143222_baseline_s2",
                 "20261006-160334_baseline_s3", "20261006-171751_baseline_s4"],
}


def uret():
    harita, gecersiz = {}, []
    for d in sorted((WS / "runs").iterdir()):
        cf, df = d / "config.json", d / ".done"
        if not (d.is_dir() and cf.exists()):
            continue
        c = json.loads(cf.read_text(encoding="utf-8"))
        if c.get("kuyruk") not in KAYNAK or c.get("varyant") not in KOLLAR:
            continue
        j = json.loads(df.read_text(encoding="utf-8")) if df.exists() else {}
        if j.get("rc") != 0 or not j.get("metrics_var") or not (d / "metrics.json").exists():
            gecersiz.append(f"{d.name} rc={j.get('rc')}")
            continue
        v, s = c["varyant"], str(c["seed"])
        assert d.name == c["run_id"], d.name
        if s in harita.setdefault(v, {}):
            raise SystemExit(f"HATA: {v} s{s} için iki rc=0 koşum: {harita[v][s]} {d.name}")
        harita[v][s] = d.name
    bek = {v: {str(i): r for i, r in enumerate(L)} for v, L in SIRALAMA4.items()}
    assert harita == bek, f"harita SIRALAMA §4 tablosuna eşit değil:\n{harita}\n≠\n{bek}"
    ks = {}
    with open(WS / "sonuclar" / "tahlil-tur2-ek" / "kosum_secimi.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kol"] in KOLLAR:
                ks.setdefault(r["kol"], {})[r["seed"]] = r["run"]
    assert ks == bek, f"harita tahlil-tur2 kosum_secimi.csv'ye eşit değil: {ks}"
    return harita, gecersiz


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yaz", action="store_true")
    a = p.parse_args()
    harita, gecersiz = uret()
    out = {"_aciklama": "tur 3 ebeveyn haritası (SIRALAMA §4; tahlil-tur2 kosum_secimi.csv ile birebir): tur2-v2/tur2-v3'te "
                        "rc=0 bitmiş rs-g-cs, tpe-cs, baseline s0–4. ortak.harita_bul yalnız kapsam_kuyruklar'dan "
                        "çağrıldığında etkili; yeniden başlatmada (tur3-v2 …) kapsam genişletilir, eşleme değişmez. "
                        "Üretici: varyantlar/ortak/kardes_haritasi_tur3_uret.py.",
           "kaynak_kuyruklar": KAYNAK, "kapsam_kuyruklar": KAPSAM, "dislanan_kaynak_kosumlar": gecersiz, "harita": harita}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.yaz:
        yol = Path(__file__).resolve().parent / "kardes_haritasi_tur3.json"
        yol.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"yazıldı: {yol}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
