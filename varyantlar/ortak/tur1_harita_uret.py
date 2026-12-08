#!/usr/bin/env python
"""tur1_kosum_haritasi.json üreticisi — tur 1 (tur1 + tur1-v2 kuyrukları) koşumlarının açık run-id eşlemesi.

Tur 2'nin eğitimsiz türetme kolları (rs-g-cs, tpe-cs) ve oran anahtarları (sure_orani_*) ebeveyn koşumlarını
kardes_bul ile değil (kuyruk adına bağlı) bu dosyadan çözer. Kart H04'te yazılı run-id'lerle eşitlik assert edilir.
Yalnız rc=0 + metrics.json'u olan, seed 0–4 koşumlar. Bir (varyant, seed) için birden fazla aday → HATA.
"""
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
KUYRUKLAR = ("tur1", "tur1-v2")
VARYANTLAR = ("baseline", "h01-es-lr005", "rs-g", "h02-tpe", "rs-g-valsec", "h03-cvsec")
KART_H04 = {  # hipotezler/H04.md "Ebeveyn varyant" satırı
    "h02-tpe": ["20261005-234142_h02-tpe_s0", "20261006-003000_h02-tpe_s1", "20261006-012110_h02-tpe_s2",
                "20261006-023304_h02-tpe_s3", "20261006-023626_h02-tpe_s4"],
    "rs-g": ["20261005-234142_rs-g_s0", "20261006-003000_rs-g_s1", "20261006-012110_rs-g_s2",
             "20261006-020851_rs-g_s3", "20261006-020851_rs-g_s4"],
    "h03-cvsec": ["20261006-000637_h03-cvsec_s0", "20261006-005647_h03-cvsec_s1", "20261006-014728_h03-cvsec_s2",
                  "20261006-031153_h03-cvsec_s3", "20261006-031813_h03-cvsec_s4"],
}


def main():
    harita = {v: {} for v in VARYANTLAR}
    for d in sorted((WS / "runs").iterdir()):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        c = json.loads(c.read_text()); j = json.loads(dn.read_text())
        if c.get("kuyruk") not in KUYRUKLAR or c.get("varyant") not in VARYANTLAR or j.get("rc") != 0:
            continue
        s = str(c["seed"])
        if int(s) > 4 or not (d / "metrics.json").exists():
            continue
        if s in harita[c["varyant"]]:
            raise SystemExit(f"HATA: {c['varyant']} s{s} için iki koşum: {harita[c['varyant']][s]} {d.name}")
        harita[c["varyant"]][s] = d.name
    for v, ids in KART_H04.items():
        assert [harita[v][str(s)] for s in range(5)] == ids, f"{v}: harita {harita[v]} ≠ kart {ids}"
    for v in VARYANTLAR:
        assert sorted(harita[v]) == [str(s) for s in range(5)], f"{v}: eksik seed {harita[v]}"
    out = {"_aciklama": "Tur 1 koşum haritası (kuyruklar tur1 + tur1-v2, rc=0, seed 0–4); varyantlar/ortak/tur1_harita_uret.py "
                        "ile üretildi; H04 kartının listelediği run-id'lerle eşitlik assert edildi. Salt-okunur.",
           "kuyruklar": list(KUYRUKLAR), "harita": harita}
    yol = Path(__file__).resolve().parent / "tur1_kosum_haritasi.json"
    yol.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(harita, indent=1)); print(f"yazıldı: {yol}")


if __name__ == "__main__":
    sys.exit(main())
