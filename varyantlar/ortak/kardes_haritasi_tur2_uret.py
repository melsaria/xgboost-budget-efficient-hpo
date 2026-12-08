#!/usr/bin/env python
"""kardes_haritasi_tur2.json üreticisi — tur2-v2'de rc=0 bitmiş koşumların açık (varyant, seed) → run_id eşlemesi.

Neden: ortak.kardes_bul kardeşi config.json 'kuyruk' alanıyla arar; tur2-v3 yeniden kurulan kuyrukta tur2-v2'de bitmiş
ebeveynler (ör. tpe-cs s1 → h06 s1) bulunamaz. Harita yalnız 'kapsam_kuyruklar' içindeki kuyruklardan çağrıldığında
etkilidir (ortak.harita_bul); tur 1 ve tur2-v2 davranışı değişmez.

Doğrulama (kod): her girdi config varyant/seed eşit, kuyruk == tur2-v2, .done rc=0, metrics_var, metrics.json var;
(varyant, seed) başına tek koşum; küme listesine (s0: 7 kol + butce-kapisi; s1: rs-g-cs, tpe-cs, rs-g-es,
h04-tpe-es, baseline) birebir eşit. Geçersiz (rc=96) tur2 / tur2-v2 koşumları kapsanmaz.

  python varyantlar/ortak/kardes_haritasi_tur2_uret.py [--yaz]
"""
import argparse
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
KAYNAK = ["tur2-v2"]
KAPSAM = ["tur2-v3", "tur2-v3-duman"]
BEKLENEN = {"0": {"rs-g-cs", "tpe-cs", "rs-g-es", "h04-tpe-es", "baseline", "h05-probst", "h06-tpe-cs-top5", "butce-kapisi"},
            "1": {"rs-g-cs", "tpe-cs", "rs-g-es", "h04-tpe-es", "baseline"}}


def uret():
    harita, gecersiz = {}, []
    for d in sorted((WS / "runs").iterdir()):
        cf, df = d / "config.json", d / ".done"
        if not (d.is_dir() and cf.exists()):
            continue
        c = json.loads(cf.read_text(encoding="utf-8"))
        if c.get("kuyruk") not in KAYNAK:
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
    kume = {}
    for v, ss in harita.items():
        for s in ss:
            kume.setdefault(s, set()).add(v)
    assert kume == BEKLENEN, f"harita kümesi yazar listesine eşit değil: {kume} ≠ {BEKLENEN}"
    return harita, gecersiz


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yaz", action="store_true")
    a = p.parse_args()
    harita, gecersiz = uret()
    out = {"_aciklama": "tur2-v3 kardeş/ebeveyn haritası: tur2-v2'de rc=0 bitmiş koşumlar, yeniden koşulmadan kullanılır "
                        "(ortak.harita_bul; yalnız kapsam_kuyruklar'dan çağrıldığında etkili). Üretici: "
                        "varyantlar/ortak/kardes_haritasi_tur2_uret.py. h05-probst s0 8 setlidir (Bike dahil; 7-set alt "
                        "kümesi geçerli, val_Gw7 tahlilde h05-probst/gw7_turet.py ile türetilir).",
           "kaynak_kuyruklar": KAYNAK, "kapsam_kuyruklar": KAPSAM, "dislanan_kaynak_kosumlar": gecersiz, "harita": harita}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.yaz:
        yol = Path(__file__).resolve().parent / "kardes_haritasi_tur2.json"
        yol.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"yazıldı: {yol}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
