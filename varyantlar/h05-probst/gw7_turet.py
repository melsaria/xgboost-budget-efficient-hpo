#!/usr/bin/env python
"""gw7_turet.py — H05 7-set (Bike hariç) eşleştirilmiş anahtarlarını herhangi bir koşumun metrics.json'undaki
val_score__<set> değerlerinden YENİDEN KOŞMADAN türetir (tahlil aracı; koşum üretmez, test okumaz).

  val_Gw7            = (1/7)·Σ_{j≠Bike} val_score__j / g_j      (ortak.ozet7; val_Gw tanımının Bike terimi çıkarılmış hâli)
  val_score_ort_reg7 = ort(val_score__cpu_act, val_score__house_sales)
  val_score_ort_clf  = 5 clf ortalaması (Bike reg olduğu için 8-set tanımıyla aynı; kontrol edilir)

Kontroller (assert): koşum rc=0; 7 setin val_score__* anahtarları var; 8-set koşumda yeniden hesaplanan val_Gw ve
val_score_ort_clf yazılı değerle == ; koşum zaten val_Gw7 yazmışsa (tur2-v3 h05 7-set) türetilen == yazılan (bit-bit).

  python varyantlar/h05-probst/gw7_turet.py RUN_ID [RUN_ID ...]
  python varyantlar/h05-probst/gw7_turet.py --varyant baseline --varyant h05-probst [--kuyruk tur2-v2 --kuyruk tur2-v3] [--csv yol]
H05 G (7 set, eşleştirilmiş): G_s = val_Gw7(h05-probst, s) − val_Gw7(baseline, s); s0 için h05 = tur2-v2 8-set koşumu
(20261006-111202_h05-probst_s0), alt kümesi bu araçla; s1–4 için tur2-v3 7-set koşumlarının yazdığı val_Gw7.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
import ortak  # noqa: E402


def turet(d: Path) -> dict:
    c = json.loads((d / "config.json").read_text(encoding="utf-8"))
    j = json.loads((d / ".done").read_text(encoding="utf-8"))
    assert j.get("rc") == 0 and j.get("metrics_var"), f"{d.name}: rc={j.get('rc')}"
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    skor = {s: float(m[f"val_score__{s}"]) for s in ortak.SETLER if f"val_score__{s}" in m}
    eksik = [s for s in ortak.SET7_BIKESIZ if s not in skor]
    assert not eksik, f"{d.name}: 7-set eksik {eksik}"
    o7 = ortak.ozet7(skor)
    oc = ortak.ozet_ort({s: skor[s] for s in ortak.SET7_BIKESIZ})["val_score_ort_clf"]
    kontrol = []
    if "val_score_ort_clf" in m:
        assert oc == m["val_score_ort_clf"], f"{d.name}: clf ort {oc} ≠ yazılı {m['val_score_ort_clf']}"
        kontrol.append("clf==")
    if set(skor) == set(ortak.SETLER) and "val_Gw" in m:
        k, g8 = ortak.val_gw(skor)
        assert k == "val_Gw" and g8 == m["val_Gw"], f"{d.name}: val_Gw {g8} ≠ yazılı {m['val_Gw']}"
        kontrol.append("Gw8==")
    if "val_Gw7" in m:
        assert o7["val_Gw7"] == m["val_Gw7"] and o7["val_score_ort_reg7"] == m["val_score_ort_reg7"], \
            f"{d.name}: türetilen {o7} ≠ yazılı ({m['val_Gw7']}, {m['val_score_ort_reg7']})"
        kontrol.append("Gw7==yazili")
    return {"run_id": d.name, "varyant": c["varyant"], "seed": str(c["seed"]), "kuyruk": c.get("kuyruk"),
            "n_set_kosum": len(skor), "val_score_ort_clf": oc, **o7, "kontrol": "+".join(kontrol)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_id", nargs="*")
    p.add_argument("--varyant", action="append", default=[])
    p.add_argument("--kuyruk", action="append", default=[])
    p.add_argument("--csv", default=None)
    a = p.parse_args()
    runs = ortak.WS / "runs"
    dirs = [runs / r for r in a.run_id]
    if a.varyant:
        for d in sorted(runs.iterdir()):
            c = ortak.run_dir_bilgi(d) if d.is_dir() else {}
            dn = d / ".done"
            if (c.get("varyant") in a.varyant and (not a.kuyruk or c.get("kuyruk") in a.kuyruk) and dn.exists()
                    and json.loads(dn.read_text(encoding="utf-8")).get("rc") == 0):
                dirs.append(d)
    rows = [turet(d) for d in dirs]
    for r in rows:
        print(f"{r['run_id']:40s} {r['kuyruk'] or '-':10s} n_set={r['n_set_kosum']} clf={r['val_score_ort_clf']:.6f} "
              f"reg7={r['val_score_ort_reg7']:.6f} Gw7={r['val_Gw7']:.6f} [{r['kontrol']}]")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f"yazıldı: {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
