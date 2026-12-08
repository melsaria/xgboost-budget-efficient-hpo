#!/usr/bin/env python
"""kardes_haritasi_final.json üreticisi — final turu (F1–F5) ebeveynlerinin açık (varyant, seed) → run_id eşlemesi.

Kapsam (tahlil-tur3 §7 final kol listesi; H11 kartı "Ebeveyn varyant" satırı):
  h08-tpe-llm  s0–4 → tur3            (F1 h08-tpe-llm-n100'ün n ≤ 50 öneki: trials 0–49, CV 0–49)
  rs-g-es      s0–4 → tur2-v2/tur2-v3 (F2 rs-g-es-n100'ün n ≤ 50 öneki: ES trials 0–49, iç-içe CV 0–49)
  rs-g-cs      s0–4 → tur2-v2/tur2-v3 (F3 rs-g-cs-n100'ün n ≤ 50 seçimleri + CV 0–9)
  baseline     s0–4 → tur2-v2/tur2-v3 (G vs C paydası; H11 h11-c-ordinal referansı)
  h05-probst   s0–4 → tur2-v2/tur2-v3 (F5 h05-abl-t3'ün ebeveyni)
Final içi kardeşler (F1 → H11 h11-kodlama) haritada YOK: aynı kuyrukta, sırada önce (ortak.kardes_bekle).

Doğrulama (tur-2/tur-3 üreticileriyle aynı kod kuralı): her girdi config varyant/seed eşit, kuyruk ∈ kaynak, .done rc=0,
metrics_var, metrics.json var; kaynak kuyruklarda (varyant, seed) başına tek rc=0 koşum; eşleme tahlil-tur2/tahlil-tur3
kosum_secimi.csv'ye birebir eşit (h08: tahlil-tur3; diğerleri: tahlil-tur2) ve tur-3 haritasıyla (rs-g-cs, baseline) tutarlı.
'tur2' (bellekle ölen ilk kuyruk) kaynak DEĞİL: kanonik s0 koşumları tur2-v2'dedir (tahlil-tur2 kosum_secimi).

  python varyantlar/ortak/kardes_haritasi_final_uret.py [--yaz]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
KAYNAK = ["tur2-v2", "tur2-v3", "tur3"]
KAPSAM = ["final", "final-duman", "final-onucus"]
KOLLAR = {"h08-tpe-llm": "tahlil-tur3-ek", "rs-g-es": "tahlil-tur2-ek", "rs-g-cs": "tahlil-tur2-ek",
          "baseline": "tahlil-tur2-ek", "h05-probst": "tahlil-tur2-ek"}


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
        if int(s) > 4:  # taze seed'ler (5–9) final eşlemesine girmez
            continue
        if s in harita.setdefault(v, {}):
            raise SystemExit(f"HATA: {v} s{s} için iki rc=0 koşum: {harita[v][s]} {d.name}")
        harita[v][s] = d.name
    for v in KOLLAR:
        assert sorted(harita.get(v, {})) == [str(i) for i in range(5)], f"{v}: seed kümesi {sorted(harita.get(v, {}))} ≠ 0–4"
    for v, ek in KOLLAR.items():
        ks = {}
        with open(WS / "sonuclar" / ek / "kosum_secimi.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["kol"] == v:
                    ks[r["seed"]] = r["run"]
        assert ks == harita[v], f"{v}: harita {ek}/kosum_secimi.csv'ye eşit değil: {harita[v]} ≠ {ks}"
    t3 = json.loads((Path(__file__).resolve().parent / "kardes_haritasi_tur3.json").read_text(encoding="utf-8"))["harita"]
    for v in ("rs-g-cs", "baseline"):
        assert t3[v] == harita[v], f"{v}: tur-3 haritasıyla çelişki"
    return harita, gecersiz


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yaz", action="store_true")
    a = p.parse_args()
    harita, gecersiz = uret()
    out = {"_aciklama": "final turu ebeveyn haritası (tahlil-tur3 §7 F1–F5; H11 kartı): h08-tpe-llm (tur3), rs-g-es, rs-g-cs, "
                        "baseline, h05-probst (tur2-v2/tur2-v3) s0–4; tahlil-tur2/tur3 kosum_secimi.csv ile birebir. "
                        "varyantlar/final-n100/n100_ortak.harita() açık eşlemeyle çözer ve her çağrıda yeniden doğrular "
                        "(kuyruk adından bağımsız); kapsam_kuyruklar bilgi amaçlıdır. Final içi kardeş (F1 → H11) haritada yok. "
                        "Üretici: varyantlar/ortak/kardes_haritasi_final_uret.py.",
           "kaynak_kuyruklar": KAYNAK, "kapsam_kuyruklar": KAPSAM, "dislanan_kaynak_kosumlar": gecersiz, "harita": harita}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.yaz:
        yol = Path(__file__).resolve().parent / "kardes_haritasi_final.json"
        if yol.exists():
            eski = json.loads(yol.read_text(encoding="utf-8"))
            if eski.get("harita") != harita:
                raise SystemExit(f"HATA: {yol} var ve eşleme farklı — final haritası değiştirilmez")
        yol.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"yazıldı: {yol}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
