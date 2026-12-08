#!/usr/bin/env python
"""Aşama bütçe kapısı (SIRALAMA §3 / H04 "Bütçe" satırı) — kuyruk satırı olarak, aşamanın SON satırı.

Aynı kuyruk + aynı aşamadaki diğer satırların hepsi damgalanana (.done) kadar bekler (sırada kendinden önce oldukları
için hepsi başlamıştır; kilitlenme yok). Sonra aşama duvar süresini ölçer: min(config.baslangic) → max(.done.bitis).
Kalan aşamaların izdüşümü = duvar × --carpan (SIRALAMA §3: 3.6 = aşama 2 + 3). İzdüşüm > --esik-sa ise rc=3 ile çıkar:
kuyruk.py aşama kapısı (beklenti_kontrol 'mekanik: rc≠0') İHLAL verir ve sonraki aşama başlamaz → yazar kullanıcıya
"rs-g-es kolunu final tura erteleme" seçeneğini sunar (H04 Bütçe). metrics.json her durumda yazılır (val metriği yok:
kapının bilimsel kurallarına ve kollar_farkli'ya girmez).

  python varyantlar/ortak/butce_kapisi.py --carpan 3.6 --esik-sa 6.5 --out {RUN_DIR}/metrics.json

tur 3 (SIRALAMA §4: "aşama-1 duvarı × 5 > 12.0 sa → DUR"): --toplam-carpan 5 --esik-sa 12.0 → TOPLAM izdüşüm = duvar × 5
eşiğe karşı sınanır (kalan = toplam − duvar). --toplam-carpan verilmezse davranış tur 2 ile aynıdır (kalan = duvar × --carpan).
  python varyantlar/ortak/butce_kapisi.py --toplam-carpan 5 --esik-sa 12.0 --out {RUN_DIR}/metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--carpan", type=float, default=3.6)
    p.add_argument("--esik-sa", type=float, default=6.5)
    p.add_argument("--toplam-carpan", type=float, default=None,
                   help="(tur 3) toplam izdüşüm = duvar × bu çarpan, eşikle karşılaştırılan TOPLAM'dır")
    p.add_argument("--bekle-sn", type=float, default=4 * 3600)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out).resolve()
    rd = out.parent
    ben = ortak.run_dir_bilgi(rd)
    kuyruk, asama = ben.get("kuyruk"), int(ben.get("asama", 3))
    jsonl = ortak.WS / "kuyruk" / f"{kuyruk}.jsonl"
    satirlar = [json.loads(x) for x in jsonl.read_text(encoding="utf-8").splitlines() if x.strip()] if jsonl.exists() else []
    beklenen = sum(1 for j in satirlar if int(j.get("asama", 3)) == asama and j.get("varyant") != ben.get("varyant"))
    t0 = time.time()
    while True:
        diger = []
        for d in ortak.WS.joinpath("runs").iterdir():
            c = ortak.run_dir_bilgi(d) if d.is_dir() and d != rd else {}
            if c.get("kuyruk") == kuyruk and int(c.get("asama", 3)) == asama and c.get("varyant") != ben.get("varyant"):
                diger.append(d)
        bitti = [d for d in diger if (d / ".done").exists()]
        if len(bitti) >= beklenen and len(diger) >= beklenen:
            break
        if time.time() - t0 > a.bekle_sn:
            raise SystemExit(f"HATA: {a.bekle_sn:.0f}s içinde aşama {asama} bitmedi ({len(bitti)}/{beklenen})")
        ortak.progress_yaz(rd, {"adim": len(bitti), "toplam": beklenen, "val_score": 1.0, "bekleniyor": f"aşama {asama}"})
        time.sleep(15)
    bas = min(datetime.fromisoformat(ortak.run_dir_bilgi(d)["baslangic"]) for d in bitti)
    son = max(datetime.fromisoformat(json.loads((d / ".done").read_text())["bitis"]) for d in bitti)
    duvar_sa = (son - bas).total_seconds() / 3600
    if a.toplam_carpan is None:
        izd = duvar_sa * a.carpan
        toplam, sinanan, carpan = duvar_sa + izd, izd, a.carpan
    else:
        toplam = duvar_sa * a.toplam_carpan
        izd, sinanan, carpan = toplam - duvar_sa, toplam, a.toplam_carpan
    sure = {ortak.run_dir_bilgi(d)["varyant"]: json.loads((d / ".done").read_text()).get("sure_sn") for d in bitti}
    m = {"butce_asama": asama, "butce_asama_duvar_sa": round(duvar_sa, 3), "butce_carpan": carpan,
         "butce_sinanan": "toplam" if a.toplam_carpan is not None else "kalan",
         "butce_kalan_izdusum_sa": round(izd, 3), "butce_toplam_izdusum_sa": round(toplam, 3),
         "butce_esik_sa": a.esik_sa, "butce_gecti": int(sinanan <= a.esik_sa), "butce_kosum_n": len(bitti),
         "kosum_sure_sn": sure, "egitim_sure_sn": 0.0, "cihaz": ortak.cihaz(), "alt_grup": f"kuyruk {kuyruk} aşama {asama}"}
    ortak.json_yaz(out, m)
    print(f"[butce] aşama {asama} duvar {duvar_sa:.2f} sa × {carpan} = {m['butce_sinanan']} izdüşüm {sinanan:.2f} sa "
          f"(eşik {a.esik_sa}) → {'GEÇTİ' if sinanan <= a.esik_sa else 'DUR'}; koşum süreleri {sure}", flush=True)
    return 0 if sinanan <= a.esik_sa else 3


if __name__ == "__main__":
    sys.exit(main())
