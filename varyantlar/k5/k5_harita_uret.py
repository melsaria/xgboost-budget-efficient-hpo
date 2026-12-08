#!/usr/bin/env python
"""K5 koşum haritası üreticisi (k5-plan §2): kolların konfigürasyon/val kaynağı olan val koşumlarının AÇIK run-id eşlemesi.

Çıktı: varyantlar/k5/k5_kosum_haritasi.json (salt-okunur yazılır). K5 test köprüsü (k5_test_kos.py) yalnız bu dosyadan
çözer ve her çağrıda yeniden doğrular (config.json varyant/seed, .done rc=0, metrics_var).

Doğrulamalar (hepsi assert; biri tutmazsa dosya YAZILMAZ):
  D1 her run: runs/<id>/config.json varyant + seed eşit; .done rc = 0, metrics_var; metrics.json var.
  D2 tahlil-final kosum_secimi.csv (analiz; plan girdisi) ile birebir (orada bulunan her (kol, seed)).
  D3 kardeş haritaları ile birebir: ortak/kardes_haritasi_final.json, kardes_haritasi_tur3.json, tur1_kosum_haritasi.json,
     kardes_haritasi_tur2.json (ortak anahtarlar).
  D4 k5-plan.md §2 tablosunda yazılı run-id'ler (aşağıda PLAN_RUN) ile birebir.
  D5 k5_refit_listesi.csv 'config_kaynak' sütunundaki her run-id, o kolun beklenen kaynak varyantının haritadaki run'ı.
Test okunmaz; veri yüklenmez.

  python varyantlar/k5/k5_harita_uret.py [--yaz]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import stat
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CIKTI = HERE / "k5_kosum_haritasi.json"
S5 = [0, 1, 2, 3, 4]

# kosum_secimi.csv'deki kol adı → varyant adı
KS_KOL = {"F1": "h08-tpe-llm-n100", "F2": "rs-g-es-n100", "F3": "rs-g-cs-n100", "F4": "h11-kodlama"}
VARYANTLAR = ["baseline", "h08-tpe-llm-n100", "rs-g-es-n100", "rs-g-cs-n100", "h11-kodlama", "h08-tpe-llm", "tpe-cs",
              "h02-tpe", "rs-g", "rs-g-valsec", "h03-cvsec", "h01-es-lr005", "h05-probst", "h09-tpe-cvobj", "rs-g-cs",
              "rs-g-es", "h04-tpe-es", "h06-tpe-cs-top5", "rs-dar", "tpe-dar"]

# k5-plan.md §2 tablosunda açıkça yazılı run-id'ler (D4)
PLAN_RUN = {
    "baseline": ["20261006-111159_baseline_s0", "20261006-124541_baseline_s1", "20261006-143222_baseline_s2",
                 "20261006-160334_baseline_s3", "20261006-171751_baseline_s4"],
    "h08-tpe-llm-n100": ["20261007-100920_h08-tpe-llm-n100_s0", "20261007-112845_h08-tpe-llm-n100_s1",
                         "20261007-125705_h08-tpe-llm-n100_s2", "20261007-141510_h08-tpe-llm-n100_s3",
                         "20261007-154031_h08-tpe-llm-n100_s4"],
    "rs-g-es-n100": ["20261007-104051_rs-g-es-n100_s0", "20261007-120257_rs-g-es-n100_s1", "20261007-133133_rs-g-es-n100_s2",
                     "20261007-145740_rs-g-es-n100_s3", "20261007-160919_rs-g-es-n100_s4"],
    "rs-g-cs-n100": ["20261007-111306_rs-g-cs-n100_s0", "20261007-124024_rs-g-cs-n100_s1", "20261007-140100_rs-g-cs-n100_s2",
                     "20261007-152638_rs-g-cs-n100_s3", "20261007-163910_rs-g-cs-n100_s4"],
    "tpe-cs": ["20261006-101055_tpe-cs_s0", "20261006-111802_tpe-cs_s1", "20261006-130945_tpe-cs_s2",
               "20261006-143739_tpe-cs_s3", "20261006-160945_tpe-cs_s4"],
    "h02-tpe": ["20261005-234142_h02-tpe_s0", "20261006-003000_h02-tpe_s1", "20261006-012110_h02-tpe_s2",
                "20261006-023304_h02-tpe_s3", "20261006-023626_h02-tpe_s4"],
    "rs-g": ["20261005-234142_rs-g_s0", "20261006-003000_rs-g_s1", "20261006-012110_rs-g_s2", "20261006-020851_rs-g_s3",
             "20261006-020851_rs-g_s4"],
    "h01-es-lr005": ["20261006-000613_h01-es-lr005_s0", "20261006-005622_h01-es-lr005_s1", "20261006-014704_h01-es-lr005_s2",
                     "20261006-031106_h01-es-lr005_s3", "20261006-031128_h01-es-lr005_s4"],
    "h05-probst": ["20261006-111202_h05-probst_s0", "20261006-130411_h05-probst_s1", "20261006-143226_h05-probst_s2",
                   "20261006-160339_h05-probst_s3", "20261006-171756_h05-probst_s4"],
    "h09-tpe-cvobj": ["20261006-234807_h09-tpe-cvobj_s0", "20261007-013533_h09-tpe-cvobj_s1", "20261007-031535_h09-tpe-cvobj_s2",
                      "20261007-051012_h09-tpe-cvobj_s3", "20261007-065003_h09-tpe-cvobj_s4"],
    "h11-kodlama": ["20261007-104029_h11-kodlama_s0", "20261007-120239_h11-kodlama_s1", "20261007-133115_h11-kodlama_s2",
                    "20261007-145713_h11-kodlama_s3", "20261007-160902_h11-kodlama_s4"],
    "h04-tpe-es": ["20261006-105039_h04-tpe-es_s0", "20261006-120829_h04-tpe-es_s1", "20261006-135816_h04-tpe-es_s2",
                   "20261006-153420_h04-tpe-es_s3", "20261006-164943_h04-tpe-es_s4"],
}

# refit listesi kolu → config_kaynak sütununda beklenen kaynak varyant (D5)
KOL_KAYNAK = {"baseline (C)": "rs-g", "h08-tpe-llm-n100 (F1)": "h08-tpe-llm-n100", "rs-g-es-n100 (F2, M3)": "rs-g-es-n100",
              "rs-g-cs-n100 (F3)": "rs-g-cs-n100", "LLM-d1 (F1 deneme 1)": "h08-tpe-llm-n100", "tpe-cs": "h02-tpe",
              "h02-tpe (val-argmax)": "h02-tpe", "rs-g (val-argmax)": "rs-g", "rs-g-valsec": "rs-g", "h03-cvsec": "rs-g",
              "h01-es-lr005": "h01-es-lr005", "h05-probst": None, "h09-tpe-cvobj": None, "h11-ordinal": "h11-kodlama",
              "h11-hist_ohe": "h11-kodlama", "h11-yerel": "h11-kodlama", "h11-hist_ordinal": "h11-kodlama", "rs-g-cs": "rs-g",
              "rs-g-es": "rs-g-es", "h04-tpe-es": "h04-tpe-es", "h06-tpe-cs-top5": "h02-tpe", "rs-dar": "rs-dar",
              "tpe-dar": "tpe-dar"}


def jl(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def run_dogrula(rid: str, varyant: str, seed: int) -> dict:
    d = WS / "runs" / rid
    c = jl(d / "config.json")
    j = jl(d / ".done")
    assert c.get("varyant") == varyant and str(c.get("seed")) == str(seed), f"D1 {rid}: {c.get('varyant')}/s{c.get('seed')}"
    assert j.get("rc") == 0 and j.get("metrics_var") and (d / "metrics.json").exists(), f"D1 {rid}: rc={j.get('rc')}"
    return {"run": rid, "kuyruk": c.get("kuyruk"), "rc": 0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yaz", action="store_true")
    a = p.parse_args()
    H = {v: {} for v in VARYANTLAR}
    # kaynak 1: tahlil-final kosum_secimi.csv (analiz'nin K5 planına girdi olan seçim)
    ks = list(csv.DictReader(open(WS / "sonuclar" / "tahlil-final-ek" / "kosum_secimi.csv", encoding="utf-8")))
    for r in ks:
        v = KS_KOL.get(r["kol"], r["kol"])
        if v in H:
            H[v][str(int(r["seed"]))] = r["run"]
    # kaynak 2: kardeş haritaları (eksik olanı tamamlar; ortak olanı eşitlik ister)
    haritalar = {"kardes_haritasi_final.json": jl(WS / "varyantlar/ortak/kardes_haritasi_final.json")["harita"],
                 "kardes_haritasi_tur3.json": jl(WS / "varyantlar/ortak/kardes_haritasi_tur3.json")["harita"],
                 "tur1_kosum_haritasi.json": jl(WS / "varyantlar/ortak/tur1_kosum_haritasi.json")["harita"],
                 "kardes_haritasi_tur2.json": jl(WS / "varyantlar/ortak/kardes_haritasi_tur2.json")["harita"]}
    d3 = 0
    for ad, hm in haritalar.items():
        for v, ss in hm.items():
            if v not in H:
                continue
            if ad == "tur1_kosum_haritasi.json" and v == "baseline":
                continue  # tur-1 baseline ≠ K5 C kaynağı (plan §2: final haritasının tur-2 baseline'ı)
            for s, rid in ss.items():
                if s in H[v]:
                    assert H[v][s] == rid, f"D3 {ad} {v} s{s}: {rid} ≠ {H[v][s]}"
                    d3 += 1
                else:
                    H[v][s] = rid
    # D4 plan run-id'leri
    d4 = 0
    for v, ids in PLAN_RUN.items():
        for s, rid in enumerate(ids):
            assert H[v].get(str(s)) == rid, f"D4 plan {v} s{s}: {rid} ≠ {H[v].get(str(s))}"
            d4 += 1
    # D1
    kayit = {}
    for v in VARYANTLAR:
        assert sorted(H[v]) == [str(s) for s in S5], f"{v}: seed eksik {sorted(H[v])}"
        for s in S5:
            kayit.setdefault(v, {})[str(s)] = run_dogrula(H[v][str(s)], v, s)
    # D5 refit listesi config_kaynak
    d5 = 0
    for r in csv.DictReader(open(WS / "sonuclar" / "tahlil-final-ek" / "k5_refit_listesi.csv", encoding="utf-8")):
        bek = KOL_KAYNAK[r["kol"]]
        m = re.match(r"(\d{8}-\d{6}_[^ ]+_s\d)", r["config_kaynak"])
        if r["kol"] == "h09-tpe-cvobj":
            if m:
                assert m.group(1) in (H["h02-tpe"][r["seed"]], H["h09-tpe-cvobj"][r["seed"]]), f"D5 {r}"
                d5 += 1
            continue
        if bek is None:
            assert m is None, f"D5 {r['kol']}: run beklenmiyordu"
            continue
        assert m and m.group(1) == H[bek][r["seed"]], f"D5 {r['kol']} s{r['seed']}: {r['config_kaynak']} ≠ {H[bek][r['seed']]}"
        d5 += 1
    out = {"_aciklama": "K5 test köprüsü (varyantlar/k5/k5_test_kos.py) için konfigürasyon / kayıtlı-val kaynağı val koşumlarının "
                        "AÇIK run-id eşlemesi (k5-plan §2). Üretici: varyantlar/k5/k5_harita_uret.py --yaz. Salt-okunur. "
                        "Köprü her çağrıda D1'i yeniden doğrular.",
           "dogrulama": {"D1_run_config_done": sum(len(x) for x in kayit.values()),
                         "D2_kosum_secimi_csv": len([r for r in ks if KS_KOL.get(r["kol"], r["kol"]) in H]),
                         "D3_kardes_haritalari_esit": d3, "D4_plan_run_id_esit": d4, "D5_refit_listesi_kaynak_esit": d5},
           "harita": {v: {s: kayit[v][s]["run"] for s in sorted(kayit[v])} for v in VARYANTLAR},
           "kaynak_kuyruk": {v: {s: kayit[v][s]["kuyruk"] for s in sorted(kayit[v])} for v in VARYANTLAR}}
    print(json.dumps(out["dogrulama"], ensure_ascii=False))
    if a.yaz:
        if CIKTI.exists():
            os.chmod(CIKTI, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
        CIKTI.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        os.chmod(CIKTI, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        print(f"yazıldı {CIKTI} sha256 {hashlib.sha256(CIKTI.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
