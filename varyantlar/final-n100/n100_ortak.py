"""varyantlar/final-n100/n100_ortak.py — final turu n = 100 kollarının (F1–F3) ortak yardımcıları.

* harita(varyant, seed): ortak/kardes_haritasi_final.json'dan AÇIK ebeveyn eşlemesi; her çağrıda yeniden doğrular
  (config varyant/seed eşit, kuyruk ∈ kaynak_kuyruklar, .done rc=0, metrics_var). Kuyruk adından bağımsız.
* NS100 = {1, 2, 5, 10, 20, 50, 100}; AUBC iki ızgarada: val_AUBC_cs (1..50; tur 2–3 ile sürekli) ve val_AUBC_cs100 (1..100).
* n50_esit(son, ebeveyn_metrics, setler): n ≤ 50 seçim + val'leri ebeveyn koşumunun metrics.json'ıyla repr eşit mi
  (öneki yeniden kullanmanın mekanik sınaması).
* rss_mb(): süreç tepe RSS (ru_maxrss, MB) — kapı kuralı rss_maks_mb ≤ 2000.
Test yüklenmez (ortak.Hazir assert); test_ anahtarı yazılmaz.
"""
from __future__ import annotations

import json
import resource
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sys  # noqa: E402

sys.path.insert(0, str(HERE.parent / "h04-es-hpo"))
sys.path.insert(0, str(HERE.parent / "ortak"))
import cs_ortak as co  # noqa: E402
from cs_ortak import ortak, hpo_kos  # noqa: E402

HARITA = HERE.parent / "ortak" / "kardes_haritasi_final.json"
NS100 = [1, 2, 5, 10, 20, 50, 100]


def harita(varyant: str, seed: int) -> Path:
    h = json.loads(HARITA.read_text(encoding="utf-8"))
    rid = h["harita"][varyant][str(seed)]
    d = ortak.WS / "runs" / rid
    c = ortak.run_dir_bilgi(d)
    j = json.loads((d / ".done").read_text(encoding="utf-8")) if (d / ".done").exists() else {}
    if not (c.get("varyant") == varyant and str(c.get("seed")) == str(seed) and c.get("kuyruk") in h["kaynak_kuyruklar"]
            and j.get("rc") == 0 and j.get("metrics_var") and (d / "metrics.json").exists()):
        raise SystemExit(f"HATA: final haritası {varyant} s{seed} → {rid} geçersiz")
    return d


def metrics(d: Path) -> dict:
    return json.loads((d / "metrics.json").read_text(encoding="utf-8"))


def ns_kur(n: int, cvn: int, kucuk: list) -> list:
    ns = [N for N in NS100 if N <= n and (N <= cvn or not kucuk)]
    if n not in ns and (cvn == n or not kucuk):
        ns.append(n)
    return sorted(set(ns))


def aubc_ekle(son: dict, setler, ns):
    """val_AUBC_cs (ızgara 1..50, 8 set) ve val_AUBC_cs100 (1..100, 8 set); kısmi durumda *_kismi."""
    son.pop("val_AUBC_cs", None)
    son.pop("val_AUBC_cs_kismi", None)
    tam8 = set(setler) == set(ortak.SETLER)
    k = "val_Gw_cs" if tam8 else "val_Gw_cs_altkume"  # cs_metrikler adlandırması
    g50 = [son[f"{k}@n{N}"] for N in co.NS_CS if N in ns]
    son["val_AUBC_cs" if (tam8 and len(g50) == len(co.NS_CS)) else "val_AUBC_cs_kismi"] = float(np.mean(g50))
    if 100 in ns:
        son["val_AUBC_cs100" if tam8 else "val_AUBC_cs100_kismi"] = float(np.mean([son[f"{k}@n{N}"] for N in NS100]))


def n50_esit(son: dict, em: dict, setler, ns) -> tuple[int, list]:
    fark = []
    for N in [N for N in ns if N <= 50]:
        for s in setler:
            for a in (f"val_score__{s}@n{N}", f"secilen_deneme__{s}@n{N}"):
                if repr(son.get(a)) != repr(em.get(a)):
                    fark.append((a, son.get(a), em.get(a)))
    return int(not fark), fark[:10]


def g_vs_c(son: dict, base_m: dict, setler, N) -> float:
    return float(np.mean([(son[f"val_score__{s}@n{N}"] - base_m[f"val_score__{s}"]) / ortak.G[s] for s in setler]))


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
