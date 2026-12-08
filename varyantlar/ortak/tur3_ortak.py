"""varyantlar/ortak/tur3_ortak.py — tur 3 (H07/H08/H09) ortak yardımcıları.

* Tur-2 ebeveynleri (rs-g-cs, tpe-cs, baseline; s0–4): ortak.kardes_bul → kardes_haritasi_tur3.json (kapsam: tur3,
  tur3-duman, tur3-onucus). Kapsam dışında (kuyruksuz foreground) --*-dir ile doğrudan verilmelidir; harita girdisiyle
  eşitlik yine sınanır (yanlış run verilemez).
* G vs C (kapı anahtarları G_cs_vsC@n.._*): (1/|J|)·Σ_j (val_score__j@N − baseline val_score__j)/g_j, baseline = seed'in
  tur-2 baseline koşumu (C). 8 sette = val_Gw_cs@N − baseline val_Gw.
* cv_skorlari.csv satır okuma/yazma: cs_ortak (tur 2) ile aynı biçim.
Test yüklenmez; test_ anahtarı yazılmaz.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import ortak  # noqa: E402

HARITA3 = HERE / "kardes_haritasi_tur3.json"


def harita3(varyant: str, seed: int) -> str:
    h = json.loads(HARITA3.read_text(encoding="utf-8"))
    return h["harita"][varyant][str(seed)]


def tur2_ebeveyn(rd: Path, varyant: str, seed: int, dogrudan: str | None = None) -> Path:
    """Tur-2 ebeveyn RUN_DIR'ı. Kuyruk kapsamdaysa harita (ortak.kardes_bul → harita_bul doğrular); değilse dogrudan
    verilmeli. Her iki yolda da run_id haritadaki girdiye eşit olmalı."""
    beklenen = harita3(varyant, seed)
    if dogrudan:
        d = Path(dogrudan).resolve()
    else:
        d = ortak.kardes_bul(rd, varyant, seed)
        if d is None:
            raise SystemExit(f"HATA: {varyant} s{seed} tur-2 ebeveyni bulunamadı (kuyruk kapsam dışı; --{varyant}-dir ver)")
    if d.name != beklenen:
        raise SystemExit(f"HATA: {varyant} s{seed} ebeveyni {d.name} ≠ harita {beklenen}")
    j = json.loads((d / ".done").read_text(encoding="utf-8"))
    assert j.get("rc") == 0 and j.get("metrics_var"), f"{d.name} rc/metrics"
    return d


def metrics(d: Path) -> dict:
    return json.loads((d / "metrics.json").read_text(encoding="utf-8"))


def g_vs_c(son: dict, base_m: dict, setler, N) -> float:
    return float(np.mean([(son[f"val_score__{s}@n{N}"] - base_m[f"val_score__{s}"]) / ortak.G[s] for s in setler]))


def c_baseline_esit(vals0: dict, base_m: dict) -> int:
    """deneme 0 (C) val'i = tur-2 baseline val_score__<set> (repr eşit; H01 uygulama notu determinizmi)."""
    return int(all(repr(float(v)) == repr(float(base_m[f"val_score__{s}"])) for s, v in vals0.items()))


def ust_n(ns):
    return max(ns)
