#!/usr/bin/env python
"""kuyruk/tur2-v3.beklenti.json üreticisi — kuyruk/tur2-v2.beklenti.json'dan TÜRETİLİR (ön-kayıt; satırlardan ÖNCE).

Değişenler (yalnız bunlar; her biri _sapmalar'da kaynaklı):
  (a) Aşama yapısı (kural listeleri seed'e bağlı kalır): v3 aşama 1 = s1 kalan (h05, h06) ← v2 aşama 2 (s1) listesi;
      v3 aşama 2 = s2 ← v2 aşama 3 (s2–4) listesi; v3 aşama 3 = s3–4 ← v2 aşama 3 listesi. min_kosum 2 / 7 / 14.
  (b) H05 Bike hariç 7 set (kullanıcı kararı 2026-10-06): h05 val_score_ort_reg yazmaz → yeni kural
      val_score_ort_reg7 ∈ [0.9138, 0.96] (aynı çıpa formülü, Bike terimi çıkarılmış); h05_bike_haric = 1; mevcut
      val_score_ort_reg kuralının eşiği AYNEN, kaynağına not eklenir.
Diğer tüm eşikler AYNEN (assert ile sınanır).
  --yol X : başka yola yaz (scratch kapı sınaması); gerçek dosya varsa üzerine yazmaz."""
import argparse
import copy
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
KAYNAK = WS / "kuyruk" / "tur2-v2.beklenti.json"
HEDEF = WS / "kuyruk" / "tur2-v3.beklenti.json"
KARAR = "KULLANICI KARARI 2026-10-06: H05 yalnız 7 sette (Bike_Sharing_Demand hariç; Probst default Bike'ta model >2 GB, 3.9 GB makinede std::bad_alloc)"

REG7 = {"tur": "ikincil_aralik", "metrik": "val_score_ort_reg7", "alt": 0.9138, "ust": 0.96,
        "kaynak": "tur2-v3 türetilmiş (yalnız h05 yazar; cpu_act + house_sales): val_score_ort_reg kuralıyla AYNI çıpa ve formül, "
                  "Bike terimi çıkarılmış — Grinsztajn default VAL (literatur-cipa §3.6) cpu .9804 (k=3), house .8775 (k=1) → "
                  "ort .92895; σ'lar K3 beklentisinin set başı toleranslarından (cpu .0080, house .00295; tolerans 3σ√(1+1/k)) → "
                  "3·√Σσ²(1+1/k)/2 = .0152 → alt .9138 (3-set kural: 3·√Σσ²(1+1/k)/3 = .0109, birebir yeniden üretildi). "
                  "Üst .96 = H04/H02 Ek C reg üst sınırı AYNEN. Kontrol: baseline s0–9 reg7 .9251–.9323, h05 s0 (8-set koşum) .9366."}
BIKE = {"tur": "ikincil_aralik", "metrik": "h05_bike_haric", "alt": 1, "ust": 1,
        "kaynak": f"{KARAR}; yalnız h05 yazar (kos.py --setler 7 set) — 8 setli h05 koşumu tur2-v3'te İHLAL"}
REG_NOT = " | tur2-v3: h05 bu anahtarı YAZMAZ (Bike hariç; 3-reg tanımı yok) → h05 için val_score_ort_reg7 kuralı; eşik AYNEN"

ASAMA = {"1": ("2", "tur2-v3 aşama 1 = seed 1 kalan satırlar: h05-probst (7 set, Bike hariç), h06-tpe-cs-top5. Referans kollar "
                    "(baseline s1, tpe-cs s1) tur2-v2'de bitti (kardes_haritasi_tur2.json) → yon_vs/tavan 'veri yok' UYARI verir "
                    "(rc=1, geçer). Kurallar = tur2-v2 aşama 2 (s1) listesi.", 2),
         "2": ("3", "tur2-v3 aşama 2 = seed 2, 7 kol (h05 7 set). Kurallar = tur2-v2 aşama 3 (s2–4) listesi "
                    "(rs-g-cs aralik yok, farkli_seedler_farkli var — tek seed'de etkisiz).", 7),
         "3": ("3", "tur2-v3 aşama 3 = seed 3–4 × 7 kol = 14 koşum; kurallar = tur2-v2 aşama 3 listesi; kapı ELLE (son aşama).", 14)}

SAPMALAR = [
    f"tur2-v3 (H05 7 set): {KARAR}. h05 metrics.json: val_score_ort_clf (5 clf; Bike reg olduğu için tanım AYNI → ana metrik "
    "ve h05 yon_vs/tavan kuralları AYNEN), val_Gw7 = (1/7)Σ_{j≠Bike} val_score__j/g_j, val_score_ort_reg7 (cpu, house); 8-set "
    "val_Gw ve 3-reg val_score_ort_reg YAZILMAZ. H05 G'si 7 set eşleştirilmiş: Δ val_Gw7 (h05 − baseline); baseline'ın ve "
    "tur2-v2 s0 h05 (8 set) koşumunun val_Gw7'si val_score__* anahtarlarından türetilir (varyantlar/h05-probst/gw7_turet.py). "
    "Kapı değişiklikleri yalnız: val_score_ort_reg7 [0.9138, 0.96] (kaynak kuralda), h05_bike_haric = 1, val_score_ort_reg "
    "kaynağına not. Bike için sınırlılık: 'Probst default bu donanımda >2 GB, uygulanamadı'.",
    "tur2-v3 aşama yapısı (kural listeleri seed'e bağlı kalır, eşikler AYNEN): aşama 1 = s1 kalan (h05, h06) ← tur2-v2 aşama 2 "
    "listesi; aşama 2 = s2 (7 kol) ← tur2-v2 aşama 3 listesi; aşama 3 = s3–4 (14) ← tur2-v2 aşama 3 listesi. min_kosum: 2 / 7 / 14. "
    "Aşama 3 kapısı yine ELLE: beklenti_kontrol.py --kuyruk tur2-v3 --asama 3.",
    "tur2-v3 aşama 1'de referans kollar yok: h05 vs baseline ve h06 vs tpe-cs yon_vs/tavan 'veri yok' UYARI (rc=1 geçer; "
    "beklenti_kontrol kuyruk-içi koşumlara bakar). Bu iki çiftin s1 sınaması yazar/tahlilde tur2-v2 referanslarıyla elle yapılır "
    "(baseline s1 = 20261006-124541_baseline_s1, tpe-cs s1 = 20261006-111802_tpe-cs_s1); h06'nın mekanik eşi "
    "(top1_yeniden_fit_esit = 1, ebeveyn seçimiyle bit-bit) kapıda AYNEN. kollar_farkli aşama 1'de yalnız h05 vs h06.",
    "tur2-v3 kardeş/ebeveyn: tur2-v2'de rc=0 bitmiş koşumlar YENİDEN KOŞULMAZ; ortak.kardes_bul önce "
    "varyantlar/ortak/kardes_haritasi_tur2.json'a bakar (kapsam: tur2-v3, tur2-v3-duman; doğrulama: varyant/seed eşit, kuyruk "
    "tur2-v2, rc=0, metrics_var). Kapsam dışı kuyruklarda (tur1, tur1-v2, tur2-v2) davranış değişmedi (tüm koşumlar üzerinde "
    "eski/yeni kardes_bul eşitliği sınandı). Seed 2–4 kardeşleri harita dışında → kuyruk-içi arama (FIFO, ebeveyn önce).",
    "tur2-v3 bütçe kapısı SATIRI YOK (SIRALAMA §3 'aşama 1 duvar × 3.6 > 6.5 sa → DUR' kuralının yerine): v3 aşama 1 yalnız iki "
    "ucuz satır (~3 dk), HPO kollarının maliyeti hakkında bilgi taşımaz; izdüşüm tur2-v2'nin 13 ölçülmüş paralel-1 koşumundan "
    "statik hesaplandı: seed başı 3 953 s (s0) – 5 592 s (s1), ort 4 770 s → s2–4 ≈ 4.0 sa (3.3–4.7) + aşama 1 ~0.05 sa; "
    "harcanan ≈ 7.6 sa (K3+tur1 4.3, tur2 0.65, tur2-v2 2.65), kalan ≈ 12.4 sa / 20. Satır başı zaman_siniri_dk (tur2-v2 ile "
    "aynı) koşum başına üst sınırdır. 'maliyet_tahmin_orani > 2.0 → DUR' ikincil_aralik ile AYNEN.",
]


def uret() -> dict:
    v2 = json.loads(KAYNAK.read_text(encoding="utf-8"))
    out = {"_aciklama": v2["_aciklama"] + " | tur2-v3 (2026-10-06, kullanıcı kararı): tur2-v2 kuyruk süreci bellek baskısıyla "
                        "durduruldu (kök neden: h05 Bike modeli >2 GB). tur2-v2'nin rc=0 koşumları geçerli ve yeniden koşulmaz "
                        "(kardes_haritasi_tur2.json); kalan satırlar: s1 h05 (7 set) + h06, s2–4 tüm kollar (h05 7 set). "
                        "Bu dosya tur2-v2.beklenti.json'dan varyantlar/ortak/beklenti_tur2v3_uret.py ile türetildi; değişiklikler "
                        "_sapmalar'ın 'tur2-v3' satırlarında, diğer eşikler AYNEN.",
           "_sapmalar": list(v2["_sapmalar"]) + SAPMALAR, "metrik": v2["metrik"], "yon": v2["yon"], "asama": {}}
    for yeni, (eski, aciklama, mk) in ASAMA.items():
        K = []
        for r in copy.deepcopy(v2["asama"][eski]["kurallar"]):
            if r["tur"] == "min_kosum":
                continue
            if r["tur"] == "ikincil_aralik" and r["metrik"] == "val_score_ort_reg":
                r["kaynak"] += REG_NOT
                K.append(r); K.append(copy.deepcopy(REG7)); K.append(copy.deepcopy(BIKE))
                continue
            K.append(r)
        K.append({"tur": "min_kosum", "n": mk})
        out["asama"][yeni] = {"aciklama": aciklama, "kurallar": K}
        # AYNEN denetimi: eklenenler ve min_kosum çıkarılınca, kaynak dışında v2 listesiyle birebir
        def yalin(L):
            return [{k: v for k, v in r.items() if k != "kaynak"} for r in L
                    if r["tur"] != "min_kosum" and r.get("metrik") not in ("val_score_ort_reg7", "h05_bike_haric")]
        assert yalin(K) == yalin(v2["asama"][eski]["kurallar"]), f"aşama {yeni}: eşikler AYNEN değil"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yol", default=None)
    a = p.parse_args()
    yol = Path(a.yol) if a.yol else HEDEF
    if yol == HEDEF and HEDEF.exists():
        raise SystemExit(f"HATA: {HEDEF} zaten var (ön-kayıt değiştirilmez)")
    B = uret()
    yol.write_text(json.dumps(B, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for k, v in B["asama"].items():
        print(f"aşama {k}: {len(v['kurallar'])} kural; {v['aciklama'][:80]}…")
    print(f"yazıldı: {yol}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
