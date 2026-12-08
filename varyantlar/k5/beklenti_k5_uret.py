#!/usr/bin/env python
"""kuyruk/k5.beklenti.json üreticisi (k5-plan §5 adım 5; kosum-izleme K6). Kuyruk satırlarından ÖNCE yazılır.

YALNIZ MEKANİK kurallar (plan §5.5: "Sonuca dayalı kural yazılmaz. Test değeri bir kapıyı tetiklemez; tetiklerse ikinci açılışa
yol açar."). Bilimsel yön (A/B/C) ve §4.4 görülmemiş eşikleri KAPIYA KONMAZ: donmuş scripts/analiz/k5_analiz.py tarafından
kuyruk bittikten sonra uygulanır (aşılırsa etiket ertelenir → İNCELE). Kapı yalnız arıza yakalar.

  python varyantlar/k5/beklenti_k5_uret.py [--yol <scratch>/k5.beklenti.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

WS = Path(__file__).resolve().parents[2]

PLAN = "sonuclar/k5-plan.md (sha256 b61c9a1b…, kullanıcı onayı 2026-10-07 17:21)"


def kurallar(asama: int):
    k = [{"tur": "sonlu"},
         {"tur": "ikincil_aralik", "metrik": "val_yeniden_esit_oran", "alt": 1.0, "ust": 1.0,
          "kaynak": f"{PLAN} §0.5 + §4.2 A3 (val eşitliği %100) + §5.5"},
         {"tur": "ikincil_aralik", "metrik": "gecersiz_satir_n", "alt": 0, "ust": 0, "kaynak": f"{PLAN} §5.5"},
         {"tur": "ikincil_aralik", "metrik": "test_erisim_n", "alt": 8, "ust": 8,
          "kaynak": f"{PLAN} §0.1 + §5.4 + §5.5 (set başına bir veri.load(test=True) → 8/seed)"},
         {"tur": "ikincil_aralik", "metrik": "test_erisim_gunluk_tutarli", "alt": 1, "ust": 1,
          "kaynak": f"{PLAN} §0.1 (günlük: yalnız k5_test_kos.py; (set, seed) tekil; satır = 8 × seed; bu koşumda +8)"},
         {"tur": "ikincil_aralik", "metrik": "rss_maks_mb", "alt": 0, "ust": 2000, "kaynak": f"{PLAN} §5.3 + §6 (2 000 MB)"},
         {"tur": "ikincil_aralik", "metrik": "maliyet_tahmin_orani", "alt": 0, "ust": 2.0,
          "kaynak": f"{PLAN} §5.5 (maliyet_tahmin_orani ≤ 2; payda §6 modeli: 1.15 × Σ tekil fit_sn_tahmin + 3 s × 8 + 15 s)"},
         {"tur": "ikincil_aralik", "metrik": "satir_n", "alt": 689, "ust": 689,
          "kaynak": "k5_refit_listesi.csv: seed başına 689 satır (3 445 / 5)"},
         {"tur": "ikincil_aralik", "metrik": "ens_satir_n", "alt": 8, "ust": 8, "kaynak": f"{PLAN} §2 H06 (8 set × 5 üye ortalaması)"},
         {"tur": "ikincil_aralik", "metrik": "tekil_refit_esit", "alt": 1, "ust": 1,
          "kaynak": f"{PLAN} §0.6 (tekil anahtar sayısı = refit listesi; grup içi konfigürasyon aynılığı)"},
         {"tur": "ikincil_aralik", "metrik": "config_anahtar_esit", "alt": 1, "ust": 1,
          "kaynak": f"{PLAN} §0.3 (çözülen kanonik anahtar = refit listesi 'anahtar')"},
         {"tur": "ikincil_aralik", "metrik": "kayit_tutarli", "alt": 1, "ust": 1,
          "kaynak": f"{PLAN} §0.3 (kayıtlı val'in ikinci kaynakla ve seçim indeksinin metrics/meta ile eşitliği)"},
         {"tur": "ikincil_aralik", "metrik": "agac_esit", "alt": 1, "ust": 1,
          "kaynak": f"{PLAN} §0.4 (ES/H01 refit ağaç sayısı = kayıtlı)"},
         {"tur": "ikincil_aralik", "metrik": "hazir_esit", "alt": 1, "ust": 1,
          "kaynak": "k5 veri hazırlığı = ortak.Hazir (train/val dizileri bit-bit)"},
         {"tur": "ikincil_aralik", "metrik": "test_sonlu_degil_n", "alt": 0, "ust": 0, "kaynak": "mekanik: test skorları sonlu"}]
    if asama == 3:
        k.append({"tur": "min_kosum", "n": 3})
    return k


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yol", default=str(WS / "kuyruk" / "k5.beklenti.json"))
    a = p.parse_args()
    B = {"_aciklama": "ÖN-KAYIT (K5 test oturumu): kuyruk k5 satırları eklenmeden ve test kilidi açılmadan ÖNCE yazıldı; sonradan "
                      "değiştirilmez. Aşama yapısı: 1 = seed 0 (bütün kollar, 689 refit satırı + 8 H06 ansamblı, 8 test yüklemesi); "
                      "2 = seed 1; 3 = seed 2–4. Aşama kapıları yalnız MEKANİK (plan §5.5). Kilitsiz duman (test=None, --dry-val) "
                      "kuyruk dışında, foreground: runs/*_k5-kuru-*.",
         "_sapmalar": [
             "(1) Ana metrik 'val_yeniden_esit_oran' (mekanik). Şablonun 'aralik'/'yon_vs'/'tavan'/'kollar_farkli'/"
             "'farkli_seedler_farkli'/'sure_orani' kuralları KULLANILMAZ: plan §5.5 sonuca dayalı kural yasaklıyor; test değeri "
             "kapıyı tetiklerse kalan seed'ler ikinci oturumda açılır (plan §0.1 = ikinci açılış).",
             "(2) yazar talimatındaki '§4.4 görülmemiş eşikleri kapıda (aşılırsa kuyruk durur)' ve 'aşama 1'de C1 çıpa ön-kontrolü' "
             "plan §5.5 ile ÇELİŞİR → kapıya konmadı; ikisi de donmuş k5_analiz.py'de (§4.4 → etiket ertelenir/İNCELE; C1 → C "
             "adayı). Çelişki dönüşte şefe bildirildi.",
             "(3) 'ikincil_aralik' metrik yoksa sessiz geçer → k5_test_kos.py bütün mekanik anahtarları her koşumda yazar; çökme "
             "rc≠0 → kapı İHLAL (mekanik).",
             "(4) Aşama 3 kapısı otomatik çağrılmaz (son aşama) → yazar ELLE: beklenti_kontrol.py --kuyruk k5 --asama 3."],
         "metrik": "val_yeniden_esit_oran", "yon": "max",
         "asama": {"1": {"aciklama": "seed 0 — kilitli oturumun ilk dilimi; mekanik kapı", "kurallar": kurallar(1)},
                   "2": {"aciklama": "seed 1 — mekanik kapı", "kurallar": kurallar(2)},
                   "3": {"aciklama": "seed 2–4 — mekanik (yazar elle)", "kurallar": kurallar(3)}}}
    Path(a.yol).write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"yazıldı {a.yol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
