"""kuyruk/tur1.beklenti.json üreticisi — H01/H02/H03 Ek C kurallarının TEK kuyruk (tur1) için birleşimi.
Koşumdan ve kuyruk satırlarından ÖNCE bir kez çalıştırılır; dosya varsa üzerine yazmaz."""
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
yol = WS / "kuyruk" / "tur1.beklenti.json"
if yol.exists():
    sys.exit(f"{yol} zaten var — ön-kayıt değiştirilmez")

K_H01 = "H01 Ek C"
K_H02 = "H02 Ek C"
K_H03 = "H03 Ek C"
BASE_ARALIK = {"tur": "aralik", "varyant": "baseline", "alt": 0.7383, "ust": 0.785,
               "kaynak": f"{K_H01}: k3-baseline-c beklentisiyle aynı: Grinsztajn ham default VAL ort 0.76168 ± 0.0233 (literatur-cipa §3.6)"}
H01_YON = {"tur": "yon_vs", "varyant": "h01-es-lr005", "referans": "baseline", "beklenen": "+", "en_az": 0.0,
           "kaynak": f"{K_H01}; keşif Ek B: seed başına Δclf +.0026…+.0182"}
H01_TAVAN = {"tur": "tavan", "varyant": "h01-es-lr005", "referans": "baseline", "en_cok": 0.020,
             "kaynak": f"{K_H01}: literatur-cipa §4.1 clf default→tuned ort +0.0098 ×2; §5#2 toplu tavan"}
RSG_ARALIK = {"tur": "aralik", "varyant": "rs-g", "alt": 0.770, "ust": 0.800,
              "kaynak": f"{K_H02}: baseline 0.7623 + Grinsztajn ham RS val@100 − val@1 clf ort +0.0193 (butce-egrisi-random-search.csv) ± 0.01"}
RSG_YON = {"tur": "yon_vs", "varyant": "rs-g", "referans": "baseline", "beklenen": "+", "en_az": 0.005,
           "kaynak": f"{K_H02}: deneme 0 = C, val seçim → yapı gereği ≥; 0.005 aramanın çalıştığını sınar"}
RSG_TAVAN = {"tur": "tavan", "varyant": "rs-g", "referans": "baseline", "en_cok": 0.036,
             "kaynak": f"{K_H02}: Grinsztajn tam havuz val boşluğu clf ort 0.0238 × 1.5 (bosluk.csv)"}
TPE_TAVAN_B = {"tur": "tavan", "varyant": "h02-tpe", "referans": "baseline", "en_cok": 0.036,
               "kaynak": f"{K_H02}: Grinsztajn tam havuz val boşluğu clf ort 0.0238 × 1.5 (bosluk.csv)"}
TPE_TAVAN_R = {"tur": "tavan", "varyant": "h02-tpe", "referans": "rs-g", "en_cok": 0.010,
               "kaynak": f"{K_H02}: Grinsztajn 2022 Ek A.7 BO≈RS; Nagler 2024 Şekil 5 BO−RS ≤ ~0.5 puan; Zhang 2023 Tablo 1"}
H03_YON = {"tur": "yon_vs", "varyant": "h03-cvsec", "referans": "rs-g-valsec", "beklenen": "-", "en_az": 0.0,
           "kaynak": f"{K_H03}: mekanik doğruluk (val argmax'ı val'de geçmek imkânsız); ana metrik bu kollarda 3 clf setin (bank, compas, eye) ortalaması"}


def ik(metrik, alt, ust, kaynak):
    return {"tur": "ikincil_aralik", "metrik": metrik, "alt": alt, "ust": ust, "kaynak": kaynak}


IKINCIL_ORTAK = [
    ik("val_score_ort_reg", 0.9194, 0.9460, f"{K_H01} (tüm kollara uygulanır; H02 Ek C üst sınırı 0.96 daha gevşek, ikisi de dosyada)"),
    ik("val_score_ort_reg", 0.9194, 0.9600, K_H02),
    ik("val_score__compas-two-years", 0.58, 0.72, f"{K_H01} + {K_H02}: Z5 gürültü tavanı .72 (hata-analizi S4)"),
    ik("val_score__eye_movements", 0.57, 0.735, f"{K_H01}: Grinsztajn tam havuz en iyi val + 3·binom SE"),
    ik("val_score__bank-marketing", 0.755, 0.861, f"{K_H01}: Grinsztajn tam havuz en iyi val + 3·binom SE"),
    ik("agac_sayisi__compas-two-years", 10, 300, f"{K_H01} aşama 1 (yalnız baseline=100 ve h01 yazar)"),
    ik("ilk10_ayni", 1, 1, f"{K_H02} aşama 1: yapı gereği (yalnız h02-tpe yazar)"),
    ik("n_deneme", 100, 100, f"{K_H02} (yalnız rs-g/h02-tpe yazar; H03 kolları n_aday yazar)"),
    ik("sure_orani_vs_rsg", 0.0, 1.3, f"{K_H02} sure_orani(referans rs-g, en_cok 1.3) — kendi raporladığı oran (bekleme hariç hesap süresi), bkz. _sapmalar"),
    ik("sure_orani_vs_C", 0.0, 40.0, f"{K_H01} sure_orani(referans baseline, en_cok 40) / kill (c) — aynı süreçte ölçülen fit süresi oranı, bkz. _sapmalar"),
    ik("proxy_dB_kucuk4", -1.0, 0.015, f"{K_H03}: üst sınır içsel oracle seçim kaybı .0029 × 5; Nagler 2024 Şekil 4"),
    ik("ayni_secim_orani", 0.0, 1.0, K_H03),
    # mekanik doğruluk (kart metinlerinden; Ek C'ye ek)
    ik("mekanik_ihlal_n", 0, 0, "H03 kill (c): val(CV-seçilen) > val(valsec) → argmax hatası"),
    ik("rsg_yeniden_fit_esit", 1, 1, "H03 uygulama notu: 1 aday/seed yeniden fit, bit-bit eşitlik"),
    ik("k3_max_abs_fark", 0.0, 0.0, "H01 uygulama notu: default = C, bit-bit (K3 baseline koşumu; KURULUM §6)"),
    ik("kesif_max_abs_fark", 0.0, 1e-6, "H01 kill (d): keşif (uyum_teshis.csv, 6 hane) ile |fark| ≤ 1e-6; ihlal = uygulama keşifle aynı değil"),
    ik("kesif_agac_farkli_n", 0, 0, "H01 kill (d): ES ağaç sayısı keşifle aynı"),
]
MEK = [{"tur": "sonlu"}, {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": "accuracy tanımı gereği [0,1] (H01/H02/H03 Ek C)"},
       {"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"}]
BILIMSEL = [BASE_ARALIK, H01_YON, H01_TAVAN, RSG_ARALIK, RSG_YON, RSG_TAVAN, TPE_TAVAN_B, TPE_TAVAN_R, H03_YON]

B = {
    "_aciklama": ("ÖN-KAYIT (K4 tur 1): kuyruk tur1 satırları eklenmeden ve hiçbir tur1 koşumu başlamadan ÖNCE yazıldı; "
                  "sonradan değiştirilmez. Kaynak: hipotezler/H01.md, H02.md, H03.md Ek C (mtime'ları günlükte). "
                  "Kullanıcı aşama yapısı: 1 = seed 0 tüm kollar (tam n), 2 = seed 1 tüm kollar, 3 = seed 2–4 + H01 taze seed 5–9 "
                  "(baseline + h01-es-lr005). Kartların duman/ön-uçuş aşamaları (kısaltılmış n) kuyruk dışında, foreground'da "
                  "(duman-*, onucus-* varyantları) koşuldu."),
    "_sapmalar": [
        "Tek kuyruk, tek ana metrik: val_score_ort_clf (yon max). H03'ün ana özeti val_score_ort_h03 kapıda ana metrik olamaz; H03 kolları kapı için val_score_ort_clf'yi kendi clf setleri (bank, compas, eye) üzerinden yazar, H03 yon_vs '-' kuralı bu metrikle aynı mekanik anlamı taşır.",
        "sure_orani kural türü HER varyantı referansa oranlar (varyant filtresi yok). H01 (baseline, ≤40) ve H03 (rs-g-valsec, ≤1000) referanslarıyla rs-g/h02-tpe/h03-cvsec yanlış İHLAL verir; H02 (rs-g, ≤1.3) referansıyla h03-cvsec'in süresi sınanmış olur. Bu yüzden sure_orani yerine kolların kendi yazdığı oranlar ikincil_aralik ile sınanır: sure_orani_vs_rsg (h02-tpe, ≤1.3) ve sure_orani_vs_C (h01, ≤40). H03'ün sure_orani'si (kartta 'anlamsız', ≤1000) çıkarıldı.",
        "ikincil_aralik varyant filtresi almaz: aynı metrik için kartlar arası kurallar hepsi birden uygulanır (val_score_ort_reg için H01 üst .946 ve H02 üst .96 ikisi de var; etkin üst sınır .946, H03 kollarında cpu+house ortalaması ≈ .94).",
        "farkli_seedler_farkli yalnız aynı aşamadaki seed'leri karşılaştırır: aşama 1 (s0) ve 2 (s1) tek seed olduğundan bu kural ancak aşama 3'te etkili; aşama 3 kapısı kuyruk tarafından otomatik çağrılmaz (son aşama) → yazar elle: beklenti_kontrol.py --kuyruk tur1 --asama 3.",
        "Ek C'ye eklenen mekanik kurallar (kart metinlerinden): mekanik_ihlal_n=0, rsg_yeniden_fit_esit=1 (H03); k3_max_abs_fark=0, kesif_max_abs_fark≤1e-6, kesif_agac_farkli_n=0 (H01 kill (d) — kartta İNCELE; kapıda İHLAL olarak durdurur, çünkü uygulama hatası demektir).",
        "min_kosum: H01 Ek C aşama 3 n=6, H02 n=9, H03 n=6 → birleşik kuyrukta aşama 3 = 28 satır (seed 2–4 × 6 kol + taze 10)."],
    "metrik": "val_score_ort_clf",
    "yon": "max",
    "asama": {
        "1": {"aciklama": "seed 0, 6 kol (baseline, h01-es-lr005, rs-g n=100, h02-tpe n=100, rs-g-valsec n=50, h03-cvsec n=50), tam setler",
              "kurallar": MEK + BILIMSEL + IKINCIL_ORTAK + [{"tur": "min_kosum", "n": 6}]},
        "2": {"aciklama": "seed 1, 6 kol (aşama 1 ile aynı)",
              "kurallar": MEK + BILIMSEL + IKINCIL_ORTAK + [{"tur": "min_kosum", "n": 6}]},
        "3": {"aciklama": "seed 2–4 × 6 kol + taze seed 5–9 (baseline, h01-es-lr005); kapı otomatik değil (son aşama), yazar elle koşar",
              "kurallar": MEK + [H01_YON, H01_TAVAN, RSG_YON, TPE_TAVAN_R, H03_YON] + [
                  ik("proxy_dB_kucuk4", -1.0, 0.015, K_H03), ik("ilk10_ayni", 1, 1, K_H02),
                  ik("mekanik_ihlal_n", 0, 0, "H03 kill (c)"), ik("rsg_yeniden_fit_esit", 1, 1, "H03 uygulama notu"),
                  ik("k3_max_abs_fark", 0.0, 0.0, "H01 uygulama notu"), ik("kesif_max_abs_fark", 0.0, 1e-6, "H01 kill (d)"),
                  {"tur": "min_kosum", "n": 28}]},
    },
}
yol.write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"yazıldı: {yol}")
