"""kuyruk/tur2.beklenti.json üreticisi — H04/H05/H06 Ek C kurallarının TEK kuyruk (tur2) için birleşimi (SIRALAMA §3).
Kuyruk satırlarından ve tam koşumlardan ÖNCE bir kez çalıştırılır; gerçek dosya varsa üzerine yazmaz.
  --yol X       : başka bir yola yaz (scratch kapı sınaması)
  --onek P      : varyant adlarına önek (scratch'te ön-uçuş koşumları 'onucus2-' önekli)
Aşama 2–3 kural listeleri AÇIK yazılır (kartlardaki özet metin değil)."""
import argparse
import copy
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
K4, K5, K6 = "H04 Ek C", "H05 Ek C", "H06 Ek C"
ONUCUS = "ön-uçuş 2026-10-06 (runs/*_onucus2-*_s0, n=20, 4 set, tek süreç)"


def ik(metrik, alt, ust, kaynak):
    return {"tur": "ikincil_aralik", "metrik": metrik, "alt": alt, "ust": ust, "kaynak": kaynak}


def kurallar_asama1():
    R = [{"tur": "sonlu"},
         {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": f"accuracy tanımı gereği [0,1] ({K4}/{K5}/{K6})"},
         {"tur": "kollar_farkli"},
         {"tur": "aralik", "varyant": "baseline", "alt": 0.7383, "ust": 0.785,
          "kaynak": f"{K4}/{K5}: K3/H01 Ek C: Grinsztajn ham default VAL ort 0.76168 ± 0.0233 (literatur-cipa §3.6)"},
         {"tur": "aralik", "varyant": "rs-g-cs", "alt": 0.765, "ust": 0.795,
          "kaynak": f"{K4}: tahlil-tur1 §3.1: rs-g Δclf@100 +.0196 → @50 ≈ ×(.82/.90); H03 §4.1 CS val farkı (3 clf) −.0081 → 5-set ort ≈ −.005; baseline .7623"},
         # H04
         {"tur": "yon_vs", "varyant": "rs-g-es", "referans": "baseline", "beklenen": "+", "en_az": 0.005,
          "kaynak": f"{K4} (H02 Ek C): aramanın çalıştığını sınar"},
         {"tur": "tavan", "varyant": "rs-g-es", "referans": "baseline", "en_cok": 0.036,
          "kaynak": f"{K4} (H02 Ek C): Grinsztajn tam havuz val boşluğu clf ort 0.0238 × 1.5"},
         {"tur": "tavan", "varyant": "h04-tpe-es", "referans": "baseline", "en_cok": 0.036,
          "kaynak": f"{K4} (H02 Ek C): Grinsztajn tam havuz val boşluğu clf ort 0.0238 × 1.5"},
         {"tur": "tavan", "varyant": "h04-tpe-es", "referans": "tpe-cs", "en_cok": 0.010,
          "kaynak": f"{K4}: görülmemiş eşiği ΔG>.40 ≈ ham clf .009; H01 taze Δclf .0059 (aramasız ES'nin tamamı); Probst 2019 Tablo 7 nrounds Tun.O .002"},
         {"tur": "tavan", "varyant": "rs-g-es", "referans": "rs-g-cs", "en_cok": 0.010,
          "kaynak": f"{K4}: aynı gerekçe (ΔG_RS>.50 İNCELE)"},
         {"tur": "yon_vs", "varyant": "h04-tpe-es", "referans": "tpe-cs", "beklenen": "+", "en_az": -0.010,
          "kaynak": f"{K4}: taban (mekanik): ES+refit bütün bir havuzu clf ortalamasında 1 puan kötüleştiremez; H01 keşif 8/8 set Δ>0"},
         {"tur": "yon_vs", "varyant": "rs-g-es", "referans": "rs-g-cs", "beklenen": "+", "en_az": -0.010,
          "kaynak": f"{K4}: aynı taban"},
         # H05
         {"tur": "tavan", "varyant": "h05-probst", "referans": "baseline", "en_cok": 0.020,
          "kaynak": f"{K5}: literatur-cipa §4.1 clf default→tuned ort +0.0098 × 2 (H01 toplu eşiği); Probst 2019 Tablo 6 Improv .023 (acc, 38 görev ort.)"},
         {"tur": "yon_vs", "varyant": "h05-probst", "referans": "baseline", "beklenen": "+", "en_az": -0.020,
          "kaynak": f"{K5}: taban (mekanik): hata-analizi S5'te lr×ağaç≈120 olan C@400'ün 5-clf ort Δ'sı +.0006, en kötü set compas −.019; ortalamada −.02 HP eşleme hatası demektir"},
         # H06
         {"tur": "tavan", "varyant": "h06-tpe-cs-top5", "referans": "tpe-cs", "en_cok": 0.010,
          "kaynak": f"{K6}: görülmemiş ΔG>.50 ≈ ham clf .011; TabArena-v0.1 Tablo A.1 T→T+E Improvability −0.3 puan (× ~3)"},
         {"tur": "yon_vs", "varyant": "h06-tpe-cs-top5", "referans": "tpe-cs", "beklenen": "+", "en_az": -0.008,
          "kaynak": f"{K6}: taban (mekanik): aynı sıralamanın ilk 5'inin olasılık ortalaması clf ortalamasında 0.8 puandan fazla kaybettiremez; tek-seed eye gürültüsü payı dahil"},
         # ikincil (varyant süzgeci yok → tüm yazan kollar)
         ik("val_score_ort_reg", 0.9194, 0.96, f"{K4} (H02 Ek C); {K5} notu: h05'e de uygulanır"),
         ik("val_score__compas-two-years", 0.58, 0.72, f"{K4}: Z5 gürültü tavanı; {K5} notu: h05'te beklenen düşüş (−.025'e kadar) alt sınırın üstünde"),
         ik("val_score__eye_movements", 0.57, 0.735, f"{K4} (H01 Ek C)"),
         ik("val_score__bank-marketing", 0.755, 0.861, f"{K4} (H01 Ek C)"),
         ik("ilk10_ayni", 1, 1, f"{K4}: yapı gereği (yalnız h04-tpe-es yazar; vs rs-g-es)"),
         ik("tpe_onek_esit", 1, 1, f"{K4}: TPE yeniden oynatma (yalnız tpe-cs yazar)"),
         ik("h03_cv_n10_esit", 1, 1, f"{K4}: H03 CV yeniden üretimi (yalnız rs-g-cs yazar)"),
         ik("es_val_kesisim_n", 0, 0, f"{K4}: sızıntı koruması (ES kolları)"),
         ik("cs_mekanik_ihlal_n", 0, 0, f"{K4}: val(CS-seçilen) > val(val-argmax) imkânsız (H03 kill c)"),
         ik("es_tavan_payi", 0.02, 0.95, f"{K4}: ES işliyor mu: RS lr<1e-2 payı %62 (log-uniform), TPE lr<1e-3 %10 (tahlil H02_hp_davranis)"),
         ik("sure_orani_rsges_vs_rsg", 0.0, 2.5, f"{K4}: tahmin 1.25 × 2 (H02 duman DUR kuralı). Ölçülen (2-işçi eşdeğeri) ≈1.25: {ONUCUS} fg oran .623 × çekişme 2.0"),
         ik("sure_orani_tpees_vs_tpe", 0.0, 1.8, f"{K4}: tahmin 0.9 × 2. Ölçülen (2-işçi eşdeğeri) ≈0.87: {ONUCUS} fg oran .433 × çekişme 2.0"),
         ik("cv_sn_aday_set", 0.0, 27.0,
            f"REVİZYON ({K4} 16.5 → 27.0; tur-1 ders (1): süre kuralları ölçülen değerle). Kart sınırı ES'siz TPE CV'sinden "
            f"türetilmişti (5.07 s × 1.61 × 2). İç-içe ES-CV (kat başına ES fit + kat-train refit) ölçüldü: {ONUCUS} h04-tpe-es "
            f"fg 6.68 s/aday-set (compas+cpu, TPE deneme 10–19) → tur-1 h02-tpe küçük-4 deneme 10–49 fit_sn toplamlarıyla ölçeklenip "
            f"2-işçi çekişme ×2.0 (tur-1 baseline fit .605/.273 s; seçilen-refit fg/tur-1 .48–.56) → s0–4 izdüşüm 12.3–14.7 s "
            f"(ort 13.5; çekişme 2.2'de en çok 16.1 > eski 16.5'e çok yakın) × 2 = 27. Asılma/aşırı yük (≫27) hâlâ yakalanır."),
         ik("maliyet_tahmin_orani", 0.0, 2.0, f"{K4}/{K5}/{K6}: kart seed-başı tahminleri × 2 (tur-1 B7 dersi; H04 bütçe kapısı)"),
         ik("probst_param_esit", 1, 1, f"{K5}: Tablo 7 sözlüğü = kurulan model (yalnız h05 yazar)"),
         ik("agac_sayisi_probst", 3342, 3342, f"{K5}: Probst 2019 Tablo 7 nrounds (yalnız h05 yazar)"),
         ik("top1_yeniden_fit_esit", 1, 1, f"{K6}: üye 1 = ebeveynin seçimi (bit-bit)"),
         ik("topk_k", 5, 5, f"{K6}: kart"),
         # uygulama mekaniği (kart uygulama notlarından; Ek C'ye ek — bkz. _sapmalar)
         ik("secilen_yeniden_fit_esit", 1, 1, "H04 uygulama (M7 tahmini): seçilen n=50 konfigürasyonun yeniden fit'i tur-1/HPO val'ini repr eşit verir (determinizm; rs-g-cs, tpe-cs, rs-g-es, h04-tpe-es)"),
         ik("h03_secim_n10_esit", 1, 1, "H04 uygulama: rs-g-cs CV 0–9 argmax'ı H03 secilen_deneme@n10 ile aynı (h03_cv_n10_esit'in seçim eşi)"),
         ik("n_deneme", 50, 50, "SIRALAMA §0 / kullanıcı kararı: keşif turlarında n=50 (HPO kolları + h06 yazar)"),
         ik("k3_max_abs_fark", 0.0, 0.0, "H01 uygulama notu: baseline (--rejim default) = K3 C, bit-bit (tur1 ile aynı kural)"),
         ]
    return R


def kurallar(onek=""):
    a1 = kurallar_asama1() + [{"tur": "min_kosum", "n": 7}]
    a2 = copy.deepcopy(kurallar_asama1()) + [{"tur": "min_kosum", "n": 7}]
    a3 = [r for r in copy.deepcopy(kurallar_asama1()) if not (r["tur"] == "aralik" and r.get("varyant") == "rs-g-cs")]
    a3.insert(2, {"tur": "farkli_seedler_farkli"})
    a3 += [{"tur": "min_kosum", "n": 21}]
    if onek:
        for L in (a1, a2, a3):
            for r in L:
                for k in ("varyant", "referans"):
                    if k in r:
                        r[k] = onek + r[k]
    return a1, a2, a3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yol", default=None)
    p.add_argument("--onek", default="")
    a = p.parse_args()
    yol = Path(a.yol) if a.yol else WS / "kuyruk" / "tur2.beklenti.json"
    if not a.yol and yol.exists():
        sys.exit(f"{yol} zaten var — ön-kayıt değiştirilmez")
    a1, a2, a3 = kurallar(a.onek)
    B = {
        "_aciklama": "ÖN-KAYIT (K4 tur 2): kuyruk tur2 satırları eklenmeden ve hiçbir tur2 tam koşumu başlamadan ÖNCE yazıldı; "
                     "sonradan değiştirilmez. Kaynak: hipotezler/H04.md, H05.md, H06.md Ek C + SIRALAMA §3 (mtime'lar günlükte: "
                     "H04 08:32:00, H05 08:33:12, H06 08:34:07, SIRALAMA 08:36:43 UTC). Aşama yapısı (SIRALAMA §3): 1 = seed 0, "
                     "7 kol (+ bütçe kapısı satırı); 2 = seed 1, 7 kol; 3 = seed 2–4, 21 koşum. Duman + ön-uçuş kuyruk dışında, "
                     "foreground (duman-*, onucus2-* varyantları; ön-uçuş kuyruk etiketi tur2-onucus).",
        "_sapmalar": [
            "Tek kuyruk, tek ana metrik: val_score_ort_clf (yon max). HPO kollarında (rs-g-cs, tpe-cs, rs-g-es, h04-tpe-es) bu "
            "metrik CS seçimiyle n=50; h06'da top-5 ensemble; baseline/h05'te n=1. Kartların karar metriği val_Gw_cs@n50 / val_Gw "
            "metrics.json'da (val_Gw = kolun son modelinin G'si) — kapı ana metriği değil.",
            "sure_orani kural türü kullanılmadı (tüm varyantları referansa oranlar; tur-1 _sapmalar #2). Kollar kendi oranlarını "
            "yazar: sure_orani_rsges_vs_rsg, sure_orani_tpees_vs_tpe (payda: aynı seed tur-1 rs-g / h02-tpe trials.csv ilk n "
            "deneme fit_sn toplamı, varyantlar/ortak/tur1_kosum_haritasi.json), maliyet_tahmin_orani.",
            "ikincil_aralik varyant süzgeci almaz → kola özgü anahtar adları (ilk10_ayni, tpe_onek_esit, h03_cv_n10_esit, "
            "probst_param_esit, top1_yeniden_fit_esit ...). Ortak adlar (es_tavan_payi, cv_sn_aday_set, maliyet_tahmin_orani, "
            "val_score__*) tüm yazan kollarda aynı sınırla geçerli. maliyet_tahmin_orani H04/H05/H06'da aynı (≤2.0), tek kural.",
            "rs-g-cs aralik kuralı tur-1 verisinden türetilmiştir (yeniden üretim kontrolü); aşama 3'te çıkarılır (H04 Ek C).",
            "Aşama 3 kapısı kuyruk tarafından otomatik çağrılmaz (son aşama) → yazar elle: beklenti_kontrol.py --kuyruk tur2 --asama 3. "
            "farkli_seedler_farkli yalnız aynı aşamadaki seed'leri karşılaştırır → yalnız aşama 3 listesinde.",
            "kollar_farkli tüm kol çiftlerini (ortak seed'de val_score_ort_clf) karşılaştırır; 7 kol farklı havuz/model kullandığı "
            "için yapı gereği eşit çıkması beklenmez (eşitlik = değişiklik devreye girmemiş).",
            "REVİZYON cv_sn_aday_set üst sınırı 16.5 → 27.0 (kaynak kuralda; tur-1 dersi (1): süre kuralları ölçülen değerle). "
            "Kart Ek C'deki 16.5 iç-içe ES-CV'sini hesaba katmıyordu; ön-uçuş izdüşümü h04-tpe-es için 12.3–16.1 s.",
            "Ek C'ye eklenen uygulama mekaniği kuralları: secilen_yeniden_fit_esit=1, h03_secim_n10_esit=1, n_deneme=50, "
            "k3_max_abs_fark=0 (tur-1 ile aynı). Kartların uygulama notlarındaki bit-bit kontrollerinin kapıdaki karşılığı.",
            "Bütçe kapısı (SIRALAMA §3 'aşama 1 duvar × 3.6 > 6.5 sa → DUR'): beklenti_kontrol.py duvar saati sınamaz; aşama 1'in "
            "SON satırı 'butce-kapisi' (varyantlar/ortak/butce_kapisi.py) aşamanın diğer koşumlarını bekler, izdüşüm > 6.5 sa ise "
            "rc=3 ile biter → kapı 'mekanik: rc≠0' İHLAL → aşama 2 başlamaz. Val metriği yazmadığı için bilimsel kurallara ve "
            "min_kosum'a girmez. 'maliyet_tahmin_orani > 2.0 → DUR' kuralı ikincil_aralik ile.",
            "min_kosum: aşama 1–2 = 7 (bütçe satırı val metriği yazmaz, sayılmaz), aşama 3 = 21 (H04 15 + H05 6 + H06 6 − ortak "
            "kollar: 7 kol × 3 seed).",
        ],
        "metrik": "val_score_ort_clf", "yon": "max",
        "asama": {
            "1": {"aciklama": "seed 0: rs-g-cs, tpe-cs, rs-g-es, h04-tpe-es, baseline, h05-probst, h06-tpe-cs-top5 (n=50, CS) + butce-kapisi", "kurallar": a1},
            "2": {"aciklama": "seed 1: aynı 7 kol (aşama 1 listesiyle aynı, açık yazıldı)", "kurallar": a2},
            "3": {"aciklama": "seed 2–4 × 7 kol = 21 koşum; aşama 1 listesi + farkli_seedler_farkli, rs-g-cs aralik çıkarıldı; "
                              "kapı ELLE (son aşama)", "kurallar": a3},
        },
    }
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"yazıldı: {yol} (aşama 1: {len(a1)} kural, 2: {len(a2)}, 3: {len(a3)})")


if __name__ == "__main__":
    main()
