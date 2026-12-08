"""kuyruk/tur3.beklenti.json üreticisi — H07/H08/H09 Ek C kurallarının TEK kuyruk (tur3) için birleşimi (SIRALAMA §4).
Kuyruk satırlarından ve tam koşumlardan ÖNCE bir kez çalıştırılır; gerçek dosya varsa üzerine yazmaz.
  --yol X   : başka bir yola yaz (scratch kapı sınaması)
  --onek P  : varyant adlarına önek (scratch'te ön-uçuş koşumları 'onucus3-' önekli)
Aşama 1–3 kural listeleri AÇIK yazılır (kartlardaki özet metin değil). Eşikler kartların Ek C'sinden AYNEN; Ek C dışı
eklenen kurallar yalnız uygulama mekaniği (bit-bit eşitlikler) ve _sapmalar'da beyan edilir."""
import argparse
import copy
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
K7, K8, K9 = "H07 Ek C", "H08 Ek C", "H09 Ek C"
ONUCUS = ("ön-uçuş 2026-10-06 (runs/*_onucus3-*_s0, n=15, 5 set {Magic, electricity, compas, eye, Bike}, paralel 1, "
          "foreground) + duman (runs/*_duman-*_s0, n=12, compas+cpu)")


def ik(metrik, alt, ust, kaynak):
    return {"tur": "ikincil_aralik", "metrik": metrik, "alt": alt, "ust": ust, "kaynak": kaynak}


def kurallar_temel():
    return [
        {"tur": "sonlu"},
        {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": f"accuracy tanımı gereği [0,1] ({K7})"},
        {"tur": "kollar_farkli"},
        # ── H07 ──
        {"tur": "aralik", "varyant": "rs-dar", "alt": 0.760, "ust": 0.798,
         "kaynak": f"{K7}: alt: baseline .7623 (tahlil-tur2 kol_ozet) − tek seed payı; rs-g-cs .7748±.0047; üst: H02 Ek C tavanı baseline + .036"},
        {"tur": "aralik", "varyant": "tpe-dar", "alt": 0.760, "ust": 0.798,
         "kaynak": f"{K7}: tpe-cs .7795±.0062 (tahlil-tur2 kol_ozet) − .010 mekanik taban − tek seed payı; üst: H02 Ek C tavanı"},
        {"tur": "tavan", "varyant": "tpe-dar", "referans": "rs-dar", "en_cok": 0.015,
         "kaynak": f"{K7}: Grinsztajn uzayında TPE−RS clf Δ: n=50 CS .0047 (tahlil-tur2), n=100 val-argmax .0077 (tahlil-tur1) × 2"},
        {"tur": "yon_vs", "varyant": "tpe-dar", "referans": "rs-dar", "beklenen": "+", "en_az": -0.010,
         "kaynak": f"{K7}: Perrone 2019 §6.1–6.2: öğrenilmiş uzayda optimizer'lar eşitlenir → fark ≈ 0; mekanik taban −.010"},
        # ── H08 ──
        {"tur": "aralik", "varyant": "h08-tpe-llm", "alt": 0.760, "ust": 0.798,
         "kaynak": f"{K8}: tpe-cs .7795±.0062 (tahlil-tur2 kol_ozet) − .010 taban − tek seed payı; üst: H02 Ek C tavanı baseline + .036"},
        # ── H09 ──
        {"tur": "aralik", "varyant": "h09-tpe-cvobj", "alt": 0.755, "ust": 0.798,
         "kaynak": f"{K9}: tpe-cs .7795±.0062 (tahlil-tur2) − beklenen şişkinlik kaybı (küçük-4 clf: bank/compas/eye) − tek seed payı; üst: H02 Ek C tavanı"},
        # ── ikincil (varyant süzgeci yok → tüm yazan kollar) ──
        ik("val_score_ort_reg", 0.9194, 0.96, f"{K7} (H02 Ek C)"),
        ik("val_score__compas-two-years", 0.58, 0.72, f"{K7}: Z5 gürültü tavanı; {K8}/{K9} görülmemiş eşiği compas val > .72 ile aynı"),
        ik("val_score__eye_movements", 0.57, 0.735, f"{K7} (H01 Ek C)"),
        ik("val_score__bank-marketing", 0.755, 0.861, f"{K7} (H01 Ek C)"),
        ik("G_cs_vsC@n50_dar", -0.5, 1.6, f"{K7}: görülmemiş ΔG_TPE>.50 → tpe-cs 1.053+.55; alt: C havuzda, mekanik (yalnız tpe-dar yazar)"),
        ik("G_cs_vsC@n50_rsdar", -0.5, 1.6, f"{K7}: görülmemiş ΔG_RS>.80 → rs-g-cs .708+.80 ≈ 1.5; tek seed payı (yalnız rs-dar yazar)"),
        ik("G_cs_vsC@n5_llm", -0.5, 1.05, f"{K8}: görülmemiş: 5 denemede tpe-cs@50 (1.053) aşılamaz; literatur-cipa §5 #5 (yalnız h08 yazar)"),
        ik("G_cs_vsC@n50_cvobj", 0.3, 1.5, f"{K9}: tpe-cs 1.053 (seed std .109) + görülmemiş ΔG>.30 + tek seed payı; alt: n≤10 eğrisi ebeveynle özdeş (.469) − pay (yalnız h09 yazar)"),
        ik("ilk11_ayni", 1, 1, f"{K7}: yapı gereği (yalnız tpe-dar yazar; tpe-dar deneme 0–10 = rs-dar, val bit-bit)"),
        ik("c_cv_esit", 1, 1, f"{K7}: deneme 0 = C, H03 katları (yalnız rs-dar yazar; tur-2 rs-g-cs cv_skorlari deneme 0 ile bit-bit)"),
        ik("uzay_disi_n", 0, 0, f"{K7}: deneme 1–49 S₋ⱼ içinde (dar kollar)"),
        ik("lodo_kendi_set_n", 0, 0, f"{K7}: LODO sızıntı koruması (dar kollar)"),
        ik("iyi_bolge_esit", 1, 1, f"{K7}: uzay üreticisi hp_iyi_bolge.csv'yi yeniden üretir (dar kollar)"),
        ik("cs_mekanik_ihlal_n", 0, 0, f"{K7}/{K8}: val(CS) > val(val-argmax) imkânsız (H03 kill c); H09 yazmaz (kart)"),
        ik("cv_sn_aday_set", 0.0, 12.0, f"{K7}/{K8}/{K9}: tur-2 paralel-1 ölçümü TPE konf. 6.02 s × 2 (butce_birim_maliyet.csv)"),
        ik("sure_orani_tpedar_vs_rsdar", 0.0, 2.8,
           f"{K7}: aynı-koşul TPE/RS deneme süresi oranı tur-1 2.74/1.97 = 1.39 × 2 (yalnız tpe-dar yazar; pay/payda aynı kuyruk, "
           f"aynı seed, paralel 1). Ölçülen: {ONUCUS}: .85 (duman) / 1.06 (ön-uçuş)"),
        ik("maliyet_tahmin_orani", 0.0, 2.0,
           f"{K7}/{K8}/{K9}: kart seed-başı tahmini × 2 (rs-dar 1710, tpe-dar 1460, h08 1890, h09 1015 s; tur-1 B7 dersi). "
           f"Ölçümden izdüşüm (bkz. _sapmalar): .94 / .89 / .88 / .90"),
        ik("llm_oneri_aralik_ici", 1, 1, f"{K8}: kör önerici protokolü adım 3"),
        ik("llm_oneri_sayisi", 5, 5, f"{K8}: kart"),
        ik("llm_arac_cagrisi_n", 0, 0, f"{K8}: körlük (adım 1)"),
        ik("llm_l69_ayni", 1, 1, f"{K8}: deneme 0, 6–9 = ebeveyn (bit-bit; tur-2 S9 determinizm)"),
        ik("cvobj_n10_esit", 1, 1, f"{K9}: yapı gereği"),
        ik("cvobj_ilk10_cv_esit", 1, 1, f"{K9}: H03 katları, rs-g-cs cv_skorlari"),
        ik("cvobj_buyuk4_esit", 1, 1, f"{K9}: büyük-4 yörüngesi ebeveynle aynı"),
        ik("cvobj_kat_val_kesisim_n", 0, 0, f"{K9}: sızıntı koruması"),
        # ── uygulama mekaniği (Ek C dışı; _sapmalar (5)) ──
        ik("secilen_yeniden_fit_esit", 1, 1, "uygulama (M7 tahmini): seçilen n=50 konfigürasyonun yeniden fit'i koşum içi val'i repr eşit verir (determinizm; rs-dar, tpe-dar, h08)"),
        ik("c_baseline_esit", 1, 1, "uygulama: deneme 0 (C) val'i = seed'in tur-2 baseline val_score__<set>'i, bit-bit (H01 uygulama notu; G_cs_vsC paydası tutarlılığı; rs-dar, tpe-dar, h08)"),
        ik("cv_0_10_kopya", 1, 1, "uygulama (H07 notu): tpe-dar deneme 0–10 CV'si kardeş rs-dar'dan okundu (kardeş yoksa 0 → İHLAL)"),
        ik("cvobj_kopya_fit_esit", 1, 1, "uygulama (H09): n>10 seçimi deneme 0–9'dan biriyse yeniden fit val'i tur-1 h02-tpe val'iyle bit-bit"),
        ik("n_deneme", 50, 50, "SIRALAMA §0 / kullanıcı kararı: keşif turlarında n=50 (dört kol yazar)"),
    ]


def kurallar(onek=""):
    a1 = kurallar_temel() + [{"tur": "min_kosum", "n": 4}]
    a2 = kurallar_temel() + [{"tur": "min_kosum", "n": 4}]
    a3 = kurallar_temel()
    a3.insert(2, {"tur": "farkli_seedler_farkli"})
    a3 += [{"tur": "min_kosum", "n": 12}]
    if onek:
        for L in (a1, a2, a3):
            for r in L:
                for k in ("varyant", "referans"):
                    if k in r:
                        r[k] = onek + r[k]
    return a1, a2, a3


SAPMALAR = [
    "(1) Ebeveynler (tpe-cs, rs-g-cs) bu kuyrukta koşmaz (tur-2 koşumları, varyantlar/ortak/kardes_haritasi_tur3.json). "
    "Ebeveyne göre sınırlar 'aralik' kuralıyla tur-2 ölçülen değerlerinden kaynaklı; 'yon_vs'/'tavan' yalnız kuyruk içi "
    "kardeşler arasında (tpe-dar ↔ rs-dar). Ebeveyne göre karar tahlil betiğinin işidir.",
    "(2) 'sure_orani' kural türü KULLANILMAZ (tüm varyantları tek referansa oranlar; tahlil-tur2 R yanlılığı dersi: süre "
    "oranı yalnız AYNI kuyrukta, aynı paralellikte ölçülen kollar arasında kural olur). Tek oran kuralı "
    "sure_orani_tpedar_vs_rsdar (aynı kuyruk, aynı seed, paralel 1; pay tpe-dar sure@n50, payda rs-dar sure@n50 = tam-train "
    "fit_sn toplamı). Ebeveyn süresine oran yalnız betimsel (tahlil).",
    "(3) 'ikincil_aralik' varyant süzgeci almaz → kola özgü anahtar adları (G_cs_vsC@n50_dar / _rsdar, G_cs_vsC@n5_llm, "
    "G_cs_vsC@n50_cvobj, llm_*, cvobj_*, ilk11_ayni, c_cv_esit, cv_0_10_kopya). Ortak adlar (cv_sn_aday_set ≤ 12.0, "
    "maliyet_tahmin_orani ≤ 2.0, cs_mekanik_ihlal_n = 0, val_score__*) tüm kartlarda aynı sınırla, tek kural.",
    "(4) Aşama 3 kapısı kuyruk tarafından otomatik çağrılmaz (son aşama) → yazar ELLE: beklenti_kontrol.py --kuyruk tur3 "
    "--asama 3. 'farkli_seedler_farkli' yalnız aynı aşamadaki seed'leri karşılaştırır → yalnız aşama 3 listesinde.",
    "(5) Ek C dışı eklenen kurallar yalnız uygulama mekaniği (bit-bit eşitlikler): secilen_yeniden_fit_esit=1, "
    "c_baseline_esit=1, cv_0_10_kopya=1, cvobj_kopya_fit_esit=1, n_deneme=50 — tur-2 ile aynı ilke (kart uygulama "
    "notlarındaki eşitliklerin kapıdaki karşılığı). Duman + ön-uçuşta hepsi 1/0 beklendiği gibi.",
    "(6) Bütçe kapısı (SIRALAMA §4: 'aşama-1 duvarı × 5 > 12.0 sa → DUR'): beklenti_kontrol duvar saati sınamaz; aşama 1'in "
    "SON satırı 'butce-kapisi' (varyantlar/ortak/butce_kapisi.py --toplam-carpan 5 --esik-sa 12.0) aşamanın diğer "
    "koşumlarını bekler, toplam izdüşüm > 12 sa ise rc=3 → kapı 'mekanik: rc≠0' İHLAL → aşama 2 başlamaz; yazar kullanıcıya "
    "SIRALAMA §2 kesme sırasını sunar: (1) H09 s2–4, (2) rs-dar s2–4, (3) H08 s2–4; tpe-dar kesilmez. Satır val metriği "
    "yazmadığı için bilimsel kurallara ve min_kosum'a girmez.",
    "(7) G_cs_vsC@n<N>_* = (1/8)Σ_j (val_score__j@n<N> − baseline val_score__j)/g_j; baseline = seed'in tur-2 baseline "
    "koşumu (kardes_haritasi_tur3.json). 8 sette = val_Gw_cs@n<N> − baseline val_Gw. Kapı içindir; karar tahlil betiğinden.",
    "(8) H08 llm_oneri_aralik_ici / llm_oneri_sayisi / llm_arac_cagrisi_n dondurulmuş oneriler.json'dan okunur (her koşumda "
    "sha256 = 4d2e44e7… doğrulanır; aralık-içi değeri koşumda yeniden hesaplanıp dosyayla eşitliği assert edilir). "
    "llm_arac_cagrisi_n = 0: _meta notu — her alt-LLM'in tek araç çağrısı rapor teslimidir; veri/dosya/web aracı yok.",
    "(9) maliyet_tahmin_orani = egitim_sure_sn / kart seed-başı tahmini (rs-dar 1710, tpe-dar 1460, h08 1890, h09 1015); "
    "egitim_sure_sn kardeş beklemesini içermez (bekleme_sn ayrı). Ölçülen birimlerden seed-başı izdüşüm (duman + ön-uçuş, "
    "paralel 1): rs-dar ≈1600, tpe-dar ≈1300, h08 ≈1670, h09 ≈910 s (oran .94/.89/.88/.90).",
    "(10) min_kosum: aşama 1–2 = 4 (bütçe satırı val metriği yazmaz, sayılmaz), aşama 3 = 12 (4 kol × s2–4).",
    "(11) H09 kolu val_Gw@n50 (val-argmax) ve cs_mekanik_ihlal_n YAZMAZ (kart: küçük-4 adaylarının val'i ölçülmüyor) → "
    "cs_mekanik_ihlal_n kuralı H09'a uygulanmaz (anahtar yok).",
    "(12) Kuyruk sırası (her aşamada): rs-dar → tpe-dar → h08-tpe-llm → h09-tpe-cvobj; aşama 3 seed-major (s2: 4 kol, s3, "
    "s4). Bekleyen kol (tpe-dar) kardeşinden (rs-dar, aynı seed) sonra; paralel 1, FIFO → kilitlenme yok. Tur-2 "
    "ebeveynleri harita ile (bekleme yok).",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yol", default=None)
    p.add_argument("--onek", default="")
    a = p.parse_args()
    yol = Path(a.yol) if a.yol else WS / "kuyruk" / "tur3.beklenti.json"
    if not a.yol and yol.exists():
        sys.exit(f"{yol} zaten var — ön-kayıt değiştirilmez")
    a1, a2, a3 = kurallar(a.onek)
    B = {
        "_aciklama": "ÖN-KAYIT (K4 tur 3): kuyruk tur3 satırları eklenmeden ve hiçbir tur3 tam koşumu başlamadan ÖNCE "
                     "yazıldı; sonradan değiştirilmez. Kaynak: hipotezler/H07.md, H08.md, H09.md Ek C + SIRALAMA §4 (mtime'lar "
                     "günlükte: H07 21:27:20, H08 21:28:41, H09 21:30:01, SIRALAMA 21:37:22 UTC). Aşama yapısı: 1 = seed 0, "
                     "4 kol (+ bütçe kapısı satırı); 2 = seed 1, 4 kol; 3 = seed 2–4, 12 koşum. Duman (tur3-duman) + ön-uçuş "
                     "(tur3-onucus) kuyruk dışında, foreground (duman-*, onucus3-* varyantları). Dondurulmuş girdiler: "
                     "varyantlar/h07-dar/uzay_lodo.json, liste_dar_s{0..4}.json, varyantlar/h08-llm/oneriler.json.",
        "_sapmalar": SAPMALAR,
        "metrik": "val_score_ort_clf", "yon": "max",
        "asama": {
            "1": {"aciklama": "seed 0: rs-dar, tpe-dar, h08-tpe-llm, h09-tpe-cvobj (n=50, CS) + butce-kapisi", "kurallar": a1},
            "2": {"aciklama": "seed 1: aynı 4 kol (aşama 1 listesiyle aynı, açık yazıldı)", "kurallar": a2},
            "3": {"aciklama": "seed 2–4 × 4 kol = 12 koşum; aşama 1 listesi + farkli_seedler_farkli; kapı ELLE (son aşama)",
                  "kurallar": a3},
        },
    }
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(B, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"yazıldı: {yol} (aşama 1: {len(a1)} kural, 2: {len(a2)}, 3: {len(a3)})")


if __name__ == "__main__":
    main()
